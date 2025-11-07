================================================================================
PROGRAM: ans-cuda
SOURCE FILES: 15
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/15: ans_encoder.h
// RELATIVE PATH: include/ans_encoder.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef ANS_ENCODER_
#define ANS_ENCODER_

#include "ans_encoder_table.h"
#include "ans_table_generator.h"
#include "cuhd_input_buffer.h"
#include "cuhd_definitions.h"
#include "cuhd_constants.h"

#include <memory>

struct Decoder_Info {
    UNIT_TYPE state;
    size_t bit;
    
    // encoded size in units
    size_t size;
};

class ANSEncoder {
    public:
        static std::shared_ptr<CUHDInputBuffer> encode(
            SYMBOL_TYPE* in,
            size_t size_in,
            std::shared_ptr<ANSEncoderTable> encoder_table);
    
    private:
        static void encode_memory(
            UNIT_TYPE* out,
            size_t size_out,
            SYMBOL_TYPE* in,
            size_t size_in,
            std::shared_ptr<ANSEncoderTable> encoder_table,
            std::shared_ptr<Decoder_Info> decoder_info);
};

#endif /* ANS_ENCODER_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 2/15: ans_encoder_table.h
// RELATIVE PATH: include/ans_encoder_table.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef ANS_ENCODER_TABLE_
#define ANS_ENCODER_TABLE_

#include "cuhd_constants.h"

#include <memory>
#include <vector>

struct ANSEncoderTable {
    struct ANSEncoderTableItem {
        
        // next state index
        std::uint32_t next_state;
        
        // code sequence to write to output
        std::uint32_t code_sequence;
        
        // length of code sequence
        std::uint32_t code_length;
        
        SYMBOL_TYPE symbol;
    };
    
    // maximum number of symbols
    size_t max_number_of_symbols;
    
    // number of symbols
    size_t number_of_symbols;
    
    // number of ANS states
    size_t number_of_states;
    
    // the table
    std::vector<std::vector<ANSEncoderTableItem>> table;
};

#endif /* ANS_ENCODER_TABLE */



////////////////////////////////////////////////////////////////////////////////
// FILE 3/15: ans_table_generator.h
// RELATIVE PATH: include/ans_table_generator.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef ANS_TABLE_GENERATOR_
#define ANS_TABLE_GENERATOR_

#include "cuhd_constants.h"
#include "cuhd_definitions.h"
#include "cuhd_codetable.h"
#include "ans_encoder_table.h"

#include <memory>
#include <vector>
#include <functional>

struct Distribution {
    std::shared_ptr<std::vector<double>> prob;
    std::shared_ptr<std::vector<size_t>> dist;
    std::shared_ptr<std::vector<SYMBOL_TYPE>> symbols;
};

struct XS_pair {SYMBOL_TYPE s; std::uint32_t next_state;};

struct Queue_Entry {double p; SYMBOL_TYPE s;};

struct Encoder_Table_Entry {
    std::uint32_t x;
    std::uint32_t rem;
    std::uint32_t shift;
    SYMBOL_TYPE symbol;};

class ANSTableGenerator {
    public:
        static Distribution generate_distribution(
            size_t seed,
            size_t n,
            size_t N,
            std::function<double(double)> fun);
        
        static Distribution generate_distribution_from_buffer(
            size_t seed,
            size_t N,
            std::uint8_t* in,
            size_t size);
        
        static std::shared_ptr<std::vector<SYMBOL_TYPE>> generate_test_data(
            std::shared_ptr<std::vector<size_t>> distr,
            size_t size,
            size_t num_states,
            size_t seed);
        
        static std::shared_ptr<std::vector<std::vector<Encoder_Table_Entry>>>
            generate_table(
            std::shared_ptr<std::vector<double>> P_s,
            std::shared_ptr<std::vector<size_t>> L_s,
            std::shared_ptr<std::vector<SYMBOL_TYPE>> symbols,
            size_t num_symbols,
            size_t num_states);
            
        static std::shared_ptr<CUHDCodetable> get_decoder_table(
            std::shared_ptr<ANSEncoderTable> enc_table);
        
        static std::shared_ptr<ANSEncoderTable> generate_encoder_table(
            std::shared_ptr<std::vector<std::vector<Encoder_Table_Entry>>> tab);
        
        static size_t get_max_compressed_size(
            std::shared_ptr<ANSEncoderTable> encoder_table, size_t input_size);
};

#endif /* ANS_TABLE_GENERATOR_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 4/15: cuhd_codetable.h
// RELATIVE PATH: include/cuhd_codetable.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_CODETABLE_
#define CUHD_CODETABLE_

#include "cuhd_constants.h"
#include "cuhd_definitions.h"

#include <memory>
#include <cstring>

struct CUHDCodetableItem {
    std::uint16_t next_state;
    std::uint8_t symbol;
    std::uint8_t min_num_bits;
};

class CUHDCodetable {
    public:
        CUHDCodetable(size_t num_entries);

        size_t get_size();
        size_t get_num_entries();
        size_t get_max_codeword_length();
        
        CUHDCodetableItem* get();
        
    private:
        
        // total number of rows
        size_t size_;

        // actual number of items
        size_t num_entries_;
        
        cuhd_buf(CUHDCodetableItem, table_);
};

#endif /* CUHD_CODETABLE_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 5/15: cuhd_constants.h
// RELATIVE PATH: include/cuhd_constants.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_CONSTANTS_
#define CUHD_CONSTANTS_

#include <cstdint>

// maximum codeword length this implementation can process
#define MAX_CODEWORD_LENGTH 11

// data type of a unit
#define UNIT_TYPE std::uint32_t

// state register type
#define STATE_TYPE std::uint32_t

// data type of a symbol
#define SYMBOL_TYPE std::uint8_t

// data type for storing the bit length of codewords
#define BIT_COUNT_TYPE std::uint8_t

#endif /* CUHD_CONSTANTS_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 6/15: cuhd_cuda_definitions.h
// RELATIVE PATH: include/cuhd_cuda_definitions.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_CUDA_DEFINITIONS_
#define CUHD_CUDA_DEFINITIONS_

#include <cuda.h>

#include <iostream>

// CUERR may be called for error checking
#define CUERR {                                                              \
    cudaError_t err;                                                         \
    if ((err = cudaGetLastError()) != cudaSuccess) {                         \
       std::cout << "CUDA error: " << cudaGetErrorString(err) << " : "       \
                 << __FILE__ << ", line " << __LINE__ << std::endl;          \
       exit(1);                                                              \
    }                                                                        \
}

#endif /* CUHD_CUDA_DEFINITIONS */



////////////////////////////////////////////////////////////////////////////////
// FILE 7/15: cuhd_definitions.h
// RELATIVE PATH: include/cuhd_definitions.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_DEFINITIONS_
#define CUHD_DEFINITIONS_

#define cuhd_buf(TYPE, IDENTIFIER) std::shared_ptr<TYPE[]> IDENTIFIER
#define cuhd_out_buf(TYPE, IDENTIFIER) std::shared_ptr<TYPE[]> IDENTIFIER

#endif /* CUHD_DEFINITIONS_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 8/15: cuhd_gpu_decoder.h
// RELATIVE PATH: include/cuhd_gpu_decoder.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_GPU_DECODER_
#define CUHD_GPU_DECODER_

#include "cuhd_constants.h"
#include "cuhd_codetable.h"
#include "cuhd_util.h"
#include "cuhd_subsequence_sync_point.h"
#include "cuhd_cuda_definitions.h"

namespace cuhd {
    class CUHDGPUDecoder {
        public:
            static void decode(UNIT_TYPE* d_input_buffer,
                               size_t input_size,
                               SYMBOL_TYPE* d_output_buffer,
                               size_t output_size,
                               std::uint32_t* d_table,
                               uint4* d_sync_info,
                               std::uint32_t* d_output_sizes,
                               std::uint8_t* d_sequence_synced,
                               std::uint8_t* h_sequence_synced,
                               STATE_TYPE initial_state,
                               std::uint32_t initial_bit,
                               std::uint32_t number_of_states,
                               size_t max_codeword_length,
                               size_t preferred_subsequence_size,
                               size_t threads_per_block);
    };
}

#endif /* CUHD_GPU_DECODER */




////////////////////////////////////////////////////////////////////////////////
// FILE 9/15: cuhd_input_buffer.h
// RELATIVE PATH: include/cuhd_input_buffer.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_INPUT_BUFFER_
#define CUHD_INPUT_BUFFER_

#include <memory>

#include "cuhd_constants.h"
#include "cuhd_definitions.h"

class CUHDInputBuffer {
    public:
	    CUHDInputBuffer(UNIT_TYPE* buffer, size_t size,
	        size_t first_bit, size_t first_state);

	    // returns reference to compressed data
	    UNIT_TYPE* get_compressed_data();
	    
	    size_t get_first_bit();
	    size_t get_first_state();
	    size_t get_compressed_size();
	    size_t get_unit_size();

    private:
	    
	    // encoded data begins at this index
	    size_t first_bit_;
	    
	    // initial decoder state
	    size_t first_state_;
	    
	    // compressed size of input
	    size_t compressed_size_;

	    // size of a unit
	    const size_t unit_size_ = sizeof(UNIT_TYPE);
	
	    // buffer containing the compressed input
	    cuhd_buf(UNIT_TYPE, buffer_);
};

#endif /* CUHD_INPUT_BUFFER_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 10/15: cuhd_output_buffer.h
// RELATIVE PATH: include/cuhd_output_buffer.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_OUTPUT_BUFFER_
#define CUHD_OUTPUT_BUFFER_

#include "cuhd_constants.h"
#include "cuhd_definitions.h"

#include <memory>

class CUHDOutputBuffer {
    public:
	    CUHDOutputBuffer(size_t size);
	
	    // returns reference to uncompressed data
	    std::shared_ptr<SYMBOL_TYPE[]>& get_decompressed_data();

        void reverse();
	    size_t get_uncompressed_size();
	    size_t get_symbol_size();

    private:
	    // total size of decompressed output in symbols
	    size_t uncompressed_size_;

	    // size of a symbol in bytes
	    const size_t symbol_size_ = sizeof(SYMBOL_TYPE);

	    // buffer containing the decompressed output
	    cuhd_out_buf(SYMBOL_TYPE, buffer_);
};

#endif /* CUHD_OUTPUT_BUFFER_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 11/15: cuhd_subsequence_sync_point.h
// RELATIVE PATH: include/cuhd_subsequence_sync_point.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_SUBSEQUENCE_SYNC_POINT_
#define CUHD_SUBSEQUENCE_SYNC_POINT_

#include "cuhd_constants.h"

namespace cuhd {
    struct CUHDSubsequenceSyncPoint {
        std::uint32_t unit;
        std::uint32_t bit;
        std::uint32_t output_size;
        std::uint32_t state;
    };
}

#endif /* CUHD_SUBSEQUENCE_SYNC_POINT_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 12/15: cuhd_util.h
// RELATIVE PATH: include/cuhd_util.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#ifndef CUHD_UTIL_
#define CUHD_UTIL_

#include "cuhd_constants.h"

#include <string>
#include <functional>
#include <chrono>

namespace cuhd {
    class CUHDUtil {
        public:

            // calls given function and returns runtime in microseconds
            static std::pair<std::string, size_t> time(std::string s,
                std::function<void()> f);
            
            // easy to use timers
            #define TIMER_START(vec, label) vec.push_back(\
            cuhd::CUHDUtil::time(label, [&]() {
            
            #define TIMER_STOP }));
            
            // returns true if arrays equal, false otherwise        
            static bool equals(SYMBOL_TYPE* a, SYMBOL_TYPE* b, size_t size);

            // save integer division
            #define SDIV(n, m) ((n + m - 1) / m)
            
            // returns optimal subsequence size for given compression ratio
            static size_t optimal_subsequence_size(size_t input_size, 
                size_t output_size, size_t pref, size_t device_pref);
    };
}

#endif /* CUHD_UTIL_H_ */




////////////////////////////////////////////////////////////////////////////////
// FILE 13/15: multians.h
// RELATIVE PATH: include/multians.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#include "cuhd_constants.h"
#include "cuhd_codetable.h"
#include "cuhd_input_buffer.h"
#include "cuhd_output_buffer.h"
#include "cuhd_util.h"
#include "ans_encoder_table.h"
#include "ans_table_generator.h"
#include "ans_encoder.h"

#include "cuhd_cuda_definitions.h"
#include "cuhd_gpu_decoder.h"



////////////////////////////////////////////////////////////////////////////////
// FILE 14/15: main.cu
// RELATIVE PATH: src/main.cu
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#include <cassert>
#include <chrono>
#include <random>
#include <algorithm>
#include <iostream>
#include <iomanip>

#include "multians.h"

// encoder configuration //
#define NUM_SYMBOLS 256
#define NUM_STATES 1024

// seed for PRNG to generate random test data
#define SEED 5

// decoder configuration //

// SUBSEQUENCE_SIZE must be a multiple of 4
#define SUBSEQUENCE_SIZE 4

// number of GPU threads per thread block //
#define THREADS_PER_BLOCK 128

void run(long int input_size) {

  // print column headers
  std::cout << "\u03BB | compressed size (bytes) | ";
  std::cout << std::endl << std::endl;

  auto start = std::chrono::steady_clock::now();

  for(float lambda = 0.1f; lambda < 2.5f; lambda += 0.16) {

    // vectors to record timings
    std::cout << std::left << std::setw(5) << lambda << std::setfill(' ');

    // generate random, exponentially distributed data
    auto dist = ANSTableGenerator::generate_distribution(
        SEED, NUM_SYMBOLS, NUM_STATES,
        [&](double x) {return lambda * exp(-lambda * x);});

    auto random_data = ANSTableGenerator::generate_test_data(
          dist.dist, input_size, NUM_STATES, SEED);

    // create an ANS table, based on the distribution
    auto table = ANSTableGenerator::generate_table(
        dist.prob, dist.dist, nullptr, NUM_SYMBOLS,
        NUM_STATES);

    // derive an encoder table from the ANS table
    auto encoder_table = ANSTableGenerator::generate_encoder_table(table);

    // derive a decoder table from the ANS table
    auto decoder_table = ANSTableGenerator::get_decoder_table(encoder_table);

    // tANS-encode the generated data using the encoder table
    auto input_buffer = ANSEncoder::encode(
        random_data->data(), input_size, encoder_table);

    // allocate buffer for the decoded output
    auto output_buffer = std::make_shared<CUHDOutputBuffer>(input_size);

    // allocate device buffer for compressed input
    size_t compressed_size = input_buffer->get_compressed_size();
    size_t input_buffer_bytes = sizeof(UNIT_TYPE) * (compressed_size + 4);
    UNIT_TYPE* d_input_buffer;
    cudaMalloc((void**)&d_input_buffer, input_buffer_bytes);
    cudaMemcpy(d_input_buffer, input_buffer->get_compressed_data(), 
        input_buffer_bytes, cudaMemcpyHostToDevice);

    // allocate device buffer for coding table
    size_t decoder_table_size = decoder_table->get_size() * sizeof(CUHDCodetableItem);
    std::uint32_t *d_decoder_table;
    cudaMalloc((void**)&d_decoder_table, decoder_table_size);
    cudaMemcpy(d_decoder_table, reinterpret_cast<std::uint32_t*>(decoder_table->get()), 
               decoder_table_size, cudaMemcpyHostToDevice); //cast the type CUHDCodetableItem 

    // allocate device buffer for decompressed output
    size_t output_buffer_bytes = sizeof(SYMBOL_TYPE) * output_buffer->get_uncompressed_size();
    SYMBOL_TYPE* d_output_buffer;
    cudaMalloc((void**)&d_output_buffer, output_buffer_bytes);

    size_t num_subseq = SDIV(compressed_size, SUBSEQUENCE_SIZE);
    size_t num_blocks = SDIV(num_subseq, THREADS_PER_BLOCK);

    // allocate device buffer for subsequence synchronization
    // Note the original type is cuhd::CUHDSubsequenceSyncPoint (uint4 is equivalent)
    uint4 *d_sync_info;
    cudaMalloc((void**) &d_sync_info, num_subseq * sizeof(uint4));
    cudaMemset(d_sync_info, 0, num_subseq * sizeof(uint4));

    // allocate device buffer for size of output for each subsequence
    std::uint32_t *d_output_sizes;
    cudaMalloc((void**) &d_output_sizes, num_subseq * sizeof(std::uint32_t));

    // allocate device buffer for indicating inter-sequence synchronisation
    std::uint8_t *d_sequence_synced;
    cudaMalloc((void**)&d_sequence_synced, num_blocks * sizeof(std::uint8_t));
    cudaMemset(d_sequence_synced, 0, num_blocks * sizeof(std::uint8_t));

    std::uint8_t* h_sequence_synced = (std::uint8_t*) malloc(num_blocks * sizeof(std::uint8_t));

    // decode the compressed data on a GPU

    cuhd::CUHDGPUDecoder::decode(
        d_input_buffer, input_buffer->get_compressed_size(),
        d_output_buffer, output_buffer->get_uncompressed_size(),
        d_decoder_table,
        d_sync_info,
        d_output_sizes,
        d_sequence_synced,
        h_sequence_synced,
        input_buffer->get_first_state(),
        input_buffer->get_first_bit(), 
        decoder_table->get_num_entries(),
        11, 
        SUBSEQUENCE_SIZE, 
        THREADS_PER_BLOCK);

      // copy decompressed output from the GPU to the host system
    cudaMemcpy(output_buffer->get_decompressed_data().get(), d_output_buffer, 
          output_buffer_bytes, cudaMemcpyDeviceToHost);

    // reverse all bytes
    output_buffer->reverse();

    // check for errors in decompressed data
    if(cuhd::CUHDUtil::equals(random_data->data(),
          output_buffer->get_decompressed_data().get(), input_size));
    else std::cout << "********* MISMATCH ************" << std::endl;

    // print compressed size (bytes)
    std::cout << std::left << std::setw(10)
      << input_buffer->get_compressed_size() * sizeof(UNIT_TYPE)
      << std::setfill(' ') << std::endl;

    cudaFree(d_input_buffer);
    cudaFree(d_output_buffer);
    cudaFree(d_decoder_table);
    cudaFree(d_sync_info);
    cudaFree(d_output_sizes);
    cudaFree(d_sequence_synced);
    free(h_sequence_synced);
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Total elapsed time " << time * 1e-9f << " (s)\n";
}

int main(int argc, char **argv) {

  // name of the binary file
  const char* bin = argv[0];

  auto print_help = [&]() {
    std::cout << "USAGE: " << bin << "<size of input in megabytes> " << std::endl;
  };

  if(argc < 2) {print_help(); return 1;}

  // input size in MB
  const long int size = atoi(argv[1]) * 1024 * 1024;

  if(size < 1) {
    print_help();
    return 1;
  }

  // SUBSEQUENCE_SIZE must be a multiple of 4
  assert(SUBSEQUENCE_SIZE % 4 == 0);

  // run the test
  run(size);

  return 0;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 15/15: multians_gpu_decoder.cu
// RELATIVE PATH: src/multians_gpu_decoder.cu
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#include "cuhd_gpu_decoder.h"

//#include <thrust/device_ptr.h>
//#include <thrust/scan.h>

__device__ __forceinline__ void decode_subsequence(
    std::uint32_t subsequence_size,
    std::uint32_t current_subsequence,
    std::uint32_t subsequences_processed,
    UNIT_TYPE mask,
    std::uint32_t shift,
    std::uint32_t start_bit,
    std::uint32_t &in_pos,
    UNIT_TYPE* in_ptr,
    UNIT_TYPE &window,
    UNIT_TYPE &next,
    STATE_TYPE &state,
    std::uint32_t &last_word_unit,
    std::uint32_t &last_word_bit,
    std::uint32_t &num_symbols,
    std::uint32_t &out_pos,
    SYMBOL_TYPE* out_ptr,
    std::uint32_t &next_out_pos,
    const uint* __restrict__ table,
    const std::uint32_t bits_in_unit,
    const std::uint32_t number_of_states,
    std::uint32_t &last_at,
    STATE_TYPE &last_state,
    bool overflow,
    bool write_output) {

      // current unit in this subsequence
      std::uint32_t current_unit = 0;

      // current bit position in unit
      std::uint32_t at = start_bit;

      // number of symbols found in this subsequence
      std::uint32_t num_symbols_l = 0;

      UNIT_TYPE copy_next = next;

      auto load_next = [&]() {
        window = in_ptr[in_pos];
        next = in_ptr[in_pos + 1];
        copy_next = next;
      };

      // shift to start
      if(current_subsequence == 0 || subsequences_processed == 0) {

        copy_next <<= bits_in_unit - at;

        next >>= at;
        window >>= at;
        window |= copy_next;
      }

      // perform overflow from previous subsequence
      if(overflow && current_subsequence > 0 && subsequences_processed == 0) {

        // decode first symbol
        const uint hit_p = table[state - number_of_states];
        const STATE_TYPE next_state_p = (std::uint16_t) (hit_p & 0x0000FFFF);
        std::uint32_t taken = hit_p >> 24;

        state = (next_state_p << taken) | (~(mask << taken) & window);

        while(state < number_of_states) {
          std::uint32_t shift_w = window >> taken;
          ++taken;
          state = (state << 1) | (~(mask << 1) & shift_w);
        }

        if(at == 0) {
          ++num_symbols_l;

          if(write_output) {
            if(out_pos < next_out_pos) {
              out_ptr[out_pos] = (hit_p & ((std::uint32_t) 0x00FF0000)) >> 16;
              ++out_pos;
            }
          }
        }

        if(taken > 0) {
          copy_next = next;
          copy_next <<= bits_in_unit - taken;
        }

        else copy_next = 0;

        next >>= taken;
        window >>= taken;
        at += taken;
        window |= copy_next;

        // overflow
        if(at > bits_in_unit) {
          ++in_pos;
          load_next();
          at -= bits_in_unit;
          window >>= at;
          next >>= at;

          copy_next <<= bits_in_unit - at;
          window |= copy_next;
        }

        if(at == bits_in_unit) {
          ++in_pos;
          load_next();
          at = 0;
        }
      }

      while(current_unit < subsequence_size) {

        while(at < bits_in_unit) {

          last_state = state;

          const uint hit = table[state - number_of_states];

          // decode a symbol
          const STATE_TYPE next_state = (std::uint16_t) (hit & 0x0000FFFF);
          std::uint32_t taken = hit >> 24;

          state = (next_state << taken) | (~(mask << taken) & window);

          while(state < number_of_states) {
            shift = window >> taken;
            ++taken;
            state = (state << 1) | (~(mask << 1) & shift);
          }

          ++num_symbols_l;

          if(write_output) {
            if(out_pos < next_out_pos) {
              out_ptr[out_pos] = (hit & ((std::uint32_t) 0x00FF0000)) >> 16;
              ++out_pos;
            }
          }

          if(taken > 0) {
            copy_next = next;
            copy_next <<= bits_in_unit - taken;
          }

          else copy_next = 0;

          next >>= taken;
          window >>= taken;
          last_word_bit = at;
          at += taken;
          window |= copy_next;
          last_word_unit = current_unit;
        }

        // refill decoder window if necessary
        ++current_unit;
        ++in_pos;

        load_next();

        if(at == bits_in_unit) {
          at = 0;
        }

        else {
          at -= bits_in_unit;
          window >>= at;
          next >>= at;

          copy_next <<= bits_in_unit - at;
          window |= copy_next;
        }
      }

      num_symbols = num_symbols_l;
      last_at = at;
    }

__global__ void phase1_decode_subseq(
    std::uint32_t subsequence_size,
    std::uint32_t total_num_subsequences,
    std::uint32_t table_size,
    UNIT_TYPE* in_ptr,
    const uint* __restrict__ table,
    uint4* sync_points,
    const std::uint32_t bits_in_unit,
    const std::uint32_t number_of_states,
    const STATE_TYPE initial_state,
    const std::uint32_t initial_bit) {

  const std::uint32_t gid = blockDim.x * blockIdx.x + threadIdx.x;

  if(gid * 4 < total_num_subsequences) {
    std::uint32_t current_subsequence = gid * 4;
    std::uint32_t in_pos = gid * subsequence_size * 4;

    // mask
    const UNIT_TYPE mask = (UNIT_TYPE) (0) - 1;

    // shift right
    const std::uint32_t shift = bits_in_unit - table_size;

    std::uint32_t out_pos = 0;
    std::uint32_t next_out_pos = 0;
    std::uint8_t* out_ptr = 0;

    // current state
    STATE_TYPE state = initial_state;

    // sliding window
    UNIT_TYPE window = in_ptr[in_pos];
    UNIT_TYPE next = in_ptr[in_pos + 1];

    // start bit of last codeword in this subsequence
    std::uint32_t last_word_unit = 0;
    std::uint32_t last_word_bit = 0;

    // last state in this subsequence
    STATE_TYPE last_state;

    // number of symbols found in this subsequence
    std::uint32_t num_symbols = 0;

    // bit position of next codeword
    std::uint32_t last_at = (gid == 0) ?
      bits_in_unit - initial_bit : 0;

    std::uint32_t subsequences_processed = 0;
    bool synchronised_flag = false;

    std::uint32_t last_subsequence = blockDim.x * (blockIdx.x + 1) * 4;
    if(last_subsequence > total_num_subsequences)
      last_subsequence = total_num_subsequences;

    auto sync = [&](std::uint32_t i) {
      if(subsequences_processed >= 4) {
        uint4 sync_point = sync_points[current_subsequence + i];

        if(sync_point.x == last_word_unit
            && sync_point.y == last_word_bit
            && sync_point.w == last_state) {
          synchronised_flag = true;
        }
      }
    };

    uint4 s0, s1, s2, s3;
    bool wrt0 = false;
    bool wrt1 = false;
    bool wrt2 = false;
    bool wrt3 = false;

    while(subsequences_processed < blockDim.x * 4) {

      if(!synchronised_flag
          && current_subsequence < last_subsequence) {

        decode_subsequence(subsequence_size, current_subsequence,
            subsequences_processed,
            mask, shift, last_at, in_pos, in_ptr,
            window, next,
            state, last_word_unit, last_word_bit, num_symbols,
            out_pos, out_ptr, next_out_pos, table, bits_in_unit,
            number_of_states, last_at, last_state, false, false);

        sync(0);
        s0 = {last_word_unit, last_word_bit, num_symbols, last_state};
        wrt0 = true;
      }

      if(!synchronised_flag
          && current_subsequence < last_subsequence) {

        decode_subsequence(subsequence_size, current_subsequence + 1,
            subsequences_processed + 1,
            mask, shift, last_at, in_pos, in_ptr,
            window, next,
            state, last_word_unit, last_word_bit, num_symbols,
            out_pos, out_ptr, next_out_pos, table, bits_in_unit,
            number_of_states, last_at, last_state, false, false);

        sync(1);
        s1 = {last_word_unit, last_word_bit, num_symbols, last_state};
        wrt1 = true;
      }

      if(!synchronised_flag
          && current_subsequence < last_subsequence) {

        decode_subsequence(subsequence_size, current_subsequence + 2,
            subsequences_processed + 2,
            mask, shift, last_at, in_pos, in_ptr,
            window, next,
            state, last_word_unit, last_word_bit, num_symbols,
            out_pos, out_ptr, next_out_pos, table, bits_in_unit,
            number_of_states, last_at, last_state, false, false);

        sync(2);
        s2 = {last_word_unit, last_word_bit, num_symbols, last_state};
        wrt2 = true;
      }

      if(!synchronised_flag
          && current_subsequence < last_subsequence) {

        decode_subsequence(subsequence_size, current_subsequence + 3,
            subsequences_processed + 3,
            mask, shift, last_at, in_pos, in_ptr,
            window, next,
            state, last_word_unit, last_word_bit, num_symbols,
            out_pos, out_ptr, next_out_pos, table, bits_in_unit,
            number_of_states, last_at, last_state, false, false);

        sync(3);
        s3 = {last_word_unit, last_word_bit, num_symbols, last_state};
        wrt3 = true;
      }

      if(wrt0) {
        sync_points[current_subsequence] = s0;
        wrt0 = false;
      }

      if(wrt1) {
        sync_points[current_subsequence + 1] = s1;
        wrt1 = false;
      }

      if(wrt2) {
        sync_points[current_subsequence + 2] = s2;
        wrt2 = false;
      }

      if(wrt3) {
        sync_points[current_subsequence + 3] = s3;
        wrt3 = false;
      }

      current_subsequence += 4;
      subsequences_processed += 4;

      __syncthreads();
    }
  }
}

__global__ void phase2_synchronise_blocks(
    std::uint32_t subsequence_size,
    std::uint32_t total_num_subsequences,
    std::uint32_t table_size,
    std::uint32_t num_blocks,
    UNIT_TYPE* in_ptr,
    const uint* __restrict__ table,
    uint4* sync_points,
    SYMBOL_TYPE* block_synchronised,
    const std::uint32_t bits_in_unit,
    const std::uint32_t number_of_states,
    const STATE_TYPE initial_state) {

  const std::uint32_t gid = blockIdx.x;
  const std::uint32_t num_of_seams = num_blocks - 1;

  if(gid < num_of_seams) {

    // mask
    const UNIT_TYPE mask = (UNIT_TYPE) (0) - 1;

    // shift
    const std::uint32_t shift = bits_in_unit - table_size;

    std::uint32_t out_pos = 0;
    std::uint32_t next_out_pos = 0;
    std::uint8_t* out_ptr = 0;

    // jump to first sequence of the block
    std::uint32_t current_subsequence = (gid + 1) * blockDim.x;

    // search for synchronised sequences at the end of previous block
    uint4 sync_point = sync_points[current_subsequence - 1];

    // current unit
    std::uint32_t in_pos = (current_subsequence - 1) * subsequence_size;

    // start bit of last codeword in this subsequence
    std::uint32_t last_word_unit = in_pos + sync_point.x;
    std::uint32_t last_word_bit = sync_point.y;

    // state
    STATE_TYPE state = sync_point.w;

    // last state in this subsequence
    STATE_TYPE last_state;

    // number of symbols found in this subsequence
    std::uint32_t num_symbols = 0;

    std::uint32_t last_at = sync_point.y;

    in_pos += sync_point.x;

    // sliding window
    UNIT_TYPE window = in_ptr[in_pos];
    UNIT_TYPE next = in_ptr[in_pos + 1];

    std::uint32_t subsequences_processed = 0;
    bool synchronised_flag = false;

    while(subsequences_processed < blockDim.x) {

      if(!synchronised_flag) {
        decode_subsequence(subsequence_size, current_subsequence,
            subsequences_processed,
            mask, shift, last_at, in_pos, in_ptr, 
            window, next, state,
            last_word_unit, last_word_bit, num_symbols,
            out_pos, out_ptr, next_out_pos, table, bits_in_unit,
            number_of_states, last_at, last_state, true, false);

        sync_point = sync_points[current_subsequence];

        // if sync point detected
        if(sync_point.x == last_word_unit
            && sync_point.y == last_word_bit
            && sync_point.w == last_state) {
          sync_point.z = num_symbols;

          block_synchronised[gid + 1] = 1;
          synchronised_flag = true;
        }

        // correct erroneous position data
        else {
          sync_point.x = last_word_unit;
          sync_point.y = last_word_bit;
          sync_point.z = num_symbols;
          sync_point.w = last_state;

          block_synchronised[gid + 1] = 0;
        }

        sync_points[current_subsequence] = sync_point;
      }

      ++current_subsequence;
      ++subsequences_processed;

      __syncthreads();
    }
  }
}

__global__ void phase3_copy_num_symbols_from_sync_points_to_aux(
    std::uint32_t total_num_subsequences,
    const uint4* __restrict__ sync_points,
    std::uint32_t* subsequence_output_sizes) {

  const std::uint32_t gid = blockDim.x * blockIdx.x + threadIdx.x;

  if(gid < total_num_subsequences) {
    subsequence_output_sizes[gid] = sync_points[gid].z;
  }
}

__global__ void phase3_copy_num_symbols_from_aux_to_sync_points(
    std::uint32_t total_num_subsequences,
    uint4* sync_points,
    const std::uint32_t* __restrict__ subsequence_output_sizes) {

  const std::uint32_t gid = blockDim.x * blockIdx.x + threadIdx.x;

  if(gid < total_num_subsequences) {
    sync_points[gid].z = subsequence_output_sizes[gid];
  }
}

__global__ void phase4_decode_write_output(
    std::uint32_t subsequence_size,
    std::uint32_t total_num_subsequences,
    std::uint32_t table_size,
    UNIT_TYPE* in_ptr,
    SYMBOL_TYPE* out_ptr,
    std::uint32_t output_size,
    const uint* __restrict__ table,
    const uint4* __restrict__ sync_points,
    const std::uint32_t bits_in_unit,
    const std::uint32_t number_of_states,
    const STATE_TYPE initial_state,
    const std::uint32_t initial_bit) {

  const std::uint32_t gid = blockDim.x * blockIdx.x + threadIdx.x;

  if(gid < total_num_subsequences) {

    // mask
    const UNIT_TYPE mask = (UNIT_TYPE) (0) - 1;

    // shift
    const size_t shift = bits_in_unit - table_size;

    // start bit of last codeword in this subsequence
    std::uint32_t last_word_unit = 0;
    std::uint32_t last_word_bit = 0;

    // state
    STATE_TYPE state = initial_state;

    // number of symbols found in this subsequence
    std::uint32_t num_symbols = 0;

    // bit position of next codeword
    std::uint32_t last_at = 0;

    // last state in this subsequence
    STATE_TYPE last_state;

    std::uint32_t subsequences_processed = 0;

    std::uint32_t current_subsequence = gid;
    std::uint32_t in_pos = current_subsequence * subsequence_size;

    uint4 sync_point = sync_points[current_subsequence];
    uint4 next_sync_point = sync_points[current_subsequence + 1];

    std::uint32_t out_pos = sync_point.z;
    std::uint32_t next_out_pos = gid == total_num_subsequences - 1 ?
      output_size : next_sync_point.z;

    if(gid > 0) {
      sync_point = sync_points[current_subsequence - 1];
      in_pos = (current_subsequence - 1) * subsequence_size;
      state = sync_point.w;
    }

    // sliding window
    UNIT_TYPE window = in_ptr[in_pos];
    UNIT_TYPE next = in_ptr[in_pos + 1];

    // start bit
    std::uint32_t start = bits_in_unit - initial_bit;

    if(gid > 0) {
      in_pos += sync_point.x;
      start = sync_point.y;

      window = in_ptr[in_pos];
      next = in_ptr[in_pos + 1];
    }

    // overflow from previous subsequence, decode, write output
    decode_subsequence(subsequence_size, current_subsequence,
        subsequences_processed, mask, shift,
        start, in_pos, in_ptr, window, next, state,
        last_word_unit, last_word_bit, num_symbols, out_pos, out_ptr,
        next_out_pos, table, bits_in_unit, number_of_states,
        last_at, last_state, true, true);
  }
}

void cuhd::CUHDGPUDecoder::decode(
    UNIT_TYPE* d_input_buffer,
    size_t input_size,
    SYMBOL_TYPE* d_output_buffer,
    size_t output_size,
    std::uint32_t* d_table,
    uint4* d_sync_info,
    std::uint32_t* d_output_sizes,
    std::uint8_t* d_sequence_synced,
    std::uint8_t* h_sequence_synced,
    STATE_TYPE initial_state,
    std::uint32_t initial_bit,
    std::uint32_t number_of_states,
    size_t max_codeword_length,
    size_t preferred_subsequence_size,
    size_t threads_per_block) 
{

  size_t num_subseq = SDIV(input_size, preferred_subsequence_size);
  size_t num_sequences = SDIV(num_subseq, threads_per_block);

  const std::uint32_t bits_in_unit = sizeof(UNIT_TYPE) * 8;

  // launch phase 1 (intra-sequence synchronisation)
  phase1_decode_subseq<<<num_sequences, threads_per_block>>>(
      preferred_subsequence_size,
      num_subseq,
      max_codeword_length,
      d_input_buffer,
      d_table,
      d_sync_info,
      bits_in_unit,
      number_of_states,
      initial_state,
      initial_bit);

  // launch phase 2 (inter-sequence synchronisation)
  bool blocks_synchronised = true;

  do {
    phase2_synchronise_blocks<<<num_sequences, threads_per_block>>>(
        preferred_subsequence_size,
        num_subseq,
        max_codeword_length,
        num_sequences,
        d_input_buffer,
        d_table,
        d_sync_info,
        d_sequence_synced,
        bits_in_unit,
        number_of_states,
        initial_state);

    cudaMemcpy(h_sequence_synced, d_sequence_synced,
        num_sequences * sizeof(std::uint8_t), cudaMemcpyDeviceToHost);

    bool zero_found = false;

    for(size_t i = 1; i < num_sequences-1; ++i) {
      if(h_sequence_synced[i] == 0) {
        zero_found = true;
        break;
      }
    }

    if(zero_found) {
      blocks_synchronised = false;
    }

    else {
      blocks_synchronised = true;
    }

  } while(!blocks_synchronised);

  // launch phase 3 (parallel prefix sum)

  phase3_copy_num_symbols_from_sync_points_to_aux<<<
    num_sequences, threads_per_block>>>(num_subseq, d_sync_info, d_output_sizes);

  //thrust::device_ptr<std::uint32_t> thrust_sync_points(d_output_sizes);
  //thrust::exclusive_scan(thrust_sync_points,
  //thrust_sync_points + num_subseq, thrust_sync_points); 

  std::uint32_t *h_output_sizes = (std::uint32_t*) malloc ((num_subseq + 1) * sizeof(std::uint32_t));
  h_output_sizes[0] = 0;
  cudaMemcpy(h_output_sizes + 1, d_output_sizes, num_subseq * sizeof(std::uint32_t), cudaMemcpyDeviceToHost);

  for (int i = 1; i < num_subseq; i++) {
    h_output_sizes[i] += h_output_sizes[i-1];
  }
  cudaMemcpy(d_output_sizes, h_output_sizes, num_subseq * sizeof(std::uint32_t), cudaMemcpyHostToDevice);
  free(h_output_sizes);

  phase3_copy_num_symbols_from_aux_to_sync_points<<<
    num_sequences, threads_per_block>>>(num_subseq, d_sync_info, d_output_sizes);

  // launch phase 4 (final decoding)
  phase4_decode_write_output<<<num_sequences, threads_per_block>>>(
      preferred_subsequence_size,
      num_subseq,
      max_codeword_length,
      d_input_buffer,
      d_output_buffer,
      output_size,
      d_table,
      d_sync_info,
      bits_in_unit,
      number_of_states,
      initial_state,
      initial_bit);
}



