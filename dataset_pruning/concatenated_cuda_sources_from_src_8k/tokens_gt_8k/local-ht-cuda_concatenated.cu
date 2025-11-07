================================================================================
PROGRAM: local-ht-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: helper.cu
// RELATIVE PATH: src/helper.cu
////////////////////////////////////////////////////////////////////////////////

#include "helper.hpp"

std::vector<std::string> read_fasta(std::string in_file, int &largest){
    std::ifstream in_stream(in_file);
    std::string in_line;
    std::vector<std::string> in_sequences;
    int max_size = 0;

    if(in_stream.is_open())
    {
      while(getline(in_stream, in_line))
      {
          if(in_line[0] == '>'){
            continue;
          }else{
            std::string seq = in_line;
            in_sequences.push_back(seq);
            if(max_size < seq.length())
                max_size = seq.length();
          }
      }
      in_stream.close();
    }
    largest = max_size;
    return in_sequences;
}

void read_locassm_data(std::vector<CtgWithReads> *data_in, std::string fname, 
uint32_t& max_ctg_size, uint32_t& total_r_reads, uint32_t& total_l_reads, uint32_t& max_read_size, uint32_t& max_r_count, uint32_t& max_l_count){
    std::ifstream f(fname);
    std::string line;
    max_ctg_size = 0, total_l_reads = 0, total_r_reads = 0, max_read_size = 0, max_read_size = 0, max_l_count = 0, max_r_count = 0;
    while(getline(f, line)) {
      std::stringstream ss(line);
      CtgWithReads temp_in;
      int lsize = 0, rsize = 0;
      //CtgWithReads ctg_with_reads;
      ss >> temp_in.cid >> temp_in.seq >> temp_in.depth >> lsize >> rsize;
      total_l_reads += lsize;
      total_r_reads += rsize;
      if(max_r_count < rsize)
        max_r_count = rsize;
      if(max_l_count < lsize)
        max_l_count = lsize;
      temp_in.max_reads = max(lsize, rsize);
      if (temp_in.seq.size() > max_ctg_size)
          max_ctg_size = temp_in.seq.size();
      for (int i = 0; i < lsize; i++) {
        ReadSeq read_seq;
        ss >> read_seq.read_id >> read_seq.seq >> read_seq.quals;
        if(read_seq.seq.size() > max_read_size)
          max_read_size = read_seq.seq.size();
        temp_in.reads_left.push_back(read_seq);
      }
      for (int i = 0; i < rsize; i++) {
        ReadSeq read_seq;
        ss >> read_seq.read_id >> read_seq.seq >> read_seq.quals;
        if(read_seq.seq.size() > max_read_size)
          max_read_size = read_seq.seq.size();
        temp_in.reads_right.push_back(read_seq);
      }
      //ctgs_map->insert({ctg_with_reads.cid, ctg_with_reads});
      data_in->push_back(temp_in);
    }
    print_vals("inside max:", max_r_count);
  }

  void print_loc_data(std::vector<CtgWithReads> *data_in){
        for(int i = 0; i < (*data_in).size(); i++){
        print_vals("contig_id: ", (*data_in)[i].cid, "\n seq: ", (*data_in)[i].seq, "\n depth: ", (*data_in)[i].depth, "\n right: ", (*data_in)[i].reads_right.size(), "\n left: ",(*data_in)[i].reads_left.size());
        print_vals("**READS**");
        for(int j = 0; j< (*data_in)[i].reads_left.size(); j++){
            ReadSeq read = (*data_in)[i].reads_left[j];
            print_vals(read.read_id, " ", read.seq, " ", read.quals);
            print_vals("READ_SIZE:", read.seq.size(), "QUALS_SIZE:", read.quals.size());
        }
        for(int j = 0; j< (*data_in)[i].reads_right.size(); j++){
            ReadSeq read = (*data_in)[i].reads_right[j];
            print_vals(read.read_id, " ", read.seq, " ", read.quals);
            print_vals("READ_SIZE:", read.seq.size(), "QUALS_SIZE:", read.quals.size());
        }

    }
  }






////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: helper.hpp
// RELATIVE PATH: src/helper.hpp
////////////////////////////////////////////////////////////////////////////////


#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <sstream>
#include <chrono>

#define CUDA_CHECK(ans)                                                                  \
    {                                                                                    \
        gpuAssert((ans), __FILE__, __LINE__);                                            \
    }
inline void
gpuAssert(cudaError_t code, const char* file, int line, bool abort = true)
{
    if(code != cudaSuccess)
    {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if(abort)
            exit(code);
    }
}

struct timer{
double total_time = 0;
std::chrono::time_point<std::chrono::high_resolution_clock> time_begin;
std::chrono::time_point<std::chrono::high_resolution_clock> time_end;
std::chrono::duration<double> diff;

void timer_start(){
    time_begin = std::chrono::high_resolution_clock::now();
}

void timer_end(){
    time_end = std::chrono::high_resolution_clock::now();
}

double get_total_time(){
    diff = time_end - time_begin;
    return diff.count();
}


};

struct ReadSeq {
  std::string read_id;
  std::string seq;
  std::string quals;
};

struct CtgWithReads {
  int32_t cid;
  std::string seq;
  double depth;
  int max_reads;
  std::vector<ReadSeq> reads_left;
  std::vector<ReadSeq> reads_right;
};




std::vector<std::string> read_fasta(std::string in_file, int &largest);
void read_locassm_data(std::vector<CtgWithReads> *data_in, std::string fname, 
uint32_t& max_ctg_size, uint32_t& total_r_reads, uint32_t& total_l_reads, uint32_t& max_read_size, uint32_t& max_r_count, uint32_t& max_l_count);
//templated functions needs to be in the same translation unit
template<typename T>
void print_log(T _log){
    std::cout<<_log<<std::endl;
}

template<typename T>
void print_vals(T val){
    print_log(val);
}

template<typename T, typename... Types>
void print_vals(T val, Types... val_){
    if(sizeof...(val_) == 0){
        print_vals(val);
    }else{
        print_vals(val);
        print_vals(val_...);
        }
}

void print_loc_data(std::vector<CtgWithReads> *data_in);

inline void revcomp(char* str, char* str_rc, int size) {
  int size_rc = 0;
  for (int i = size - 1; i >= 0; i--) {
    switch (str[i]) {
      case 'A': str_rc[size_rc]= 'T'; break;
      case 'C': str_rc[size_rc]= 'G'; break;
      case 'G': str_rc[size_rc]= 'C'; break;
      case 'T': str_rc[size_rc]= 'A'; break;
      case 'N': str_rc[size_rc]= 'N'; break;
      case 'U': case 'R': case 'Y': case 'K': case 'M': case 'S': case 'W': case 'B': case 'D': case 'H': case 'V':
        str_rc[size_rc]= 'N';
        break;
      default:
        print_vals("Illegal char", str[i], "in revcomp of ");
    }
    size_rc++;
  }
}

inline std::string revcomp(std::string instr) {
  std::string str_rc;
  for (int i = instr.size() - 1; i >= 0; i--) {
    switch (instr[i]) {
      case 'A': str_rc += 'T'; break;
      case 'C': str_rc += 'G'; break;
      case 'G': str_rc += 'C'; break;
      case 'T': str_rc += 'A'; break;
      case 'N': str_rc += 'N'; break;
      case 'U': case 'R': case 'Y': case 'K': case 'M': case 'S': case 'W': case 'B': case 'D': case 'H': case 'V':
        str_rc += 'N';
        break;
      default:
        print_vals("Illegal char", instr[i], "in revcomp of ");
    }
  }
  return str_rc;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: kernel.cu
// RELATIVE PATH: src/kernel.cu
////////////////////////////////////////////////////////////////////////////////

#include "kernel.hpp"


__device__ int bcast_warp(int arg) {
    int laneId = threadIdx.x & 0x1f;
    int value;
    if (laneId == 0)        // Note unused variable for
        value = arg;        // all threads except lane 0
    value = __shfl_sync(0xffffffff, value, 0);   // Synchronize all threads in warp, and get "value" from lane 0
    if (value != arg && laneId == 0)
        printf("Thread %d failed. with val:%d, arg:%d \n", threadIdx.x, value, arg);
    return value;
}

__device__ void print_mer(cstr_type& mer){
   // if(threadIdx.x%32 == 0){
    for(int i = 0; i < mer.length; i++){
        printf("%c",mer.start_ptr[i]);
    }
    printf("\n");
   // }
}

__device__ void cstr_copy(cstr_type& str1, cstr_type& str2){

    for(int i = 0; i < str2.length; i++){
        str1.start_ptr[i] = str2.start_ptr[i];
    }
    str1.length = str2.length;
}

__device__ unsigned hash_func(cstr_type key, uint32_t max_size){
    unsigned hash, i;
    for(hash = i = 0; i < key.length; ++i)
    {
        hash += key.start_ptr[i];
        hash += (hash << 10);
        hash ^= (hash >> 6);
    }
    hash += (hash << 3);
    hash ^= (hash >> 11);
    hash += (hash << 15);
    return hash%max_size;//(hash & (HT_SIZE - 1));
}
#define MIX(h,k,m) { k *= m; k ^= k >> r; k *= m; h *= m; h ^= k; }

__device__
uint32_t MurmurHashAligned2 (cstr_type key_in, uint32_t max_size)
{
  int len = key_in.length;
  char* key = key_in.start_ptr;
  const uint32_t m = 0x5bd1e995;
  const int r = 24;
  uint32_t seed = 0x3FB0BB5F;

  const unsigned char * data = (const unsigned char *)key;

  uint32_t h = seed ^ len;

  int align = (uint64_t)data & 3;

  if(align && (len >= 4))
  {
    /* Pre-load the temp registers  */

    uint32_t t = 0, d = 0;

    switch(align)
    {
      case 1: t |= data[2] << 16;
      case 2: t |= data[1] << 8;
      case 3: t |= data[0];
    }

    t <<= (8 * align);

    data += 4-align;
    len -= 4-align;

    int sl = 8 * (4-align);
    int sr = 8 * align;

    /* Mix */

    while(len >= 4)
    {
      d = *(uint32_t *)data;
      t = (t >> sr) | (d << sl);

      uint32_t k = t;

      MIX(h,k,m);

      t = d;

      data += 4;
      len -= 4;
    }

    /* Handle leftover data in temp registers  */

    d = 0;

    if(len >= align)
    {
      switch(align)
      {
      case 3: d |= data[2] << 16;
      case 2: d |= data[1] << 8;
      case 1: d |= data[0];
      }

      uint32_t k = (t >> sr) | (d << sl);
      MIX(h,k,m);

      data += align;
      len -= align;

      /* Handle tail bytes  */

      switch(len)
      {
      case 3: h ^= data[2] << 16;
      case 2: h ^= data[1] << 8;
      case 1: h ^= data[0];
          h *= m;
      };
    }
    else
    {
      switch(len)
      {
      case 3: d |= data[2] << 16;
      case 2: d |= data[1] << 8;
      case 1: d |= data[0];
      case 0: h ^= (t >> sr) | (d << sl);
          h *= m;
      }
    }

    h ^= h >> 13;
    h *= m;
    h ^= h >> 15;

    return h%max_size;
  }
  else
  {
    while(len >= 4)
    {
      uint32_t k = *(uint32_t *)data;

      MIX(h,k,m);

      data += 4;
      len -= 4;
    }

    /* Handle tail bytes  */

    switch(len)
    {
    case 3: h ^= data[2] << 16;
    case 2: h ^= data[1] << 8;
    case 1: h ^= data[0];
        h *= m;
    };

    h ^= h >> 13;
    h *= m;
    h ^= h >> 15;

    return h%max_size;
  }
}


__device__ void ht_insert(loc_ht* thread_ht, cstr_type kmer_key, MerFreqs mer_val, uint32_t max_size){
    unsigned hash_val = hash_func(kmer_key, max_size);
    //int count = 0; // for debugging
    while(true){
        int if_empty = thread_ht[hash_val].key.length; // length is set to some unimaginable number to indicate if its empty
        if(if_empty == EMPTY){ //the case where there is a key but no val, will not happen

            thread_ht[hash_val].key = kmer_key;
            thread_ht[hash_val].val = mer_val;
            return;
        }
        hash_val = (hash_val +1 ) % max_size;//(hash_val + 1) & (HT_SIZE-1);

    }
}
//overload for bool vals
__device__ void ht_insert(loc_ht_bool* thread_ht, cstr_type kmer_key, bool bool_val, uint32_t max_size){
    unsigned hash_val = hash_func(kmer_key, max_size);
    //int count = 0; // for debugging
    while(true){
        int if_empty = thread_ht[hash_val].key.length; // length is set to some unimaginable number to indicate if its empty
        if(if_empty == EMPTY){ //the case where there is a key but no val, will not happen
            thread_ht[hash_val].key = kmer_key;
            thread_ht[hash_val].val = bool_val;
            return;
        }
        hash_val = (hash_val +1 ) % max_size;//(hash_val + 1) & (HT_SIZE-1);
        //count++; //for debugging

    }
}


__device__ 
loc_ht& ht_get(loc_ht* thread_ht, cstr_type kmer_key, uint32_t max_size){
    unsigned hash_val = MurmurHashAligned2(kmer_key, max_size);
    unsigned orig_hash = hash_val;
    
    while(true){
        if(thread_ht[hash_val].key.length == EMPTY){
            return thread_ht[hash_val];
        }
        else if(thread_ht[hash_val].key == kmer_key){
            //printf("key found, returning\n");// keep this for debugging
            return thread_ht[hash_val];
        }
        hash_val = (hash_val +1 ) %max_size;//hash_val = (hash_val + 1) & (HT_SIZE -1);
        if(hash_val == orig_hash){ // loop till you reach the same starting positions and then return error
            printf("*****end reached, hashtable full*****\n"); // for debugging
            printf("*****end reached, hashtable full*****\n");
            printf("*****end reached, hashtable full*****\n");
           // return loc_ht(cstr_type(NULL,-1), MerFreqs());
        }
    }

}

//overload for bool vals
__device__ 
loc_ht_bool& ht_get(loc_ht_bool* thread_ht, cstr_type kmer_key, uint32_t max_size){
    unsigned hash_val = MurmurHashAligned2(kmer_key, max_size);
    unsigned orig_hash = hash_val;
    
    while(true){
        if(thread_ht[hash_val].key.length == EMPTY){
            return thread_ht[hash_val];
        }
        else if(thread_ht[hash_val].key == kmer_key){
            //printf("key found, returning\n");// keep this for debugging
            return thread_ht[hash_val];
        }
        hash_val = (hash_val +1 ) %max_size;//hash_val = (hash_val + 1) & (HT_SIZE -1);
        if(hash_val == orig_hash){ // loop till you reach the same starting positions and then return error
            printf("*****end reached, hashtable full*****\n"); // for debugging
            printf("*****end reached, hashtable full*****\n");
            printf("*****end reached, hashtable full*****\n");
           // return loc_ht(cstr_type(NULL,-1), MerFreqs());
        }
    }

}

__device__ 
loc_ht& ht_get_atomic(loc_ht* thread_ht, cstr_type kmer_key, uint32_t max_size){
    unsigned hash_val = MurmurHashAligned2(kmer_key, max_size);
    unsigned orig_hash = hash_val;

    while(true){
        int prev = atomicCAS(&thread_ht[hash_val].key.length, EMPTY, kmer_key.length);
        int mask = __match_any_sync(__activemask(), (unsigned long long)&thread_ht[hash_val]); // all the threads in the warp which have same address
        
        if(prev == EMPTY){
            thread_ht[hash_val].key.start_ptr = kmer_key.start_ptr;
            thread_ht[hash_val].val = {.hi_q_exts = {0}, .low_q_exts = {0}, .ext = 0, .count = 0};
        }
        __syncwarp(mask);
        if(prev != EMPTY && thread_ht[hash_val].key == kmer_key){
            //printf("key found, returning\n");// keep this for debugging
            return thread_ht[hash_val];
        }else if (prev == EMPTY){
            return thread_ht[hash_val];
        }
        hash_val = (hash_val +1 ) %max_size;//hash_val = (hash_val + 1) & (HT_SIZE -1);
        if(hash_val == orig_hash){ // loop till you reach the same starting positions and then return error
            printf("*****end reached, hashtable full*****\n"); // for debugging
            printf("*****end reached, hashtable full*****\n");
            printf("*****end reached, hashtable full*****\n");
        }
    }

}
__device__ char walk_mers(loc_ht* thrd_loc_ht, loc_ht_bool* thrd_ht_bool, uint32_t max_ht_size, int& mer_len, cstr_type& mer_walk_temp, cstr_type& longest_walk, cstr_type& walk, const int idx, int max_walk_len){
    char walk_result = 'X';
    #ifdef DEBUG_PRINT_GPU
    int test = 1;
    #endif
    for( int nsteps = 0; nsteps < max_walk_len; nsteps++){
        //check if there is a cycle in graph
        loc_ht_bool &temp_mer_loop = ht_get(thrd_ht_bool, mer_walk_temp, max_walk_len);
        if(temp_mer_loop.key.length == EMPTY){ // if the mer has not been visited, add it to the table and mark visited
            temp_mer_loop.key = mer_walk_temp;
            temp_mer_loop.val = true;
        }else{
            walk_result = 'R'; // if the table already contains this mer then a cycle exits, return the walk with repeat.
            #ifdef DEBUG_PRINT_GPU
            if(idx == test)
                printf("breaking at cycle found, res: %c\n", walk_result);
            #endif
            break;
        }

        loc_ht &temp_mer = ht_get(thrd_loc_ht, mer_walk_temp, max_ht_size);
        if(temp_mer.key.length == EMPTY){//if mer is not found then dead end reached, terminate the walk
            walk_result = 'X';
            #ifdef DEBUG_PRINT_GPU
            if(idx == test)
               printf("breaking at mer not found,res: %c\n", walk_result);
            #endif
            break;
        }
        char ext = temp_mer.val.ext;
        if(ext == 'F' || ext == 'X'){ // if the table points that ext is fork or dead end the terminate the walk
            walk_result = ext;
            #ifdef DEBUG_PRINT_GPU
                if(idx == test){
                    printf("breaking at dead end, res: %c\n", walk_result);
                    printf("Mer Looked up:\n");
                    print_mer(mer_walk_temp);
                    printf("ext:%c\n",temp_mer.val.ext);
                    printf("walk with mer_len:%d\n", mer_len);
                    print_mer(walk);
                }
            #endif
            break;
        }

         #ifdef DEBUG_PRINT_GPU
         if(test == idx){
             printf("Mer Looked up:\n");
             print_mer(mer_walk_temp);
             printf("ext:%c\n",temp_mer.val.ext);
             printf("walk with mer_len:%d\n", mer_len);
            // print_mer(walk);
         }
         #endif

        mer_walk_temp.start_ptr = mer_walk_temp.start_ptr + 1; // increment the mer pointer and append the ext
        mer_walk_temp.start_ptr[mer_walk_temp.length-1] = ext; // walk pointer points at the end of initial mer point.
        if (ext != 0) walk.length++;

        
    }
    
    #ifdef DEBUG_PRINT_GPU
    if(idx == test)
        for (int k = 0; k < max_walk_len; k++) {
            if(thrd_ht_bool[k].key.length != EMPTY){
                printf("from bool ht:\n");
                print_mer(thrd_ht_bool[k].key);
                printf("Bool:%d\n",thrd_ht_bool[k].val);
            }
        }
    #endif
    return walk_result;
}

__device__ 
void count_mers(loc_ht* thrd_loc_ht, char* loc_r_reads, uint32_t max_ht_size, char* loc_r_quals, uint32_t* reads_r_offset, uint32_t& r_rds_cnt, 
uint32_t* rds_count_r_sum, double& loc_ctg_depth, int& mer_len, uint32_t& qual_offset, int64_t& excess_reads, const long int idx){
    const int lane_id = threadIdx.x%32;
    cstr_type read;
    cstr_type qual;
    uint32_t running_sum_len = 0;
    // #ifdef DEBUG_PRINT_GPU
    // int test = 1;
    // if(DEBUG_PRINT_GPU && idx == test)
    //     printf("inside_count_mers, hash size:%d \n", max_ht_size);
    // #endif
    for(int i = 0; i < r_rds_cnt; i++){
        // #ifdef DEBUG_PRINT_GPU
        // if(DEBUG_PRINT_GPU && idx == test)
        //     printf("read loop iter:%d, thread:%d, loop max:%d\n",i, threadIdx.x, r_rds_cnt);
        // #endif
        read.start_ptr = loc_r_reads + running_sum_len;
        qual.start_ptr = loc_r_quals + running_sum_len;
        if(i == 0){
            if(idx == 0){
                read.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i];
                qual.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i];
                // #ifdef DEBUG_PRINT_GPU
                // if(DEBUG_PRINT_GPU && idx == test)
                //     printf("rds_count_r_sum[idx]:%d, rds_cnt:%d, read_length:%d, thread_id:%d\n",rds_count_r_sum[idx], r_rds_cnt, read.length, threadIdx.x);
                // #endif
                }
            else{  
                // printf("idx:%d, r_rdsx_cnt: %d, i: %d \n", idx, r_rds_cnt, i); 
                // printf("i:%d, rds_count:%d, idx:%d, thread:%d, blk:%d\n", i, r_rds_cnt, idx, threadIdx.x, blockIdx.x); 
                // #ifdef DEBUG_PRINT_GPU
                // if(DEBUG_PRINT_GPU && idx == test)
                //     printf("rds_count_r_sum[idx]:%d,rds_count_r_sum[idx-1]:%d,i:%d, rds_cnt:%d, reads_offset_0:%d, thread:%d\n",rds_count_r_sum[idx], rds_count_r_sum[idx-1],i, r_rds_cnt, read.length, threadIdx.x);
                // #endif
                if(rds_count_r_sum[idx - 1] == 0){
                    read.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i];
                    qual.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i];                    
                }else{
                    read.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i] - reads_r_offset[(rds_count_r_sum[idx - 1] -1)];
                    qual.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i] - reads_r_offset[(rds_count_r_sum[idx - 1] -1)];
                 }
            }
        }
        else{
            read.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i] - reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + (i-1)];
            qual.length = reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + i] - reads_r_offset[(rds_count_r_sum[idx] - r_rds_cnt) + (i-1)];
            // #ifdef DEBUG_PRINT_GPU
            // if(DEBUG_PRINT_GPU && idx == test)
            //      printf("rds_count_r_sum[idx]:%d, rds_cnt:%d, reads_offset_0:%d, thread:%d\n",rds_count_r_sum[idx], r_rds_cnt, read.length, threadIdx.x);
            // #endif
                
            }
        // #ifdef DEBUG_PRINT_GPU
        // if(DEBUG_PRINT_GPU && idx == test){
        //     printf("mer_len:%d, read_len:%d\n",mer_len, read.length);
        //     printf("read from idx:%d, thread:%d\n", idx, threadIdx.x);
        //     print_mer(read);
        //   }
        // #endif
        if (mer_len > read.length) // skip the read which is smaller than merlen
            continue;
        int num_mers = read.length - mer_len;
        for( int start = lane_id; start < num_mers; start+=32){
            //TODO: on cpu side add a check that if a certain read contains 'N', 
            cstr_type mer(read.start_ptr + start, mer_len);
            loc_ht &temp_Mer = ht_get_atomic(thrd_loc_ht, mer, max_ht_size);
            
            int ext_pos = start + mer_len;
          //  assert(ext_pos < (int)read.length); // TODO: verify that assert works on gpu, for now commenting it out and replacing with printf
          if(ext_pos >= (int) read.length)
            printf("*********ASSERTION FAILURE IN COUNT_MERS****");
            char ext = read.start_ptr[ext_pos];
            if (ext == 'N') continue; // TODO: why the redundant check?
            int qual_diff = qual.start_ptr[ext_pos] - qual_offset;
            if (qual_diff >= LASSM_MIN_QUAL) temp_Mer.val.low_q_exts.inc(ext, 1);
            if (qual_diff >= LASSM_MIN_HI_QUAL) temp_Mer.val.hi_q_exts.inc(ext, 1);

            //temp_Mer.val.set_ext(loc_ctg_depth);
        }
        __syncwarp();
       running_sum_len += read.length; // right before the for loop ends, update the prev_len to offset next read correctly
    }
    __syncwarp();
    for(auto k = lane_id; k < max_ht_size; k+=32){
        if(thrd_loc_ht[k].key.length != EMPTY){
            thrd_loc_ht[k].val.set_ext(loc_ctg_depth);
        }
    }
    __syncwarp();
    int test = 1;
    #ifdef DEBUG_PRINT_GPU
    if(idx == test){
        if(lane_id == 0)    
            for(int k = 0; k < max_ht_size; k++){
            //{
                if( thrd_loc_ht[k].key.length != EMPTY){
                printf("from ht:\n");
                print_mer(thrd_loc_ht[k].key);
                printf("MerFreq.ext:%c, MerFreq.count:%d\n",thrd_loc_ht[k].val.ext,thrd_loc_ht[k].val.count);
                thrd_loc_ht[k].val.hi_q_exts.print();
                thrd_loc_ht[k].val.low_q_exts.print();
                }
            //}
            }
    }
    #endif
    __syncwarp();
}
//same kernel will be used for right and left walks
__global__ void iterative_walks_kernel(uint32_t* cid, uint32_t* ctg_offsets, char* contigs, char* reads_r, char* quals_r,  uint32_t* reads_r_offset,  uint32_t* rds_count_r_sum, 
double* ctg_depth, loc_ht* global_ht,  uint32_t* prefix_ht, loc_ht_bool* global_ht_bool, int kmer_len, uint32_t max_mer_len_off, uint32_t *term_counts, int64_t num_walks, int64_t max_walk_len, 
int64_t sum_ext, int32_t max_read_size, int32_t max_read_count, uint32_t qual_offset, char* longest_walks, char* mer_walk_temp, uint32_t* final_walk_lens, int tot_ctgs)
{
    const long int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const long int warp_id_glb = idx/32;
    const long int lane_id = threadIdx.x%32;
    if(warp_id_glb < tot_ctgs){ // so that no out of bound accesses 
    cstr_type loc_ctg;
    char *loc_r_reads, *loc_r_quals;
    uint32_t r_rds_cnt;
    loc_ht* loc_mer_map;
    uint32_t ht_loc_size;
    loc_ht_bool* loc_bool_map;
    double loc_ctg_depth;
    int64_t excess_reads;
    uint32_t max_ht_size = 0;
    char* longest_walk_loc;
    char* loc_mer_walk_temp;
    #ifdef DEBUG_PRINT_GPU
    int test = 1;
    #endif

    int min_mer_len = LASSM_MIN_KMER_LEN;
    int max_mer_len = LASSM_MAX_KMER_LEN;
    
    //the warp portion is for HT phase only so mapping only reads related data based on warp id
    if(warp_id_glb == 0){
        loc_ctg.start_ptr = contigs;
        loc_ctg.length = ctg_offsets[warp_id_glb];
        loc_bool_map = global_ht_bool + warp_id_glb * max_walk_len;
        longest_walk_loc = longest_walks + warp_id_glb * max_walk_len;
        loc_mer_walk_temp = mer_walk_temp + warp_id_glb * (max_walk_len + max_mer_len_off);
        r_rds_cnt = rds_count_r_sum[warp_id_glb];
        loc_r_reads = reads_r;
        loc_r_quals = quals_r;
        loc_mer_map = global_ht;
        ht_loc_size = prefix_ht[warp_id_glb];
        loc_ctg_depth = ctg_depth[warp_id_glb];
    }else{
        loc_ctg.start_ptr = contigs + ctg_offsets[warp_id_glb-1];
        loc_ctg.length = ctg_offsets[warp_id_glb] - ctg_offsets[warp_id_glb - 1];
        loc_bool_map = global_ht_bool + warp_id_glb * max_walk_len;
        longest_walk_loc = longest_walks + warp_id_glb * max_walk_len;
        loc_mer_walk_temp = mer_walk_temp + warp_id_glb * (max_walk_len + max_mer_len_off);
        loc_ctg_depth = ctg_depth[warp_id_glb];
        r_rds_cnt = rds_count_r_sum[warp_id_glb] - rds_count_r_sum[warp_id_glb - 1];
        if (rds_count_r_sum[warp_id_glb - 1] == 0)
            loc_r_reads = reads_r;
        else
            loc_r_reads = reads_r + reads_r_offset[rds_count_r_sum[warp_id_glb - 1] - 1]; // you want to start from where previous contigs, last read ends.

        if (rds_count_r_sum[warp_id_glb - 1] == 0)
            loc_r_quals = quals_r;
        else
            loc_r_quals = quals_r + reads_r_offset[rds_count_r_sum[warp_id_glb - 1] - 1]; // you want to start from where previous contigs, last read ends.
       
        loc_mer_map = global_ht + prefix_ht[warp_id_glb - 1];
        ht_loc_size = prefix_ht[warp_id_glb] - prefix_ht[warp_id_glb - 1];
    }

    max_ht_size = ht_loc_size;
    max_mer_len = min(max_mer_len, loc_ctg.length);

    cstr_type longest_walk_thread(longest_walk_loc,0);

    //main for loop
    int shift = 0;

    for(int mer_len = kmer_len; mer_len >= min_mer_len && mer_len <= max_mer_len; mer_len += shift){
            // #ifdef DEBUG_PRINT_GPU
            // if(warp_id_glb == test){
            //    printf("GPU: shift:%d, mer_len:%d, min_mer_len:%d, idx:%d, max_mer_len:%d \n", shift, mer_len, min_mer_len, threadIdx.x, max_mer_len);
            //    printf("contig:\n");
            //    print_mer(loc_ctg);
            //    }
            // #endif

    if(warp_id_glb < tot_ctgs){ // all warps within this range can go in execute count mers, for walk_mers only the lane 0 of each warp does the work
            for(uint32_t k = lane_id; k < max_ht_size; k+=32){ // resetting hash table in parallel with warps
                loc_mer_map[k].key.length = EMPTY;
            }
            count_mers(loc_mer_map, loc_r_reads, max_ht_size, loc_r_quals, reads_r_offset, r_rds_cnt, rds_count_r_sum, loc_ctg_depth, mer_len, qual_offset, excess_reads, warp_id_glb);//passing warp_id instead of idx now
            for(uint32_t k = lane_id; k < max_walk_len; k+=32){ // resetting bool map for next go
                loc_bool_map[k].key.length = EMPTY;
            }
        if(lane_id == 0){ // this phase is processed by single thread of a warp
            cstr_type ctg_mer(loc_ctg.start_ptr + (loc_ctg.length - mer_len), mer_len);
            cstr_type loc_mer_walk(loc_mer_walk_temp, 0);
            cstr_copy(loc_mer_walk, ctg_mer);
            cstr_type walk(loc_mer_walk.start_ptr + mer_len, 0);

            // #ifdef DEBUG_PRINT_GPU
            // if(warp_id_glb == test){
            //     printf("read_count:%d, idx:%d\n",r_rds_cnt, warp_id_glb);
            //     printf("mer ctg len:%d mer_walk before:\n",loc_mer_walk.length);
            //     print_mer(loc_mer_walk);

            //    printf("ctg mer:\n");
            //    print_mer(ctg_mer);
            // }
            // #endif

            char walk_res = walk_mers(loc_mer_map, loc_bool_map, max_ht_size, mer_len, loc_mer_walk, longest_walk_thread, walk, warp_id_glb, max_walk_len);
            // #ifdef DEBUG_PRINT_GPU
            // if(warp_id_glb == test){
            //     printf("walk_res:%c, idx:%d\n",walk_res, warp_id_glb);
            //     printf("GPU: walk.len:%d, longest.len:%d, idx:%d\n", walk.length, longest_walk_thread.length, warp_id_glb);
            // }
            // #endif
            //int walk_len = walk.length
            if (walk.length > longest_walk_thread.length){ // this walk is longer than longest then copy it to longest walk
                cstr_copy(longest_walk_thread, walk);
            }
            if (walk_res == 'X') {
               // atomicAdd(&term_counts[0], 1);
                // walk reaches a dead-end, downshift, unless we were upshifting
                if (shift == LASSM_SHIFT_SIZE) 
                    break;
                shift = -LASSM_SHIFT_SIZE;
            }else {
                //if (walk_res == 'F') 
                   // atomicAdd(&term_counts[1], 1);
                //else 
                    //atomicAdd(&term_counts[2], 1);
                // otherwise walk must end with a fork or repeat, so upshift
                if (shift == -LASSM_SHIFT_SIZE){
                    // #ifdef DEBUG_PRINT_GPU
                    // printf("breaking at shift neg:%d\n", shift);
                    // #endif
                    break;
                    }
                if (mer_len > loc_ctg.length){
                    // #ifdef DEBUG_PRINT_GPU
                    // printf("breaking at mer_len too large:%d\n", mer_len);
                    // #endif
                    break;
                }
                shift = LASSM_SHIFT_SIZE;
            }

        }// lane id cond ended
        __syncwarp(FULL_MASK);
        unsigned mask = __activemask();
        unsigned active = mask & 1; // zero if lane 0 has returned
        if(active == 0) break; // return if lane 0 has returned
        shift = bcast_warp(shift);
        }//warp id cond end

    }
    if(lane_id == 0){
    if(longest_walk_thread.length > 0){
        final_walk_lens[warp_id_glb] = longest_walk_thread.length;
        // printf("final longest walk len:%d/n", longest_walk_thread.length);
        // print_mer(longest_walk_thread);
       // atomicAdd(num_walks, 1);
     //   atomicAdd(sum_ext, longest_walk_thread.length);
    }else{
        final_walk_lens[warp_id_glb] = 0;
    }
    }

    #ifdef DEBUG_PRINT_GPU
    if(idx == test){
       // printf("walk:\n");
       // print_mer(walk);
       // printf("walk len:%d\n", walk.length);
       // printf("mer_walk after:\n");
       // print_mer(loc_mer_walk);
       // printf("mer_walk after, len:%d\n", loc_mer_walk.length);
        }
        //printf("walk result:%c\n", walk_res);
    #endif
}//end if to check if idx exceeds contigs
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: kernel.hpp
// RELATIVE PATH: src/kernel.hpp
////////////////////////////////////////////////////////////////////////////////

#include<stdio.h>
#include <iostream>
#define EMPTY 0xFFFFFFFF

//TODO: add this in a separate file for definitions
#ifdef DEBUG_GPU
#define DEBUG_PRINT_GPU 1
#endif

#ifdef DEBUG_CPU
#define DEBUG_PRINT_CPU 1
#endif

#define LASSM_MIN_QUAL 10
#define LASSM_MIN_HI_QUAL 20
#define LASSM_MIN_VIABLE_DEPTH 0.2
#define LASSM_MIN_EXPECTED_DEPTH 0.3
#define LASSM_RATING_THRES 0
//#define MAX_WALK_LEN 121+(2*251)
#define LASSM_MIN_KMER_LEN 21
#define LASSM_SHIFT_SIZE 8
#define LASSM_MAX_KMER_LEN 121
#define FULL_MASK 0xffffffff


struct cstr_type{
    char* start_ptr;
    int length;
    __device__ cstr_type(){}
    __device__ cstr_type(char* ptr, int len){
        start_ptr = ptr;
        length = len;
    }

    __device__ bool operator==(const cstr_type& in2){
        bool str_eq = true;
        if(length != EMPTY && in2.length != EMPTY)
            for(int i = 0; i < in2.length; i++){
                if(start_ptr[i] != in2.start_ptr[i]){
                    str_eq = false;
                    break;
                }
            }
        return (str_eq && (length == in2.length));
    }
};

__device__ void cstr_copy(cstr_type& str1, cstr_type& str2);

struct ExtCounts {
  uint32_t count_A;
  uint32_t count_C;
  uint32_t count_G;
  uint32_t count_T;

  __device__ void print(){
    printf("count_A:%d, count_C:%d, count_G:%d, count_T:%d\n", count_A, count_C, count_G, count_T);
  }

  __device__
  void inc(char ext, int count) {
    switch (ext) {
      case 'A':
        atomicAdd(&count_A,count);
        // count_A = (count_A > 65535) ? 65535 : count_A;
        break;
      case 'C':
        atomicAdd(&count_C,count);
        // count_C = (count_C > 65535) ? 65535 : count_C;
        break;
      case 'G':
        atomicAdd(&count_G,count);
        // count_G = (count_G > 65535) ? 65535 : count_G;
        break;
      case 'T':
        atomicAdd(&count_T,count);
        // count_T = (count_T > 65535) ? 65535 : count_T;
        break;
    }
  }
};


  struct MerBase {
    char base;
    uint32_t nvotes_hi_q, nvotes, rating;
    __device__ void print(){
      printf("base:%c, nvotes_hiq_q:%d, nvotes:%d, rating:%d\n", base, nvotes_hi_q, nvotes, rating);
    }

    __device__
    uint16_t get_base_rating(int depth) {
      double min_viable = max(LASSM_MIN_VIABLE_DEPTH * depth, 2.0);
      double min_expected_depth = max(LASSM_MIN_EXPECTED_DEPTH * depth, 2.0);
      if (nvotes == 0) return 0;
      if (nvotes == 1) return 1;
      if (nvotes < min_viable) return 2;
      if (min_expected_depth > nvotes && nvotes >= min_viable && nvotes_hi_q < min_viable) return 3;
      if (min_expected_depth > nvotes && nvotes >= min_viable && nvotes_hi_q >= min_viable) return 4;
      if (nvotes >= min_expected_depth && nvotes_hi_q < min_viable) return 5;
      if (nvotes >= min_expected_depth && min_viable < nvotes_hi_q && nvotes_hi_q < min_expected_depth) return 6;
      return 7;
    }
  };

struct MerFreqs {

  // how many times this kmer has occurred: don't need to count beyond 65536
  // count of high quality extensions and low quality extensions - structure comes from kmer_dht.hpp
  ExtCounts hi_q_exts, low_q_exts;
  // the final extensions chosen - A,C,G,T, or F,X
  char ext;
  // the count of the final extension
  int count;

    __device__
    bool comp_merbase(MerBase& elem1, MerBase& elem2){
        if(elem1.rating != elem2.rating)
            return elem1.rating > elem2.rating;
        if (elem1.nvotes_hi_q != elem2.nvotes_hi_q)
            return elem1.nvotes_hi_q > elem2.nvotes_hi_q;
        if (elem1.nvotes != elem2.nvotes)
            return elem1.nvotes > elem2.nvotes;

        return true;
    }

    __device__
    void sort_merbase(MerBase (&merbases)[4]){
        for(int i = 0; i < 4; i++){
            for(int j = 0; j < 4; j++){
                if(comp_merbase(merbases[i], merbases[j])){
                    MerBase temp = merbases[i];
                    merbases[i] = merbases[j];
                    merbases[j] = temp;
                }
            }
        }
    }
  __device__
  void set_ext(int seq_depth) {
    // set extension similarly to how it is done with localassm in mhm
    MerBase mer_bases[4] = {{.base = 'A', .nvotes_hi_q = hi_q_exts.count_A, .nvotes = low_q_exts.count_A},
                            {.base = 'C', .nvotes_hi_q = hi_q_exts.count_C, .nvotes = low_q_exts.count_C},
                            {.base = 'G', .nvotes_hi_q = hi_q_exts.count_G, .nvotes = low_q_exts.count_G},
                            {.base = 'T', .nvotes_hi_q = hi_q_exts.count_T, .nvotes = low_q_exts.count_T}};
    for (int i = 0; i < 4; i++) {
      mer_bases[i].rating = mer_bases[i].get_base_rating(seq_depth);
    }

    // sort bases in descending order of quality
    sort_merbase(mer_bases);

    int top_rating = mer_bases[0].rating;
    int runner_up_rating = mer_bases[1].rating;
    //if (top_rating < runner_up_rating) 
    //DIE("top_rating ", top_rating, " < ", runner_up_rating, "\n");
    //the commented stuff above is handled by the assertion below on GPU
   // assert(top_rating >= runner_up_rating);// for now finding a way around for assertion
    if(top_rating < runner_up_rating)
      printf("******* ASSERTION FAILED IN sort_merbase************");
    int top_rated_base = mer_bases[0].base;
    ext = 'X';
    count = 0;
    // no extension (base = 0) if the runner up is close to the top rating
    // except, if rating is 7 (best quality), then all bases of rating 7 are forks
    if (top_rating > LASSM_RATING_THRES) {         // must have at least minViable bases
      if (top_rating <= 3) {    // must be uncontested
        if (runner_up_rating == 0) ext = top_rated_base;
      } else if (top_rating < 6) {
        if (runner_up_rating < 3) ext = top_rated_base;
      } else if (top_rating == 6) {  // viable and fair hiQ support
        if (runner_up_rating < 4) ext = top_rated_base;
      } else {                     // strongest rating trumps
        if (runner_up_rating < 7) {
          ext = top_rated_base;
        } else {
          if (mer_bases[2].rating == 7 || mer_bases[0].nvotes == mer_bases[1].nvotes) ext = 'F';
          else if (mer_bases[0].nvotes > mer_bases[1].nvotes) ext = mer_bases[0].base;
          else if (mer_bases[1].nvotes > mer_bases[0].nvotes) ext = mer_bases[1].base;
        }
      }
    }
    for (int i = 0; i < 4; i++) {
      if (mer_bases[i].base == ext) {
        count = mer_bases[i].nvotes;
        break;
      }
    }
  }
};


struct loc_ht{
    cstr_type key;
    MerFreqs val;
    __device__ loc_ht(cstr_type in_key, MerFreqs in_val){
      key = in_key;
      val = in_val;
    }
};

struct loc_ht_bool{
    cstr_type key;
    bool val;
    __device__ loc_ht_bool(cstr_type in_key, bool in_val){
      key = in_key;
      val = in_val;
    }
};

__device__ void print_mer(cstr_type& mer);
__global__ void ht_kernel(loc_ht* ht, char* contigs, int* offset_sum, int kmer_size);
__device__ void ht_insert(loc_ht* thread_ht, cstr_type kmer_key, cstr_type ctg_val, uint32_t max_size);
__device__ void ht_delete(loc_ht* thread_ht, cstr_type kmer_key, uint32_t max_size);
__device__ loc_ht& ht_get(loc_ht* thread_ht, cstr_type kmer_key, uint32_t max_size);
__device__ unsigned hash_func(cstr_type key, uint32_t max_size);
__device__ void count_mers(loc_ht* thrd_loc_ht, char* loc_r_reads, uint32_t max_ht_size, char* loc_r_quals, int32_t* reads_r_offset, int32_t& r_rds_cnt, 
int32_t* rds_count_r_sum, double& loc_ctg_depth, int& mer_len, uint32_t& qual_offset, int64_t& excess_reads, const long int idx);
__device__ char walk_mers(loc_ht* thrd_loc_ht, loc_ht_bool* thrd_ht_bool, uint32_t max_ht_size, int& mer_len, cstr_type& mer_walk_temp, cstr_type& longest_walk, cstr_type& walk, const int idx, int max_walk_len);
__global__ void iterative_walks_kernel(uint32_t* cid, uint32_t* ctg_offsets, char* contigs, char* reads_r, char* quals_r,  uint32_t* reads_r_offset,  uint32_t* rds_count_r_sum, 
double* ctg_depth, loc_ht* global_ht,  uint32_t* prefix_ht, loc_ht_bool* global_ht_bool, int kmer_len, uint32_t max_mer_len_off, uint32_t *term_counts, int64_t num_walks, int64_t max_walk_len, 
int64_t sum_ext, int32_t max_read_size, int32_t max_read_count, uint32_t qual_offset, char* longest_walks, char* mer_walk_temp, uint32_t* final_walk_lens, int tot_ctgs);



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: main.cu
// RELATIVE PATH: src/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <unordered_map>
#include <typeinfo>
#include <random>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <numeric>
#include "helper.hpp"
#include "kernel.hpp"
#include <memory>


size_t get_device_mem(){
  int gpus;
  size_t free_mem, total_mem;
  cudaGetDeviceCount(&gpus);
  for ( int id = 0; id < gpus; id++ ) {
    cudaSetDevice(id);
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "GPU: " << id << " has free memory (Mbytes):=" << (double)free_mem/(1024*1024) << ", out of total (Mbytes):=" << (double)total_mem/(1024*1024) << std::endl;
  }
  return free_mem;
}

struct accum_data{
  std::vector<uint32_t> ht_sizes;
  std::vector<uint32_t> l_reads_count;
  std::vector<uint32_t> r_reads_count;
  std::vector<uint32_t> ctg_sizes;
};


void call_kernel(std::vector<CtgWithReads>& data_in, uint32_t max_ctg_size, uint32_t max_read_size, uint32_t max_r_count, uint32_t max_l_count, int mer_len,int max_reads_count, accum_data& sizes_outliers, std::ofstream& out_file_g);

// sample cmd line: ./build/ht_loc ../locassm_data/localassm_extend_7-21.dat <kmer_size> ./out_file 
int main (int argc, char* argv[]){
  if(argc != 4){
    std::cout << "argc:"<<argc<<std::endl;
    std::cout<< "Usage:\n";
    std::cout<< "./build/ht_loc ../locassm_data/localassm_extend_7-21.dat 21 ./out_file.dat"<<std::endl;
    return 0;
  }

  std::string in_file = argv[1];
  int max_mer_len = std::stoi(argv[2]);
  std::ofstream ofile(argv[3]);
  std::vector<CtgWithReads> data_in;
  uint32_t max_ctg_size, total_r_reads, total_l_reads, max_read_size, max_r_count, max_l_count;
  read_locassm_data(&data_in, in_file, max_ctg_size, total_r_reads, total_l_reads, max_read_size, max_r_count, max_l_count);
  timer overall_time;
  overall_time.timer_start();

  std::vector<CtgWithReads> zero_slice, mid_slice, midsup_slice, outlier_slice;
  uint32_t mid_l_max = 0, mid_r_max = 0, outlier_l_max = 0, outlier_r_max = 0, mid_max_contig_sz = 0;
  uint32_t outliers_max_contig_sz = 0, mids_tot_r_reads = 0, mids_tot_l_reads = 0, outliers_tot_r_reads = 0;
  uint32_t outliers_tot_l_reads = 0;
  accum_data sizes_mid, sizes_outliers;

  for(int i = 0; i < data_in.size(); i++){
    CtgWithReads temp_in = data_in[i];
    if(temp_in.max_reads == 0){
      zero_slice.push_back(temp_in);
    }else if(temp_in.max_reads > 0 && temp_in.max_reads < 10){
      mid_slice.push_back(temp_in);
      uint32_t temp_ht_size = temp_in.max_reads * max_read_size;
      sizes_mid.ht_sizes.push_back(temp_ht_size);
      sizes_mid.ctg_sizes.push_back(temp_in.seq.size());
      sizes_mid.l_reads_count.push_back(temp_in.reads_left.size());
      sizes_mid.r_reads_count.push_back(temp_in.reads_right.size());
      mids_tot_r_reads += temp_in.reads_right.size();
      mids_tot_l_reads += temp_in.reads_left.size();
      if(mid_l_max < temp_in.reads_left.size())
        mid_l_max = temp_in.reads_left.size();
      if(mid_r_max < temp_in.reads_right.size())
        mid_r_max = temp_in.reads_right.size();
      if(mid_max_contig_sz < temp_in.seq.size())
        mid_max_contig_sz = temp_in.seq.size();
    }else{
      outlier_slice.push_back(temp_in);
      uint32_t temp_ht_size = temp_in.max_reads * max_read_size;
      sizes_outliers.ht_sizes.push_back(temp_ht_size);
      sizes_outliers.ctg_sizes.push_back(temp_in.seq.size());
      sizes_outliers.l_reads_count.push_back(temp_in.reads_left.size());
      sizes_outliers.r_reads_count.push_back(temp_in.reads_right.size());
      outliers_tot_r_reads += temp_in.reads_right.size();
      outliers_tot_l_reads += temp_in.reads_left.size();
      if(outlier_l_max < temp_in.reads_left.size())
        outlier_l_max = temp_in.reads_left.size();
      if(outlier_r_max < temp_in.reads_right.size())
        outlier_r_max = temp_in.reads_right.size();
      if(outliers_max_contig_sz < temp_in.seq.size())
        outliers_max_contig_sz = temp_in.seq.size();
    }
  }

  print_vals("zeroes, count:", zero_slice.size());
  timer file_time;
  file_time.timer_start();
  for(int i = 0; i < zero_slice.size(); i++){
    ofile << zero_slice[i].cid<<" "<<zero_slice[i].seq<<std::endl;

  }
  file_time.timer_end();
  print_vals("zeroes file write time:",file_time.get_total_time());
  zero_slice = std::vector<CtgWithReads>();
  data_in = std::vector<CtgWithReads>();
  print_vals("mids calling",  "mids count:", mid_slice.size());

  int max_reads_count = 10;
  call_kernel(mid_slice, mid_max_contig_sz, max_read_size, mid_r_max, mid_l_max, max_mer_len,max_reads_count, sizes_mid, ofile);

  print_vals("outliers calling", "outliers count:", outlier_slice.size());
  call_kernel(outlier_slice, outliers_max_contig_sz, max_read_size, outlier_r_max, outlier_l_max, max_mer_len, max_reads_count, sizes_outliers, ofile);
  overall_time.timer_end();

  print_vals("Total Time including file write:", overall_time.get_total_time());

  ofile.flush();
  ofile.close();

  return 0;
}


void call_kernel(std::vector<CtgWithReads>& data_in, uint32_t max_ctg_size, uint32_t max_read_size, uint32_t max_r_count, uint32_t max_l_count, int mer_len, int max_reads_count, accum_data& sizes_vecs, std::ofstream& out_file_g)
{

  int max_mer_len = LASSM_MAX_KMER_LEN;//mer_len;

  unsigned tot_extensions = data_in.size();
  uint32_t max_read_count = max_r_count>max_l_count ? max_r_count : max_l_count;
  int insert_avg = 121;
  int insert_stddev = 246;
  int max_walk_len = insert_avg + 2 * insert_stddev;
  uint32_t ht_tot_size = std::accumulate(sizes_vecs.ht_sizes.begin(), sizes_vecs.ht_sizes.end(), 0);
  uint32_t total_r_reads = std::accumulate(sizes_vecs.r_reads_count.begin(), sizes_vecs.r_reads_count.end(), 0);
  uint32_t total_l_reads = std::accumulate(sizes_vecs.l_reads_count.begin(), sizes_vecs.l_reads_count.end(), 0);
  uint32_t total_ctg_len = std::accumulate(sizes_vecs.ctg_sizes.begin(), sizes_vecs.ctg_sizes.end(), 0);
  print_vals("new HT size:", ht_tot_size*sizeof(loc_ht));
  size_t gpu_mem_req = sizeof(int32_t) * tot_extensions * 6 + sizeof(int32_t) * total_l_reads
    + sizeof(int32_t) * total_r_reads + sizeof(char) * total_ctg_len
    + sizeof(char) * total_l_reads * max_read_size*2 + sizeof(char) * total_r_reads * max_read_size*2 // for quals included
    + sizeof(double) * tot_extensions + sizeof(char) * total_r_reads * max_read_size 
    + sizeof(char) * total_l_reads * max_read_size + sizeof(int64_t)*3
    + sizeof(loc_ht)*ht_tot_size // changed to try the new method
    + sizeof(char)*tot_extensions * max_walk_len
    + (max_mer_len + max_walk_len) * sizeof(char) * tot_extensions
    + sizeof(loc_ht_bool) * tot_extensions * max_walk_len;


  print_vals("Total GPU mem required (GBs):", (double)gpu_mem_req/(1024*1024*1024));                     
  size_t gpu_mem_avail = get_device_mem();
  float factor = 0.90;
  print_vals("GPU Mem using (MB):",((double)gpu_mem_avail*factor)/(1024*1024)); 
  int iterations = ceil(((double)gpu_mem_req)/((double)gpu_mem_avail*factor)); // 0.8 is to buffer for the extra mem that is used when allocating once and using again
  print_vals("Iterations:", iterations);
  unsigned slice_size = tot_extensions/iterations;
  unsigned remaining = tot_extensions % iterations;
  std::vector<uint32_t> max_ht_sizes;
  //to get the largest ht size for any iteration and allocate GPU memory for that (once)
  uint32_t max_ht = 0, max_r_rds_its = 0, max_l_rds_its = 0, max_ctg_len_it = 0, test_sum = 0;
  for(int i = 0; i < iterations; i++){
    uint32_t temp_max_ht = 0, temp_max_r_rds = 0, temp_max_l_rds = 0, temp_max_ctg_len = 0;
    if(i < iterations -1 ){
      temp_max_ht = std::accumulate(sizes_vecs.ht_sizes.begin() + i*slice_size, sizes_vecs.ht_sizes.begin()+(i+1)*slice_size, 0 );
      temp_max_r_rds = std::accumulate(sizes_vecs.r_reads_count.begin() + i*slice_size, sizes_vecs.r_reads_count.begin()+(i+1)*slice_size, 0 );
      temp_max_l_rds = std::accumulate(sizes_vecs.l_reads_count.begin() + i*slice_size, sizes_vecs.l_reads_count.begin()+(i+1)*slice_size, 0 );
      temp_max_ctg_len = std::accumulate(sizes_vecs.ctg_sizes.begin() + i*slice_size, sizes_vecs.ctg_sizes.begin()+(i+1)*slice_size, 0 );
    }
    else{
      temp_max_ht = std::accumulate(sizes_vecs.ht_sizes.begin() + i*slice_size, sizes_vecs.ht_sizes.begin()+((i+1)*slice_size) + remaining, 0 );
      temp_max_r_rds = std::accumulate(sizes_vecs.r_reads_count.begin() + i*slice_size, sizes_vecs.r_reads_count.begin()+((i+1)*slice_size) + remaining, 0 );
      temp_max_l_rds = std::accumulate(sizes_vecs.l_reads_count.begin() + i*slice_size, sizes_vecs.l_reads_count.begin()+((i+1)*slice_size) + remaining, 0 );
      temp_max_ctg_len = std::accumulate(sizes_vecs.ctg_sizes.begin() + i*slice_size, sizes_vecs.ctg_sizes.begin()+((i+1)*slice_size) + remaining, 0 );
    }
    if(temp_max_ht > max_ht)
      max_ht = temp_max_ht;
    if(temp_max_r_rds > max_r_rds_its)
      max_r_rds_its = temp_max_r_rds;
    if(temp_max_l_rds > max_l_rds_its)
      max_l_rds_its = temp_max_l_rds; 
    if(temp_max_ctg_len > max_ctg_len_it)
      max_ctg_len_it = temp_max_ctg_len;
    test_sum += temp_max_ht;
  }

  print_vals("test_sum:", test_sum*sizeof(loc_ht));
  print_vals("slice size regular:", slice_size);
  slice_size = slice_size + remaining; // this is the largest slice size, mostly the last iteration handles the leftovers
  //allocating maximum possible memory for a single iteration
  print_vals("slice size maximum:", slice_size);
  print_vals("max ctg size:", max_ctg_size, "slice size:",slice_size, "product:", max_ctg_size*slice_size);
  size_t cpu_mem_est = sizeof(int32_t)*slice_size * 4
    + sizeof(char) * max_ctg_size * slice_size * 2
    + sizeof(double) * slice_size
    + sizeof(char) * max_l_count * max_read_size * slice_size
    + sizeof(char) * max_r_count * max_read_size * slice_size
    + sizeof(int32_t) * max_l_count* slice_size
    + sizeof(int32_t) * max_r_count* slice_size
    + sizeof(char) * slice_size * max_walk_len * iterations * 2
    + sizeof(int) * slice_size * iterations * 2;
  print_vals("cpu_mem:", cpu_mem_est);
  timer mem_timer;
  double cpu_mem_aloc_time = 0, gpu_mem_aloc_time = 0, cpu_mem_dealoc_time = 0, gpu_mem_dealoc_time = 0;

  mem_timer.timer_start();
  std::unique_ptr<char[]> ctg_seqs_h{new char[max_ctg_size * slice_size]};
  std::unique_ptr<uint32_t[]> cid_h{new uint32_t[slice_size]};
  std::unique_ptr<char[]> ctgs_seqs_rc_h{new char[max_ctg_size * slice_size]};// revcomps not requried on GPU, ctg space will be re-used on GPU, but if we want to do right left extensions in parallel, then we need separate space on GPU
  std::unique_ptr<uint32_t[]> ctg_seq_offsets_h{new uint32_t[slice_size]};
  std::unique_ptr<double[]> depth_h{new double[slice_size]};
  std::unique_ptr<char[]> reads_left_h{new char[max_l_count * max_read_size * slice_size]}; 
  std::unique_ptr<char[]> reads_right_h{new char[max_r_count * max_read_size * slice_size]};
  std::unique_ptr<char[]> quals_right_h{new char[max_r_count * max_read_size * slice_size]};
  std::unique_ptr<char[]> quals_left_h{new char[max_l_count * max_read_size * slice_size]};
  std::unique_ptr<uint32_t[]> reads_l_offset_h{new uint32_t[max_l_count* slice_size]};
  std::unique_ptr<uint32_t[]> reads_r_offset_h{new uint32_t[max_r_count * slice_size]};
  std::unique_ptr<uint32_t[]> rds_l_cnt_offset_h{new uint32_t[slice_size]};
  std::unique_ptr<uint32_t[]> rds_r_cnt_offset_h{new uint32_t[slice_size]};
  std::unique_ptr<uint32_t[]> term_counts_h{new uint32_t[3]};
  std::unique_ptr<char[]> longest_walks_r_h{new char[slice_size * max_walk_len * iterations]};// reserve memory for all the walks
  std::unique_ptr<char[]> longest_walks_l_h{new char[slice_size * max_walk_len * iterations]}; // not needed on device, will re-use right walk memory
  std::unique_ptr<uint32_t[]> final_walk_lens_r_h{new uint32_t[slice_size * iterations]}; // reserve memory for all the walks.
  std::unique_ptr<uint32_t[]> final_walk_lens_l_h{new uint32_t[slice_size * iterations]}; // not needed on device, will re use right walk memory
  std::unique_ptr<uint32_t[]> prefix_ht_size_h{new uint32_t[slice_size]};
  mem_timer.timer_end();
  cpu_mem_aloc_time += mem_timer.get_total_time();
  gpu_mem_req = sizeof(int32_t) * slice_size * 6 + sizeof(int32_t) * 3
    + sizeof(int32_t) * max_l_rds_its
    + sizeof(int32_t) * max_r_rds_its
    + sizeof(char) * max_ctg_len_it
    + sizeof(char) * max_l_rds_its * max_read_size * 2
    + sizeof(char) * max_r_rds_its * max_read_size  * 2
    + sizeof(double) * slice_size 
    + sizeof(loc_ht) * max_ht
    + sizeof(char) * slice_size * max_walk_len
    + (max_mer_len + max_walk_len) * sizeof(char) * slice_size
    + sizeof(loc_ht_bool) * slice_size * max_walk_len;

  print_vals("Device Mem requesting per slice (MB):", (double)gpu_mem_req/ (1024*1024));

  print_vals("**old lochash size:",sizeof(loc_ht)*(max_read_size*max_read_count)*slice_size, "new local hash:",sizeof(loc_ht) * max_ht);
  print_vals("**boolhash size:",sizeof(loc_ht_bool) * slice_size * max_walk_len);
  print_vals("**max_read_count:", max_read_count);
  print_vals("max read l count:", max_l_count);
  print_vals("max read r count:", max_r_count);
  print_vals("size of loc_host:", sizeof(loc_ht));

  uint32_t *cid_d, *ctg_seq_offsets_d, *reads_l_offset_d, *reads_r_offset_d; 
  uint32_t *rds_l_cnt_offset_d, *rds_r_cnt_offset_d, *prefix_ht_size_d;
  char *ctg_seqs_d, *reads_left_d, *reads_right_d, *quals_left_d, *quals_right_d;
  char *longest_walks_d, *mer_walk_temp_d;
  double *depth_d;
  uint32_t *term_counts_d;
  loc_ht *d_ht;
  loc_ht_bool *d_ht_bool;
  uint32_t* final_walk_lens_d;
  mem_timer.timer_start();
  //allocate GPU  memory
  CUDA_CHECK(cudaMalloc(&prefix_ht_size_d, sizeof(uint32_t) * slice_size));
  CUDA_CHECK(cudaMalloc(&cid_d, sizeof(uint32_t) * slice_size));
  CUDA_CHECK(cudaMalloc(&ctg_seq_offsets_d, sizeof(uint32_t) * slice_size));
  CUDA_CHECK(cudaMalloc(&reads_l_offset_d, sizeof(uint32_t) * max_l_rds_its));// changed this with new max
  CUDA_CHECK(cudaMalloc(&reads_r_offset_d, sizeof(uint32_t) * max_r_rds_its)); // changed this with new max
  CUDA_CHECK(cudaMalloc(&rds_l_cnt_offset_d, sizeof(uint32_t) * slice_size));
  CUDA_CHECK(cudaMalloc(&rds_r_cnt_offset_d, sizeof(uint32_t) * slice_size));
  CUDA_CHECK(cudaMalloc(&ctg_seqs_d, sizeof(char) * max_ctg_len_it)); // changed this with new max
  CUDA_CHECK(cudaMalloc(&reads_left_d, sizeof(char) * max_read_size * max_l_rds_its)); // changed
  CUDA_CHECK(cudaMalloc(&reads_right_d, sizeof(char) * max_read_size * max_r_rds_its));//changed
  CUDA_CHECK(cudaMalloc(&depth_d, sizeof(double) * slice_size));
  CUDA_CHECK(cudaMalloc(&quals_right_d, sizeof(char) *max_read_size * max_r_rds_its));//changed this
  CUDA_CHECK(cudaMalloc(&quals_left_d, sizeof(char) * max_read_size * max_l_rds_its));//changed this with new
  CUDA_CHECK(cudaMalloc(&term_counts_d, sizeof(uint32_t)*3));
  // if we separate out kernels for right and left walks then we can use r_count/l_count separately but for now use the max of two
  // also subtract the appropriate kmer length from max_read_size to reduce memory footprint of global ht_loc.
  // one local hashtable for each thread, so total hash_tables equal to vec_size i.e. total contigs
  CUDA_CHECK(cudaMalloc(&d_ht, sizeof(loc_ht)*max_ht)); //**changed for new modifications
  CUDA_CHECK(cudaMalloc(&longest_walks_d, sizeof(char)*slice_size * max_walk_len));
  CUDA_CHECK(cudaMalloc(&mer_walk_temp_d, (max_mer_len + max_walk_len) * sizeof(char) * slice_size));
  CUDA_CHECK(cudaMalloc(&d_ht_bool, sizeof(loc_ht_bool) * slice_size * max_walk_len));
  CUDA_CHECK(cudaMalloc(&final_walk_lens_d, sizeof(uint32_t) * slice_size));
  mem_timer.timer_end();
  gpu_mem_aloc_time += mem_timer.get_total_time();



  //start a loop here which takes a slice of data_in
  //performs data packing on that slice on cpu memory
  //and then moves that data to allocated GPU memory
  //calls the kernels, revcomps, copy backs walks and
  timer loop_time;
  loop_time.timer_start();
  double data_mv_tim = 0;
  double packing_tim = 0;
  slice_size = tot_extensions/iterations;
  for(int slice = 0; slice < iterations; slice++){
    print_vals("Done(%):", ((double)slice/iterations)*100);
    uint32_t left_over;
    if(iterations - 1 == slice)
      left_over = tot_extensions % iterations;
    else
      left_over = 0;
    std::vector<CtgWithReads> slice_data (&data_in[slice*slice_size], &data_in[(slice + 1)*slice_size + left_over]);
    uint32_t vec_size = slice_data.size();
    print_vals("current_slice vec_size:", vec_size);
    print_vals("current_slice slice_size:", slice_size);

    print_vals("Starting Data Packing");
    uint32_t ctgs_offset_sum = 0;
    uint32_t prefix_ht_sum = 0;
    uint32_t reads_r_offset_sum = 0;
    uint32_t reads_l_offset_sum = 0;
    int read_l_index = 0, read_r_index = 0;
    timer tim_temp;
    tim_temp.timer_start();
    for(int i = 0; i < slice_data.size(); i++){
      CtgWithReads temp_data = slice_data[i];
      cid_h[i] = temp_data.cid;
      depth_h[i] = temp_data.depth;
      //convert string to c-string
      char *ctgs_ptr = ctg_seqs_h.get() + ctgs_offset_sum;
      memcpy(ctgs_ptr, temp_data.seq.c_str(), temp_data.seq.size());
      ctgs_offset_sum += temp_data.seq.size();
      ctg_seq_offsets_h[i] = ctgs_offset_sum;
      prefix_ht_sum += temp_data.max_reads * max_read_size;
      prefix_ht_size_h[i] = prefix_ht_sum;

      for(int j = 0; j < temp_data.reads_left.size(); j++){
        char *reads_l_ptr = reads_left_h.get() + reads_l_offset_sum;
        char *quals_l_ptr = quals_left_h.get() + reads_l_offset_sum;
        memcpy(reads_l_ptr, temp_data.reads_left[j].seq.c_str(), temp_data.reads_left[j].seq.size());
        //quals offsets will be same as reads offset because quals and reads have same length
        memcpy(quals_l_ptr, temp_data.reads_left[j].quals.c_str(), temp_data.reads_left[j].quals.size());
        reads_l_offset_sum += temp_data.reads_left[j].seq.size();
        reads_l_offset_h[read_l_index] = reads_l_offset_sum;
        read_l_index++;
      }
      rds_l_cnt_offset_h[i] = read_l_index; // running sum of left reads count

      for(int j = 0; j < temp_data.reads_right.size(); j++){
        char *reads_r_ptr = reads_right_h.get() + reads_r_offset_sum;
        char *quals_r_ptr = quals_right_h.get() + reads_r_offset_sum;
        memcpy(reads_r_ptr, temp_data.reads_right[j].seq.c_str(), temp_data.reads_right[j].seq.size());
        //quals offsets will be same as reads offset because quals and reads have same length
        memcpy(quals_r_ptr, temp_data.reads_right[j].quals.c_str(), temp_data.reads_right[j].quals.size());
        reads_r_offset_sum += temp_data.reads_right[j].seq.size();
        reads_r_offset_h[read_r_index] = reads_r_offset_sum;
        read_r_index++;
      }
      rds_r_cnt_offset_h[i] = read_r_index; // running sum of right reads count
    }// data packing for loop ends
    tim_temp.timer_end();
    packing_tim += tim_temp.get_total_time();

    int total_r_reads_slice = read_r_index;
    int total_l_reads_slice = read_l_index;

    for(int i = 0; i < 3; i++){
      term_counts_h[i] = 0;
    }

    tim_temp.timer_start();
    print_vals("Host to Device Transfer...");
    CUDA_CHECK(cudaMemcpy(prefix_ht_size_d, prefix_ht_size_h.get(), sizeof(uint32_t) * vec_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cid_d, cid_h.get(), sizeof(uint32_t) * vec_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctg_seq_offsets_d, ctg_seq_offsets_h.get(), sizeof(uint32_t) * vec_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reads_l_offset_d, reads_l_offset_h.get(), sizeof(uint32_t) * total_l_reads_slice, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reads_r_offset_d, reads_r_offset_h.get(), sizeof(uint32_t) * total_r_reads_slice, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rds_l_cnt_offset_d, rds_l_cnt_offset_h.get(), sizeof(uint32_t) * vec_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rds_r_cnt_offset_d, rds_r_cnt_offset_h.get(), sizeof(uint32_t) * vec_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctg_seqs_d, ctg_seqs_h.get(), sizeof(char) * ctgs_offset_sum, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reads_left_d, reads_left_h.get(), sizeof(char) * reads_l_offset_sum, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(reads_right_d, reads_right_h.get(), sizeof(char) * reads_r_offset_sum, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(depth_d, depth_h.get(), sizeof(double) * vec_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(quals_right_d, quals_right_h.get(), sizeof(char) * reads_r_offset_sum, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(quals_left_d, quals_left_h.get(), sizeof(char) * reads_l_offset_sum, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(term_counts_d, term_counts_h.get(), sizeof(uint32_t)*3, cudaMemcpyHostToDevice));
    tim_temp.timer_end();
    data_mv_tim += tim_temp.get_total_time();
    //call kernel here, one thread per contig
    unsigned total_threads = vec_size*32;// we need one warp (32 threads) per extension, vec_size = extensions
    unsigned thread_per_blk = 512;
    unsigned blocks = (total_threads + thread_per_blk)/thread_per_blk;


    print_vals("Calling Kernel with blocks:", blocks, "Threads:", thread_per_blk);
    int64_t sum_ext=0, num_walks=0;
    uint32_t qual_offset = 33;
    iterative_walks_kernel<<<blocks,thread_per_blk>>>(cid_d, ctg_seq_offsets_d, ctg_seqs_d, reads_right_d, quals_right_d, reads_r_offset_d, rds_r_cnt_offset_d, 
        depth_d, d_ht, prefix_ht_size_d, d_ht_bool, mer_len, max_mer_len, term_counts_d, num_walks, max_walk_len, sum_ext, max_read_size, max_read_count, qual_offset, longest_walks_d, mer_walk_temp_d, final_walk_lens_d, vec_size);

    CUDA_CHECK(cudaDeviceSynchronize());

    //perform revcomp of contig sequences and launch kernel with left reads, 
    print_vals("revcomp-ing the contigs for next kernel");
    // timer rev_comp_;
    // rev_comp_.timer_start();
    for(int j = 0; j < vec_size; j++){
      int size_lst;
      char* curr_seq;
      char* curr_seq_rc;
      if(j == 0){
        size_lst = ctg_seq_offsets_h[j];
        curr_seq = ctg_seqs_h.get();
        curr_seq_rc = ctgs_seqs_rc_h.get();
      }
      else{
        size_lst = ctg_seq_offsets_h[j] - ctg_seq_offsets_h[j-1];
        curr_seq = ctg_seqs_h.get() + ctg_seq_offsets_h[j - 1];
        curr_seq_rc = ctgs_seqs_rc_h.get() + ctg_seq_offsets_h[j - 1];
      }
      revcomp(curr_seq, curr_seq_rc, size_lst);
#ifdef DEBUG_PRINT_CPU   
      print_vals("orig seq:");
      for(int h = 0; h < size_lst; h++)
        std::cout<<curr_seq[h];
      std::cout << std::endl;
      print_vals("recvomp seq:");
      for(int h = 0; h < size_lst; h++)
        std::cout<<curr_seq_rc[h];
      std::cout << std::endl;    
#endif   

    }
    tim_temp.timer_start();
    CUDA_CHECK(cudaMemcpy(longest_walks_r_h.get() + slice * max_walk_len * slice_size, longest_walks_d, sizeof(char) * vec_size * max_walk_len, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(final_walk_lens_r_h.get() + slice * slice_size, final_walk_lens_d, sizeof(int32_t) * vec_size, cudaMemcpyDeviceToHost)); 

    //cpying rev comped ctgs to device on same memory as previous ctgs
    CUDA_CHECK(cudaMemcpy(ctg_seqs_d, ctgs_seqs_rc_h.get(), sizeof(char) * ctgs_offset_sum, cudaMemcpyHostToDevice));
    tim_temp.timer_end();
    data_mv_tim += tim_temp.get_total_time();
    iterative_walks_kernel<<<blocks,thread_per_blk>>>(cid_d, ctg_seq_offsets_d, ctg_seqs_d, reads_left_d, quals_left_d, reads_l_offset_d, rds_l_cnt_offset_d, 
        depth_d, d_ht, prefix_ht_size_d, d_ht_bool, mer_len, max_mer_len, term_counts_d, num_walks, max_walk_len, sum_ext, max_read_size, max_read_count, qual_offset, longest_walks_d, mer_walk_temp_d, final_walk_lens_d, vec_size);
    print_vals("Device to Host Transfer...", "Copying back left walks");

    tim_temp.timer_start();
    CUDA_CHECK(cudaMemcpy(longest_walks_l_h.get() + slice * max_walk_len * slice_size , longest_walks_d, sizeof(char) * vec_size * max_walk_len, cudaMemcpyDeviceToHost)); // copy back left walks
    CUDA_CHECK(cudaMemcpy(final_walk_lens_l_h.get() + slice * slice_size , final_walk_lens_d, sizeof(int32_t) * vec_size, cudaMemcpyDeviceToHost)); 
    tim_temp.timer_end();
    data_mv_tim += tim_temp.get_total_time();
  }// the big for loop over all slices ends here
  loop_time.timer_end();
  print_vals("Total Loop Time:", loop_time.get_total_time());
  print_vals("Total Data Move Time:", data_mv_tim);
  print_vals("Total Packing Time:", packing_tim);

  //once all the alignments are on cpu, then go through them and stitch them with contigs in front and back.

  int loc_left_over = tot_extensions % iterations;
  for(int j = 0; j < iterations; j++){
    int loc_size = (j == iterations - 1) ? slice_size + loc_left_over : slice_size;

    for(int i = 0; i< loc_size; i++){
      if(final_walk_lens_l_h[j*slice_size + i] != 0){
        std::string left(longest_walks_l_h.get() + j*slice_size*max_walk_len + max_walk_len*i,final_walk_lens_l_h[j*slice_size + i]);
        std::string left_rc = revcomp(left);
        //print_vals("cid:",data_in[j*slice_size + i].cid, "walk:",left, "length:",final_walk_lens_l_h[j*slice_size + i]);
        data_in[j*slice_size + i].seq.insert(0,left_rc);  
      }
      if(final_walk_lens_r_h[j*slice_size + i] != 0){
        std::string right(longest_walks_r_h.get() + j*slice_size*max_walk_len + max_walk_len*i,final_walk_lens_r_h[j*slice_size + i]);
        data_in[j*slice_size + i].seq += right;
      }
      out_file_g << data_in[j*slice_size + i].cid<<" "<<data_in[j*slice_size + i].seq<<std::endl;
    }
  }


  mem_timer.timer_start();  
  CUDA_CHECK(cudaFree(term_counts_d));
  CUDA_CHECK(cudaFree(cid_d));
  CUDA_CHECK(cudaFree(ctg_seq_offsets_d));
  CUDA_CHECK(cudaFree(reads_l_offset_d));
  CUDA_CHECK(cudaFree(reads_r_offset_d));
  CUDA_CHECK(cudaFree(rds_l_cnt_offset_d));
  CUDA_CHECK(cudaFree(rds_r_cnt_offset_d));
  CUDA_CHECK(cudaFree(ctg_seqs_d));
  CUDA_CHECK(cudaFree(reads_left_d));
  CUDA_CHECK(cudaFree(reads_right_d));
  CUDA_CHECK(cudaFree(depth_d));
  CUDA_CHECK(cudaFree(quals_right_d));
  CUDA_CHECK(cudaFree(quals_left_d));
  CUDA_CHECK(cudaFree(d_ht)); 
  CUDA_CHECK(cudaFree(longest_walks_d));
  CUDA_CHECK(cudaFree(mer_walk_temp_d));
  CUDA_CHECK(cudaFree(d_ht_bool));
  CUDA_CHECK(cudaFree(final_walk_lens_d));
  mem_timer.timer_end();
  gpu_mem_dealoc_time += mem_timer.get_total_time();

  mem_timer.timer_start();
  mem_timer.timer_end();
  cpu_mem_dealoc_time += mem_timer.get_total_time();
  print_vals("gpu_aloc_time:", gpu_mem_aloc_time, "gpu_dealoc_time:",gpu_mem_dealoc_time, "cpu_aloc_time:", cpu_mem_aloc_time, "cpu_dealoc_time:", cpu_mem_dealoc_time);

}


