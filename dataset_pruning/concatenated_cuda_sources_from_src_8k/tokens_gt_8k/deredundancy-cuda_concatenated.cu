================================================================================
PROGRAM: deredundancy-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernels.cu
// RELATIVE PATH: deredundancy-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

// kernel_baseToNumber
__global__ void kernel_baseToNumber(char *reads, const long length)
{
  long index = blockIdx.x * blockDim.x + threadIdx.x;
  while (index < length) {
    switch (reads[index]) {
      case 'A':
        reads[index] = 0;
        break;
      case 'a':
        reads[index] = 0;
        break;
      case 'C':
        reads[index] = 1;
        break;
      case 'c':
        reads[index] = 1;
        break;
      case 'G':
        reads[index] = 2;
        break;
      case 'g':
        reads[index] = 2;
        break;
      case 'T':
        reads[index] = 3;
        break;
      case 't':
        reads[index] = 3;
        break;
      case 'U':
        reads[index] = 3;
        break;
      case 'u':
        reads[index] = 3;
        break;
      default:
        reads[index] = 4;
        break;
    }
    index += 128*128;
  }
}

// 1 base use 2 bit, drop gap
// kernel_compressedData
__global__ void kernel_compressData(
    const int *lengths, 
    const long *offsets, 
    const char *reads,
    unsigned int *compressed, 
    int *gaps, 
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;  // out of range
  long mark = offsets[index]/16;  // compressed data offset
  int round = 0;  // write when round is 16
  int gapCount = 0;  // gap count
  unsigned int compressedTemp = 0;  // compressed data
  long start = offsets[index];
  long end = start + lengths[index];
  for (long i=start; i<end; i++) {
    unsigned char base = reads[i];  // read a base
    if (base < 4) {
      compressedTemp += base << (15-round)*2;
      round++;
      if (round == 16) {
        compressed[mark] = compressedTemp;
        compressedTemp = 0;
        round = 0;
        mark++;
      }
    } else {  // gap
      gapCount++;
    }
  }
  compressed[mark] = compressedTemp;
  gaps[index] = gapCount;
}

__global__ void kernel_createIndex4(
    const char *reads, 
    const int *lengths, 
    const long *offsets,
    unsigned short *indexs, 
    unsigned short *orders, 
    long *words, 
    int *magicBase,
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;  // out of range
  int start = offsets[index];
  int end = start + lengths[index];
  int magic0=0, magic1=0, magic2=0, magic3=0;  // magic base
  char bases[4];
  for(int i=0; i<4; i++) {  // default is gap
    bases[i] = 4;
  }
  int wordCount = 0;
  for (int i=start; i<end; i++) {
    for(int j=0; j<3; j++) {  // copy base to array
      bases[j] = bases[j+1];
    }
    bases[3] = reads[i];
    switch (bases[3]) {  // update magic
      case 0:
        magic0++;
        break;
      case 1:
        magic1++;
        break;
      case 2:
        magic2++;
        break;
      case 3:
        magic3++;
        break;
    }
    unsigned short indexValue = 0;
    int flag = 0;  // if has gap
    for (int j=0; j<4; j++) {
      indexValue += (bases[j]&3)<<(3-j)*2;
      flag += max((int)(bases[j] - 3), 0);
    }
    indexs[i] = flag?65535:indexValue;  // gap value is 65535
    wordCount += flag?0:1;
  }
  words[index] = wordCount;  // index length
  magicBase[index*4+0] = magic0;  // update magicBase
  magicBase[index*4+1] = magic1;
  magicBase[index*4+2] = magic2;
  magicBase[index*4+3] = magic3;
}

__global__ void kernel_createIndex5(
    const char *reads, 
    const int *lengths, 
    const long *offsets,
    unsigned short *indexs, 
    unsigned short *orders, 
    long *words, 
    int *magicBase,
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;
  int start = offsets[index];
  int end = start + lengths[index];
  int magic0=0, magic1=0, magic2=0, magic3=0;
  char bases[5];
  for(int i=0; i<5; i++) {
    bases[i] = 4;
  }
  int wordCount = 0;
  for (int i=start; i<end; i++) {
    for(int j=0; j<4; j++) {
      bases[j] = bases[j+1];
    }
    bases[4] = reads[i];
    switch (bases[4]) {
      case 0:
        magic0++;
        break;
      case 1:
        magic1++;
        break;
      case 2:
        magic2++;
        break;
      case 3:
        magic3++;
        break;
    }
    unsigned short indexValue = 0;
    int flag = 0;
    for (int j=0; j<5; j++) {
      indexValue += (bases[j]&3)<<(4-j)*2;
      flag += max((int)(bases[j] - 3), 0);
    }
    indexs[i] = flag?65535:indexValue;
    wordCount += flag?0:1;
  }
  words[index] = wordCount;
  magicBase[index*4+0] = magic0;
  magicBase[index*4+1] = magic1;
  magicBase[index*4+2] = magic2;
  magicBase[index*4+3] = magic3;
}

__global__ void kernel_createIndex6(
    const char *reads, 
    const int *lengths, 
    const long *offsets,
    unsigned short *indexs, 
    unsigned short *orders, 
    long *words, 
    int *magicBase,
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;
  int start = offsets[index];
  int end = start + lengths[index];
  int magic0=0, magic1=0, magic2=0, magic3=0;
  char bases[6];
  for(int i=0; i<6; i++) {
    bases[i] = 4;
  }
  int wordCount = 0;
  for (int i=start; i<end; i++) {
    for(int j=0; j<5; j++) {
      bases[j] = bases[j+1];
    }
    bases[5] = reads[i];
    switch (bases[5]) {
      case 0:
        magic0++;
        break;
      case 1:
        magic1++;
        break;
      case 2:
        magic2++;
        break;
      case 3:
        magic3++;
        break;
    }
    unsigned short indexValue = 0;
    int flag = 0;
    for (int j=0; j<6; j++) {
      indexValue += (bases[j]&3)<<(5-j)*2;
      flag += max((int)(bases[j] - 3), 0);
    }
    indexs[i] = flag?65535:indexValue;
    wordCount += flag?0:1;
  }
  words[index] = wordCount;
  magicBase[index*4+0] = magic0;
  magicBase[index*4+1] = magic1;
  magicBase[index*4+2] = magic2;
  magicBase[index*4+3] = magic3;
}

__global__ void kernel_createIndex7(
    const char *reads, 
    const int *lengths, 
    const long *offsets,
    unsigned short *indexs, 
    unsigned short *orders, 
    long *words, 
    int *magicBase,
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;
  int start = offsets[index];
  int end = start + lengths[index];
  int magic0=0, magic1=0, magic2=0, magic3=0;
  char bases[7];
  for(int i=0; i<7; i++) {
    bases[i] = 4;
  }
  int wordCount = 0;
  for (int i=start; i<end; i++) {
    for(int j=0; j<6; j++) {
      bases[j] = bases[j+1];
    }
    bases[6] = reads[i];
    switch (bases[6]) {
      case 0:
        magic0++;
        break;
      case 1:
        magic1++;
        break;
      case 2:
        magic2++;
        break;
      case 3:
        magic3++;
        break;
    }
    unsigned short indexValue = 0;
    int flag = 0;
    for (int j=0; j<7; j++) {
      indexValue += (bases[j]&3)<<(6-j)*2;
      flag += max((int)(bases[j] - 3), 0);
    }
    indexs[i] = flag?65535:indexValue;
    wordCount += flag?0:1;
  }
  words[index] = wordCount;
  magicBase[index*4+0] = magic0;
  magicBase[index*4+1] = magic1;
  magicBase[index*4+2] = magic2;
  magicBase[index*4+3] = magic3;
}

__global__ void kernel_createCutoff(
    float threshold, 
    int wordLength,
    const int *lengths, 
    long *words, 
    int *wordCutoff, 
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;  // out of range
  int length = lengths[index];
  int required = length - wordLength + 1;
  int cutoff = ceil((float)length * (1.f - threshold) * (float)wordLength);
  required -= cutoff;
  wordCutoff[index] = required;
}

__global__ void kernel_mergeIndex(
    const long *offsets, 
    const unsigned short *indexs,
    unsigned short *orders, 
    const long *words, 
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;  // out of range
  int start = offsets[index];
  int end = start + words[index];
  unsigned short basePrevious = indexs[start];
  unsigned short baseNow;
  int count = 1;
  for (int i=start+1; i<end; i++) {  // merge same index orders is count
    baseNow = indexs[i];
    if (baseNow == basePrevious) {
      count++;
      orders[i-1] = 0;
    } else {
      basePrevious = baseNow;
      orders[i-1] = count;
      count = 1;
    }
  }
  orders[end-1] = count;
}

__global__ void kernel_updateRepresentative(
    int *cluster, 
    int *representative, 
    const int readsCount) 
{
  int r = *representative;
  r++;
  while (r < readsCount) {
    if (cluster[r] < 0) {  // is representative
      cluster[r] = r;
      break;
    }
    r++;
  }
  *representative = r;
}

// updateRepresentative
void updateRepresentative(
    int *d_cluster, 
    int *representative, 
    int readsCount) 
{
  int *d_r;
  cudaMalloc((void**)&d_r, sizeof(int));
  cudaMemcpy(d_r, representative, sizeof(int), cudaMemcpyHostToDevice);

  kernel_updateRepresentative<<<1, 1>>>(
    d_cluster, 
    d_r,
    readsCount); 

  cudaMemcpy(representative, d_r, sizeof(int), cudaMemcpyDeviceToHost);
  cudaFree(d_r);
}

// kernel_makeTable
__global__ void kernel_makeTable(
    const long *offsets,
    const unsigned short *indexs,
    const unsigned short *orders,
    const long *words,
    unsigned short *table,
    int representative)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int start = offsets[representative];
  int end = start + words[representative];
  for (int i=index+start; i<end; i+=128*128) {
    unsigned short order = orders[i];
    if (order == 0) continue;
    table[indexs[i]] = order;
  }
}

// kernel_cleanTable
__global__ void kernel_cleanTable(
    const long *offsets, 
    const unsigned short *indexs,
    const unsigned short *orders,  
    const long *words,
    unsigned short *table,
    const int representative)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int start = offsets[representative];
  int end = start + words[representative];
  for (int i=index+start; i<end; i+=128*128) {
    if (orders[i] == 0) continue;
    table[indexs[i]] = 0;
  }
}

__global__ void kernel_magic(float threshold, 
    const int *lengths, 
    const int *magicBase,
    int *cluster, 
    const int representative, 
    const int readsCount)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;  // out of range
  if (cluster[index] >= 0) return;  // is clustered
  int offsetOne = representative*4;  // representative magic offset
  int offsetTwo = index*4;  // query magic offset
  int magic = min(magicBase[offsetOne + 0], magicBase[offsetTwo + 0]) +
    min(magicBase[offsetOne + 1], magicBase[offsetTwo + 1]) +
    min(magicBase[offsetOne + 2], magicBase[offsetTwo + 2]) +
    min(magicBase[offsetOne + 3], magicBase[offsetTwo + 3]);
  int length = lengths[index];
  int minLength = ceil((float)length*threshold);
  if (magic > minLength) {  // pass filter
    cluster[index] = -2;
  }
}

// kernel_filter
__global__ void kernel_filter(
    const float threshold, 
    const int wordLength, 
    const int *lengths,
    const long *offsets, 
    const unsigned short *indexs, 
    const unsigned short *orders, 
    const long *words,
    const int *wordCutoff, 
    int *cluster, 
    const unsigned short *table, 
    const int readsCount)
{
  __shared__ int result[128];

  int gid = blockIdx.x;
  int lid = threadIdx.x;

  if (gid >= readsCount) return;  // out of range
  if (cluster[gid] != -2) return; // out of filter
  result[lid] = 0;             // result in thread
  int start = offsets[gid];
  int end = start + words[gid];
  for (int i = lid + start; i < end; i += 128) {
    result[lid] += min(table[indexs[i]], orders[i]);
  }
  __syncthreads();

  if (lid == 0) {
    for (int i=1; i<128; i++) {
      result[0] += result[i];
    }
    if (result[0] > wordCutoff[gid]) { // pass filter
      cluster[gid] = -3;
    } else {
      cluster[gid] = -1; // not pass filter
    }
  }
}

// kernel_align
__global__ void kernel_align(
    const float threshold,
    const int *lengths,
    const long *offsets, 
    const unsigned int *compressed,
    const int *gaps,
    const int representative,
    int *cluster,
    const int readsCount)
{
  // variables
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= readsCount) return;  // out of range
  if (cluster[index] != -3) return;  // not pass filter
  int target = representative;  // representative read
  int query = index;  // query read
  int minLength = ceil((float)lengths[index] * threshold);
  int targetLength = lengths[target] - gaps[target];  // representative base count
  int queryLength = lengths[query] - gaps[query];  // query base count
  int target32Length = targetLength/16+1;  // compressed target length
  int query32Length  = queryLength/16+1;  // compressed query length
  int targetOffset = offsets[target]/16;  // representative offset
  int queryOffset = offsets[query]/16;  // query offset
  short rowNow[3000] = {0};  // dynamic matrix row
  short rowPrevious[3000] = {0};  // dynamic matrix row
  int columnPrevious[17] = {0};  // dynamic matrix column
  int columnNow[17] = {0};  // dynamic matrix column
  int shift = ceil((float)targetLength - (float)queryLength*threshold);
  shift = ceil((float)shift / 16.f); // shift form diagonal
  // compute
  for (int i = 0; i < query32Length; i++) {  // query is column
    // first big loop
    for (int j=0; j<17; j++) {
      columnPrevious[j] = 0;
      columnNow[j] = 0;
    }
    int targetIndex = 0;  // target position
    unsigned int queryPack = compressed[queryOffset+i];  // get 16 query bases
    int jstart = i-shift;
    jstart = max(jstart, 0);
    int jend = i+shift;
    jend = min(jend, target32Length);
    for (int j=0; j<target32Length; j++) {  // target is row
      columnPrevious[0] = rowPrevious[targetIndex];
      unsigned int targetPack = compressed[targetOffset+j];  // get 16 target bases
      //---16*16core----//
      for (int k=30; k>=0; k-=2) {  // 16 loops get target bases
        // first small loop
        int targetBase = (targetPack>>k)&3;  // get base from target
        int m=0;
        columnNow[m] = rowPrevious[targetIndex+1];
        for (int l=30; l>=0; l-=2) {  // 16 loops get query bases
          m++;
          int queryBase = (queryPack>>l)&3;  // get base from query
          int diffScore = queryBase == targetBase;
          columnNow[m] = columnPrevious[m-1] + diffScore;
          columnNow[m] = max(columnNow[m], columnNow[m - 1]);
          columnNow[m] = max(columnNow[m], columnPrevious[m]);
        }
        targetIndex++;
        rowNow[targetIndex] = columnNow[16];
        if (targetIndex == targetLength) {  // last column of dynamic matirx
          if(i == query32Length-1) {  // complete
            int score = columnNow[queryLength%16];
            if (score >= minLength) {
              cluster[index] = target;
            } else {
              cluster[index] = -1;
            }
            return;
          }
          break;
        }
        // secode small loop exchange columnPrevious and columnNow
        k-=2;
        targetBase = (targetPack>>k)&3;
        m=0;
        columnPrevious[m] = rowPrevious[targetIndex+1];
        for (int l=30; l>=0; l-=2) {
          m++;
          int queryBase = (queryPack>>l)&3;
          int diffScore = queryBase == targetBase;
          columnPrevious[m] = columnNow[m-1] + diffScore;
          columnPrevious[m] =
            max(columnPrevious[m], columnPrevious[m - 1]);
          columnPrevious[m] =
            max(columnPrevious[m], columnNow[m]);
        }
        targetIndex++;
        rowNow[targetIndex] = columnPrevious[16];
        if (targetIndex == targetLength) {
          if(i == query32Length-1) {
            int score = columnPrevious[queryLength%16];
            if (score >= minLength) {
              cluster[index] = target;
            } else {
              cluster[index] = -1;
            }
            return;
          }
          break;
        }
      }
    }
    // secode big loop exchage rowPrevious and rowNow
    i++;
    for (int j=0; j<17; j++) {
      columnPrevious[j] = 0;
      columnNow[j] = 0;
    }
    targetIndex = 0;
    queryPack = compressed[queryOffset+i];
    jstart = i-shift;
    jstart = max(jstart, 0);
    jend = i+shift;
    jend = min(jend, target32Length);
    for (int j=0; j<target32Length; j++) {
      unsigned int targetPack = compressed[targetOffset+j];
      //---16*16 core----//
      for (int k=30; k>=0; k-=2) {
        // first small loop
        int targetBase = (targetPack>>k)&3;
        int m=0;
        columnNow[m] = rowNow[targetIndex+1];
        for (int l=30; l>=0; l-=2) {
          m++;
          int queryBase = (queryPack>>l)&3;
          int diffScore = queryBase == targetBase;
          columnNow[m] = columnPrevious[m-1] + diffScore;
          columnNow[m] = max(columnNow[m], columnNow[m - 1]);
          columnNow[m] = max(columnNow[m], columnPrevious[m]);
        }
        targetIndex++;
        rowPrevious[targetIndex] = columnNow[16];
        if (targetIndex == targetLength) {
          if(i == query32Length-1) {
            int score = columnNow[queryLength%16];
            if (score >= minLength) {
              cluster[index] = target;
            } else {
              cluster[index] = -1;
            }
            return;
          }
          break;
        }
        // second small loop
        k-=2;
        targetBase = (targetPack>>k)&3;
        m=0;
        columnPrevious[m] = rowNow[targetIndex+1];
        for (int l=30; l>=0; l-=2) {
          m++;
          int queryBase = (queryPack>>l)&3;
          int diffScore = queryBase == targetBase;
          columnPrevious[m] = columnNow[m-1] + diffScore;
          columnPrevious[m] =
            max(columnPrevious[m], columnPrevious[m - 1]);
          columnPrevious[m] =
            max(columnPrevious[m], columnNow[m]);
        }
        targetIndex++;
        rowPrevious[targetIndex] = columnPrevious[16];
        if (targetIndex == targetLength) {
          if(i == query32Length-1) {
            int score = columnPrevious[queryLength%16];
            if (score >= minLength) {
              cluster[index] = target;
            } else {
              cluster[index] = -1;
            }
            return;
          }
          break;
        }
      }
    }
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main.cu
// RELATIVE PATH: deredundancy-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include "utils.h"
#include "kernels.cu"

int main(int argc, char **argv) {
  Option option;
  checkOption(argc, argv, option);
  std::vector<Read> reads;
  bool fail = readFile(reads, option);
  if (fail) return 1;

  int readsCount = reads.size();
  int* h_lengths = (int*) malloc (sizeof(int) * readsCount);
  long* h_offsets = (long*) malloc (sizeof(long) * (1 + readsCount));

  h_offsets[0] = 0;
  for (int i = 0; i < readsCount; i++) {  // copy data for lengths and offsets
    int length = reads[i].data.size();
    h_lengths[i] = length;
    h_offsets[i+1] = h_offsets[i] + length/16*16+16;
  }

  long total_length = h_offsets[readsCount];

  char* h_reads = (char*) malloc (sizeof(char) * total_length);
  for (int i = 0; i < readsCount; i++) {  // copy data for reads
    memcpy(&h_reads[h_offsets[i]], reads[i].data.c_str(), h_lengths[i]*sizeof(char));
  }

  auto t1 = std::chrono::high_resolution_clock::now();

  int *d_lengths; 
  cudaMalloc((void**)&d_lengths, readsCount * sizeof(int));
  cudaMemcpy(d_lengths, h_lengths, readsCount * sizeof(int), cudaMemcpyHostToDevice);

  long *d_offsets; 
  cudaMalloc((void**)&d_offsets, (1+readsCount) * sizeof(long));
  cudaMemcpy(d_offsets, h_offsets, (1+readsCount) * sizeof(long), cudaMemcpyHostToDevice);

  char *d_reads; 
  cudaMalloc((void**)&d_reads, total_length * sizeof(char));
  cudaMemcpy(d_reads, h_reads, total_length * sizeof(char), cudaMemcpyHostToDevice);

  dim3 baseToNum_grid(128);
  dim3 baseToNum_block(128);

  kernel_baseToNumber<<<baseToNum_grid, baseToNum_block>>>(d_reads, total_length);

  unsigned int *d_compressed;
  cudaMalloc((void**)&d_compressed, (total_length / 16) * sizeof(int));

  int *d_gaps;
  cudaMalloc((void**)&d_gaps, readsCount * sizeof(int));

  dim3 compress_grid((readsCount+127)/128);
  dim3 compress_block(128);
  kernel_compressData<<<compress_grid, compress_block>>>(
      d_lengths,
      d_offsets, 
      d_reads, 
      d_compressed, 
      d_gaps, 
      readsCount);

  //createIndex(data, option);

  unsigned short* h_indexs = (unsigned short*) malloc (sizeof(unsigned short) * total_length);
  long* h_words = (long*) malloc (sizeof(long) * readsCount);

  unsigned short *d_indexs;
  cudaMalloc((void**)&d_indexs, total_length * sizeof(unsigned short)); 

  unsigned short *d_orders;
  cudaMalloc((void**)&d_orders, total_length * sizeof(unsigned short)); 

  long *d_words;
  cudaMalloc((void**)&d_words, readsCount * sizeof(long)); 

  int *d_magicBase;
  cudaMalloc((void**)&d_magicBase, (readsCount * 4) * sizeof(int)); 

  int wordLength = option.wordLength;

  dim3 index_grid ((readsCount+127)/128);
  dim3 index_block (128);

  switch (wordLength) {
    case 4:
      kernel_createIndex4<<<index_grid, index_block>>>(
          d_reads, 
          d_lengths,
          d_offsets, 
          d_indexs,
          d_orders,
          d_words, 
          d_magicBase, 
          readsCount);
      break;
    case 5:
      kernel_createIndex5<<<index_grid, index_block>>>(
          d_reads, 
          d_lengths,
          d_offsets, 
          d_indexs,
          d_orders,
          d_words, 
          d_magicBase, 
          readsCount);
      break;
    case 6:
      kernel_createIndex6<<<index_grid, index_block>>>(
          d_reads, 
          d_lengths,
          d_offsets, 
          d_indexs,
          d_orders,
          d_words, 
          d_magicBase, 
          readsCount);
      break;
    case 7:
      kernel_createIndex7<<<index_grid, index_block>>>(
          d_reads, 
          d_lengths,
          d_offsets, 
          d_indexs,
          d_orders,
          d_words, 
          d_magicBase, 
          readsCount);
      break;
  }

  // createCutoff(data, option);
  float threshold = option.threshold;
  int *d_wordCutoff;
  cudaMalloc((void**)&d_wordCutoff,  sizeof(int) * readsCount);

  kernel_createCutoff<<<index_grid, index_block>>>(
      threshold, 
      wordLength, 
      d_lengths,
      d_words,
      d_wordCutoff,
      readsCount);

  // sd_ortIndex(data);
  cudaMemcpy(h_indexs, d_indexs, sizeof(unsigned short) * total_length, cudaMemcpyDeviceToHost); 

  cudaMemcpy(h_offsets, d_offsets, sizeof(long) * (1+readsCount), cudaMemcpyDeviceToHost); 

  cudaMemcpy(h_words, d_words, sizeof(long) * readsCount, cudaMemcpyDeviceToHost); 

  for (int i = 0; i< readsCount; i++) {
    int start = h_offsets[i];
    int length = h_words[i];
    std::sort(&h_indexs[start], &h_indexs[start]+length);
  }

  // mergeIndex(data);
  cudaMemcpy(d_indexs, h_indexs, sizeof(unsigned short) * total_length, cudaMemcpyHostToDevice); 

  kernel_mergeIndex<<<index_grid, index_block>>>(
      d_offsets, 
      d_indexs, 
      d_orders,
      d_words, 
      readsCount);

  int* h_cluster = (int*) malloc (sizeof(int) * readsCount);
  for (int i = 0; i < readsCount; i++) {
    h_cluster[i] = -1;
  }

  int *d_cluster;
  cudaMalloc((void**)&d_cluster, sizeof(int) * readsCount);
  cudaMemcpy(d_cluster, h_cluster, sizeof(int) * readsCount, cudaMemcpyHostToDevice);

  unsigned short* table = (unsigned short*) malloc (sizeof(unsigned short) * 65536);
  memset(table, 0, 65536*sizeof(unsigned short));  // fill zero

  unsigned short *d_table;
  cudaMalloc((void**)&d_table, 65536*sizeof(unsigned short));
  cudaMemcpy(d_table, table, 65536*sizeof(unsigned short), cudaMemcpyHostToDevice);

  int r = -1; // a shorthand for representative

  dim3 makeTable_grid(128);
  dim3 makeTable_block(128);
  dim3 cleanTable_grid(128);
  dim3 cleanTable_block(128);
  dim3 magic_grid((readsCount+127)/128);
  dim3 magic_block(128);
  dim3 filter_grid(readsCount);
  dim3 filter_block(128);
  dim3 align_grid((readsCount+127)/128);
  dim3 align_block(128);

  while (r < readsCount) {  // clustering

    updateRepresentative(d_cluster, &r, readsCount);  // update representative
    if (r >= readsCount-1) {  // complete
      break;
    }
    //std::cout << r << "/" << readsCount << std::endl;

    kernel_makeTable<<<makeTable_grid, makeTable_block>>>(
        d_offsets, 
        d_indexs,
        d_orders,
        d_words,
        d_table,
        r);

    kernel_magic<<<magic_grid, magic_block>>>(
        threshold,
        d_lengths,
        d_magicBase,
        d_cluster,
        r,
        readsCount);

    kernel_filter<<<filter_grid, filter_block>>>(
        threshold, 
        wordLength, 
        d_lengths,
        d_offsets, 
        d_indexs,
        d_orders,
        d_words,
        d_wordCutoff,
        d_cluster,
        d_table,
        readsCount);

    kernel_align<<<align_grid, align_block>>>(
        threshold, 
        d_lengths, 
        d_offsets,
        d_compressed, 
        d_gaps, 
        r,
        d_cluster, 
        readsCount);

    kernel_cleanTable<<<cleanTable_grid, cleanTable_block>>>(
        d_offsets, 
        d_indexs,
        d_orders,
        d_words,
        d_table,
        r);
  }

  cudaMemcpy(h_cluster, d_cluster, sizeof(int) * readsCount, cudaMemcpyDeviceToHost);

  auto t2 = std::chrono::high_resolution_clock::now();
  double total_time = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
  printf("Device offload time %lf secs \n", total_time / 1.0e6);

  std::ofstream file(option.outputFile.c_str());
  int sum = 0;
  for (int i = 0; i < readsCount; i++) {
    if (h_cluster[i] == i) {
      file << reads[i].name << std::endl;
      file << reads[i].data << std::endl;
      sum++;
    }
  }
  file.close();

  std::cout << "cluster count: " << sum << std::endl;
  free(h_lengths);
  free(h_offsets);
  free(h_reads);
  free(h_indexs);
  free(h_words);
  free(h_cluster);
  free(table);

  cudaFree(d_lengths);
  cudaFree(d_offsets);
  cudaFree(d_reads);
  cudaFree(d_compressed);
  cudaFree(d_gaps);
  cudaFree(d_indexs);
  cudaFree(d_orders);
  cudaFree(d_words);
  cudaFree(d_magicBase);
  cudaFree(d_wordCutoff);
  cudaFree(d_cluster);
  cudaFree(d_table);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: utils.cu
// RELATIVE PATH: deredundancy-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

#include "utils.h"

//--------------------function--------------------//
// printUsage
void printUsage() {
  std::cout << "Check the input please."  << std::endl;
  std::cout << "a.out i inputFile t threshold" << std::endl;
  exit(0);
}

// checkOption
void checkOption(int argc, char **argv, Option &option) {
  if (argc%2 != 1) printUsage();  // parameter shoud be odd
  option.inputFile = "testData.fasta";  // input file name
  option.outputFile = "result.fasta";  // output file name
  option.threshold = 0.95;
  for (int i=1; i<argc; i+=2) {  // parsing parameters 
    switch (argv[i][0]) {
      case 'i':
        option.inputFile = argv[i+1];
        break;
      case 'o':
        option.outputFile = argv[i+1];
        break;
      case 't':
        option.threshold = std::atof(argv[i+1]);
        break;
      default:
        printUsage();
        break;
    }
  }
  if (option.threshold < 0.8 || option.threshold >= 1) {
    std::cout << "Threshold out of range." << std::endl;
    exit(0);
  }
  int temp = (option.threshold*100-80)/5;
  switch (temp) {  // wordLength decided by threshold
    case 0:  // threshold:0.80-0.85 wordLength:4
      option.wordLength = 4;
      break;
    case 1:  // threshold:0.85-0.90 wordLength:5
      option.wordLength = 5;
      break;
    case 2:  // threshold:0.90-0.95 wordLength:6
      option.wordLength = 6;
      break;
    case 3:  // threshold:0.90-1.00 wordLength:7
      option.wordLength = 7;
      break;
  }
  std::cout << "input:\t" << option.inputFile << std::endl;
  std::cout << "output:\t" << option.outputFile << std::endl;
  std::cout << "threshold:\t" << option.threshold << std::endl;
  std::cout << "word length:\t" << option.wordLength << std::endl;
}

// compare
bool compare(const Read &a, const Read &b) {
  return a.data.size() > b.data.size();
}

// readFile
bool readFile(std::vector<Read> &reads, Option &option) {
  std::ifstream file(option.inputFile.c_str());
  if (!file.is_open()) {
    std::cout << "Failed to open file " << option.inputFile << ". Exit\n";
    return true;
  }
  Read read;
  std::string line;
  getline(file, line);
  read.name = line;
  while (getline(file, line)) {  // getline has no \n
    if (line[0] == '>') {
      reads.push_back(read);
      read.name = line;
      read.data = "";
      continue;
    }
    read.data += line;
  }
  reads.push_back(read);
  file.close();
  std::sort(reads.begin(), reads.end(), compare);
  std::cout << "reads count:\t" << reads.size() << std::endl;
  return false;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: utils.h
// RELATIVE PATH: deredundancy-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#pragma once
#include <iostream> // cout
#include <fstream>  // ifstream
#include <vector>  // vector
#include <cstring>  // memcpy
#include <algorithm>  // sort
#include <cuda.h>
//--------------------data--------------------//
struct Option {
  std::string inputFile;
  std::string outputFile;
  float threshold;
  int wordLength;
};

struct Read {
  std::string data;
  std::string name;
};

//--------------------function--------------------//
void checkOption(int argc, char **argv, Option &option);
bool readFile(std::vector<Read> &reads, Option &option);


