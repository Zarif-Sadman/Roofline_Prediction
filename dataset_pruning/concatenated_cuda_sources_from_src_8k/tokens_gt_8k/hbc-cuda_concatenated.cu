================================================================================
PROGRAM: hbc-cuda
SOURCE FILES: 8
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/8: kernels.cu
// RELATIVE PATH: hbc-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#include <vector>
#include <iostream>
#include <chrono>
#include <cuda.h>
#include "util.h"  // graph

#define DIAMETER_SAMPLES 512

// This will output the proper CUDA error strings in the event that a CUDA host call returns an error
#ifndef checkCudaErrors
#define checkCudaErrors(err)  __checkCudaErrors (err, __FILE__, __LINE__)

// These are the inline versions for all of the SDK helper functions
inline void __checkCudaErrors(cudaError_t err, const char *file, const int line)
{   
  if (cudaSuccess != err)
  {   
    std::cerr << "CUDA Error = " << err << ": " << cudaGetErrorString(err) << " from file "
              << file  << ", line " << line << std::endl;
  }
}
#endif

//Note: N must be a power of two
//Simple/Naive bitonic sort. We're only sorting ~512 elements one time, so performance isn't important
__device__ void bitonic_sort(int *values, const int N)
{
  unsigned int idx = threadIdx.x;

  for (int k = 2; k <= N; k <<= 1)
  {
    for (int j = k >> 1; j > 0; j = j >> 1)
    {
      while(idx < N) 
      {
        int ixj = idx^j;
        if (ixj > idx) 
        {
          if ((idx&k) == 0 && values[idx] > values[ixj]) 
          {
            //exchange(idx, ixj);
            int tmp = values[idx];
            values[idx] = values[ixj];
            values[ixj] = tmp;
          }
          if ((idx&k) != 0 && values[idx] < values[ixj]) 
          {
            //exchange(idx, ixj);
            int tmp = values[idx];
            values[idx] = values[ixj];
            values[ixj] = tmp;
          }
        }
        idx += blockDim.x;
      }
      __syncthreads();
      idx = threadIdx.x;
    }
  }
}


__global__ void bc_kernel(
  float *__restrict__ bc,
  const int *__restrict__ R,
  const int *__restrict__ C,
  const int *__restrict__ F,
  const int n,
  const int m,
  const int *__restrict__ d,
  const unsigned long long *__restrict__ sigma,
  const float *__restrict__ delta,
  const int *__restrict__ Q,
  const int *__restrict__ Q2,
  const int *__restrict__ S,
  const int *__restrict__ endpoints,
  int *__restrict__ next_source,
  const size_t pitch_d,
  const size_t pitch_sigma,
  const size_t pitch_delta,
  const size_t pitch_Q,
  const size_t pitch_Q2,
  const size_t pitch_S,
  const size_t pitch_endpoints,
  const int start,
  const int end,
  int *__restrict__ jia,
  int *__restrict__ diameters,
  const int *__restrict__ source_vertices,
  const bool approx)
{
  __shared__ int ind;
  __shared__ int i;
  __shared__ int *Q_row;
  __shared__ int *Q2_row;
  __shared__ int *S_row;
  __shared__ int *endpoints_row;

  int j = threadIdx.x;
  int *d_row = (int*)((char*)d + blockIdx.x*pitch_d);
  unsigned long long *sigma_row = (unsigned long long*)((char*)sigma + blockIdx.x*pitch_sigma);
  float *delta_row = (float*)((char*)delta + blockIdx.x*pitch_delta);
  if(j == 0)
  {
    ind = blockIdx.x + start;
    i = approx ? source_vertices[ind] : ind;
    Q_row = (int*)((char*)Q + blockIdx.x*pitch_Q);
    Q2_row = (int*)((char*)Q2 + blockIdx.x*pitch_Q2);
    S_row = (int*)((char*)S + blockIdx.x*pitch_S);
    endpoints_row = (int*)((char*)endpoints + blockIdx.x*pitch_endpoints);
    *jia = 0;
  }
  __syncthreads();

  if((ind==0) && (j < DIAMETER_SAMPLES))
  {
    diameters[j] = INT_MAX;
  }
  __syncthreads();

  while(ind < end)
  {
    //Initialization
    for(int k=threadIdx.x; k<n; k+=blockDim.x)
    {
      if(k == i) //If k is the source node...
      {
        d_row[k] = 0;
        sigma_row[k] = 1;
      }
      else
      {
        d_row[k] = INT_MAX;
        sigma_row[k] = 0;
      }  
      delta_row[k] = 0;
    }
    __syncthreads();

    //Shortest Path Calculation
    __shared__ int Q_len;
    __shared__ int Q2_len;
    __shared__ int S_len;
    __shared__ int current_depth; 
    __shared__ int endpoints_len;
    __shared__ bool sp_calc_done;

    if(j == 0)
    {
      Q_row[0] = i;
      Q_len = 1;
      Q2_len = 0;
      S_row[0] = i;
      S_len = 1;
      endpoints_row[0] = 0;
      endpoints_row[1] = 1;
      endpoints_len = 2;
      current_depth = 0;
      sp_calc_done = false;
    }
    __syncthreads();

    //Do first iteration separately since we already know the edges to traverse
    for(int r=threadIdx.x+R[i]; r<R[i+1]; r+=blockDim.x)
    {
      int w = C[r];
      //No multiple/self edges - each value of w is unique, so no need for atomics
      if(d_row[w] == INT_MAX)
      {
        d_row[w] = 1; 
        int t = atomicAdd(&Q2_len,1);
        Q2_row[t] = w;
      }
      if(d_row[w] == (d_row[i]+1))
      {
        atomicAdd(&sigma_row[w],1); 
      }
    }
    __syncthreads();

    if(Q2_len == 0)
    {
      sp_calc_done = true;
    }
    else
    {
      for(int kk=threadIdx.x; kk<Q2_len; kk+=blockDim.x)
      {
        Q_row[kk] = Q2_row[kk];
        S_row[kk+S_len] = Q2_row[kk];
      }
      __syncthreads();
      if(j == 0)
      {
        endpoints_row[endpoints_len] = endpoints_row[endpoints_len-1] + Q2_len;
        endpoints_len++;
        Q_len = Q2_len;
        S_len += Q2_len;
        Q2_len = 0;
        current_depth++;
      }
    }
    __syncthreads();

    while(!sp_calc_done)
    {
      if((*jia) && (Q_len > 512))
      {
        for(int k=threadIdx.x; k<2*m; k+=blockDim.x)
        {
          int v = F[k];
          if(d_row[v] == current_depth) 
          {
            int w = C[k];
            if(atomicCAS(&d_row[w],INT_MAX,d_row[v]+1) == INT_MAX)
            {
              int t = atomicAdd(&Q2_len,1);
              Q2_row[t] = w;
            }
            if(d_row[w] == (d_row[v]+1))
            {
              atomicAdd(&sigma_row[w],sigma_row[v]);
            }
          }  
        }
      }
      else
      {
        __shared__ int next_index;
        if(j == 0)
        {
          next_index = blockDim.x;
        }
        __syncthreads();
        int k = threadIdx.x; //Initial vertices
        while(k < Q_len)
        {
          int v = Q_row[k];
          for(int r=R[v]; r<R[v+1]; r++)
          {
            int w = C[r];
            //Use atomicCAS to prevent duplicates
            if(atomicCAS(&d_row[w],INT_MAX,d_row[v]+1) == INT_MAX)
            {
              int t = atomicAdd(&Q2_len,1);
              Q2_row[t] = w;
            }
            if(d_row[w] == (d_row[v]+1))
            {
              atomicAdd(&sigma_row[w],sigma_row[v]);
            }
          }
          k = atomicAdd(&next_index,1);
        }
      }
      __syncthreads();

      if(Q2_len == 0) //If there is no additional work found, we're done
      {
        break;
      }
      else //If there is additional work, transfer elements from Q2 to Q, reset lengths, and add vertices to the stack
      {
        for(int kk=threadIdx.x; kk<Q2_len; kk+=blockDim.x)
        {
          Q_row[kk] = Q2_row[kk];
          S_row[kk+S_len] = Q2_row[kk];
        }
        __syncthreads();
        if(j == 0)
        {
          endpoints_row[endpoints_len] = endpoints_row[endpoints_len-1] + Q2_len;
          endpoints_len++;
          Q_len = Q2_len;
          S_len += Q2_len;
          Q2_len = 0;
          current_depth++;
        }
        __syncthreads();
      }
    }

    //The elements at the end of the stack will have the largest distance from the source
    //Using the successor method, we can start from one depth earlier
    if(j == 0)
    {
      current_depth = d_row[S_row[S_len-1]] - 1;
      if(ind<DIAMETER_SAMPLES)
      {
        diameters[ind] = current_depth+1;
      }
    }
    __syncthreads();

    //Dependency Accumulation (Madduri/Ediger successor method)
    while(current_depth > 0)
    {
      int stack_iter_len = endpoints_row[current_depth+1]-endpoints_row[current_depth];
      if((*jia) && (stack_iter_len>512))
      {
        for(int kk=threadIdx.x; kk<2*m; kk+=blockDim.x)
        {
          int w = F[kk];
          if(d_row[w] == current_depth)
          {
            int v = C[kk];
            if(d_row[v] == (d_row[w]+1))
            {
              float change = (sigma_row[w]/(float)sigma_row[v])*(1.0f+delta_row[v]);
              atomicAdd(&delta_row[w],change);
            }    
          }
        }
      }
      else 
      {
        for(int kk=threadIdx.x+endpoints_row[current_depth]; kk<endpoints_row[current_depth+1]; kk+=blockDim.x)
        {
          int w = S_row[kk];
          float dsw = 0;
          float sw = (float)sigma_row[w];
          for(int z=R[w]; z<R[w+1]; z++)
          {
            int v = C[z];
            if(d_row[v] == (d_row[w]+1))
            {
              dsw += (sw/(float)sigma_row[v])*(1.0f+delta_row[v]);
            }
          }
          delta_row[w] = dsw;  
        }
      }
      __syncthreads();
      if(j == 0)
      {
        current_depth--;
      }
      __syncthreads();
    }

    for(int kk=threadIdx.x; kk<n; kk+=blockDim.x)
    {
      atomicAdd(&bc[kk],delta_row[kk]); //Would need to check that kk != i here, but delta_row[kk] is guaranteed to be 0.
    }

    if(j == 0)
    {
      ind = atomicAdd(next_source,1);
      if(approx)
      {
        i = source_vertices[ind];
      }
      else
      {
        i = ind;
      }
    }
    __syncthreads();

    if(ind == 2*DIAMETER_SAMPLES)
    {
      __shared__ int diameter_keys[DIAMETER_SAMPLES];
      for(int kk = threadIdx.x; kk<DIAMETER_SAMPLES; kk+=blockDim.x)
      {
        diameter_keys[kk] = diameters[kk];
      }
      __syncthreads();
      bitonic_sort(diameter_keys,DIAMETER_SAMPLES);
      __syncthreads();
      if(j == 0)
      {
        int log2n = 0;
        int tempn = n;
        while(tempn >>= 1)
        {
          ++log2n;
        }
        if(diameter_keys[DIAMETER_SAMPLES/2] < 4*log2n) //Use the median
        {
          *jia = 1;
        }
      }
    }
    __syncthreads();
  }
}

std::vector<float> bc_gpu(
  graph g,
  int max_threads_per_block,
  int number_of_SMs,
  program_options op,
  const std::set<int> &source_vertices)
{
  float *bc_gpu = new float[g.n];
  int next_source = number_of_SMs; 

  float *bc_d, *delta_d;
  int *d_d, *R_d, *C_d, *F_d, *Q_d, *Q2_d, *S_d, *endpoints_d, *next_source_d, *source_vertices_d;
  unsigned long long *sigma_d;
  size_t pitch_d, pitch_sigma, pitch_delta, pitch_Q, pitch_Q2, pitch_S, pitch_endpoints;
  int *jia_d, *diameters_d;

  dim3 dimGrid (number_of_SMs, 1, 1);
  dim3 dimBlock (max_threads_per_block, 1, 1); 

  //Allocate and transfer data to the GPU
  checkCudaErrors(cudaMalloc((void**)&bc_d,sizeof(float)*g.n));
  checkCudaErrors(cudaMalloc((void**)&R_d,sizeof(int)*(g.n+1)));
  checkCudaErrors(cudaMalloc((void**)&C_d,sizeof(int)*(2*g.m)));
  checkCudaErrors(cudaMalloc((void**)&F_d,sizeof(int)*(2*g.m)));

  checkCudaErrors(cudaMallocPitch((void**)&d_d,&pitch_d,sizeof(int)*g.n,dimGrid.x));
  checkCudaErrors(cudaMallocPitch((void**)&sigma_d,&pitch_sigma,sizeof(unsigned long long)*g.n,dimGrid.x));
  checkCudaErrors(cudaMallocPitch((void**)&delta_d,&pitch_delta,sizeof(float)*g.n,dimGrid.x));
  //Making Queues/Stack of size O(n) since we won't duplicate
  checkCudaErrors(cudaMallocPitch((void**)&Q_d,&pitch_Q,sizeof(int)*g.n,dimGrid.x));
  checkCudaErrors(cudaMallocPitch((void**)&Q2_d,&pitch_Q2,sizeof(int)*g.n,dimGrid.x));
  checkCudaErrors(cudaMallocPitch((void**)&S_d,&pitch_S,sizeof(int)*g.n,dimGrid.x));
  checkCudaErrors(cudaMallocPitch((void**)&endpoints_d,&pitch_endpoints,sizeof(int)*(g.n+1),dimGrid.x));

  checkCudaErrors(cudaMalloc((void**)&next_source_d,sizeof(int)));

  // source_vertices of type "std::set" has no data() method
  std::vector<int> source_vertices_h(source_vertices.size());
  std::copy(source_vertices.begin(),source_vertices.end(),source_vertices_h.begin());
  checkCudaErrors(cudaMalloc((void**)&source_vertices_d, sizeof(int) * source_vertices.size()));
  
  if(op.approx)
  {
    checkCudaErrors(cudaMemcpy(source_vertices_d, source_vertices_h.data(),
                    sizeof(int) * source_vertices.size(), cudaMemcpyHostToDevice));
  }

  checkCudaErrors(cudaMalloc((void**)&jia_d,sizeof(int)));
  checkCudaErrors(cudaMalloc((void**)&diameters_d,sizeof(int)*DIAMETER_SAMPLES));
  checkCudaErrors(cudaMemset(jia_d,0,sizeof(int)));
  checkCudaErrors(cudaMemset(diameters_d,0,sizeof(int)*DIAMETER_SAMPLES));

  checkCudaErrors(cudaMemcpy(R_d,g.R,sizeof(int)*(g.n+1),cudaMemcpyHostToDevice));
  checkCudaErrors(cudaMemcpy(C_d,g.C,sizeof(int)*(2*g.m),cudaMemcpyHostToDevice));
  checkCudaErrors(cudaMemcpy(F_d,g.F,sizeof(int)*(2*g.m),cudaMemcpyHostToDevice));
  checkCudaErrors(cudaMemset(bc_d,0,sizeof(float)*g.n));
  checkCudaErrors(cudaMemcpy(next_source_d,&next_source,sizeof(int),cudaMemcpyHostToDevice));

  int end;
  bool approx;
  if(op.approx)
  { 
    end = op.k;
    approx = true;
  } else {
    end = g.n;
    approx = false;
  }

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();
  
  bc_kernel<<<dimGrid,dimBlock>>>(
      bc_d,
      R_d,
      C_d,
      F_d,
      g.n,
      g.m,
      d_d,
      sigma_d,
      delta_d,
      Q_d,
      Q2_d,
      S_d,
      endpoints_d,
      next_source_d,
      pitch_d,
      pitch_sigma,
      pitch_delta,
      pitch_Q,
      pitch_Q2,
      pitch_S,
      pitch_endpoints,
      0,
      end,
      jia_d,
      diameters_d,
      source_vertices_d,
      approx);

  cudaDeviceSynchronize();
  auto stop = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
  std::cout << "Kernel execution time " << time * 1e-9f << " (s)\n";

  // GPU result
  checkCudaErrors(cudaMemcpy(bc_gpu,bc_d,sizeof(float)*g.n,cudaMemcpyDeviceToHost));

  checkCudaErrors(cudaFree(bc_d));
  checkCudaErrors(cudaFree(R_d));
  checkCudaErrors(cudaFree(C_d));
  checkCudaErrors(cudaFree(F_d));
  checkCudaErrors(cudaFree(d_d));
  checkCudaErrors(cudaFree(sigma_d));
  checkCudaErrors(cudaFree(delta_d));
  checkCudaErrors(cudaFree(Q_d));
  checkCudaErrors(cudaFree(Q2_d));
  checkCudaErrors(cudaFree(S_d));
  checkCudaErrors(cudaFree(endpoints_d));
  checkCudaErrors(cudaFree(next_source_d));
  checkCudaErrors(cudaFree(jia_d));
  checkCudaErrors(cudaFree(diameters_d));
  checkCudaErrors(cudaFree(source_vertices_d));

  //Copy GPU result to a vector
  std::vector<float> bc_gpu_v(bc_gpu,bc_gpu+g.n);

  for(int i=0; i<g.n; i++)
  {
    bc_gpu_v[i] /= 2.0f; //we don't want to double count the unweighted edges
  }

  delete[] bc_gpu;
  return bc_gpu_v;
}

// query the properties of a single device for simplicity
void query_device(int &max_threads_per_block, int &number_of_SMs, program_options op)
{
  op.device = 0;
  checkCudaErrors(cudaSetDevice(op.device));
  cudaDeviceProp prop;
  checkCudaErrors(cudaGetDeviceProperties(&prop, op.device));

  std::cout << "Chosen Device: " << prop.name << std::endl;
  std::cout << "Number of Multiprocessors: " << prop.multiProcessorCount << std::endl;
  std::cout << "Size of Global Memory: " << prop.totalGlobalMem/(float)(1024*1024*1024)
            << " GB" << std::endl << std::endl;

  max_threads_per_block = prop.maxThreadsPerBlock;
  number_of_SMs = prop.multiProcessorCount;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 2/8: main.cpp
// RELATIVE PATH: hbc-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <chrono>

#include "parse.h"
#include "sequential.h"
#include "util.h"

int main(int argc, char *argv[])
{
  program_options op = parse_arguments(argc,argv);
  int max_threads_per_block, number_of_SMs;
  query_device(max_threads_per_block,number_of_SMs,op);

  graph g = parse(op.infile);

  std::cout << "Number of nodes: " << g.n << std::endl;
  std::cout << "Number of edges: " << g.m << std::endl;

  //If we're approximating, choose source vertices at random
  std::set<int> source_vertices;
  if(op.approx)
  {
    if(op.k > g.n || op.k < 1) op.k = g.n;

    while(source_vertices.size() < (size_t)op.k)
    {
      int temp_source = rand() % g.n;
      source_vertices.insert(temp_source);
    }
  }

  float CPU_time = 0;
  std::vector<float> bc;
  if(op.verify) //Only run CPU code if verifying
  {
    auto t1 = std::chrono::high_resolution_clock::now();
    bc = bc_cpu(g,source_vertices);
    auto t2 = std::chrono::high_resolution_clock::now();
    CPU_time = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
  }

  std::vector<float> bc_g;
  auto t1 = std::chrono::high_resolution_clock::now();
  bc_g = bc_gpu(g,max_threads_per_block,number_of_SMs,op,source_vertices);
  auto t2 = std::chrono::high_resolution_clock::now();
  float GPU_time = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();

  if(op.verify) verify(g,bc,bc_g);
  if(op.printBCscores) g.print_BC_scores(bc_g,op.scorefile);

  std::cout << std::setprecision(9);
  if(op.verify) std::cout << "Time for CPU execution: " << CPU_time/1.0e6 << " s" << std::endl;
  std::cout << "Time for GPU execution: " << GPU_time/1.0e6 << " s" << std::endl;

  delete[] g.R;
  delete[] g.C;
  delete[] g.F;

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/8: parse.cpp
// RELATIVE PATH: hbc-cuda/parse.cpp
////////////////////////////////////////////////////////////////////////////////

#include "parse.h"

bool is_alphanumeric(const std::string &s)
{
  std::string::const_iterator it = s.begin();
  while(it!=s.end() && (std::isalnum(*it))) ++it;
  return !s.empty() && it == s.end();
}

bool is_number(const std::string& s)
{   
  std::string::const_iterator it = s.begin();
  while (it != s.end() && std::isdigit(*it)) ++it;
  return !s.empty() && it == s.end();
}

graph parse(char *file)
{
  std::string s(file);

  if(s.find(".graph") != std::string::npos)
  {
    return parse_metis(file);
  }
  else if(s.find(".txt") != std::string::npos)
  {
    return parse_edgelist(file);
  }
  else if(s.find(".edge") != std::string::npos)
  {
    return parse_edgelist(file);
  }
  else
  {
    std::cerr << "Error: Unsupported file type." << std::endl;
    exit(-1);
  }
}

graph parse_metis(char *file)
{
  graph g;

  //Get n,m
  std::ifstream metis(file,std::ifstream::in);
  std::string line;
  bool firstline = true;
  int current_node = 0;
  int current_edge = 0;

  if(!metis.good())
  {
    std::cerr << "Error opening graph file." << std::endl;
    exit(-1);
  }

  while(std::getline(metis,line))
  {
    if(line[0] == '%')
    {
      continue;
    }

    std::vector<std::string> splitvec;
    boost::split(splitvec,line, boost::is_any_of(" \t"), boost::token_compress_on); //Now tokenize

    //If the first or last element is a space or tab itself, erase it
    if(!splitvec.empty() && !is_number(splitvec[0]))
    {
      splitvec.erase(splitvec.begin());
    }
    if(!splitvec.empty() && !is_number(splitvec[splitvec.size()-1]))
    {
      splitvec.erase(splitvec.end()-1);
    }

    if(firstline)
    {
      g.n = stoi(splitvec[0]);
      g.m = stoi(splitvec[1]);
      if(splitvec.size() > 3)
      {
        std::cerr << "Error: Weighted graphs are not yet supported." << std::endl;
        exit(-2);
      }
      else if((splitvec.size() == 3) && (stoi(splitvec[2]) != 0))
      {
        std::cerr << "Error: Weighted graphs are not yet supported." << std::endl;
        exit(-2);
      }
      firstline = false;
      g.R = new int[g.n+1];
      g.F = new int[2*g.m];
      g.C = new int[2*g.m];
      g.R[0] = 0;
      current_node++;
    }
    else
    {
      //Count the number of edges that this vertex has and add that to the most recent value in R
      g.R[current_node] = splitvec.size()+g.R[current_node-1];
      for(unsigned i=0; i<splitvec.size(); i++)
      {
        //coPapersDBLP uses a space to mark the beginning of each line, so we'll account for that here
        if(!is_number(splitvec[i]))
        {
          //Need to adjust g.R
          g.R[current_node]--;
          continue;
        }
        //Store the neighbors in C
        //METIS graphs are indexed by one, but for our convenience we represent them as if
        //they were zero-indexed
        g.C[current_edge] = stoi(splitvec[i])-1; 
        g.F[current_edge] = current_node-1;
        current_edge++;
      }
      current_node++;
    }
  }

  return g;
}

/*graph parse_snap(char *file)
  {

  }*/

graph parse_edgelist(char *file)
{
  graph g;
  std::set<std::string> vertices;

  //Scan the file
  std::ifstream edgelist(file,std::ifstream::in);
  std::string line;

  if(!edgelist.good())
  {
    std::cerr << "Error opening graph file." << std::endl;
    exit(-1);
  }

  std::vector<std::string> from;
  std::vector<std::string> to;
  while(std::getline(edgelist,line))
  {
    if((line[0] == '%') || (line[0] == '#')) //Allow comments
    {
      continue;
    }

    std::vector<std::string> splitvec;
    boost::split(splitvec,line,boost::is_any_of(" \t"),boost::token_compress_on);

    if(splitvec.size() != 2)
    {
      std::cerr << "Warning: Found a row that does not represent an edge or comment." << std::endl;
      std::cerr << "Row in question: " << std::endl;  
      for(unsigned i=0; i<splitvec.size(); i++)
      {
        std::cout << splitvec[i] << std::endl;
      }
      exit(-1);
    }

    for(unsigned i=0; i<splitvec.size(); i++)
    {
      vertices.insert(splitvec[i]);
    }

    from.push_back(splitvec[0]);
    to.push_back(splitvec[1]);
  }

  edgelist.close();

  g.n = vertices.size();
  g.m = from.size();

  unsigned id = 0;
  for(std::set<std::string>::iterator i = vertices.begin(), e = vertices.end(); i!=e; ++i)
  {
    g.IDs.insert(boost::bimap<unsigned,std::string>::value_type(id++,*i));
  }

  g.R = new int[g.n+1];
  g.F = new int[2*g.m];
  g.C = new int[2*g.m];

  for(int i=0; i<g.m; i++)
  {
    boost::bimap<unsigned,std::string>::right_map::iterator itf = g.IDs.right.find(from[i]);
    boost::bimap<unsigned,std::string>::right_map::iterator itc = g.IDs.right.find(to[i]);

    if((itf == g.IDs.right.end()) || (itc == g.IDs.right.end()))
    {
      std::cerr << "Error parsing graph file." << std::endl;
      exit(-1);
    }
    else
    {
      if(itf->second == itc->second)
      {
        std::cerr << "Error: self edge! " << itf->second << " -> " << itc->second << std::endl;
        std::cerr << "Aborting. Graphs with self-edges aren't supported." << std::endl;
        exit(-1);
      }
      g.F[2*i] = itf->second;
      g.C[2*i] = itc->second;
      //Treat undirected edges as two directed edges
      g.F[(2*i)+1] = itc->second;
      g.C[(2*i)+1] = itf->second;
    }
  }

  //Sort edges by F
  std::vector< std::pair<int,int> >edges;
  for(int i=0; i<2*g.m; i++)
  {
    edges.push_back(std::make_pair(g.F[i],g.C[i]));
  }
  std::sort(edges.begin(),edges.end()); //By default, pair sorts with precedence to it's first member, which is precisely what we want.
  g.R[0] = 0;
  int last_node = 0;
  for(int i=0; i<2*g.m; i++)
  {
    g.F[i] = edges[i].first;
    g.C[i] = edges[i].second;
    while(edges[i].first > last_node)
    {
      g.R[++last_node] = i;
    }
  }
  g.R[g.n] = 2*g.m;
  edges.clear();

  return g;
}

void graph::print_R()
{
  if(R == NULL)
  {
    std::cerr << "Error: Attempt to print CSR of a graph that has not been parsed." << std::endl;
  }

  std::cout << "R = [";
  for(int i=0; i<(n+1); i++)
  {
    if(i == n)
    {
      std::cout << R[i] << "]" << std::endl;
    }
    else
    {
      std::cout << R[i] << ",";
    }
  }
}

void graph::print_number_of_isolated_vertices()
{
  if(R == NULL)
  {
    std::cerr << "Error: Attempt to print CSR of a graph that has not been parsed." << std::endl;
  }

  int isolated = 0;
  for(int i=0; i<n; i++)
  {
    int degree = R[i+1]-R[i];
    if(degree == 0)
    {
      isolated++;
    }
  }

  std::cout << "Number of isolated vertices: " << isolated << std::endl;
}

void graph::print_CSR()
{
  if((R == NULL) || (C == NULL) || (F == NULL))
  {
    std::cerr << "Error: Attempt to print CSR of a graph that has not been parsed." << std::endl;
    exit(-1);
  }

  std::cout << "R = [";
  for(int i=0; i<(n+1); i++)
  {
    if(i == n)
    {
      std::cout << R[i] << "]" << std::endl;
    }
    else
    {
      std::cout << R[i] << ",";
    }
  }

  std::cout << "C = [";
  for(int i=0; i<(2*m); i++)
  {
    if(i == ((2*m)-1))
    {
      std::cout << C[i] << "]" << std::endl;
    }
    else
    {
      std::cout << C[i] << ",";
    }
  }  

  std::cout << "F = [";
  for(int i=0; i<(2*m); i++)
  {
    if(i == ((2*m)-1))
    {
      std::cout << F[i] << "]" << std::endl;
    }
    else
    {
      std::cout << F[i] << ",";
    }
  }  
}

void graph::print_high_degree_vertices()
{
  if(R == NULL)
  {
    std::cerr << "Error: Attempt to search adjacency list of graph that has not been parsed." << std::endl;
    exit(-1);
  }

  int max_degree = 0;
  for(int i=0; i<n; i++)
  {
    int degree = R[i+1]-R[i];
    if(degree > max_degree)
    {
      max_degree = degree;
      std::cout << "Max degree: " << degree << std::endl;
    }
  }
}

void graph::print_adjacency_list()
{
  if(R == NULL)
  {
    std::cerr << "Error: Attempt to print adjacency list of graph that has not been parsed." << std::endl;
    exit(-1);
  }

  std::cout << "Edge lists for each vertex: " << std::endl;

  for(int i=0; i<n; i++)
  {
    int begin = R[i];
    int end = R[i+1];
    boost::bimap<unsigned,std::string>::left_map::iterator itr = IDs.left.find(i);
    for(int j=begin; j<end; j++)
    {
      boost::bimap<unsigned,std::string>::left_map::iterator itc = IDs.left.find(C[j]);
      if(j==begin)
      {
        std::cout << itr->second << " | " << itc->second;
      }
      else
      {
        std::cout << ", " << itc->second;
      }
    }
    if(begin == end) //Single, unconnected node
    {
      std::cout << itr->second << " | ";
    }
    std::cout << std::endl;
  }
}

void graph::print_numerical_edge_file(char *outfile)
{
  std::ofstream ofs(outfile, std::ios::out);
  if(!ofs.good())
  {
    std::cerr << "Error opening output file." << std::endl;
    exit(-1);
  }  
  for(int i=0; i<2*m; i++)
  {
    if(F[i] < C[i])
    {
      ofs << F[i] << " " << C[i] << std::endl;
    }
  }
}

void graph::print_BC_scores(const std::vector<float> bc, char *outfile)
{
  std::ofstream ofs;
  if(outfile != NULL)
  {
    ofs.open(outfile, std::ios::out);
  }
  std::ostream &os = (outfile ? ofs : std::cout);
  for(int i=0; i<n; i++)
  {
    boost::bimap<unsigned,std::string>::left_map::iterator it = IDs.left.find(i);
    if(it != IDs.left.end())
    {
      os << it->second << " " << bc[i] << std::endl;
    }
    else
    {
      //Just print the numeric id
      os << i << " " << bc[i] << std::endl;
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/8: parse.h
// RELATIVE PATH: hbc-cuda/parse.h
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <iostream>
#include <fstream>
#include <map>
#include <string>
#include <set>
#include <vector>
#include <cstdlib>
#include <boost/algorithm/string.hpp>
#include <boost/bimap.hpp>

class graph 
{
  public:  
    graph() : R(NULL), C(NULL), F(NULL), n(-1), m(-1) {}

    void print_adjacency_list();
    void print_BC_scores(const std::vector<float> bc, char *outfile);
    void print_CSR();
    void print_R();
    void print_high_degree_vertices();
    void print_numerical_edge_file(char *outfile);
    void print_number_of_isolated_vertices();

    int *R;
    int *C;
    int *F;
    int n; //Number of vertices
    int m; //Number of edges
    boost::bimap<unsigned,std::string> IDs; 
    //Associate vertices with other data. In general the unsigned could be replaced with a struct of attributes. 
};

graph parse(char *file);
graph parse_metis(char *file);
graph parse_edgelist(char *file);



////////////////////////////////////////////////////////////////////////////////
// FILE 5/8: sequential.cpp
// RELATIVE PATH: hbc-cuda/sequential.cpp
////////////////////////////////////////////////////////////////////////////////

#include "sequential.h"

std::vector<float> bc_cpu(graph g, const std::set<int> &source_vertices)
{
	std::vector<float> bc(g.n,0);
	int end = source_vertices.empty() ? g.n : source_vertices.size();
	std::set<int>::iterator it = source_vertices.begin();

	for(int k=0; k<end; k++)
	{
		int i = source_vertices.empty() ? k : *it++;
		std::queue<int> Q;
		std::stack<int> S;
		std::vector<int> d(g.n,INT_MAX);
		d[i] = 0;
		std::vector<unsigned long long> sigma(g.n,0);
		sigma[i] = 1;
		std::vector<float> delta(g.n,0);
		Q.push(i);

		while(!Q.empty())
		{
			int v = Q.front();
			Q.pop();
			S.push(v);
			for(int j=g.R[v]; j<g.R[v+1]; j++)
			{
				int w = g.C[j];
				if(d[w] == INT_MAX)
				{
					Q.push(w);
					d[w] = d[v]+1;
				}
				if(d[w] == (d[v]+1))
				{
					sigma[w] += sigma[v];
				}
			}
		}

		while(!S.empty())
		{
			int w = S.top();
			S.pop();
			for(int j=g.R[w]; j<g.R[w+1]; j++)
			{
				int v = g.C[j];
				if(d[v] == (d[w] - 1))
				{
					delta[v] += (sigma[v]/(float)sigma[w])*(1+delta[w]);
				}
			}	
			
			if(w != i)
			{
				bc[w] += delta[w];
			}
		}
	}

	for(int i=0; i<g.n; i++)
	{
		bc[i] /= 2.0f; //Undirected edges are modeled as two directed edges, but the scores shouldn't be double counted.
	}

	return bc;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/8: sequential.h
// RELATIVE PATH: hbc-cuda/sequential.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SEQUENTIAL
#define SEQUENTIAL

#include <vector>
#include <set>
#include <queue>
#include <stack>
#include "parse.h"

std::vector<float> bc_cpu(graph g, const std::set<int> &source_vertices);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/8: util.cpp
// RELATIVE PATH: hbc-cuda/util.cpp
////////////////////////////////////////////////////////////////////////////////

#include "util.h"

program_options parse_arguments(int argc, char *argv[])
{
  program_options op;
  int c;

  static struct option long_options[] =
  {
    {"device",required_argument,0,'d'},
    {"help",no_argument,0,'h'},
    {"infile",required_argument,0,'i'},
    {"approx",required_argument,0,'k'},
    {"printscores",optional_argument,0,'p'},
    {"verify",no_argument,0,'v'},
    {0,0,0,0} //Terminate with null
  };

  int option_index = 0;

  while((c = getopt_long(argc,argv,"hi:k:p::v",long_options,&option_index)) != -1)
  {
    switch(c)
    {
      case 'h':
        std::cout << "Usage: " << argv[0] << " -i <input graph file> [-v verify GPU calculation] [-p <output file> print BC scores]" << std::endl;  
        exit(0);

      case 'i':
        op.infile = optarg;
        break;

      case 'k':
        op.approx = true;
        op.k = atoi(optarg);
        break;

      case 'p':
        op.printBCscores = true;
        op.scorefile = optarg;
        break;

      case 'v':
        op.verify = true;
        break;

      case '?': //Invalid argument: getopt will print the error msg itself

        exit(-1);

      default: //Fatal error
        std::cerr << "Fatal error parsing command line arguments. Terminating." << std::endl;
        exit(-1);
    }
  }

  if(op.infile == NULL)
  {
    std::cerr << "Command line error: Input graph file is required. Use the -i switch." << std::endl;
  }

  return op;
}

void verify(graph g, const std::vector<float> bc_cpu, const std::vector<float> bc_gpu)
{
  double error = 0;
  double max_error = 0;
  for(int i=0; i<g.n; i++)
  {
    double current_error = fabs(bc_cpu[i] - bc_gpu[i]);
    error += current_error*current_error;
    if(current_error > max_error)
    {
      max_error = current_error;
    }
  }
  error = error/(float)g.n;
  error = sqrt(error);
  std::cout << "RMS Error: " << error << std::endl;
  std::cout << "Maximum error: " << max_error << std::endl;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/8: util.h
// RELATIVE PATH: hbc-cuda/util.h
////////////////////////////////////////////////////////////////////////////////

#ifndef BC_UTIL
#define BC_UTIL

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <getopt.h>
#include "parse.h"

//Command line parsing
class program_options
{
  public:
    program_options() : infile(NULL), verify(false), printBCscores(false), 
                        scorefile(NULL), device(-1), approx(false), k(256) {}

    char *infile;
    bool verify;
    bool printBCscores;
    char *scorefile;
    int device;
    bool approx;
    int k;
};

program_options parse_arguments(int argc, char *argv[]);

void query_device(int &max_threads_per_block, int &number_of_SMs, program_options op);

// compare cpu and gpu results
void verify(graph g, const std::vector<float> bc_cpu, const std::vector<float> bc_gpu);

// run bc on a GPU device
std::vector<float> bc_gpu(
  graph g,
  int max_threads_per_block,
  int number_of_SMs,
  program_options op,
  const std::set<int> &source_vertices);

#endif



