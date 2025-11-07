================================================================================
PROGRAM: mf-sgd-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: main.cpp
// RELATIVE PATH: src/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include "sgd.h"

using namespace std;

bool is_numerical(char *str)
{
  int c = 0;
  while(*str != '\0')
  {
    if(isdigit(*str))
      c++;
    str++;
  }
  return c > 0;
}

Argument parse_argument(int argc, char **argv)
{
  vector<string> args;
  for(int i = 0; i < argc; i++)
    args.push_back(string(argv[i]));

  if(argc == 1)
    throw invalid_argument("error");

  Argument arg;
  int i;
  for(i = 1;i < argc; i++)
  {
    if(args[i].compare("-g") == 0)
    {
      if((i + 1) >= argc)
        throw invalid_argument("need to specify the id of GPUs\
            after -g");
      i++;
      if(!is_numerical(argv[i]))
        throw invalid_argument("-g should be followed by a number");
      arg.param.gpu = atoi(argv[i]);

    }
    else if(args[i].compare("-l") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify lambda after -l");
      i++;

      char *pch = strtok(argv[i], ",");
      if(!is_numerical(pch))
        throw invalid_argument("regularization coefficient should be a number");
      arg.param.lambda_p = (SGDRate)strtod(pch, NULL);
      arg.param.lambda_q = (SGDRate)strtod(pch, NULL);
      pch = strtok(NULL, ",");
      if(pch != NULL)
      {
        if(!is_numerical(pch))
          throw invalid_argument("regularization coefficient should be a number");
        arg.param.lambda_q = (SGDRate)strtod(pch, NULL);
      }
    }
    else if(args[i].compare("-k") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify number of factors after -k");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-k should be followed by a number");
      arg.param.k = atoi(argv[i]);
    }
    else if(args[i].compare("-t") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify number of iterations after -t");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-i should be followed by a number");
      arg.param.num_iters = atoi(argv[i]);
    }
    else if(args[i].compare("-r") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify eta after -r");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-r should be followed by a number");
      arg.param.lrate = (SGDRate)atof(argv[i]);
    }
    else if(args[i].compare("-a") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify eta after -a");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-a should be followed by a number");
      arg.param.alpha = (SGDRate)atof(argv[i]);
    }
    else if(args[i].compare("-b") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify eta after -b");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-b should be followed by a number");
      arg.param.beta = (SGDRate)atof(argv[i]);
    }
    else if(args[i].compare("-s") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify number of parallel workers\
            after -s(multiples of 4)");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-s should be followed by a number which is multiple of 4");
      arg.param.num_workers = ((atoi(argv[i]) + 3)/4)*4;
    }
    else if(args[i].compare("-u") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify number of u grid after -u");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-u should be followed by a number");
      arg.param.u_grid = atoi(argv[i]);
    }
    else if(args[i].compare("-v") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify number of v grid after -v");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-v should be followed by a number");
      arg.param.v_grid = atoi(argv[i]);
    }
    else if(args[i].compare("-x") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify number of x grid\
            after -x");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-x should be followed by a number");
      arg.param.x_grid = atoi(argv[i]);
    }
    else if(args[i].compare("-y") == 0)
    {
      if((i+1) >= argc)
        throw invalid_argument("need to specify number of y grid after -y");
      i++;

      if(!is_numerical(argv[i]))
        throw invalid_argument("-y should be followed by a number");
      arg.param.y_grid = atoi(argv[i]);
    }
    else if(args[i].compare("-p") == 0)
    {
      if(i == argc-1)
        throw invalid_argument("need to specify path after -p");
      i++;

      arg.va_path = string(args[i]);
    }
    else break;
  }

  if(i >= argc)
    throw invalid_argument("training data not specified");

  arg.tr_path = string(args[i++]);

  if(i < argc)
  {
    arg.model_path = string(args[i]);
  }
  else if(i == argc)
  {
    const char *ptr = strrchr(&*arg.tr_path.begin(), '/');
    if(!ptr)
      ptr = arg.tr_path.c_str();
    else
      ++ptr;
    arg.model_path = string(ptr) + ".model";
  }
  else
  {
    throw invalid_argument("invalid argument");
  }

  if(arg.param.u_grid*arg.param.v_grid == 1)
  {
    arg.param.x_grid = 1;
    arg.param.y_grid = 1;
  }
  arg.param.ux = arg.param.u_grid*arg.param.x_grid;
  arg.param.vy = arg.param.v_grid*arg.param.y_grid;

  return arg;
}

//save the p & q model into file.
int save_model(mf_model const *model, char const *path)
{
  printf("save_model ...\n");

  char command[1024];
  sprintf(command, "rm -f %s", path);
  int sys_ret = system(command);

  FILE* fptr = fopen(path, "w");
  if(fptr == NULL)
  {
    printf("save model failed\n");
    return 1;
  }

  int f = 0;
  fwrite(&f, sizeof(int), 1, fptr);
  fwrite(&(model->m), sizeof(int), 1, fptr);
  fwrite(&(model->n), sizeof(int), 1, fptr);
  fwrite(&(model->k), sizeof(int), 1, fptr);
  fwrite(&(model->b), sizeof(float), 1, fptr);

  auto write = [&] (float *ptr, int size)
  {
    for(SGDIndex i = 0; i < size; i++)
    {
      SGDRate *ptr1 = ptr + (long long)i*model->k;
      size_t write_size = fwrite(ptr1, sizeof(float), model->k, fptr);
    }
  };
  printf("saving feature p(%d)...\n", model->m);
  write(model->floatp, model->m);
  printf("saving feature q(%d)...\n", model->n);
  write(model->floatq, model->n);

  fclose(fptr);
  return 0;
}

int main(int argc, char**argv)
{

  Argument arg;
  try
  {  
    arg = parse_argument(argc,argv);
    arg.print_arg();

    fflush(stdout);
  }
  catch(invalid_argument &e)
  {
    cout << e.what() << endl;
    return 1;
  }

  int deviceCount = 0;
  cudaError_t error_id = cudaGetDeviceCount(&deviceCount);
  cudaSetDevice(arg.param.gpu%deviceCount);

  mf_problem tr,va;

  tr = read_problem(arg.tr_path);
  tr.u_grid = arg.param.u_grid;
  tr.v_grid = arg.param.v_grid;
  tr.x_grid = arg.param.x_grid;
  tr.y_grid = arg.param.y_grid;
  tr.ux = arg.param.ux;
  tr.vy = arg.param.vy;

  mf_model* model = sgd_train(&tr, &va, arg.param);

  save_model(model, arg.model_path.c_str());

  cudaFreeHost(model->floatp);
  cudaFreeHost(model->floatq);
  cudaFreeHost(model->halfp);
  cudaFreeHost(model->halfq);
  cudaFreeHost(tr.R);

  printf("\ntraining application finished...\n\n\n");

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: sgd.cu
// RELATIVE PATH: src/sgd.cu
////////////////////////////////////////////////////////////////////////////////

#include <unistd.h>  // access, F_OK
#include "sgd.h"

using namespace std;

SGDIndex* gen_random_map(SGDIndex size)
{
  srand(123);
  vector<SGDIndex> map(size, 0);
  for(SGDIndex i = 0; i < size; i++) map[i] = i;

  random_device rd;
  mt19937 g(rd());
  shuffle(map.begin(), map.end(), g);

  int*map_ptr = new int[size];
  for(int i = 0;i < size;i++)map_ptr[i] = map[i];

  return map_ptr;
}

SGDIndex* gen_inv_map(SGDIndex*map,int size)
{
  int*inv_map = new int[size];
  for(int i = 0;i < size;i++)inv_map[map[i]] = i;
  return inv_map;
}

struct sort_node_by_p
{
  bool operator() (mf_node const &lhs, mf_node const& rhs)
  {
    return tie(lhs.u, lhs.v) < tie(rhs.u, rhs.v);
  }
};

struct sort_node_by_q
{
  bool operator() (mf_node const &lhs, mf_node const &rhs)
  {
    return tie(lhs.v, lhs.u) < tie(rhs.v, rhs.u);
  }
};

void collect_data(mf_problem *prob, SGDRate& ave, SGDRate& std_dev)
{
  double ex = 0;
  double ex2 = 0;

  for(long long i = 0; i < prob->nnz; i++)
  {
    SGDRate r = prob->R[i].rate;
    ex += (double)r;
    ex2 += (double)r*r;
  }
  ex  = ex/(double)prob->nnz;
  ex2 = ex2/(double)prob->nnz;

  ave = (SGDRate)ex;
  std_dev = (SGDRate)sqrt(ex2-ex*ex);
}

void scale_problem(mf_problem*prob, float scale, long long u_seg, long long v_seg)
{
  if(prob->ux*prob->vy == 1)
  {
    for(long long i = 0;i < prob->nnz; i++)
    {   
      prob->R[i].rate = prob->R[i].rate*scale;
    }
  }
  else
  {
    for(long long i = 0;i < prob->nnz; i++)
    {   
      prob->R[i].rate = prob->R[i].rate*scale;

      long long tmp_u = prob->R[i].u;
      while(tmp_u >= u_seg)tmp_u = tmp_u - u_seg;
      prob->R[i].u = tmp_u;

      long long tmp_v = prob->R[i].v;
      while(tmp_v >= v_seg)tmp_v = tmp_v - v_seg;
      prob->R[i].v = tmp_v;
    }
  }
}

void shuffle_problem(mf_problem*prob, SGDIndex*p_map, SGDIndex*q_map)
{
  for(long long i = 0; i < prob->nnz; i++)
  {
    mf_node &N = prob->R[i];
    N.u = p_map[N.u];
    N.v = q_map[N.v];
  }
}

struct pthread_arg
{
  int thread_id; 
  string path;
  mf_node *R;
  long long offset;
  long long size;
  int max_m;
  int max_n;
};

void *read_problem_thread(void *argument)
{
  pthread_arg *arg = (pthread_arg*)argument;

  FILE*fptr = fopen(arg->path.c_str(), "rb");
  if(fptr == NULL)
  {
    printf("file %s open failed\n", arg->path.c_str());
    exit(0);
  }

  int max_m = -1;
  int max_n = -1;

  for(long long idx = 0;idx < arg->size;idx ++)
  {
    int flag = 0;
    int u,v;
    float r;

    flag += fread(&u, sizeof(int), 1, fptr); 
    flag += fread(&v, sizeof(int), 1, fptr); 
    flag += fread(&r, sizeof(float), 1, fptr); 

    if(flag != 3)break;

    if(u + 1 > max_m)max_m = u + 1;
    if(v + 1 > max_n)max_n = v + 1;

    arg->R[idx + arg->offset].u = u;
    arg->R[idx + arg->offset].v = v;
    arg->R[idx + arg->offset].rate = r;

  }
  fclose(fptr);

  arg->max_m = max_m;
  arg->max_n = max_n;
  return NULL;
}

mf_problem read_problem(string path)
{
  printf("read problem called\n");
  struct timespec begin, end;
  double elapsed;
  clock_gettime(CLOCK_MONOTONIC, &begin);

  mf_problem prob;
  prob.m = 1;
  prob.n = 1;
  prob.nnz = 0;
  prob.R = NULL;

  int num_files = 0;
  vector<string> file_names;
  for(int i = 0; i < 80; i++)
  {
    stringstream tmp_name_stream;
    tmp_name_stream << path << i;
    string tmp_name = tmp_name_stream.str();

    if(access(tmp_name.c_str(), F_OK) != -1)file_names.push_back(tmp_name);
  }
  num_files = file_names.size();

  if(num_files <= 0)
  {
    if(path.empty())
    {
      printf("file %s open failed\n", path.c_str());
      exit(0);
      return prob;
    }

    FILE*fptr = fopen(path.c_str(), "rb");
    if(fptr == NULL)
    {
      printf("file %s open failed\n", path.c_str());
      exit(0);
      return prob;
    }
    fseek(fptr, 0L, SEEK_END);
    prob.nnz = ftell(fptr)/12;
    printf("prob.nnz = %lld\n", prob.nnz);

    mf_node *R;
    cudaMallocHost((void**)&R,sizeof(mf_node)*prob.nnz); 

    rewind(fptr);

    long long idx = 0;
    while(true)
    {
      int flag = 0;
      int u,v;
      float r;

      flag += fread(&u, sizeof(int), 1, fptr); 
      flag += fread(&v, sizeof(int), 1, fptr); 
      flag += fread(&r, sizeof(float), 1, fptr); 
      if(flag != 3)break;

      if(u + 1 > prob.m)prob.m = u + 1;
      if(v + 1 > prob.n)prob.n = v + 1;

      R[idx].u = u;
      R[idx].v = v;
      R[idx].rate = r;
      idx ++;
      //if(idx > 0 && idx%100000000 == 0)printf("progress: %%%.3f\n",100.0*idx/prob.nnz);
    }
    prob.R = R;

    fclose(fptr);

    printf("m:%d, n:%d, nnz:%lld\n",prob.m, prob.n, prob.nnz);
  }
  else
  {
    //data
    long long size_list[128];
    long long offset_list[128];
    pthread_t threads[128];
    pthread_arg pthread_arg_list[128];

    //get nnz & size_list
    FILE*fptrs[80];
    prob.nnz = 0;
    for(int i = 0;i < num_files;i++)
    {
      fptrs[i] = fopen(file_names[i].c_str(), "rb");
      fseek(fptrs[i], 0L, SEEK_END);
      size_list[i] = ftell(fptrs[i])/12;
      prob.nnz +=  size_list[i];
      fclose(fptrs[i]);
    }

    //get offset_list
    for(int i = 1;i < num_files;i++)
    {
      offset_list[i] = offset_list[i-1] + size_list[i-1];
    }

    //malloc
    mf_node *R;
    cudaMallocHost((void**)&R,sizeof(mf_node)*prob.nnz); 
    prob.R = R;

    //launch
    for(int i = 0;i < num_files; i++)
    {
      pthread_arg_list[i].thread_id = i;
      pthread_arg_list[i].path = file_names[i];
      pthread_arg_list[i].R = prob.R;
      pthread_arg_list[i].offset = offset_list[i];
      pthread_arg_list[i].size = size_list[i];
      pthread_create(&(threads[i]), NULL, read_problem_thread, (void*)(&(pthread_arg_list[i])));
    }

    for(int i = 0;i < num_files;i++)
    {
      pthread_join(threads[i], NULL);
    }
    prob.m = -1;
    prob.n = -1;
    for(int i = 0;i < num_files;i++)
    {
      if(pthread_arg_list[i].max_m >= prob.m) prob.m = pthread_arg_list[i].max_m;
      if(pthread_arg_list[i].max_n >= prob.n) prob.n = pthread_arg_list[i].max_n;
    }
    printf("m:%d, n:%d, nnz:%lld\n",prob.m, prob.n, prob.nnz);
  }

  clock_gettime(CLOCK_MONOTONIC, &end);
  elapsed = end.tv_sec - begin.tv_sec;
  elapsed += (end.tv_nsec - begin.tv_nsec) / 1000000000.0;
  printf("time elapsed:%.8fs\n\n\n",elapsed);

  return prob;
}

void grid_problem(mf_problem* prob)
{
  printf("grid problem ...\n");

  struct timespec begin, end;
  double elapsed;
  clock_gettime(CLOCK_MONOTONIC, &begin);

  //grid the problem into several grids
  long long u_seg, v_seg;
  if(prob->ux == 1)u_seg = prob->m;
  else u_seg = (long long)ceil((double)prob->m/prob->ux);
  if(prob->vy == 1)v_seg = prob->n;
  else v_seg = (long long)ceil((double)prob->n/prob->vy);

  prob->u_seg = u_seg;
  prob->v_seg = v_seg;

  auto get_grid_id = [=](int u, int v)
  {
    return ((u/u_seg)*prob->vy + v/v_seg);
  };

  //count the size of each grid
  prob->gridSize = new long long[prob->ux*prob->vy]();

  long long *gridSize = prob->gridSize;
  for(long long i = 0;i < prob->nnz;i++)
  {
    int tmp_u = prob->R[i].u;
    int tmp_v = prob->R[i].v;
    gridSize[get_grid_id(tmp_u, tmp_v)] ++;
  }

  long long max_grid_size = 0;
  for(int i = 0;i < prob->ux*prob->vy; i++)
  {
    //printf("gridSize[%d]:%lld\n",i,prob->gridSize[i]);
    if(max_grid_size < prob->gridSize[i])max_grid_size = prob->gridSize[i];
  }
  prob->maxGridSize = max_grid_size;

  //generate the pointer to each grid.
  mf_node**R2D = new mf_node*[prob->ux*prob->vy + 1];
  mf_node* R = prob->R;
  R2D[0] = R;
  for(int grid = 0;grid < prob->ux*prob->vy; grid++)R2D[grid + 1] = R2D[grid] + gridSize[grid];

  prob->R2D = R2D;

  //swap
  mf_node**pivots = new mf_node*[prob->ux*prob->vy];
  for(int i = 0;i < prob->ux*prob->vy; i++)pivots[i] = R2D[i];

  for(int grid = 0; grid < prob->ux*prob->vy; grid++)
  {
    for(mf_node*pivot = pivots[grid]; pivot != R2D[grid + 1];)
    {
      int corre_grid = get_grid_id(pivot->u, pivot->v);
      if(corre_grid == grid)
      {  
        pivot ++;
        continue;
      }
      mf_node *next = pivots[corre_grid];
      swap(*pivot, *next);
      pivots[corre_grid] ++;
    }
  }

  clock_gettime(CLOCK_MONOTONIC, &end);
  elapsed = end.tv_sec - begin.tv_sec;
  elapsed += (end.tv_nsec - begin.tv_nsec) / 1000000000.0;
  printf("time elapsed:%.8fs\n\n\n",elapsed);
}

__device__
float LCG_random(unsigned int * seed) {
  const unsigned int m = 2147483648;
  const unsigned int a = 26757677;
  const unsigned int c = 1;
  *seed = (a * (*seed) + c) % m;
  return (float) (*seed) / (float) m;
}

__device__
void LCG_random_init(unsigned int * seed) {
  const unsigned int m = 2147483648;
  const unsigned int a = 26757677;
  const unsigned int c = 1;
  *seed = (a * (*seed) + c) % m;
}

__global__ void init_rand_state(unsigned int seed, unsigned int *state)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  state[i] = seed ^ i;
  LCG_random_init(state+i);
}

__global__ void random_init(
    unsigned int *__restrict__ state,
    int state_size,
    half *__restrict__ array,
    long long array_size,
    long long k, 
    float scale)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int state_id = tid % state_size;
  for(int i = 0;i < array_size;i += gridDim.x*blockDim.x)
  {
    int idx = i + tid;
    if(idx >= array_size) break;
    array[idx] = __float2half(LCG_random(state+state_id)*scale);
  }
}

void init_feature(short *feature_vec, int grid, long long seg, int k)
{
  float scale = (float)sqrt(1.0/k);

  half *gpu_vec;
  cudaMalloc((void**)&gpu_vec, seg*k*sizeof(half));

  int state_size = (seg/256 + 1)*256;
  printf("state_size (a multiple of 256):%d\n", state_size);
  unsigned int* d_state;
  cudaMalloc((void**)&d_state, sizeof(unsigned int)*state_size);

  init_rand_state<<<state_size/256, 256>>>(5551212, d_state);

  const int blockSize = 256;
  const int blockNum = (seg*k + 255)/256;
  printf("\tnumber of thread blocks:%d\n", blockNum);
  printf("\tarraysize:%lld\n", seg*k);

  for(int i = 0;i < grid; i++)
  {
    printf("grid:%d\n",i);
    random_init<<<blockNum, blockSize>>>(d_state, state_size, gpu_vec, seg*k, k, scale);
    cudaMemcpy(feature_vec + i*seg*k,gpu_vec,sizeof(half)*seg*k, cudaMemcpyDeviceToHost);
  }

  cudaFree(d_state);
  cudaFree(gpu_vec);
}

mf_model* init_model(mf_problem*prob, int k, float ave)
{
  printf("init model ...\n");
  struct timespec begin, end;
  double elapsed;
  clock_gettime(CLOCK_MONOTONIC, &begin);

  mf_model *model = new mf_model;
  model->fun = 0;
  model->m = prob->m;
  model->n = prob->n;

  model->u_grid = prob->u_grid;
  model->v_grid = prob->v_grid;

  model->x_grid = prob->x_grid;
  model->y_grid = prob->y_grid;

  model->ux = prob->ux;
  model->vy = prob->vy;

  model->u_seg = prob->u_seg;
  model->v_seg = prob->v_seg;
  model->k = k;
  model->b = ave;

  //allocate memory
  cudaMallocHost((void**)&model->floatp, sizeof(float)*model->ux*model->u_seg*k);
  cudaMallocHost((void**)&model->floatq, sizeof(float)*model->vy*model->v_seg*k);

  cudaMallocHost((void**)&model->halfp, sizeof(short)*model->ux*model->u_seg*k);
  cudaMallocHost((void**)&model->halfq, sizeof(short)*model->vy*model->v_seg*k);

  gpuErr(cudaPeekAtLastError());

  //random init
  init_feature(model->halfp, model->ux, model->u_seg, k);
  init_feature(model->halfq, model->vy, model->v_seg, k);

  clock_gettime(CLOCK_MONOTONIC, &end);
  elapsed = end.tv_sec - begin.tv_sec;
  elapsed += (end.tv_nsec - begin.tv_nsec) / 1000000000.0;
  printf("time elapsed:%.8fs\n\n\n",elapsed);

  return model;
}

#include "sgd_k128_kernel_hogwild_warp32.h"

__global__ void init_rand_state(unsigned int seed, unsigned int *state, int size)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  state[i] = seed ^ i;
  if(i < size) LCG_random_init(state+i);
}


__global__ void transform_half(
  const half *__restrict__ gpu_half_feature,
  float *__restrict__ gpu_float_feature,
  long long vec_size)
{
  int tid = blockIdx.x*blockDim.x + threadIdx.x;
  int number_threads = gridDim.x*blockDim.x;

  for(long long i = tid;i < vec_size;i += number_threads)
  {
    gpu_float_feature[i] = __half2float(gpu_half_feature[i]); 
  }
}

void transform_feature_vector(short *half_feature, float *float_feature,
                              int m, int grid, long long seg, int k)
{
  half *gpu_half_feature;
  float *gpu_float_feature;

  cudaMalloc((void**)&gpu_half_feature, sizeof(half)*seg*k);
  cudaMalloc((void**)&gpu_float_feature, sizeof(float)*seg*k);
  gpuErr(cudaPeekAtLastError());

  for(int i = 0;i < grid;i++)
  {
    cudaMemcpy(gpu_half_feature, half_feature + i*seg*k, sizeof(half)*seg*k, cudaMemcpyHostToDevice);
    gpuErr(cudaPeekAtLastError());

    int num_blocks = (seg*k+255)/256;
    if(num_blocks > 8*24)num_blocks = 8*24;

    transform_half<<<num_blocks,256>>>(gpu_half_feature, gpu_float_feature, seg*k);

    gpuErr(cudaPeekAtLastError());
    cudaMemcpy(float_feature + i*seg*k, gpu_float_feature, sizeof(float)*seg*k, cudaMemcpyDeviceToHost);
    gpuErr(cudaPeekAtLastError());
  }

  cudaFree(gpu_half_feature);
  cudaFree(gpu_float_feature);
  gpuErr(cudaPeekAtLastError());
}

void sgd_update_k128(Parameter para, mf_model *model, mf_problem *prob, float scale)
{
  printf("sgd_update_k128 ...\n");

  struct timespec begin, end;
  double elapsed;
  clock_gettime(CLOCK_MONOTONIC, &begin);

  //generate the random state for the hogwild scheduling policy.
  unsigned int *rand_state;
  cudaMalloc((void**)&rand_state, sizeof(unsigned int)*para.num_workers);
  gpuErr(cudaPeekAtLastError());

  init_rand_state<<<((para.num_workers+255)/256),256>>>(5551212, rand_state, para.num_workers);
  gpuErr(cudaPeekAtLastError());

  //generate the dynamic learning rate
  float dynamic_rate[1024];
  float alpha = para.alpha;
  float beta  = para.beta;
  float lrate = para.lrate;

  for(int i = 0;i < (para.num_iters + 4);i++)
  {
    double tmp_rate = alpha/(1 + beta*pow(i, 1.5)) + lrate;
    dynamic_rate[i] = tmp_rate;
  }
  float *gpu_dynamic_rate;
  cudaMalloc((void**)&gpu_dynamic_rate, sizeof(float)*1024);
  gpuErr(cudaPeekAtLastError());
  cudaMemcpy(gpu_dynamic_rate, dynamic_rate, sizeof(float)*1024, cudaMemcpyHostToDevice);
  gpuErr(cudaPeekAtLastError());

  //malloc a problem grid on GPU
  if(prob->x_grid*prob->y_grid == 1)
  {
    cudaMalloc((void**)&(prob->gpuR), sizeof(mf_node)*prob->maxGridSize);
    prob->cur_u_id = -1;
    prob->cur_v_id = -1;
  }
  else
  {
    cudaMalloc((void**)&(prob->gpuRptrs[0]), sizeof(mf_node)*prob->maxGridSize);
    cudaMalloc((void**)&(prob->gpuRptrs[1]), sizeof(mf_node)*prob->maxGridSize);
    prob->cur_global_x_id[0] = -1;
    prob->cur_global_x_id[1] = -1;
    prob->cur_global_y_id[0] = -1;
    prob->cur_global_y_id[1] = -1;
  }

  //malloc feature vectors on GPU
  if(prob->x_grid*prob->y_grid == 1)
  {
    cudaMalloc((void**)&model->gpuHalfp, sizeof(half)*model->u_seg*model->k);
    cudaMalloc((void**)&model->gpuHalfq, sizeof(half)*model->v_seg*model->k);
    model->cur_u_id = -1;
    model->cur_v_id = -1;
  }
  else
  {
    cudaMalloc((void**)&model->gpuHalfPptrs[0], sizeof(half)*model->u_seg*model->k);
    cudaMalloc((void**)&model->gpuHalfPptrs[1], sizeof(half)*model->u_seg*model->k);
    cudaMalloc((void**)&model->gpuHalfQptrs[0], sizeof(half)*model->v_seg*model->k);
    cudaMalloc((void**)&model->gpuHalfQptrs[1], sizeof(half)*model->v_seg*model->k);

    model->cur_global_x_id[0] = -1;
    model->cur_global_x_id[1] = -1;
    model->cur_global_y_id[0] = -1;
    model->cur_global_y_id[1] = -1;
  }   

  //set update count
  int update_vector_size = 128;
  int *update_count_per_block = new int[prob->ux*prob->vy]();
  int max_update_count_per_block = -1;
  for(int cur_grid_id = 0;cur_grid_id < prob->ux*prob->vy; cur_grid_id ++)
  {
    update_count_per_block[cur_grid_id] = (ceil)(1.0*prob->gridSize[cur_grid_id]/(para.num_workers*update_vector_size));   
    if(max_update_count_per_block < update_count_per_block[cur_grid_id])
    {
      max_update_count_per_block = update_count_per_block[cur_grid_id];
    }
  }

  // random shuffle
  random_device rd;
  mt19937 g(rd());

  //run the update kernel
  if(prob->u_grid*prob->v_grid == 1)
  {
    cudaMemcpy(prob->gpuR, prob->R2D[0], sizeof(mf_node)*prob->gridSize[0], cudaMemcpyHostToDevice);
    cudaMemcpy(model->gpuHalfp, model->halfp, sizeof(half)*model->u_seg*model->k, cudaMemcpyHostToDevice);
    cudaMemcpy(model->gpuHalfq, model->halfq, sizeof(half)*model->v_seg*model->k, cudaMemcpyHostToDevice);

    sgd_k128_kernel_hogwild_warp32_lrate<<<para.num_workers/4,128>>>(
        prob->gpuR,
        prob->gridSize[0],
        model->gpuHalfp,
        model->gpuHalfq,
        rand_state,
        gpu_dynamic_rate,
        model->u_seg,
        model->v_seg,
        model->k,
        para.num_iters,
        0,
        max_update_count_per_block,
        update_count_per_block[0],
        update_vector_size,
        para.lambda_p,
        para.lambda_q,
        prob->u_grid,
        prob->v_grid,
        0,
        0);
    cudaMemcpy(model->halfp, model->gpuHalfp, sizeof(half)*model->u_seg*model->k, cudaMemcpyDeviceToHost);
    cudaMemcpy(model->halfq, model->gpuHalfq, sizeof(half)*model->v_seg*model->k, cudaMemcpyDeviceToHost);
  }
  else if(prob->x_grid*prob->y_grid == 1)
  {
    //random shuffle
    vector<int> u_id_vec(prob->u_grid, 0);
    vector<int> v_id_vec(prob->v_grid, 0);
    for(int i = 0;i < prob->u_grid;i++) u_id_vec[i] = i;
    for(int i = 0;i < prob->v_grid;i++) v_id_vec[i] = i;

    for(int iter = 0;iter < para.num_iters; iter ++)
    {
      shuffle(u_id_vec.begin(), u_id_vec.end(), g);
      for(int u_ite = 0;u_ite < prob->u_grid; u_ite ++)
      {

        shuffle(v_id_vec.begin(), v_id_vec.end(), g);
        for(int v_ite = 0;v_ite < prob->v_grid; v_ite ++)
        {
          int cur_u_id = u_id_vec[u_ite];
          int cur_v_id = v_id_vec[v_ite];

          int cur_grid_id = cur_u_id*prob->v_grid + cur_v_id;
          //transfer problem grid to gpu.
          if(prob->cur_u_id != cur_u_id || prob->cur_v_id != cur_v_id)
          {
            cudaMemcpy(prob->gpuR, prob->R2D[cur_grid_id], sizeof(mf_node)*prob->gridSize[cur_grid_id], cudaMemcpyHostToDevice);
          }
          gpuErr(cudaPeekAtLastError());
          prob->cur_u_id = cur_u_id;
          prob->cur_v_id = cur_v_id;

          //transfer p grid to gpu
          if(model->cur_u_id == -1)
          {
            short *p_tmp = model->halfp + model->u_seg*model->k*cur_u_id; 
            cudaMemcpy(model->gpuHalfp, p_tmp, sizeof(half)*model->u_seg*model->k, cudaMemcpyHostToDevice);
            gpuErr(cudaPeekAtLastError());
          }
          else if(model->cur_u_id != cur_u_id)
          {
            short *p_tmp = model->halfp + model->u_seg*model->k*model->cur_u_id;
            cudaMemcpy(p_tmp, model->gpuHalfp, sizeof(half)*model->u_seg*model->k, cudaMemcpyDeviceToHost);
            gpuErr(cudaPeekAtLastError());

            p_tmp = model->halfp + model->u_seg*model->k*cur_u_id;
            cudaMemcpy(model->gpuHalfp, p_tmp, sizeof(half)*model->u_seg*model->k, cudaMemcpyHostToDevice);
            gpuErr(cudaPeekAtLastError());
          }
          model->cur_u_id = cur_u_id;
          gpuErr(cudaPeekAtLastError());

          //transfer q grid to gpu
          if(model->cur_v_id == -1)
          {
            short *q_tmp = model->halfq + model->v_seg*model->k*cur_v_id;
            cudaMemcpy(model->gpuHalfq, q_tmp, sizeof(half)*model->v_seg*model->k, cudaMemcpyHostToDevice);
            gpuErr(cudaPeekAtLastError());
          }
          else if(model->cur_v_id != cur_v_id)
          {
            short *q_tmp = model->halfq + model->v_seg*model->k*model->cur_v_id;
            cudaMemcpy(q_tmp, model->gpuHalfq, sizeof(half)*model->v_seg*model->k, cudaMemcpyDeviceToHost);
            gpuErr(cudaPeekAtLastError());

            q_tmp = model->halfq + model->v_seg*model->k*cur_v_id;
            cudaMemcpy(model->gpuHalfq, q_tmp, sizeof(half)*model->v_seg*model->k, cudaMemcpyHostToDevice);
            gpuErr(cudaPeekAtLastError());
          }
          model->cur_v_id = cur_v_id;
          gpuErr(cudaPeekAtLastError());

          //call the kernel
          sgd_k128_kernel_hogwild_warp32_lrate<<<para.num_workers/4,128>>>(
              prob->gpuR,
              prob->gridSize[cur_grid_id],
              model->gpuHalfp,
              model->gpuHalfq,
              rand_state,
              gpu_dynamic_rate,
              model->u_seg,
              model->v_seg,
              model->k,
              1,
              iter,
              max_update_count_per_block,
              update_count_per_block[cur_grid_id],
              update_vector_size,
              para.lambda_p,
              para.lambda_q,
              prob->u_grid,
              prob->v_grid,
              cur_u_id,
              cur_v_id);
          gpuErr(cudaPeekAtLastError());
        }
      }
      cudaDeviceSynchronize();

    }
    cudaDeviceSynchronize();

    //printf("%d,%d\n", model->cur_u_id, model->cur_v_id);

    //transfer p back to CPU
    if(model->cur_u_id >= 0)
    {
      short *p_tmp = model->halfp + model->u_seg*model->k*model->cur_u_id;
      cudaMemcpy(p_tmp, model->gpuHalfp, sizeof(half)*model->u_seg*model->k, cudaMemcpyDeviceToHost);
      gpuErr(cudaPeekAtLastError());
    }
    //transfer q back to CPU
    if(model->cur_v_id >= 0)
    {
      short *q_tmp = model->halfq + model->v_seg*model->k*model->cur_v_id;
      cudaMemcpy(q_tmp, model->gpuHalfq, sizeof(half)*model->v_seg*model->k, cudaMemcpyDeviceToHost);
      gpuErr(cudaPeekAtLastError());
    }
  }
  else
  {
    //scheduling info
    int *global_x_list = new int[prob->x_grid*prob->y_grid];
    int *global_y_list = new int[prob->x_grid*prob->y_grid];
    int *global_id_list = new int[prob->x_grid*prob->y_grid];

    //create stream
    cudaStream_t stream_com, stream_mem_d2h, stream_mem_h2d;
    cudaStreamCreate(&stream_com);
    cudaStreamCreate(&stream_mem_d2h);
    cudaStreamCreate(&stream_mem_h2d);

    //random shuffle
    vector<int> u_id_vec(prob->u_grid, 0);
    vector<int> v_id_vec(prob->v_grid, 0);
    for(int i = 0;i < prob->u_grid;i++)u_id_vec[i] = i;
    for(int i = 0;i < prob->v_grid;i++)v_id_vec[i] = i;

    vector<int> x_id_vec(prob->x_grid, 0);
    vector<int> y_id_vec(prob->y_grid, 0);
    for(int i = 0;i < prob->x_grid;i++)x_id_vec[i] = i;
    for(int i = 0;i < prob->y_grid;i++)y_id_vec[i] = i;

    //fully random
    vector<int> uv_id_vec(prob->u_grid*prob->v_grid, 0);
    for(int i = 0;i < prob->u_grid*prob->v_grid; i++)uv_id_vec[i] = i;
    vector<int> xy_id_vec(prob->x_grid*prob->y_grid, 0);
    for(int i = 0;i < prob->x_grid*prob->y_grid; i++)xy_id_vec[i] = i;

    for(int iter = 0;iter < para.num_iters; iter ++)
    {
      shuffle(uv_id_vec.begin(), uv_id_vec.end(), g);
      shuffle(u_id_vec.begin(), u_id_vec.end(), g);

      for(int u_ite = 0;u_ite < prob->u_grid; u_ite ++)
      {
        shuffle(v_id_vec.begin(), v_id_vec.begin(), g);
        for(int v_ite = 0;v_ite < prob->v_grid; v_ite ++)
        {

          //fully random
          int tmp_uv_id = u_ite*prob->v_grid + v_ite;
          int cur_u_id = uv_id_vec[tmp_uv_id]/prob->v_grid;
          int cur_v_id = uv_id_vec[tmp_uv_id]%prob->v_grid;

          //set information
          shuffle(x_id_vec.begin(), x_id_vec.end(), g);
          shuffle(xy_id_vec.begin(), xy_id_vec.end(), g);

          for(int local_x_ite = 0;local_x_ite < prob->x_grid;local_x_ite ++)
          {
            shuffle(y_id_vec.begin(),y_id_vec.end(), g);
            for(int local_y_ite = 0;local_y_ite < prob->y_grid;local_y_ite ++)
            {

              //fully random
              int tmp_xy_id = local_x_ite*prob->y_grid + local_y_ite;
              int cur_x_id = xy_id_vec[tmp_xy_id]/prob->y_grid;
              int cur_y_id = xy_id_vec[tmp_xy_id]%prob->y_grid;

              int local_id = cur_x_id*prob->y_grid + cur_y_id;

              int global_x = cur_u_id*prob->x_grid + cur_x_id;
              int global_y = cur_v_id*prob->y_grid + cur_y_id;
              int global_id = global_x*prob->vy + global_y;

              global_x_list[local_id] = global_x;
              global_y_list[local_id] = global_y;
              global_id_list[local_id] = global_id;

            }
          }

          //run
          for(int i = -1;i < prob->x_grid*prob->y_grid;i++)
          {
            //compute
            if(i >= 0)
            {

              sgd_k128_kernel_hogwild_warp32_lrate<<<para.num_workers/4,128, 0, stream_com>>>(
                  prob->gpuRptrs[i%2],
                  prob->gridSize[global_id_list[i]],
                  model->gpuHalfPptrs[i%2],
                  model->gpuHalfQptrs[i%2],
                  rand_state,
                  gpu_dynamic_rate,
                  model->u_seg,
                  model->v_seg,
                  model->k,
                  1,
                  iter,
                  max_update_count_per_block,
                  update_count_per_block[global_id_list[i]],
                  update_vector_size,
                  para.lambda_p,
                  para.lambda_q,
                  prob->ux,
                  prob->vy,
                  global_x_list[i],
                  global_y_list[i]);
            }

            //memcpy for the next block
            if(i != (prob->x_grid*prob->y_grid - 1))
            {
              int next_global_x = global_x_list[i+1];
              int next_global_y = global_y_list[i+1];
              int next_global_id = global_id_list[i+1];

              //transfer problem grid to gpu
              if(prob->cur_global_x_id[(i+1)%2] !=  next_global_x || prob->cur_global_y_id[(i+1)%2] != next_global_y)
              {
                cudaMemcpyAsync(prob->gpuRptrs[(i+1)%2], 
                    prob->R2D[next_global_id], 
                    sizeof(mf_node)*prob->gridSize[next_global_id],
                    cudaMemcpyHostToDevice,
                    stream_mem_h2d);
              }

              //transfer feature p
              if(model->cur_global_x_id[(i+1)%2] == -1)
              {
                if(model->cur_global_x_id[(i+2)%2] == next_global_x)
                {
                  model->cur_global_x_id[(i+2)%2] = -1;
                  model->cur_global_x_id[(i+1)%2] = next_global_x;

                  half *tmp_ptr = model->gpuHalfPptrs[(i+1)%2];
                  model->gpuHalfPptrs[(i+1)%2] = model->gpuHalfPptrs[(i+2)%2];
                  model->gpuHalfPptrs[(i+2)%2] = tmp_ptr;
                }
                else
                {
                  short *p_tmp = model->halfp + model->u_seg*model->k*next_global_x;
                  cudaMemcpyAsync(model->gpuHalfPptrs[(i+1)%2],
                      p_tmp,    
                      sizeof(half)*model->u_seg*model->k,
                      cudaMemcpyHostToDevice,
                      stream_mem_h2d);
                  model->cur_global_x_id[(i+1)%2] = next_global_x;
                }
              }
              else if(model->cur_global_x_id[(i+1)%2] != next_global_x)
              {
                if(model->cur_global_x_id[(i+2)%2] == -1)
                {
                  //swap value
                  int tmp = model->cur_global_x_id[(i+1)%2];
                  model->cur_global_x_id[(i+1)%2] = next_global_x;
                  model->cur_global_x_id[(i+2)%2] = tmp;

                  //swap pointer
                  half *p_tmp = model->gpuHalfPptrs[(i+1)%2];
                  model->gpuHalfPptrs[(i+1)%2] = model->gpuHalfPptrs[(i+2)%2];
                  model->gpuHalfPptrs[(i+2)%2] = p_tmp;

                  //transfer
                  short *p_tmp_trans = model->halfp + model->u_seg*model->k*next_global_x;
                  cudaMemcpyAsync(model->gpuHalfPptrs[(i+1)%2],
                      p_tmp_trans,    
                      sizeof(half)*model->u_seg*model->k,
                      cudaMemcpyHostToDevice,
                      stream_mem_h2d);
                  model->cur_global_x_id[(i+1)%2] = next_global_x;
                }
                else if(model->cur_global_x_id[(i+2)%2] == next_global_x)
                {
                  //swap value
                  int tmp = model->cur_global_x_id[(i+1)%2];
                  model->cur_global_x_id[(i+1)%2] = next_global_x;
                  model->cur_global_x_id[(i+2)%2] = tmp;

                  //swap pointer
                  half *p_tmp = model->gpuHalfPptrs[(i+1)%2];
                  model->gpuHalfPptrs[(i+1)%2] = model->gpuHalfPptrs[(i+2)%2];
                  model->gpuHalfPptrs[(i+2)%2] = p_tmp;
                }
                else
                {
                  short *p_tmp = model->halfp + model->u_seg*model->k*model->cur_global_x_id[(i+1)%2];
                  cudaMemcpyAsync(p_tmp,
                      model->gpuHalfPptrs[(i+1)%2],
                      sizeof(half)*model->u_seg*model->k,
                      cudaMemcpyDeviceToHost,
                      stream_mem_d2h);

                  p_tmp = model->halfp + model->u_seg*model->k*next_global_x;
                  cudaMemcpyAsync(model->gpuHalfPptrs[(i+1)%2],
                      p_tmp,
                      sizeof(half)*model->u_seg*model->k,
                      cudaMemcpyHostToDevice,
                      stream_mem_h2d);

                  model->cur_global_x_id[(i+1)%2] = next_global_x;
                }
              }

              //transfer feature q
              if(model->cur_global_y_id[(i+1)%2] == -1)
              {
                if(model->cur_global_y_id[(i+2)%2] == next_global_y)
                {
                  model->cur_global_y_id[(i+2)%2] = -1;
                  model->cur_global_y_id[(i+1)%2] = next_global_y;

                  half *tmp_ptr = model->gpuHalfQptrs[(i+1)%2];
                  model->gpuHalfQptrs[(i+1)%2] = model->gpuHalfQptrs[(i+2)%2];
                  model->gpuHalfQptrs[(i+2)%2] = tmp_ptr;
                }
                else
                {
                  short *q_tmp = model->halfq + model->v_seg*model->k*next_global_y;
                  cudaMemcpyAsync(model->gpuHalfQptrs[(i+1)%2],
                      q_tmp,
                      sizeof(half)*model->v_seg*model->k,
                      cudaMemcpyHostToDevice,
                      stream_mem_h2d);
                  model->cur_global_y_id[(i+1)%2] = next_global_y;
                }
              }
              else if(model->cur_global_y_id[(i+1)%2] != next_global_y)
              {
                if(model->cur_global_y_id[(i+2)%2] == -1)
                {
                  //swap value
                  int tmp = model->cur_global_y_id[(i+1)%2];
                  model->cur_global_y_id[(i+1)%2] = model->cur_global_y_id[(i+2)%2];
                  model->cur_global_y_id[(i+2)%2] = tmp;

                  //swap pointer
                  half *q_tmp = model->gpuHalfQptrs[(i+1)%2];
                  model->gpuHalfQptrs[(i+1)%2] = model->gpuHalfQptrs[(i+2)%2];
                  model->gpuHalfQptrs[(i+2)%2] = q_tmp;

                  short *q_tmp_trans = model->halfq + model->v_seg*model->k*next_global_y;
                  cudaMemcpyAsync(model->gpuHalfQptrs[(i+1)%2],
                      q_tmp_trans,
                      sizeof(half)*model->v_seg*model->k,
                      cudaMemcpyHostToDevice,
                      stream_mem_h2d);
                  model->cur_global_y_id[(i+1)%2] = next_global_y;
                }
                else if(model->cur_global_y_id[(i+2)%2] == next_global_y)
                {
                  //swap value
                  int tmp = model->cur_global_y_id[(i+1)%2];
                  model->cur_global_y_id[(i+1)%2] = model->cur_global_y_id[(i+2)%2];
                  model->cur_global_y_id[(i+2)%2] = tmp;

                  //swap pointer
                  half *q_tmp = model->gpuHalfQptrs[(i+1)%2];
                  model->gpuHalfQptrs[(i+1)%2] = model->gpuHalfQptrs[(i+2)%2];
                  model->gpuHalfQptrs[(i+2)%2] = q_tmp;
                }
                else
                {
                  short *q_tmp = model->halfq + model->v_seg*model->k*model->cur_global_y_id[(i+1)%2];
                  cudaMemcpyAsync(q_tmp,
                      model->gpuHalfQptrs[(i+1)%2],
                      sizeof(half)*model->v_seg*model->k,
                      cudaMemcpyDeviceToHost,
                      stream_mem_d2h);

                  q_tmp = model->halfq + model->v_seg*model->k*next_global_y;
                  cudaMemcpyAsync(model->gpuHalfQptrs[(i+1)%2],
                      q_tmp,
                      sizeof(half)*model->v_seg*model->k,
                      cudaMemcpyHostToDevice,
                      stream_mem_h2d);
                  model->cur_global_y_id[(i+1)%2] = next_global_y;
                }
              }
            }
            cudaDeviceSynchronize();
          }   
        }
      }
      cudaDeviceSynchronize();
    }
    cudaDeviceSynchronize();

    //transfer p back
    if(model->cur_global_x_id[0] != -1)
    {
      short *p_tmp = model->halfp + model->u_seg*model->k*model->cur_global_x_id[0];
      cudaMemcpy(p_tmp, model->gpuHalfPptrs[0], sizeof(half)*model->u_seg*model->k, cudaMemcpyDeviceToHost);
    }
    if(model->cur_global_x_id[1] != -1)
    {
      short *p_tmp = model->halfp + model->u_seg*model->k*model->cur_global_x_id[1];
      cudaMemcpy(p_tmp, model->gpuHalfPptrs[1], sizeof(half)*model->u_seg*model->k, cudaMemcpyDeviceToHost);
    }

    //transfer q back
    if(model->cur_global_y_id[0] != -1)
    {
      short *q_tmp = model->halfq + model->v_seg*model->k*model->cur_global_y_id[0];
      cudaMemcpy(q_tmp, model->gpuHalfQptrs[0], sizeof(half)*model->v_seg*model->k, cudaMemcpyDeviceToHost);
    }
    if(model->cur_global_y_id[1] != -1)
    {
      short *q_tmp = model->halfq + model->v_seg*model->k*model->cur_global_y_id[1];
      cudaMemcpy(q_tmp, model->gpuHalfQptrs[1], sizeof(half)*model->v_seg*model->k, cudaMemcpyDeviceToHost);
    }
  }   

  if(prob->x_grid*prob->y_grid == 1)
  {
    cudaFree(model->gpuHalfp);
    cudaFree(model->gpuHalfq);
    cudaFree(prob->gpuR);
  }
  else
  {
    cudaFree(model->gpuHalfPptrs[0]);
    cudaFree(model->gpuHalfPptrs[1]);
    cudaFree(model->gpuHalfQptrs[0]);
    cudaFree(model->gpuHalfQptrs[1]);
    cudaFree(prob->gpuRptrs[0]);
    cudaFree(prob->gpuRptrs[1]);
  }

  gpuErr(cudaPeekAtLastError());

  //transform halfp & halfq to floatp & floatq.
  cudaDeviceSynchronize();
  transform_feature_vector(model->halfp, model->floatp, model->m, model->ux, model->u_seg, model->k);
  transform_feature_vector(model->halfq, model->floatq, model->n, model->vy, model->v_seg, model->k);

  cudaFree(gpu_dynamic_rate);
  cudaFree(rand_state);

  clock_gettime(CLOCK_MONOTONIC, &end);
  elapsed = end.tv_sec - begin.tv_sec;
  elapsed += (end.tv_nsec - begin.tv_nsec) / 1000000000.0;
  printf("time elapsed:%.8fs\n\n\n",elapsed);
}

void scale_model(mf_model *model, float scale)
{
  printf("scale model ...\n");

  struct timespec begin, end;
  double elapsed;
  clock_gettime(CLOCK_MONOTONIC, &begin);

  float factor_scale = sqrt(scale);
  for(long long i = 0; i < ((long long)model->m)*model->k; i++)model->floatp[i] = model->floatp[i]*factor_scale;


  for(long long i = 0; i < model->n*model->k; i++)model->floatq[i] = model->floatq[i]*factor_scale;

  clock_gettime(CLOCK_MONOTONIC, &end);
  elapsed = end.tv_sec - begin.tv_sec;
  elapsed += (end.tv_nsec - begin.tv_nsec) / 1000000000.0;
  printf("time elapsed:%.8fs\n\n\n",elapsed);
}


void shuffle_model(mf_model *model, int* inv_p_map, int* inv_q_map)
{
  printf("shuffle model ...\n");

  struct timespec begin, end;
  double elapsed;
  clock_gettime(CLOCK_MONOTONIC, &begin);

  auto inv_shuffle1 = [] (float *vec, int *map, int size, int k)
  {
    for(int pivot = 0; pivot < size;)
    {
      if(pivot == map[pivot])
      {
        ++pivot;
        continue;
      }

      int next = map[pivot];

      for(SGDIndex d = 0; d < k; d++)swap(*(vec + (long long)pivot*k+d), *(vec+(long long)next*k+d));

      map[pivot] = map[next];
      map[next] = next;
    }
  };

  inv_shuffle1(model->floatp, inv_p_map, model->m, model->k);
  inv_shuffle1(model->floatq, inv_q_map, model->n, model->k);

  clock_gettime(CLOCK_MONOTONIC, &end);
  elapsed = end.tv_sec - begin.tv_sec;
  elapsed += (end.tv_nsec - begin.tv_nsec) / 1000000000.0;
  printf("time elapsed:%.8fs\n\n\n",elapsed);
}

//the core computation function
mf_model*sgd_train(mf_problem*tr, mf_problem*te, Parameter para)
{
  printf("sgd_train called\n");

  //collect the factor. scaling is used to make sure every rating is around 1.
  SGDRate ave;
  SGDRate std_dev;
  SGDRate scale = 1.0;

  collect_data(tr, ave, std_dev);
  scale = max((SGDRate)1e-4, std_dev);

  //shuffle the u & v randomly to: 1) increase randomness. 2) block balance.
  int* p_map = gen_random_map(tr->m);
  int* q_map = gen_random_map(tr->n);
  int* inv_p_map = gen_inv_map(p_map, tr->m);
  int* inv_q_map = gen_inv_map(q_map, tr->n);

  shuffle_problem(tr, p_map, q_map);

  grid_problem(tr); 

  //scale problem
  scale_problem(tr, 1.0/scale, tr->u_seg, tr->v_seg);
  para.lambda_p = para.lambda_p/scale;
  para.lambda_q = para.lambda_q/scale;

  //init model
  mf_model*model = init_model(tr, para.k, ave/std_dev);

  //train
  sgd_update_k128(para, model, tr, scale);

  //scale model
  scale_model(model, scale);

  //shuffle model
  shuffle_model(model, inv_p_map, inv_q_map);

  return model;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: sgd.h
// RELATIVE PATH: src/sgd.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _SGD_GPU_H_
#define _SGD_GPU_H_

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <tuple>
#include <time.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

using namespace std;

typedef int SGDIndex; 
typedef float SGDRate;

SGDIndex const kALIGNByte = 4;
SGDIndex const kALIGN = kALIGNByte/sizeof(SGDRate);

struct Parameter
{
  int k;
  int num_workers;
  int u_grid;
  int v_grid;
  int x_grid;
  int y_grid;
  int ux;
  int vy;
  int num_iters;
  int gpu;
  SGDRate lambda_p;
  SGDRate lambda_q;
  SGDRate lrate;
  float alpha,beta;
  bool do_nmf;
  bool quiet;
  bool copy_data;
  Parameter(): k(80), num_workers(12), u_grid(1), v_grid(1), 
               x_grid(1), y_grid(1), ux(1), vy(1), num_iters(30),
               gpu(0), lambda_p(0.05), lambda_q(0.05), lrate(0), alpha(0.01), beta(0.01){}
};

struct Argument
{
  Argument() : param(), on_disk(false), do_cv(false) {}
  string tr_path, va_path, model_path;
  Parameter param;
  bool on_disk;
  bool do_cv;

  void print_arg()
  {
    printf("k          :%d\n",  param.k);
    printf("num_workers:%d\n",  param.num_workers);
    printf("u_grid     :%d\n",  param.u_grid);
    printf("v_grid     :%d\n",  param.v_grid);
    printf("x_grid     :%d\n",  param.x_grid);
    printf("y_grid     :%d\n",  param.y_grid);
    printf("ux         :%d\n",  param.ux);
    printf("vy         :%d\n",  param.vy);
    printf("num_iters  :%d\n",  param.num_iters);
    printf("gpu        :%d\n",  param.gpu);
    printf("lambda_p   :%.5f\n",param.lambda_p);
    printf("lambda_q   :%.5f\n",param.lambda_q);
    printf("lrate      :%.5f\n",param.lrate);
    printf("alpha      :%.4f\n",param.alpha);
    printf("beta       :%.4f\n",param.beta);
    printf("tr_path    :%s\n",  tr_path.c_str());
    printf("va_path    :%s\n",  va_path.c_str());
    printf("model_path :%s\n",  model_path.c_str());
  }
};

struct mf_node
{
  SGDIndex u,v;
  SGDRate rate;
};

struct mf_problem
{
  SGDIndex m;
  SGDIndex n;
  long long nnz;
  int u_grid, v_grid;
  int x_grid, y_grid;
  int ux, vy;
  long long u_seg, v_seg;

  struct mf_node *R;
  struct mf_node **R2D;
  long long *gridSize;
  long long maxGridSize;

  struct mf_node *gpuR;
  int cur_u_id;
  int cur_v_id;

  struct mf_node *gpuRptrs[2];
  int cur_global_x_id[2];
  int cur_global_y_id[2];

};

struct mf_model
{
  int fun;
  SGDIndex m;
  SGDIndex n;
  int u_grid, v_grid;
  int x_grid, y_grid;
  int ux, vy;
  long long u_seg, v_seg;

  int k;
  float b;
  float *floatp;
  float *floatq;
  short *halfp;
  short *halfq;

  half *gpuHalfp;
  half *gpuHalfq;
  int cur_u_id;
  int cur_v_id;

  half *gpuHalfPptrs[2];
  half *gpuHalfQptrs[2];

  int cur_global_x_id[2];
  int cur_global_y_id[2];
};

mf_problem read_problem(string path);
mf_model* sgd_train(mf_problem*, mf_problem*, Parameter);

#define gpuErr(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
  if (code != cudaSuccess) 
  {
    fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(code);
  }
}


void sgd_update_k128(Parameter para, mf_model *model, mf_problem *prob, float scale);

#endif





////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: sgd_k128_kernel_hogwild_warp32.h
// RELATIVE PATH: src/sgd_k128_kernel_hogwild_warp32.h
////////////////////////////////////////////////////////////////////////////////

__global__ void sgd_k128_kernel_hogwild_warp32_lrate(
    const mf_node *__restrict__ R,
    long long nnz,
    half *__restrict__ p,
    half *__restrict__ q,
    unsigned int *state,
    const float *__restrict__ dynamic_rate,
    long long u_seg,
    long long v_seg,
    int k,
    int num_iters,
    int current_iter,
    int update_count_per_block, 
    int update_count_this_block,
    int update_vector_size,
    float lambda_p,
    float lambda_q,
    int u_grid,
    int v_grid,
    int u_id,
    int v_id)
{
  //persistant thread
  for(int ite = current_iter; ite < current_iter + num_iters; ite ++)
  {
    float tmp_lrate = __ldg(&dynamic_rate[ite]);

    for(int update_ite = 0; update_ite < update_count_this_block; update_ite ++)
    {

      int lane_id = threadIdx.x%32;
      int local_wid = threadIdx.x/32;
      int wid = 4*blockIdx.x + local_wid;  

      long long start_id = 0;
      if(lane_id == 0)
      {
        long long origin = (long long)(LCG_random(state+wid)*nnz);
        start_id = origin%nnz;
      }
      start_id = __shfl(start_id, 0);

      for(int i = 0;i < update_vector_size;i++)
      {
        int offset = (start_id + i)%nnz;

        float r = __ldg(&R[offset].rate);
        int u = __ldg(&R[offset].u);
        int v = __ldg(&R[offset].v);

        //read the p & q into register file.
        int base_p = u*k;
        int base_q = v*k;

        float tmp_p1 = __half2float(p[base_p + lane_id]);
        float tmp_q1 = __half2float(q[base_q + lane_id]);

        float tmp_p2 = __half2float(p[base_p + lane_id + 32]);
        float tmp_q2 = __half2float(q[base_q + lane_id + 32]);

        float tmp_p3 = __half2float(p[base_p + lane_id + 64]);
        float tmp_q3 = __half2float(q[base_q + lane_id + 64]);

        float tmp_p4 = __half2float(p[base_p + lane_id + 96]);
        float tmp_q4 = __half2float(q[base_q + lane_id + 96]);

        float tmp_product = tmp_p1*tmp_q1 + tmp_p2*tmp_q2 + tmp_p3*tmp_q3 + tmp_p4*tmp_q4;

        //get dot product.
        tmp_product += __shfl_down(tmp_product, 16);
        tmp_product += __shfl_down(tmp_product, 8);
        tmp_product += __shfl_down(tmp_product, 4);
        tmp_product += __shfl_down(tmp_product, 2);
        tmp_product += __shfl_down(tmp_product, 1);
        tmp_product = __shfl(tmp_product,0);

        float ruv = r - tmp_product;

        //update
        //only works for k=blockDim.x=128
        p[base_p + lane_id +  0] = __float2half(tmp_p1 + tmp_lrate*(ruv*tmp_q1 - lambda_p*tmp_p1));
        q[base_q + lane_id +  0] = __float2half(tmp_q1 + tmp_lrate*(ruv*tmp_p1 - lambda_q*tmp_q1));

        p[base_p + lane_id + 32] = __float2half(tmp_p2 + tmp_lrate*(ruv*tmp_q2 - lambda_p*tmp_p2));
        q[base_q + lane_id + 32] = __float2half(tmp_q2 + tmp_lrate*(ruv*tmp_p2 - lambda_q*tmp_q2));

        p[base_p + lane_id + 64] = __float2half(tmp_p3 + tmp_lrate*(ruv*tmp_q3 - lambda_p*tmp_p3));
        q[base_q + lane_id + 64] = __float2half(tmp_q3 + tmp_lrate*(ruv*tmp_p3 - lambda_q*tmp_q3));

        p[base_p + lane_id + 96] = __float2half(tmp_p4 + tmp_lrate*(ruv*tmp_q4 - lambda_p*tmp_p4));
        q[base_q + lane_id + 96] = __float2half(tmp_q4 + tmp_lrate*(ruv*tmp_p4 - lambda_q*tmp_q4));
      }    
    }
  }
}





