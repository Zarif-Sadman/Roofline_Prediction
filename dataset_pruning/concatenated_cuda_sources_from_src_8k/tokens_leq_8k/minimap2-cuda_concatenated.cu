================================================================================
PROGRAM: minimap2-cuda
SOURCE FILES: 12
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/12: device_kernel.cu
// RELATIVE PATH: device/device_kernel.cu
////////////////////////////////////////////////////////////////////////////////

#include "kernel_common.h"
#include "datatypes.h"

__device__
score_dt device_ilog2(const score_dt v)
{
  if (v < 2) return 0;
  else if (v < 4) return 1;
  else if (v < 8) return 2;
  else if (v < 16) return 3;
  else if (v < 32) return 4;
  else if (v < 64) return 5;
  else if (v < 128) return 6;
  else if (v < 256) return 7;
  else return 8;
}

__device__
score_dt chain_dp_score(
  const anchor_dt *active,
  const anchor_dt curr,
  const float avg_qspan,
  const int max_dist_x,
  const int max_dist_y, 
  const int bw, const int id)
{
  anchor_dt act;
  *((short4*)&act) = ((short4*)active)[id];

  if (curr.tag != act.tag) return NEG_INF_SCORE_GPU;

  score_dt dist_x = act.x - curr.x;
  if (dist_x == 0 || dist_x > max_dist_x) return NEG_INF_SCORE_GPU;

  score_dt dist_y = act.y - curr.y;
  if (dist_y > max_dist_y || dist_y <= 0) return NEG_INF_SCORE_GPU;

  score_dt dd = dist_x > dist_y ? dist_x - dist_y : dist_y - dist_x;
  if (dd > bw) return NEG_INF_SCORE_GPU;

  score_dt min_d = dist_y < dist_x ? dist_y : dist_x;
  score_dt log_dd = device_ilog2(dd);

  score_dt sc = min_d > act.w ? act.w : min_d;
  sc -= (score_dt)(dd * (0.01f * avg_qspan)) + (log_dd >> 1);

  return sc;
}

__global__
void device_chain_tiled(
  return_dt *__restrict__ ret,
  const anchor_dt *__restrict__ a,
  const control_dt *__restrict__ cont,
  score_dt *__restrict__ max_tracker_g,
  parent_dt *__restrict__ j_tracker_g,
  const int max_dist_x, 
  const int max_dist_y,
  const int bw)
{
  int block = blockIdx.x;
  int id = threadIdx.x;
  int ofs = block;
  auto control = cont[ofs];

  __shared__ anchor_dt active[BACK_SEARCH_COUNT_GPU];
  __shared__ score_dt max_tracker[BACK_SEARCH_COUNT_GPU];
  __shared__ parent_dt j_tracker[BACK_SEARCH_COUNT_GPU];

  ((short4*)active)[id] = ((short4*)a)[ofs * TILE_SIZE_ACTUAL + id];
  if (control.is_new_read) {
    max_tracker[id] = 0;
    j_tracker[id] = -1;
  } else {
    max_tracker[id] = max_tracker_g[ofs * BACK_SEARCH_COUNT_GPU + id];
    j_tracker[id] = j_tracker_g[ofs * BACK_SEARCH_COUNT_GPU + id];
  }

  for (int i = BACK_SEARCH_COUNT_GPU, curr_idx = 0; curr_idx < TILE_SIZE; i++, curr_idx++) {

    __syncthreads();
    anchor_dt curr;
    *((short4*)&curr) = ((short4*)active)[i % BACK_SEARCH_COUNT_GPU];
    score_dt f_curr = max_tracker[i % BACK_SEARCH_COUNT_GPU];
    parent_dt p_curr = j_tracker[i % BACK_SEARCH_COUNT_GPU];
    if (curr.w >= f_curr) {
      f_curr = curr.w;
      p_curr = (parent_dt)-1;
    }

    /* read in new query anchor, put into active array*/
    __syncthreads();
    if (id == i % BACK_SEARCH_COUNT_GPU) {
      ((short4*)active)[id] = ((short4*)a)[ofs * TILE_SIZE_ACTUAL + i];
      max_tracker[id] = 0;
      j_tracker[id] = -1;
    }

    __syncthreads();
    score_dt sc = chain_dp_score(active, curr,
        control.avg_qspan, max_dist_x, max_dist_y, bw, id);

    __syncthreads();
    if (sc + f_curr >= max_tracker[id]) {
      max_tracker[id] = sc + f_curr;
      j_tracker[id] = (parent_dt)curr_idx + (parent_dt)control.tile_num * TILE_SIZE;
    }

    __syncthreads();
    if (id == curr_idx % BACK_SEARCH_COUNT_GPU) {
      return_dt tmp;
      tmp.score = f_curr;
      tmp.parent = p_curr;
      ((short4*)ret)[ofs * TILE_SIZE + curr_idx] = *((short4*)&tmp);
    }
  }

  __syncthreads();
  max_tracker_g[ofs * BACK_SEARCH_COUNT_GPU + id] = max_tracker[id];
  j_tracker_g[ofs * BACK_SEARCH_COUNT_GPU + id] = j_tracker[id];
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/12: device_kernel_wrapper.cu
// RELATIVE PATH: device/device_kernel_wrapper.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <cstring>
#include <cstdio>
#include <vector>
#include "device_kernel_wrapper.h"
#include "datatypes.h"
#include "kernel_common.h"
#include "memory_scheduler.h"

__global__
void device_chain_tiled(
    return_dt *ret, const anchor_dt *a,
    const control_dt *control, score_dt *max_tracker_g, parent_dt *j_tracker_g,
    const int max_dist_x, const int max_dist_y, const int bw);

__host__
void device_chain_kernel_wrapper(
    std::vector<control_dt> &cont,
    std::vector<anchor_dt> &arg,
    std::vector<return_dt> &ret,
    int max_dist_x, int max_dist_y, int bw)
{
  auto batch_count = cont.size() / PE_NUM;

  control_dt *h_control;
  anchor_dt *h_arg;
  return_dt *h_ret;

  cudaMallocHost(&h_control, cont.size() * sizeof(control_dt));
  cudaMallocHost(&h_arg, arg.size() * sizeof(anchor_dt));
  cudaMallocHost(&h_ret, batch_count * TILE_SIZE * PE_NUM * sizeof(return_dt));
  ret.resize(batch_count * TILE_SIZE * PE_NUM);

  memcpy(h_control, cont.data(), cont.size() * sizeof(control_dt));
  memcpy(h_arg, arg.data(), arg.size() * sizeof(anchor_dt));

  control_dt *d_control;
  anchor_dt *d_arg;
  return_dt *d_ret;
  score_dt *d_max_tracker;
  parent_dt *d_j_tracker;

  cudaMalloc((void**)&d_control, cont.size() * sizeof(control_dt));
  cudaMalloc((void**)&d_arg, arg.size() * sizeof(anchor_dt));
  cudaMalloc((void**)&d_ret, batch_count * TILE_SIZE * PE_NUM * sizeof(return_dt));
  cudaMalloc((void**)&d_max_tracker, PE_NUM * BACK_SEARCH_COUNT_GPU * sizeof(score_dt));
  cudaMalloc((void**)&d_j_tracker, PE_NUM * BACK_SEARCH_COUNT_GPU * sizeof(parent_dt));

  cudaMemcpy(d_control, h_control, cont.size() * sizeof(control_dt), cudaMemcpyHostToDevice);
  cudaMemcpy(d_arg, h_arg, arg.size() * sizeof(anchor_dt), cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();
  auto k_start = std::chrono::steady_clock::now();
  
  for (auto batch = 0; batch < batch_count; batch++) {
    device_chain_tiled<<<BLOCK_NUM, BACK_SEARCH_COUNT_GPU>>> (
        d_ret + batch * PE_NUM * TILE_SIZE,
        d_arg + batch * PE_NUM * TILE_SIZE_ACTUAL,
        d_control + batch * PE_NUM ,
        d_max_tracker,
        d_j_tracker,
        max_dist_x, max_dist_y, bw);
  }

  cudaDeviceSynchronize();
  auto k_end = std::chrono::steady_clock::now();
  auto k_time = std::chrono::duration_cast<std::chrono::nanoseconds>(k_end - k_start).count();
  printf("Total kernel execution time: %f (s)\n", k_time * 1e-9);

  cudaMemcpy(h_ret, d_ret, batch_count * TILE_SIZE * PE_NUM * sizeof(return_dt), cudaMemcpyDeviceToHost);

  cudaFree(d_control);
  cudaFree(d_arg);
  cudaFree(d_ret);
  cudaFree(d_max_tracker);
  cudaFree(d_j_tracker);

  memcpy(ret.data(), h_ret, batch_count * TILE_SIZE * PE_NUM * sizeof(return_dt));
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/12: datatypes.h
// RELATIVE PATH: include/datatypes.h
////////////////////////////////////////////////////////////////////////////////

#ifndef DATATYPES_H
#define DATATYPES_H

#include <vector>
#include <cstdint>

typedef int64_t anchor_idx_t;
typedef uint32_t tag_t;
typedef int32_t loc_t;
typedef int32_t loc_dist_t;
typedef int32_t score_t;
typedef int32_t parent_t;
typedef int32_t width_t;

struct anchor_t {
    tag_t   tag;
    loc_t   x;
    width_t w;
    loc_t   y;
};

typedef uint32_t anchor_idx_dt;
typedef uint16_t tag_dt;
typedef uint16_t loc_dt;
typedef int32_t  loc_dist_dt;
typedef int32_t  score_dt;
typedef int32_t  parent_dt;
typedef uint16_t width_dt;

struct anchor_dt {
    loc_dt   x;   // 16 bits alignment
    loc_dt   y;   // 16 bits alignment
    width_dt w;   // 16 bits alignment
    tag_dt   tag; // 16 bits alignment
};
static_assert(sizeof(anchor_dt) == 8, // bytes
        "Failed to pack anchor_dt");

struct control_dt {
    float avg_qspan;
    uint16_t tile_num;
    bool is_new_read;
};
static_assert(sizeof(control_dt) == 8, // bytes
        "Failed to pack control_dt");

struct return_dt {
    score_dt  score;
    parent_dt parent;
};
static_assert(sizeof(control_dt) == 8, // bytes
        "Failed to pack return_dt");

#define ANCHOR_NULL (anchor_idx_t)(-1)
#define TILE_NUM_NULL (0xFFFF)


struct call_t {
    anchor_idx_t n;
    float avg_qspan;
    int max_dist_x, max_dist_y, bw;
    std::vector<anchor_t> anchors;
};

struct return_t {
    anchor_idx_t n;
    std::vector<score_t> scores;
    std::vector<parent_t> parents;
};

#endif // DATATYPES_H



////////////////////////////////////////////////////////////////////////////////
// FILE 4/12: device_kernel_wrapper.h
// RELATIVE PATH: include/device_kernel_wrapper.h
////////////////////////////////////////////////////////////////////////////////

#ifndef DEVICE_KERNEL_WRAPPER_H
#define DEVICE_KERNEL_WRAPPER_H

#include "datatypes.h"

void device_chain_kernel_wrapper(
        std::vector<control_dt> &cont,
        std::vector<anchor_dt> &arg,
        std::vector<return_dt> &ret,
        int max_dist_x, int max_dist_y, int bw);

#endif // DEVICE_KERNEL_WRAPPER_H



////////////////////////////////////////////////////////////////////////////////
// FILE 5/12: host_data_io.h
// RELATIVE PATH: include/host_data_io.h
////////////////////////////////////////////////////////////////////////////////

#ifndef HOST_KERNEL_IO_H
#define HOST_KERNEL_IO_H

#include <cstdio>
#include "datatypes.h"

call_t read_call(FILE *fp);
void print_return(FILE *fp, const return_t &data);

#endif // HOST_KERNEL_IO_H



////////////////////////////////////////////////////////////////////////////////
// FILE 6/12: host_kernel.h
// RELATIVE PATH: include/host_kernel.h
////////////////////////////////////////////////////////////////////////////////

#ifndef HOST_KERNEL_H
#define HOST_KERNEL_H

#include "datatypes.h"

void host_chain_kernel(const call_t &arg, return_t &ret);

#endif // HOST_KERNEL_H



////////////////////////////////////////////////////////////////////////////////
// FILE 7/12: kernel_common.h
// RELATIVE PATH: include/kernel_common.h
////////////////////////////////////////////////////////////////////////////////

#ifndef KERNEL_COMMON_H
#define KERNEL_COMMON_H

#include <cstdint>
#include "datatypes.h"

#define BACK_SEARCH_COUNT (65)
#define BACK_SEARCH_COUNT_GPU (64)
#define NEG_INF_SCORE (-((score_t)0x3FFFFFFF))
#define NEG_INF_SCORE_GPU (-((score_dt)0x3FFFFFFF))
#define STREAM_NUM (1)
#define BLOCK_NUM (1792)
#define THREAD_FACTOR (1)
#define PE_NUM (STREAM_NUM * BLOCK_NUM * THREAD_FACTOR)
#define TILE_SIZE (1024)
#define TILE_SIZE_ACTUAL (TILE_SIZE + BACK_SEARCH_COUNT)

#endif // KERNEL_COMMON_H



////////////////////////////////////////////////////////////////////////////////
// FILE 8/12: memory_scheduler.h
// RELATIVE PATH: include/memory_scheduler.h
////////////////////////////////////////////////////////////////////////////////

#ifndef MEMORY_SCHEDULER_H
#define MEMORY_SCHEDULER_H

#include <vector>
#include <cstdio>
#include "datatypes.h"

void scheduler(FILE *in,
        std::vector<control_dt> &control,
        std::vector<anchor_dt> &data,
        std::vector<anchor_idx_t> &ns,
        int read_batch_size, int &max_dist_x, int &max_dist_y, int &bw);
void descheduler(
        std::vector<control_dt> &control,
        std::vector<return_dt> &device_returns,
        std::vector<return_t> &rets, std::vector<anchor_idx_t> &ns);

#endif // MEMORY_SCHEDULER_H



////////////////////////////////////////////////////////////////////////////////
// FILE 9/12: host_data_io.cpp
// RELATIVE PATH: src/host_data_io.cpp
////////////////////////////////////////////////////////////////////////////////

#include "host_data_io.h"
#include "datatypes.h"

void skip_to_EOR(FILE *fp) {
    const char *loc = "EOR";
    while (*loc != '\0') {
        if (fgetc(fp) == *loc) {
            loc++;
        }
    }
}

call_t read_call(FILE *fp) {
    call_t call;

    long long n;
    float avg_qspan;
    int max_dist_x, max_dist_y, bw;

    int t = fscanf(fp, "%lld%f%d%d%d",
            &n, &avg_qspan, &max_dist_x, &max_dist_y, &bw);
    if (t != 5) {
        call.n = ANCHOR_NULL;
        call.avg_qspan = .0;
        return call;
    }

    call.n = n;
    call.avg_qspan = avg_qspan;
    call.max_dist_x = max_dist_x;
    call.max_dist_y = max_dist_y;
    call.bw = bw;

    call.anchors.resize(call.n);

    for (anchor_idx_t i = 0; i < call.n; i++) {
        unsigned int tag;
        int x, w, y;
        fscanf(fp, "%u%d%d%d", &tag, &x, &w, &y);

        anchor_t t;
        t.tag = tag; t.x = x; t.w = w; t.y = y;

        call.anchors[i] = t;
    }

    skip_to_EOR(fp);
    return call;
}

void print_return(FILE *fp, const return_t &data)
{
    fprintf(fp, "%lld\n", (long long)data.n);
    for (anchor_idx_t i = 0; i < data.n; i++) {
        fprintf(fp, "%d\t%d\n", (int)data.scores[i], (int)data.parents[i]);
    }
    fprintf(fp, "EOR\n");
}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/12: host_kernel.cpp
// RELATIVE PATH: src/host_kernel.cpp
////////////////////////////////////////////////////////////////////////////////

#include <vector>
#include "host_kernel.h"
#include "kernel_common.h"

static const char LogTable256[256] = {
#define LT(n) n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n
    static_cast<char>(-1), 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    LT(4), LT(5), LT(5), LT(6), LT(6), LT(6), LT(6),
    LT(7), LT(7), LT(7), LT(7), LT(7), LT(7), LT(7), LT(7)};

static inline int32_t ilog2_32(uint32_t v)
{
    uint32_t t, tt;
    if ((tt = v >> 16))
        return (t = tt >> 8) ? 24 + LogTable256[t] : 16 + LogTable256[tt];
    return (t = v >> 8) ? 8 + LogTable256[t] : LogTable256[v];
}

void host_chain_kernel(const call_t &arg, return_t &ret)
{
    ret.n = arg.n;
    ret.scores.resize(ret.n);
    ret.parents.resize(ret.n);
    score_t  *f = ret.scores.data();
    parent_t *p = ret.parents.data();

    std::vector<score_t> max_tracker(BACK_SEARCH_COUNT, 0);
    std::vector<loc_t>   j_tracker(BACK_SEARCH_COUNT, 0);

    for (anchor_idx_t i = 0; i < arg.n; i++) {
        anchor_t curr = arg.anchors[i];

        score_t max_f = max_tracker[i % BACK_SEARCH_COUNT];
        loc_t   max_j = j_tracker[i % BACK_SEARCH_COUNT];

        if (curr.w >= max_f) {
            max_f = curr.w;
            max_j = -1;
        }

        f[i] = max_f;
        // [add] p[i] is the current best predecessor of i;
        p[i] = max_j;
        // f[] is the score ending at i, not always the peak

        // "forward" calculate
        for (anchor_idx_t j = i + 1, row = 1;
                j < arg.n && row < BACK_SEARCH_COUNT;
                j++, row++) {
            anchor_t next = arg.anchors[j];

            loc_dist_t dist_x = next.x - curr.x;
            loc_dist_t dist_y = next.y - curr.y;

            loc_dist_t dd = dist_x > dist_y ? dist_x - dist_y : dist_y - dist_x;
            loc_dist_t min_d = dist_y < dist_x ? dist_y : dist_x;

            // [add] corresponding to alpha(j, i)
            score_t sc = min_d > next.w ? next.w : min_d;
            int32_t log_dd = dd ? ilog2_32((uint32_t)dd) : 0;

            // [add] corresponding to beta(j, i)
            sc -= (score_t)(dd * 0.01 * arg.avg_qspan) + (log_dd >> 1);
            if ( (dist_x == 0 || dist_x > arg.max_dist_x) ||
                    (dist_y > arg.max_dist_y || dist_y <= 0) ||
                    (dd > arg.bw) || (curr.tag != next.tag) ){
                sc = NEG_INF_SCORE;
            }

            sc += f[i]; // [note] change to f[i]

            if (sc >= max_tracker[j % BACK_SEARCH_COUNT])
            {
                max_tracker[j % BACK_SEARCH_COUNT] = sc;
                j_tracker[j % BACK_SEARCH_COUNT] = i;
            }
        }
        max_tracker[i % BACK_SEARCH_COUNT] = 0;
        j_tracker[i % BACK_SEARCH_COUNT] = 0;
    }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/12: main.cpp
// RELATIVE PATH: src/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <cstdio>
#include <cstdlib>
#include "host_data_io.h"
#include "kernel_common.h"
#include "datatypes.h"
#include "host_kernel.h"
#include "device_kernel_wrapper.h"
#include "memory_scheduler.h"

#define READ_BATCH_SIZE 0x7FFFFFFF

int main(int argc, char *argv[]) {
    FILE *in, *out;
    if (argc == 1) {
        in = stdin;
        out = stdout;
    } else if (argc == 3) {
        in = fopen(argv[1], "r");
        out = fopen(argv[2], "w");
    } else {
        fprintf(stderr, "ERROR: %s [infile] [outfile]\n",
                argv[0]);
        return 1;
    }

    bool use_host_kernel = false;
    if (std::getenv("USE_HOST_KERNEL")) {
        use_host_kernel = true;
        fprintf(stderr, "WARN: using host kernel\n");
    }

    if (use_host_kernel) {
        for (call_t call = read_call(in);
                call.n != ANCHOR_NULL;
                call = read_call(in)) {
            return_t ret;
            host_chain_kernel(call, ret);
            print_return(out, ret);
        }
    } else {
        std::vector<control_dt> device_controls;
        std::vector<anchor_dt> device_anchors;
        std::vector<return_dt> device_returns;
        int max_dist_x, max_dist_y, bw;
        std::vector<anchor_idx_t> ns;
        scheduler(in, device_controls, device_anchors, ns,
                READ_BATCH_SIZE,  max_dist_x, max_dist_y, bw);
        device_chain_kernel_wrapper(device_controls, device_anchors,
                device_returns, max_dist_x, max_dist_y, bw);
        std::vector<return_t> rets;
        descheduler(device_controls, device_returns, rets, ns);
        for (auto i = rets.begin(); i != rets.end(); i++) {
            print_return(out, *i);
        }
    }

    return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 12/12: memory_scheduler.cpp
// RELATIVE PATH: src/memory_scheduler.cpp
////////////////////////////////////////////////////////////////////////////////

#include <cassert>
#include <vector>

#include "memory_scheduler.h"
#include "kernel_common.h"
#include "host_data_io.h"


anchor_dt format_anchor(anchor_t curr, bool init, int pe_num)
{
    anchor_dt temp;

    static std::vector<tag_t>  pre_tag(PE_NUM);
    static std::vector<tag_dt> tag_compressed(PE_NUM);

    if (curr.tag != pre_tag[pe_num] || init) {
        tag_compressed[pe_num] = tag_compressed[pe_num] + 1;
    }
    pre_tag[pe_num] = curr.tag;

    temp.x = (loc_dt)curr.x;
    temp.y = (loc_dt)curr.y;
    temp.w = (width_dt)curr.w;
    temp.tag = tag_compressed[pe_num];

    return temp;
}

void scheduler(FILE *in,
        std::vector<control_dt> &control,
        std::vector<anchor_dt> &data,
        std::vector<anchor_idx_t> &ns,
        int read_batch_size, int &max_dist_x, int &max_dist_y, int &bw)
{
    control_dt pe_controls[PE_NUM];
    call_t calls[PE_NUM];

    // initialize PEs with first PE_NUM reads
    int curr_read_id = 0;
    for (; curr_read_id < PE_NUM; curr_read_id++) {
        auto temp = read_call(in);
        calls[curr_read_id] = temp;
        ns.push_back(temp.n);
        pe_controls[curr_read_id].avg_qspan = temp.avg_qspan;
        pe_controls[curr_read_id].tile_num = 0;
        pe_controls[curr_read_id].is_new_read = true;
        // FIXME: assume all max_dist_x, max_dist_y and bw are the same
        max_dist_x = temp.max_dist_x;
        max_dist_y = temp.max_dist_y;
        bw = temp.bw;
    }

    while (true) { // each loop generate one tile of data (1 control block and PE_NUM anchor block)

        bool is_finished = true; // indicate if all anchors are processed
        for (int i = 0; i < PE_NUM; i++) {
            if (calls[i].n != ANCHOR_NULL) {
                is_finished = false;
            } else {
                pe_controls[i].tile_num = TILE_NUM_NULL;
            }
        }
        if (is_finished) break;

        // fill in control data
        for (int i = 0; i < PE_NUM; i++){
            control.push_back(pe_controls[i]);
        }

        // fill in anchor data
        for (int i = 0; i < PE_NUM; i++) {
            if (calls[i].n == ANCHOR_NULL) {
                data.resize(data.size() + TILE_SIZE_ACTUAL);
                continue;
            }

            for (int j = 0; j < TILE_SIZE_ACTUAL; j++) {
                if ((unsigned)j < calls[i].anchors.size()) {
                    data.push_back(format_anchor(calls[i].anchors[j],
                            pe_controls[i].tile_num == 0 && j == 0, i));
                } else data.push_back(anchor_dt());
            }

            if (calls[i].anchors.size() > (unsigned)TILE_SIZE) {
                calls[i].anchors.erase(calls[i].anchors.begin(),
                    calls[i].anchors.begin() + TILE_SIZE);
            } else {
                calls[i].anchors.clear();
            }

            if (calls[i].anchors.empty()) {
                if (curr_read_id > read_batch_size) {
                    calls[i].n = ANCHOR_NULL;
                    continue;
                }
                calls[i] = read_call(in);
                ns.push_back(calls[i].n);
                curr_read_id++;
                pe_controls[i].tile_num = 0;
                pe_controls[i].avg_qspan = calls[i].avg_qspan;
                pe_controls[i].is_new_read = true;
            } else {
                pe_controls[i].tile_num++;
                pe_controls[i].is_new_read = false;
            }
        }
    }
}


void descheduler(
        std::vector<control_dt> &control,
        std::vector<return_dt> &device_returns,
        std::vector<return_t> &rets,
        std::vector<anchor_idx_t> &ns)
{
    int batch_size = PE_NUM * TILE_SIZE;
    int batch_count = device_returns.size() / batch_size;
    int control_size = PE_NUM;

    int n = 0;
    int read_id[PE_NUM] = {0};

    for (int batch = 0; batch < batch_count; batch++) {
        int batch_base = batch * batch_size;
        int control_base = batch * control_size;

        // re-format data
        std::vector<return_dt> temp_data[PE_NUM];
        for (int j = 0; j < PE_NUM; j++) {
            for (int i = 0; i < TILE_SIZE; i++) {
                temp_data[j].push_back(
                    device_returns[batch_base +
                        j * TILE_SIZE + i]);
            }
        }

        for (int i = 0; i < PE_NUM; i++) {
            control_dt cont = control[control_base + i];
            if (cont.tile_num == TILE_NUM_NULL) continue;

            if (cont.is_new_read) {
                read_id[i] = n++;
                rets.resize(n);
                rets[read_id[i]].n = ns[read_id[i]];
            }

            for (auto it = temp_data[i].begin();
                    it != temp_data[i].end(); it++) {
                rets[read_id[i]].scores.push_back(it->score);
                rets[read_id[i]].parents.push_back(it->parent);
            }
        }
    }
}


