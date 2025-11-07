================================================================================
PROGRAM: cmp-cuda
SOURCE FILES: 13
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/13: log.cpp
// RELATIVE PATH: cmp-cuda/log.cpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file log.cpp
 * @date 2017-03-04
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#include "log.hpp"

#include <iostream>
#include <cstdlib>
#include <string>

////////////////////////////////////////////////////////////////////////////////

enum log_level_t logger::_verbosity_level = FAIL;

////////////////////////////////////////////////////////////////////////////////

#define CASE(c, out) \
  case c: if(logger::verbosity_level() >= level) { \
            out << "[" << #c << "]: " << msg << std::endl;\
          } break

void logger::log(enum log_level_t level, const std::string& msg) {
  switch(level) {
    CASE(WARNING, std::cerr);
    CASE(INFO, std::cout);
    default:
      std::cerr << "[FAIL]: " << msg << std::endl;
      exit(EXIT_FAILURE);
  }
}

////////////////////////////////////////////////////////////////////////////////

void logger::verbosity_level(int level) {
  switch(level) {
    case 0:  logger ::verbosity_level() = FAIL;    break ;
    case 1:  logger ::verbosity_level() = WARNING; break ;
    case 2:  logger ::verbosity_level() = INFO;    break ;
    default: logger ::verbosity_level() = INFO;
  }
}

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 2/13: log.hpp
// RELATIVE PATH: cmp-cuda/log.hpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file log.hpp
 * @date 2017-03-04
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#ifndef LOG_HPP
#define LOG_HPP

////////////////////////////////////////////////////////////////////////////////

#include <string>

////////////////////////////////////////////////////////////////////////////////

enum log_level_t {
  FAIL,
  WARNING,
  INFO
};

////////////////////////////////////////////////////////////////////////////////

class logger {
  private:
    static enum log_level_t _verbosity_level;

  public:
    static void log(enum log_level_t level, const std::string& msg);

    static void verbosity_level(int level);
    static enum log_level_t& verbosity_level() { return logger::_verbosity_level; }
};

////////////////////////////////////////////////////////////////////////////////

#define LOG(level, msg) \
  logger::log(level, std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + msg)

////////////////////////////////////////////////////////////////////////////////

#endif /*! LOG_HPP */

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 3/13: main.cu
// RELATIVE PATH: cmp-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file main.cpp
 * @date 2017-03-04
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////


#include <cstdlib>
#include <vector>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <chrono>
#include <cuda.h>

#include "log.hpp"
#include "utils.hpp"
#include "parser.hpp"
#include "su_gather.hpp"

__global__ void
init_c(real *c, real inc, real c0) 
{
  int i = blockIdx.x;
  c[i] = c0 + inc*i;
}

__global__ void
init_half(const real* __restrict__ scalco, 
          const real* __restrict__ gx, 
          const real* __restrict__ gy, 
          const real* __restrict__ sx, 
          const real* __restrict__ sy, 
          real* __restrict__ h) 
{
  int i = blockIdx.x;
  real _s = scalco[i];

  if(-EPSILON < _s && _s < EPSILON) _s = 1.0f;
  else if(_s < 0) _s = 1.0f / _s;

  real hx = (gx[i] - sx[i]) * _s;
  real hy = (gy[i] - sy[i]) * _s;

  h[i] = 0.25f * (hx * hx + hy * hy) / FACTOR;
}

__global__ void
compute_semblances(const real* __restrict__ h, 
                   const real* __restrict__ c, 
                   const real* __restrict__ samples, 
                   real* __restrict__ num,
                   real* __restrict__ stt,
                   int t_id0, 
                   int t_idf,
                   real _idt,
                   real _dt,
                   int _tau,
                   int _w,
                   int nc,
                   int ns) 
{
  real _den = 0.0f, _ac_linear = 0.0f, _ac_squared = 0.0f;
  real _num[MAX_W],  m = 0.0f;
  int err = 0;

  int i = blockIdx.x * NTHREADS + threadIdx.x;

  int t0 = i / nc;
  int c_id = i % nc;

  if(i < ns * nc)
  {
    real _c = c[c_id];
    real _t0 = _dt * t0;
    _t0 *= _t0;

    for(int j=0; j < _w; j++) _num[j] = 0.0f;

    for(int t_id=t_id0; t_id < t_idf; t_id++) {
      real t = sqrtf(_t0 + _c * h[t_id]) * _idt;

      int it = (int)( t );
      int ittau = it - _tau;
      real x = t - (real)it;

      if(ittau >= 0 && it + _tau + 1 < ns) {
        int k1 = ittau + (t_id-t_id0)*ns;
        real sk1p1 = samples[k1], sk1;

        for(int j=0; j < _w; j++) {
          k1++;
          sk1 = sk1p1;
          sk1p1 = samples[k1];
          // linear interpolation optmized for this problema
          real v = (sk1p1 - sk1) * x + sk1;

          _num[j] += v;
          _den += v * v;
          _ac_linear += v;
        }
        m += 1;
      } else { err++; }
    }

    // Reduction for num
    for(int j=0; j < _w; j++) _ac_squared += _num[j] * _num[j];

    // Evaluate semblances
    if(_den > EPSILON && m > EPSILON && _w > EPSILON && err < 2) {
      num[i] = _ac_squared / (_den * m);
      stt[i] = _ac_linear  / (_w   * m);
    }
    else {
      num[i] = -1.0f;
      stt[i] = -1.0f;
    }
  }
}

__global__ void
redux_semblances(const real* __restrict__ num, 
                 const real* __restrict__ stt, 
                 int*  __restrict__ ctr, 
                 real* __restrict__ str, 
                 real* __restrict__ stk,
                 const int nc, 
                 const int cdp_id,
                 const int ns) 
{
  int t0 = blockIdx.x * NTHREADS + threadIdx.x;

  if(t0 < ns)
  {
    real max_sem = 0.0f;
    int max_c = -1;

    for(int it=t0*nc; it < (t0+1)*nc ; it++) {
      real _num = num[it];
      if(_num > max_sem) {
        max_sem = _num;
        max_c = it;
      }
    }

    ctr[cdp_id*ns + t0] = max_c % nc;
    str[cdp_id*ns + t0] = max_sem;
    stk[cdp_id*ns + t0] = max_c > -1 ? stt[max_c] : 0;
  }
}

int main(int argc, const char** argv) {
#ifdef SAVE
  std::ofstream c_out("cmp.c.su", std::ofstream::out | std::ios::binary);
  std::ofstream s_out("cmp.coher.su", std::ofstream::out | std::ios::binary);
  std::ofstream stack("cmp.stack.su", std::ofstream::out | std::ios::binary);
#endif

  // Parse command line and read arguments
  parser::add_argument("-c0", "C0 constant");
  parser::add_argument("-c1", "C1 constant");
  parser::add_argument("-nc", "NC constant");
  parser::add_argument("-aph", "APH constant");
  parser::add_argument("-tau", "Tau constant");
  parser::add_argument("-i", "Data path");
  parser::add_argument("-v", "Verbosity Level 0-3");

  parser::parse(argc, argv);

  // Read parameters and input
  const real c0 = std::stof(parser::get("-c0", true)) * FACTOR;
  const real c1 = std::stof(parser::get("-c1", true)) * FACTOR;
  const real itau = std::stof(parser::get("-tau", true));
  const int nc = std::stoi(parser::get("-nc", true));
  const int aph = std::stoi(parser::get("-aph", true));
  std::string path = parser::get("-i", true);
  logger::verbosity_level(std::stoi(parser::get("-v", false)));

  // Reads *.su data and starts gather
  su_gather gather(path, aph, nc);

  real *h_gx, *h_gy, *h_sx, *h_sy, *h_scalco, *h_samples, *h_str, *h_stk, dt;
  int *ntraces_by_cdp_id, *h_ctr;

  // Linearize gather data in order to improve data coalescence in GPU
  gather.linearize(ntraces_by_cdp_id, h_samples, dt, h_gx, h_gy, h_sx, h_sy, h_scalco, nc);
  const int  ttraces = gather.ttraces(); // Total traces -> Total amount of traces read
  const int  ncdps = gather().size();    // Number of cdps -> Total number of cdps read
  const int  ns = gather.ns();           // Number of samples
  const int  ntrs = gather.ntrs();       // Max number of traces by cdp
  const real inc = (c1-c0) * (1.0f / (real)nc);

  dt = dt / 1000000.0f;
  real idt = 1.0f / dt;
  int tau = ((int)( itau * idt) > 0) ? ((int)( itau * idt)) : 0;
  int w = (2 * tau) + 1;

  int number_of_semblances = 0;

  LOG(INFO, "Starting CMP execution");

  // Alloc memory
  real *d_h, *d_gx,  *d_gy, *d_sx, *d_sy, *d_scalco, *d_cdpsmpl;
  real *d_c, *d_num, *d_stt, *d_str, *d_stk; // nc stts per sample
  int  *d_ctr; // ns Cs per cdp
  const size_t traces_bytes = ttraces * sizeof(real);
  cudaMalloc((void**)&d_gx, traces_bytes);
  cudaMalloc((void**)&d_gy, traces_bytes);
  cudaMalloc((void**)&d_sx, traces_bytes);
  cudaMalloc((void**)&d_sy, traces_bytes);
  cudaMalloc((void**)&d_scalco, traces_bytes);
  cudaMalloc((void**)&d_cdpsmpl, sizeof(real)*ntrs*ns);

  cudaMemcpy(d_gx    , h_gx    , traces_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_gy    , h_gy    , traces_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_sx    , h_sx    , traces_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_sy    , h_sy    , traces_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_scalco, h_scalco, traces_bytes, cudaMemcpyHostToDevice);

  cudaMalloc((void** ) &d_c  , sizeof(real)*nc      );
  cudaMalloc((void** ) &d_h  , sizeof(real)*ttraces );
  cudaMalloc((void** ) &d_num, sizeof(real)*ns*nc   );
  cudaMalloc((void** ) &d_stt, sizeof(real)*ns*nc   );
  cudaMalloc((void** ) &d_ctr, sizeof(int )*ncdps*ns);
  cudaMalloc((void** ) &d_str, sizeof(real)*ncdps*ns);
  cudaMalloc((void** ) &d_stk, sizeof(real)*ncdps*ns);

  h_ctr = (int*) malloc (sizeof(int )*ncdps*ns);
  h_str = (real*) malloc (sizeof(real)*ncdps*ns);
  h_stk = (real*) malloc (sizeof(real)*ncdps*ns);

  //
  // DEVICE REGION
  //
  cudaDeviceSynchronize();
  auto beg = std::chrono::high_resolution_clock::now();

  // Evaluate Cs - linspace
  init_c<<<nc, 1>>>(d_c, inc, c0);

  // Evaluate halfoffset points in x and y coordinates
  init_half<<<ttraces, 1>>>(d_scalco, d_gx, d_gy, d_sx, d_sy, d_h);

  for(int cdp_id = 0; cdp_id < ncdps; cdp_id++) {
    int t_id0 = cdp_id > 0 ? ntraces_by_cdp_id[cdp_id-1] : 0;
    int t_idf = ntraces_by_cdp_id[cdp_id];
    int stride = t_idf - t_id0;

    cudaMemcpy(d_cdpsmpl, h_samples + t_id0*ns , sizeof(real)*stride*ns , cudaMemcpyHostToDevice);

    // Compute semblances for each c for each sample
    compute_semblances<<<(ns*nc+NTHREADS-1)/NTHREADS, NTHREADS>>>(
        d_h, d_c, d_cdpsmpl, d_num, d_stt, t_id0, t_idf, idt, dt, tau, w, nc, ns);

    // Get max C for max semblance for each sample on this cdp
    redux_semblances<<<(ns+NTHREADS-1)/NTHREADS, NTHREADS>>>(
        d_num, d_stt, d_ctr, d_str, d_stk, nc, cdp_id, ns);

    number_of_semblances += stride;

#ifdef DEBUG
    std::cout << "Progress: " + std::to_string(cdp_id) + "/" + std::to_string(ncdps) << std::endl;
#endif
  }
  // Gets time at end of computation
  cudaDeviceSynchronize();
  auto end = std::chrono::high_resolution_clock::now();

  // Copy results back to host
  cudaMemcpy(h_ctr, d_ctr, sizeof(int ) * ncdps * ns, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_str, d_str, sizeof(real) * ncdps * ns, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_stk, d_stk, sizeof(real) * ncdps * ns, cudaMemcpyDeviceToHost);

  //
  // END DEVICE REGION
  //

  // Verify
  real* h_c   = (real*) malloc (sizeof(real)*nc      );
  real* h_h   = (real*) malloc (sizeof(real)*ttraces );
  real* h_num = (real*) malloc (sizeof(real)*ns*nc   );
  real* h_stt = (real*) malloc (sizeof(real)*ns*nc   );

  // reference results
   int* r_ctr = (int*) malloc (sizeof(int )*ncdps*ns);
  real* r_str = (real*) malloc (sizeof(real)*ncdps*ns);
  real* r_stk = (real*) malloc (sizeof(real)*ncdps*ns);

  h_init_c(nc, h_c, inc, c0);

  h_init_half(ttraces, h_scalco, h_gx, h_gy, h_sx, h_sy, h_h);

  for(int cdp_id = 0; cdp_id < ncdps; cdp_id++) {
    int t_id0 = cdp_id > 0 ? ntraces_by_cdp_id[cdp_id-1] : 0;
    int t_idf = ntraces_by_cdp_id[cdp_id];

    // Compute semblances for each c for each sample
    h_compute_semblances(
        h_h, h_c, h_samples+t_id0*ns, h_num, h_stt, t_id0, t_idf, idt, dt, tau, w, nc, ns);

    // Get max C for max semblance for each sample on this cdp
    h_redux_semblances(h_num, h_stt, r_ctr, r_str, r_stk, nc, cdp_id, ns);
#ifdef DEBUG
    std::cout << "Progress: " + std::to_string(cdp_id) + "/" + std::to_string(ncdps) << std::endl;
#endif
  }

  int err_ctr = 0, err_str = 0, err_stk = 0;
  for (int i = 0; i < ncdps*ns; i++) {
   if (r_ctr[i] != h_ctr[i]) err_ctr++;
   if (r_str[i] - h_str[i] > 1e-3) err_str++;
   if (r_stk[i] - h_stk[i] > 1e-3) err_stk++;
  }
  float err_ctr_rate = (float)err_ctr / (ncdps * ns);
  float err_str_rate = (float)err_str / (ncdps * ns); 
  float err_stk_rate = (float)err_stk / (ncdps * ns); 
  printf("Error rate: ctr=%e str=%e stk=%e\n",
         err_ctr_rate, err_str_rate, err_stk_rate);

  // Logs stats (semblance-traces per second)
  double time = std::chrono::duration_cast<std::chrono::duration<double>>(end - beg).count();
  double stps = (number_of_semblances / 1e9 ) * (ns * nc / time);
  std::string stats = "Giga semblances traces per second: " + std::to_string(stps);
  LOG(INFO, stats);

#ifdef SAVE
  // Delinearizes data and save it into a *.su file
  for(int i=0; i < ncdps; i++) {
    su_trace ctr_t = gather[i].traces()[0];
    su_trace str_t = gather[i].traces()[0];
    su_trace stk_t = gather[i].traces()[0];

    ctr_t.offset() = 0;
    ctr_t.sx() = ctr_t.gx() = (gather[i].traces()[0].sx() + gather[i].traces()[0].gx()) >> 1;
    ctr_t.sy() = ctr_t.gy() = (gather[i].traces()[0].sy() + gather[i].traces()[0].gy()) >> 1;

    for(int k=0; k < ns; k++) ctr_t.data()[k] = h_ctr[i*ns+k] < 0 ? 0.0f: (c0 + inc * h_ctr[i*ns+k]) / FACTOR;
    str_t.data().assign(h_str + i*ns, h_str + (i+1)*ns);
    stk_t.data().assign(h_stk + i*ns, h_stk + (i+1)*ns);

    ctr_t.fputtr(c_out);
    str_t.fputtr(s_out);
    stk_t.fputtr(stack);
  }
#endif

  cudaFree(d_gx     );
  cudaFree(d_gy     );
  cudaFree(d_sx     );
  cudaFree(d_sy     );
  cudaFree(d_scalco );
  cudaFree(d_cdpsmpl);
  cudaFree(d_h      );
  cudaFree(d_c      );
  cudaFree(d_num    );
  cudaFree(d_stt    );
  cudaFree(d_ctr    );
  cudaFree(d_str    );
  cudaFree(d_stk    );

  free(h_ctr    );
  free(h_str    );
  free(h_stk    );
  free(h_h      );
  free(h_c      );
  free(h_num    );
  free(h_stt    );
  free(r_ctr    );
  free(r_str    );
  free(r_stk    );

  delete [] h_gx              ;
  delete [] h_gy              ;
  delete [] h_sx              ;
  delete [] h_sy              ;
  delete [] h_scalco          ;
  delete [] h_samples         ;
  delete [] ntraces_by_cdp_id ;

  return EXIT_SUCCESS;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/13: parser.cpp
// RELATIVE PATH: cmp-cuda/parser.cpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file parser.inc
 * @date 2015-07-30
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#ifndef PARSER_INC
#define PARSER_INC

////////////////////////////////////////////////////////////////////////////////

#include "parser.hpp"

#include <iostream>

////////////////////////////////////////////////////////////////////////////////

std::map<std::string, std::string> parser::_raw_input;

// map <short_form, (help, type)>
std::map<std::string, std::string> parser::_arguments;

std::string parser::_prog_name;

///////////////////////////////////////////////////////////////////////////////

void parser::add_argument(const std::string& short_form,
        const std::string& help)
{
    parser::_arguments.insert(std::pair<std::string, std::string> (short_form, help));
}

///////////////////////////////////////////////////////////////////////////////

const std::string parser::get(const std::string& arg, bool required)
{
    if(required) {
        if(parser::_arguments.count(arg) && parser::_raw_input.count(arg))
            return parser::_raw_input.find(arg)->second;
        else { // if arg required and not found on CLI, print help
            parser::print_help();
            exit(EXIT_FAILURE);
        }
    }
    else {
        if(parser::_arguments.count(arg) && parser::_raw_input.count(arg))
            return parser::_raw_input.find(arg)->second;
    }
    // If argument not found and not required, return default string
    return DEFAULT_STRING;
}

///////////////////////////////////////////////////////////////////////////////

void parser::parse(int argc, const char** argv)
{
    parser::_prog_name = argv[0];

    if(!(argc%2) || argc == 1) { // argc needs to be even and greater than 1
        parser::print_help();
        exit(EXIT_FAILURE);
    }

    for(int i=1; i < argc; i+=2)
    {
        if(!parser::_arguments.count(argv[i]) || !strcmp(argv[i], "-h") || !strcmp(argv[i+1],"-h")) { // if argument not found, print help
            parser::print_help();
            exit(EXIT_FAILURE);
        }
        // Argument successfuly entered
        parser::_raw_input.insert(std::pair<std::string, std::string>(argv[i], argv[i+1]));
    }
}

///////////////////////////////////////////////////////////////////////////////

void parser::print_help()
{
    std::cout << "Usage: " << parser::_prog_name << " [options]" << std::endl;

    std::cout << "Options: " << std::endl;
    for(auto it: parser::_arguments)
    {
        std::cout << "  " << it.first << ": " << it.second << std::endl;
    }
}

////////////////////////////////////////////////////////////////////////////////

#endif /*! PARSER_INC */

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 5/13: parser.hpp
// RELATIVE PATH: cmp-cuda/parser.hpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file parser.hpp
 * @date 2015-07-30
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#ifndef PARSER_HPP
#define PARSER_HPP

////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <cstring>
#include <utility>
#include <map>

///////////////////////////////////////////////////////////////////////////////

/*! \brief Default string to be returned in case of failure */
#define DEFAULT_STRING "0"

///////////////////////////////////////////////////////////////////////////////

/*! \brief Class for parsing the Command Line Interface */
class parser
{
  public:
    /*!
     * \brief Parses the command line interface
     * */
    static void parse(int argc, const char** argv);

    /*!
     * \brief Adds arguments to be parsed.
     *
     * \param short_form short form of the parameter. Ex: "-t", "-a", etc
     * \param help help for the parameter
     * */
    static void add_argument(const std::string& short_form,
        const std::string& help);

    /*!
     * \brief Gets the value of the argument
     *
     * \param arg short form of the parameter. Ex: "-t", "-a", etc
     * \param required true if parameter is required, false otherwise
     * \return string containing the value passed in CLI. If parameter is
     * not required the DEFAULT_STRING will be returned
     * */
    static const std::string get(const std::string& arg, bool required);

  protected:
    /**
     * \brief Prints the help in CLI
     * */
    static void print_help();

  private:
    /*! \brief map< option, value> */
    static std::map<std::string, std::string> _raw_input;

    /*! \brief map <short_form, help> */
    static std::map<std::string, std::string> _arguments;

    /*! \brief argv[0]; */
    static std::string _prog_name;
};

////////////////////////////////////////////////////////////////////////////////

#endif /*! PARSER_HPP */

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 6/13: reference.cpp
// RELATIVE PATH: cmp-cuda/reference.cpp
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include "utils.hpp"

void
h_init_c(int nc, real *c, real inc, real c0) {
  for (int i = 0; i < nc; i++) c[i] = c0 + inc*i;
}

void
h_init_half(int ttraces, real* scalco, real* gx, real* gy, real* sx, real* sy, real* h) {
  for (int i = 0; i < ttraces; i++) {
    real _s = scalco[i];

    if(-EPSILON < _s && _s < EPSILON) _s = 1.0f;
    else if(_s < 0) _s = 1.0f / _s;

    real hx = (gx[i] - sx[i]) * _s;
    real hy = (gy[i] - sy[i]) * _s;

    h[i] = 0.25f * (hx * hx + hy * hy) / FACTOR;
  }
}

void
h_compute_semblances(const real* __restrict h, 
                     const real* __restrict c, 
                     const real* __restrict samples, 
                     real* __restrict num,
                     real* __restrict stt,
                     int t_id0, 
                     int t_idf,
                     real _idt,
                     real _dt,
                     int _tau,
                     int _w,
                     int nc,
                     int ns) 
{
  for (int i = 0; i< ns*nc; i++) {

    real _den = 0.0f, _ac_linear = 0.0f, _ac_squared = 0.0f;
    real _num[MAX_W],  m = 0.0f;
    int err = 0;
    int t0 = i / nc;
    int c_id = i % nc;

    real _c = c[c_id];
    real _t0 = _dt * t0;
    _t0 *= _t0;

    // start _num with zeros
    for(int j=0; j < _w; j++) _num[j] = 0.0f;

    for(int t_id=t_id0; t_id < t_idf; t_id++) {
      // Evaluate t
      real t = sqrtf(_t0 + _c * h[t_id]) * _idt;

      int it = (int)( t );
      int ittau = it - _tau;
      real x = t - (real)it;

      if(ittau >= 0 && it + _tau + 1 < ns) {
        int k1 = ittau + (t_id-t_id0)*ns;
        real sk1p1 = samples[k1], sk1;

        for(int j=0; j < _w; j++) {
          k1++;
          sk1 = sk1p1;
          sk1p1 = samples[k1];
          // linear interpolation optmized for this problema
          real v = (sk1p1 - sk1) * x + sk1;

          _num[j] += v;
          _den += v * v;
          _ac_linear += v;
        }
        m += 1;
      } else { err++; }
    }

    // Reduction for num
    for(int j=0; j < _w; j++) _ac_squared += _num[j] * _num[j];

    // Evaluate semblances
    if(_den > EPSILON && m > EPSILON && _w > EPSILON && err < 2) {
      num[i] = _ac_squared / (_den * m);
      stt[i] = _ac_linear  / (_w   * m);
    }
    else {
      num[i] = -1.0f;
      stt[i] = -1.0f;
    }
  }
}

////////////////////////////////////////////////////////////////////////////////

void
h_redux_semblances(const real* __restrict num, 
                   const real* __restrict  stt, 
                   int*  __restrict ctr, 
                   real* __restrict str, 
                   real* __restrict stk,
                   const int nc, 
                   const int cdp_id,
                   const int ns) 
{
  for(int t0 = 0; t0 < ns; t0++)
  {
    real max_sem = 0.0f;
    int max_c = -1;

    for(int it=t0*nc; it < (t0+1)*nc ; it++) {
      real _num = num[it];
      if(_num > max_sem) {
        max_sem = _num;
        max_c = it;
      }
    }

    ctr[cdp_id*ns + t0] = max_c % nc;
    str[cdp_id*ns + t0] = max_sem;
    stk[cdp_id*ns + t0] = max_c > -1 ? stt[max_c] : 0;
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 7/13: su_cdp.cpp
// RELATIVE PATH: cmp-cuda/su_cdp.cpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file su_cdp.hpp
 * @date 2017-03-05
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#include "su_cdp.hpp"

#include "log.hpp"

#include <climits>

////////////////////////////////////////////////////////////////////////////////

su_cdp::su_cdp() : _cdp(INT_MIN), _traces(0) {

}

////////////////////////////////////////////////////////////////////////////////

void su_cdp::push_back(const su_trace& trace) {
  if(_cdp == INT_MIN) _cdp = trace.cdp();
  else if(_cdp != trace.cdp()) LOG(FAIL, "CDPs do not match");

  _cdp = trace.cdp();
  _traces.push_back(trace);
}

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 8/13: su_cdp.hpp
// RELATIVE PATH: cmp-cuda/su_cdp.hpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file su_cdp.hpp
 * @date 2017-03-05
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#ifndef SU_CDP_HPP
#define SU_CDP_HPP

////////////////////////////////////////////////////////////////////////////////

#include "su_trace.hpp"

#include <vector>

////////////////////////////////////////////////////////////////////////////////

class su_cdp {
  private:
    std::vector<su_trace> _traces;
    int _cdp;

  public:
    su_cdp();

    void push_back(const su_trace& trace);
    inline size_t size() { return _traces.size(); }

    inline const std::vector<su_trace>& traces() const { return _traces; }

    inline int& cdp() { return _cdp; }

    inline bool operator==(const su_cdp& other) const {
      return this->_traces.size() == other.traces().size();
    }

    inline bool operator<(const su_cdp& other) const {
      return _traces.size() > other.traces().size();
    }
};

////////////////////////////////////////////////////////////////////////////////

#endif /*! SU_CDP_HPP */

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 9/13: su_gather.cpp
// RELATIVE PATH: cmp-cuda/su_gather.cpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file su_gather.cpp
 * @date 2017-03-06
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#include "su_gather.hpp"

#include "log.hpp"
#include "su_trace.hpp"

#include <algorithm>
#include <cassert>

////////////////////////////////////////////////////////////////////////////////

su_gather::su_gather(std::string& file_path, int aph, int nc) :
  _ttraces(0), _nos(0), _ns(-1), _ntrs(0)
{
  std::ifstream file(file_path, std::ios::binary);
  int min_ns = -1, max_ns = -1, max_ntrs = 0;
  std::map<int, su_cdp> traces_by_cdp;

//  su_trace tr;
//  for(int i=0; i < 50; i++) {
//    tr.fgettr(file);
  for(su_trace tr; tr.fgettr(file);) {
    real hx = tr.halfoffset_x();
    real hy = tr.halfoffset_y();

    if (hx*hx + hy*hy > aph*aph) continue;
    if (min_ns < 1) min_ns = tr.ns(); // First trace.
    if (max_ns < 1) max_ns = tr.ns(); // First trace.
    if (min_ns > tr.ns()) min_ns = tr.ns();
    if (max_ns < tr.ns()) max_ns = tr.ns();

    traces_by_cdp[tr.cdp()].push_back(tr);
    max_ntrs = max_ntrs < traces_by_cdp[tr.cdp()].size() ? traces_by_cdp[tr.cdp()].size() : max_ntrs;
  }
  assert(min_ns == max_ns);

  this->_ns = max_ns;
  this->_ntrs = max_ntrs & 0x1 ? max_ntrs + 1 : max_ntrs;

  _cdps.reserve(traces_by_cdp.size());
  for(auto& cdp: traces_by_cdp) {
    _cdps.push_back(cdp.second);
    _ttraces += cdp.second.traces().size();
  }
  this->_nos = _ttraces * _ns * nc;

  std::sort(_cdps.begin(), _cdps.end());
}

////////////////////////////////////////////////////////////////////////////////

void su_gather::linearize(int*& ntraces_by_cdp_id, real *&samples, real &dt, real* &gx, real* &gy, real* &sx, real* &sy, real* &scalco, int nc) {
  gx = new real[_ttraces];
  gy = new real[_ttraces];
  sx = new real[_ttraces];
  sy = new real[_ttraces];
  scalco = new real[_ttraces];
  samples = new real[_ttraces * _ns];
  ntraces_by_cdp_id = new int[_cdps.size()];

  dt = _cdps[0].traces()[0].dt();

  int n_traces = 0;
  for(int i=0; i < _cdps.size(); i++) {
    ntraces_by_cdp_id[i] = _cdps[i].traces().size();
    ntraces_by_cdp_id[i] += (i > 0) ? ntraces_by_cdp_id[i-1] : 0;

    for(int j=0; j < _cdps[i].traces().size(); j++, n_traces++) {
      assert(n_traces < _ttraces);

      const su_trace& tr = _cdps[i].traces()[j];

      gx[n_traces] = tr.gx();
      gy[n_traces] = tr.gy();
      sx[n_traces] = tr.sx();
      sy[n_traces] = tr.sy();
      scalco[n_traces] = tr.scalco();

      for(int k=0; k < _ns; k++) {
        assert(tr.data().size() == _ns);
        samples[n_traces*_ns + k] = tr.data()[k];
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 10/13: su_gather.hpp
// RELATIVE PATH: cmp-cuda/su_gather.hpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file su_gather.hpp
 * @date 2017-03-06
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#ifndef SU_GATHER_HPP
#define SU_GATHER_HPP

////////////////////////////////////////////////////////////////////////////////

#include "su_cdp.hpp"

#include "utils.hpp"

#include <map>

////////////////////////////////////////////////////////////////////////////////

class su_gather {
  private:
    std::vector<su_cdp> _cdps; // traces grouped by cdp, sorted by traces size
    int _ns;                   // total number of samples
    int _ntrs;
    int _nos;                  // total number of semblances
    int _ttraces;              // total number of traces

  public:
    su_gather(std::string& bin_file_path, int aph, int nc);

    inline int ns()      { return _ns;                }
    inline int ntrs()    { return _ntrs;              }
    inline int nos()     { return _nos;               }
    inline int ttraces() { return _ttraces;           }
    inline int ncdps()   { return _cdps.size();       }

    inline const su_cdp& operator[](int i) const { return _cdps[i]; }
    inline const std::vector<su_cdp>& operator()() const { return _cdps; }

    void linearize(int* &ntraces_by_cdp_id ,real* & samples, real &dt, real *&gx, real *&gy, real *&sx, real *&sy, real *&scalco, int nc);
};

////////////////////////////////////////////////////////////////////////////////

#endif /*! SU_GATHER_HPP */

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 11/13: su_trace.cpp
// RELATIVE PATH: cmp-cuda/su_trace.cpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file su.cpp
 * @date 2017-03-05
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#include "su_trace.hpp"
#include "log.hpp"

#include <cassert>
#include <cstdlib>
#include <cmath>

////////////////////////////////////////////////////////////////////////////////

su_trace::su_trace(int ns): _ns(ns), _data(ns) {
}

////////////////////////////////////////////////////////////////////////////////

bool su_trace::fgettr(std::ifstream& file) {
  assert(file);

  if(file.read((char*)this, SU_HEADER_SIZE).eof())
    return false;

  this->_data.resize(this->_ns);

  if(file.read((char*)this->_data.data(), this->_ns * sizeof(float)).eof()) {
    LOG(FAIL, "Bad input data");
    return false;
  }

  return true;
}

////////////////////////////////////////////////////////////////////////////////

void su_trace::fputtr(std::ofstream& file) {
  assert(file);

  file.exceptions(std::ofstream::failbit | std::ofstream::badbit);

  try {
    file.write((char*)this, SU_HEADER_SIZE);
    file.write((char*)this->_data.data(), this->_ns * sizeof(float));
  } catch(const std::ios_base::failure& fail) {
    LOG(FAIL, fail.what());
  }
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::halfoffset() {
  float hx = (float)(this->_gx - this->_sx) * 0.5;
  float hy = (float)(this->_gy - this->_sy) * 0.5;
  return std::sqrt(hx * hx + hy * hy);
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::halfoffset_x() {
  return this->fscalco() * (this->_gx - this->_sx) * 0.5;
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::halfoffset_y() {
  return this->fscalco() * (this->_gy - this->_sy) * 0.5;
}

////////////////////////////////////////////////////////////////////////////////

float su_trace::fscalco() const {
	if (this->_scalco == 0) return 1;
	if (this->_scalco > 0 ) return this->_scalco;

	return 1.0f / this->_scalco;
}

////////////////////////////////////////////////////////////////////////////////

su_trace& su_trace::operator=(const su_trace& other) {
  _tracl =    other.tracl();
  _tracr =    other.tracr();
  _fldr =     other.fldr();
  _tracf =    other.tracf();
  _ep =       other.ep();
  _cdp =      other.cdp();
  _cdpt =     other.cdpt();
  _trid =     other.trid();
  _nvs =      other.nvs();
  _nhs =      other.nhs();
  _duse =     other.duse();
  _offset =   other.offset();
  _gelev =    other.gelev();
  _selev =    other.selev();
  _sdepth =   other.sdepth();
  _gdel =     other.gdel();
  _sdel =     other.sdel();
  _swdep =    other.swdep();
  _gwdep =    other.gwdep();
  _scalel =   other.scalel();
  _sx =       other.sx();
  _sy =       other.sy();
  _gx =       other.gx();
  _gy =       other.gy();
  _counit =   other.counit();
  _wevel =    other.wevel();
  _swevel =   other.swevel();
  _sut =      other.sut();
  _gut =      other.gut();
  _sstat =    other.sstat();
  _gstat =    other.gstat();
  _tstat =    other.tstat();
  _laga =     other.laga();
  _lagb =     other.lagb();
  _delrt =    other.delrt();
  _muts =     other.muts();
  _mute =     other.mute();
  _ns =       other.ns();
  _dt =       other.dt();
  _gain =     other.gain();
  _igc =      other.igc();
  _igi =      other.igi();
  _corr =     other.corr();
  _sfs =      other.sfs();
  _sfe =      other.sfe();
  _slen =     other.slen();
  _styp =     other.styp();
  _stas =     other.stas();
  _stae =     other.stae();
  _tatyp =    other.tatyp();
  _afilf =    other.afilf();
  _afils =    other.afils();
  _nofilf =   other.nofilf();
  _nofils =   other.nofils();
  _lcf =      other.lcf();
  _hcf =      other.hcf();
  _lcs =      other.lcs();
  _hcs =      other.hcs();
  _year =     other.year();
  _day =      other.day();
  _hour =     other.hour();
  _minute =   other.minute();
  _sec =      other.sec();
  _timbas =   other.timbas();
  _trwf =     other.trwf();
  _grnors =   other.grnors();
  _grnofr =   other.grnofr();
  _grnlof =   other.grnlof();
  _gaps =     other.gaps();
  _otrav =    other.otrav();
  _d1 =       other.d1();
  _f1 =       other.f1();
  _d2 =       other.d2();
  _f2 =       other.f2();
  _ungpow =   other.ungpow();
  _unscale =  other.unscale();
  _ntr =      other.ntr();
  _mark =     other.mark();
  _shortpad = other.shortpad();

  this->_data.resize(this->_ns);

  return *(this);
}

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 12/13: su_trace.hpp
// RELATIVE PATH: cmp-cuda/su_trace.hpp
////////////////////////////////////////////////////////////////////////////////

///////////////////////////////////////////////////////////////////////////////
/**
 * @file su.hpp
 * @date 2017-03-05
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#ifndef SU_HPP
#define SU_HPP

////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <vector>
#include <fstream>

////////////////////////////////////////////////////////////////////////////////

class su_trace;

////////////////////////////////////////////////////////////////////////////////

#define SU_HEADER_SIZE ((unsigned long)&(((su_trace*)0)->_data))

////////////////////////////////////////////////////////////////////////////////

class su_trace {
  private:
    int _tracl;
    int _tracr;
    int _fldr;
    int _tracf;
    int _ep;
    int _cdp;
    int _cdpt;
    short _trid;
    short _nvs;
    short _nhs;
    short _duse;
    int _offset;
    int _gelev;
    int _selev;
    int _sdepth;
    int _gdel;
    int _sdel;
    int _swdep;
    int _gwdep;
    short _scalel;
    short _scalco;
    int _sx;
    int _sy;
    int _gx;
    int _gy;
    short _counit;
    short _wevel;
    short _swevel;
    short _sut;
    short _gut;
    short _sstat;
    short _gstat;
    short _tstat;
    short _laga;
    short _lagb;
    short _delrt;
    short _muts;
    short _mute;
    unsigned short _ns;
    unsigned short _dt;
    short _gain;
    short _igc;
    short _igi;
    short _corr;
    short _sfs;
    short _sfe;
    short _slen;
    short _styp;
    short _stas;
    short _stae;
    short _tatyp;
    short _afilf;
    short _afils;
    short _nofilf;
    short _nofils;
    short _lcf;
    short _hcf;
    short _lcs;
    short _hcs;
    short _year;
    short _day;
    short _hour;
    short _minute;
    short _sec;
    short _timbas;
    short _trwf;
    short _grnors;
    short _grnofr;
    short _grnlof;
    short _gaps;
    short _otrav;
    float _d1;
    float _f1;
    float _d2;
    float _f2;
    float _ungpow;
    float _unscale;
    int _ntr;
    short _mark;
    short _shortpad;
    short _unass[14];
    std::vector<float> _data;

  public:
    su_trace(int ns = 0);

    bool fgettr(std::ifstream& bin_file);
    void fputtr(std::ofstream& bin_file);

    float source_x();
    float source_y();

    float receiver_x();
    float receiver_y();

    float halfoffset();
    float halfoffset_x();
    float halfoffset_y();

    float fscalco() const;
    inline short scalco() const { return _scalco; }

    su_trace& operator=(const su_trace& other);

    std::vector<float>& data() { return _data; }
    const std::vector<float>& data() const { return _data; }

    inline int  & tracl()      { return _tracl;    }
    inline int  & tracr()      { return _tracr;    }
    inline int  & fldr()       { return _fldr;     }
    inline int  & tracf()      { return _tracf;    }
    inline int  & ep()         { return _ep;       }
    inline int  & cdp()        { return _cdp;      }
    inline int  & cdpt()       { return _cdpt;     }
    inline short& trid()       { return _trid;     }
    inline short& nvs()        { return _nvs;      }
    inline short& nhs()        { return _nhs;      }
    inline short& duse()       { return _duse;     }
    inline int  & offset()     { return _offset;   }
    inline int  & gelev()      { return _gelev;    }
    inline int  & selev()      { return _selev;    }
    inline int  & sdepth()     { return _sdepth;   }
    inline int  & gdel()       { return _gdel;     }
    inline int  & sdel()       { return _sdel;     }
    inline int  & swdep()      { return _swdep;    }
    inline int  & gwdep()      { return _gwdep;    }
    inline short& scalel()     { return _scalel;   }
    inline int  & sx()         { return _sx;       }
    inline int  & sy()         { return _sy;       }
    inline int  & gx()         { return _gx;       }
    inline int  & gy()         { return _gy;       }
    inline short& counit()     { return _counit;   }
    inline short& wevel()      { return _wevel;    }
    inline short& swevel()     { return _swevel;   }
    inline short& sut()        { return _sut;      }
    inline short& gut()        { return _gut;      }
    inline short& sstat()      { return _sstat;    }
    inline short& gstat()      { return _gstat;    }
    inline short& tstat()      { return _tstat;    }
    inline short& laga()       { return _laga;     }
    inline short& lagb()       { return _lagb;     }
    inline short& delrt()      { return _delrt;    }
    inline short& muts()       { return _muts;     }
    inline short& mute()       { return _mute;     }
    inline unsigned short& ns()         { return _ns;       }
    inline unsigned short& dt()         { return _dt;       }
    inline short& gain()       { return _gain;     }
    inline short& igc()        { return _igc;      }
    inline short& igi()        { return _igi;      }
    inline short& corr()       { return _corr;     }
    inline short& sfs()        { return _sfs;      }
    inline short& sfe()        { return _sfe;      }
    inline short& slen()       { return _slen;     }
    inline short& styp()       { return _styp;     }
    inline short& stas()       { return _stas;     }
    inline short& stae()       { return _stae;     }
    inline short& tatyp()      { return _tatyp;    }
    inline short& afilf()      { return _afilf;    }
    inline short& afils()      { return _afils;    }
    inline short& nofilf()     { return _nofilf;   }
    inline short& nofils()     { return _nofils;   }
    inline short& lcf()        { return _lcf;      }
    inline short& hcf()        { return _hcf;      }
    inline short& lcs()        { return _lcs;      }
    inline short& hcs()        { return _hcs;      }
    inline short& year()       { return _year;     }
    inline short& day()        { return _day;      }
    inline short& hour()       { return _hour;     }
    inline short& minute()     { return _minute;   }
    inline short& sec()        { return _sec;      }
    inline short& timbas()     { return _timbas;   }
    inline short& trwf()       { return _trwf;     }
    inline short& grnors()     { return _grnors;   }
    inline short& grnofr()     { return _grnofr;   }
    inline short& grnlof()     { return _grnlof;   }
    inline short& gaps()       { return _gaps;     }
    inline short& otrav()      { return _otrav;    }
    inline float& d1()         { return _d1;       }
    inline float& f1()         { return _f1;       }
    inline float& d2()         { return _d2;       }
    inline float& f2()         { return _f2;       }
    inline float& ungpow()     { return _ungpow;   }
    inline float& unscale()    { return _unscale;  }
    inline int  & ntr()        { return _ntr;      }
    inline short& mark()       { return _mark;     }
    inline short& shortpad()   { return _shortpad; }

    inline const int  & tracl()    const { return _tracl;    }
    inline const int  & tracr()    const { return _tracr;    }
    inline const int  & fldr()     const { return _fldr;     }
    inline const int  & tracf()    const { return _tracf;    }
    inline const int  & ep()       const { return _ep;       }
    inline const int  & cdp()      const { return _cdp;      }
    inline const int  & cdpt()     const { return _cdpt;     }
    inline const short& trid()     const { return _trid;     }
    inline const short& nvs()      const { return _nvs;      }
    inline const short& nhs()      const { return _nhs;      }
    inline const short& duse()     const { return _duse;     }
    inline const int  & offset()   const { return _offset;   }
    inline const int  & gelev()    const { return _gelev;    }
    inline const int  & selev()    const { return _selev;    }
    inline const int  & sdepth()   const { return _sdepth;   }
    inline const int  & gdel()     const { return _gdel;     }
    inline const int  & sdel()     const { return _sdel;     }
    inline const int  & swdep()    const { return _swdep;    }
    inline const int  & gwdep()    const { return _gwdep;    }
    inline const short& scalel()   const { return _scalel;   }
    inline const int  & sx()       const { return _sx;       }
    inline const int  & sy()       const { return _sy;       }
    inline const int  & gx()       const { return _gx;       }
    inline const int  & gy()       const { return _gy;       }
    inline const short& counit()   const { return _counit;   }
    inline const short& wevel()    const { return _wevel;    }
    inline const short& swevel()   const { return _swevel;   }
    inline const short& sut()      const { return _sut;      }
    inline const short& gut()      const { return _gut;      }
    inline const short& sstat()    const { return _sstat;    }
    inline const short& gstat()    const { return _gstat;    }
    inline const short& tstat()    const { return _tstat;    }
    inline const short& laga()     const { return _laga;     }
    inline const short& lagb()     const { return _lagb;     }
    inline const short& delrt()    const { return _delrt;    }
    inline const short& muts()     const { return _muts;     }
    inline const short& mute()     const { return _mute;     }
    inline const unsigned short& ns()       const { return _ns;       }
    inline const unsigned short& dt()       const { return _dt;       }
    inline const short& gain()     const { return _gain;     }
    inline const short& igc()      const { return _igc;      }
    inline const short& igi()      const { return _igi;      }
    inline const short& corr()     const { return _corr;     }
    inline const short& sfs()      const { return _sfs;      }
    inline const short& sfe()      const { return _sfe;      }
    inline const short& slen()     const { return _slen;     }
    inline const short& styp()     const { return _styp;     }
    inline const short& stas()     const { return _stas;     }
    inline const short& stae()     const { return _stae;     }
    inline const short& tatyp()    const { return _tatyp;    }
    inline const short& afilf()    const { return _afilf;    }
    inline const short& afils()    const { return _afils;    }
    inline const short& nofilf()   const { return _nofilf;   }
    inline const short& nofils()   const { return _nofils;   }
    inline const short& lcf()      const { return _lcf;      }
    inline const short& hcf()      const { return _hcf;      }
    inline const short& lcs()      const { return _lcs;      }
    inline const short& hcs()      const { return _hcs;      }
    inline const short& year()     const { return _year;     }
    inline const short& day()      const { return _day;      }
    inline const short& hour()     const { return _hour;     }
    inline const short& minute()   const { return _minute;   }
    inline const short& sec()      const { return _sec;      }
    inline const short& timbas()   const { return _timbas;   }
    inline const short& trwf()     const { return _trwf;     }
    inline const short& grnors()   const { return _grnors;   }
    inline const short& grnofr()   const { return _grnofr;   }
    inline const short& grnlof()   const { return _grnlof;   }
    inline const short& gaps()     const { return _gaps;     }
    inline const short& otrav()    const { return _otrav;    }
    inline const float& d1()       const { return _d1;       }
    inline const float& f1()       const { return _f1;       }
    inline const float& d2()       const { return _d2;       }
    inline const float& f2()       const { return _f2;       }
    inline const float& ungpow()   const { return _ungpow;   }
    inline const float& unscale()  const { return _unscale;  }
    inline const int  & ntr()      const { return _ntr;      }
    inline const short& mark()     const { return _mark;     }
    inline const short& shortpad() const { return _shortpad; }
};

////////////////////////////////////////////////////////////////////////////////

#endif /*! SU_HPP */

////////////////////////////////////////////////////////////////////////////////



////////////////////////////////////////////////////////////////////////////////
// FILE 13/13: utils.hpp
// RELATIVE PATH: cmp-cuda/utils.hpp
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
/**
 * @file utils.hpp
 * @date 2017-03-04
 * @author Tiago Lobato Gimenes    (tlgimenes@gmail.com)
 *
 * @copyright
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
////////////////////////////////////////////////////////////////////////////////

#ifndef UTILS_HPP
#define UTILS_HPP

////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <vector>

////////////////////////////////////////////////////////////////////////////////

//#define DOUBLE

////////////////////////////////////////////////////////////////////////////////

#ifdef DOUBLE
#define real double
#else
#define real float
#endif /* Real */

#define MAX_W 16

#define EPSILON 1e-13

#define FACTOR 1e6

#define NTHREADS 128

void
h_init_c(int nc, real *c, real inc, real c0) ;
void
h_init_half(int ttraces, real* scalco, real* gx, real* gy, real* sx, real* sy, real* h) ;
void
h_compute_semblances(const real* __restrict h, 
                     const real* __restrict c, 
                     const real* __restrict samples, 
                     real* __restrict num,
                     real* __restrict stt,
                     int t_id0, 
                     int t_idf,
                     real _idt,
                     real _dt,
                     int _tau,
                     int _w,
                     int nc,
                     int ns);
void
h_redux_semblances(const real* __restrict num, 
                   const real* __restrict  stt, 
                   int*  __restrict ctr, 
                   real* __restrict str, 
                   real* __restrict stk,
                   const int nc, 
                   const int cdp_id,
                   const int ns) ;

#endif /*! UTILS_HPP */

////////////////////////////////////////////////////////////////////////////////


