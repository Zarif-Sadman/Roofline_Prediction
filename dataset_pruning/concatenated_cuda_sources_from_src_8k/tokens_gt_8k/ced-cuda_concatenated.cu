================================================================================
PROGRAM: ced-cuda
SOURCE FILES: 6
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/6: kernel.h
// RELATIVE PATH: ced-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __KERNEL
#define __KERNEL
#include <vector>
#include <algorithm>
#include <string.h>
#ifdef CHAI_OPENCV
#include "opencv2/imgproc/imgproc.hpp"
#include <opencv2/highgui/highgui.hpp>
#endif

void run_cpu_threads(unsigned char *buffer0, unsigned char *buffer1, 
		unsigned char *theta, int rows, int cols, int num_threads, int t_index);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/6: kernel_reference.cu
// RELATIVE PATH: ced-cuda/kernel_reference.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include "kernel.h"
#include <math.h>
#include <thread>
#include <vector>
#include <algorithm>

float gaus[3][3] = {{0.0625, 0.125, 0.0625}, {0.1250, 0.250, 0.1250}, {0.0625, 0.125, 0.0625}};
// Some of the available convolution kernels
int sobx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
int soby[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
// CPU threads--------------------------------------------------------------------------------------
void run_cpu_threads(unsigned char *buffer0, unsigned char *buffer1, unsigned char *theta, int rows, int cols,
    int num_threads, int t_index) {

    // GAUSSIAN KERNEL
    std::vector<std::thread> cpu_threads;
    for(int k = 0; k < num_threads; k++) {
        cpu_threads.push_back(std::thread([=]() {

            unsigned char *data = buffer0;
            unsigned char *out  = buffer1;
            for(int row = k + 1; row < rows - 1; row += num_threads) {
                for(int col = 1; col < cols - 1; col++) {
                    int sum = 0;
                    int pos = row * cols + col;

                    for(int i = 0; i < 3; i++) {
                        for(int j = 0; j < 3; j++) {
                            sum += gaus[i][j] * data[(i + row + -1) * cols + (j + col + -1)];
                        }
                    }

                    out[pos] = std::min(255, std::max(0, sum));
                }
            }

        }));
    }
    std::for_each(cpu_threads.begin(), cpu_threads.end(), [](std::thread &t) { t.join(); });

    // SOBEL KERNEL
    std::vector<std::thread> cpu_threads_sobel;
    for(int k = 0; k < num_threads; k++) {
        cpu_threads_sobel.push_back(std::thread([=]() {

            unsigned char *data = buffer1;
            unsigned char *out  = buffer0;
            // collect sums separately. we're storing them into floats because that
            // is what hypot and atan2 will expect.
            const float PI = 3.14159265;
            for(int row = k + 1; row < rows - 1; row += num_threads) {
                for(int col = 1; col < cols - 1; col++) {
                    float sumx = 0, sumy = 0, angle = 0;
                    int   pos = row * cols + col;

                    // find x and y derivatives
                    for(int i = 0; i < 3; i++) {
                        for(int j = 0; j < 3; j++) {
                            sumx += sobx[i][j] * data[(i + row + -1) * cols + (j + col + -1)];
                            sumy += soby[i][j] * data[(i + row + -1) * cols + (j + col + -1)];
                        }
                    }

                    // The output is now the square root of their squares, but they are
                    // constrained to 0 <= value <= 255. Note that hypot is a built in function
                    // defined as: hypot(x,y) = sqrt(x*x, y*y).
                    out[pos] = std::min(255, std::max(0, (int)hypot(sumx, sumy)));
                    // Compute the direction angle theta in radians
                    // atan2 has a range of (-PI, PI) degrees
                    angle = atan2(sumy, sumx);

                    // If the angle is negative,
                    // shift the range to (0, 2PI) by adding 2PI to the angle,
                    // then perform modulo operation of 2PI
                    if(angle < 0) {
                        angle = fmod((angle + 2 * PI), (2 * PI));
                    }

                    // Round the angle to one of four possibilities: 0, 45, 90, 135 degrees
                    // then store it in the theta buffer at the proper position
                    if(angle <= PI / 8)
                        theta[pos] = 0;
                    else if(angle <= 3 * PI / 8)
                        theta[pos] = 45;
                    else if(angle <= 5 * PI / 8)
                        theta[pos] = 90;
                    else if(angle <= 7 * PI / 8)
                        theta[pos] = 135;
                    else if(angle <= 9 * PI / 8)
                        theta[pos] = 0;
                    else if(angle <= 11 * PI / 8)
                        theta[pos] = 45;
                    else if(angle <= 13 * PI / 8)
                        theta[pos] = 90;
                    else if(angle <= 15 * PI / 8)
                        theta[pos] = 135;
                    else
                        theta[pos] = 0; // (angle <= 16*PI/8)
                }
            }

        }));
    }
    std::for_each(cpu_threads_sobel.begin(), cpu_threads_sobel.end(), [](std::thread &t) { t.join(); });

    // NON-MAXIMUM SUPPRESSION KERNEL
    std::vector<std::thread> cpu_threads_nonmax;
    for(int k = 0; k < num_threads; k++) {
        cpu_threads_nonmax.push_back(std::thread([=]() {

            unsigned char *data = buffer0;
            unsigned char *out  = buffer1;
            for(int row = k + 1; row < rows - 1; row += num_threads) {
                for(int col = 1; col < cols - 1; col++) {
                    // These variables are offset by one to avoid seg. fault errors
                    // As such, this kernel ignores the outside ring of pixels

                    // The following variables are used to address the matrices more easily
                    const size_t POS = row * cols + col;
                    const size_t N   = (row - 1) * cols + col;
                    const size_t NE  = (row - 1) * cols + (col + 1);
                    const size_t E   = row * cols + (col + 1);
                    const size_t SE  = (row + 1) * cols + (col + 1);
                    const size_t S   = (row + 1) * cols + col;
                    const size_t SW  = (row + 1) * cols + (col - 1);
                    const size_t W   = row * cols + (col - 1);
                    const size_t NW  = (row - 1) * cols + (col - 1);

                    switch(theta[POS]) {
                    // A gradient angle of 0 degrees = an edge that is North/South
                    // Check neighbors to the East and West
                    case 0:
                        // supress me if my neighbor has larger magnitude
                        if(data[POS] <= data[E] || data[POS] <= data[W]) {
                            out[POS] = 0;
                        }
                        // otherwise, copy my value to the output buffer
                        else {
                            out[POS] = data[POS];
                        }
                        break;

                    // A gradient angle of 45 degrees = an edge that is NW/SE
                    // Check neighbors to the NE and SW
                    case 45:
                        // supress me if my neighbor has larger magnitude
                        if(data[POS] <= data[NE] || data[POS] <= data[SW]) {
                            out[POS] = 0;
                        }
                        // otherwise, copy my value to the output buffer
                        else {
                            out[POS] = data[POS];
                        }
                        break;

                    // A gradient angle of 90 degrees = an edge that is E/W
                    // Check neighbors to the North and South
                    case 90:
                        // supress me if my neighbor has larger magnitude
                        if(data[POS] <= data[N] || data[POS] <= data[S]) {
                            out[POS] = 0;
                        }
                        // otherwise, copy my value to the output buffer
                        else {
                            out[POS] = data[POS];
                        }
                        break;

                    // A gradient angle of 135 degrees = an edge that is NE/SW
                    // Check neighbors to the NW and SE
                    case 135:
                        // supress me if my neighbor has larger magnitude
                        if(data[POS] <= data[NW] || data[POS] <= data[SE]) {
                            out[POS] = 0;
                        }
                        // otherwise, copy my value to the output buffer
                        else {
                            out[POS] = data[POS];
                        }
                        break;

                    default: out[POS] = data[POS]; break;
                    }
                }
            }

        }));
    }
    std::for_each(cpu_threads_nonmax.begin(), cpu_threads_nonmax.end(), [](std::thread &t) { t.join(); });

    // HYSTERESIS KERNEL
    std::vector<std::thread> cpu_threads_hyst;
    for(int k = 0; k < num_threads; k++) {
        cpu_threads_hyst.push_back(std::thread([=]() {

            unsigned char *data = buffer1;
            unsigned char *out  = buffer0;
            // Establish our high and low thresholds as floats
            float        lowThresh  = 10;
            float        highThresh = 70;
            const size_t EDGE       = 255;
            for(int row = k + 1; row < rows - 1; row += num_threads) {
                for(int col = 1; col < cols - 1; col++) {
                    size_t pos = row * cols + col;

                    if(data[pos] >= highThresh)
                        out[pos] = EDGE;
                    else if(data[pos] <= lowThresh)
                        out[pos] = 0;
                    else {
                        float med = (highThresh + lowThresh) / 2;

                        if(data[pos] >= med)
                            out[pos] = EDGE;
                        else
                            out[pos] = 0;
                    }
                }
            }

        }));
    }
    std::for_each(cpu_threads_hyst.begin(), cpu_threads_hyst.end(), [](std::thread &t) { t.join(); });
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/6: main.cpp
// RELATIVE PATH: ced-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */
#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>

#include <unistd.h>
#include <thread>
#include <assert.h>
#include "kernel.h"
#include "support/partitioner.h"
#include "support/verify.h"

dpct::constant_memory<float, 1> gaus(sycl::range<1>(9),
                                     {0.0625f, 0.125f, 0.0625f, 0.1250f, 0.250f,
                                      0.1250f, 0.0625f, 0.125f, 0.0625f});
dpct::constant_memory<int, 1> sobx(sycl::range<1>(9),
                                   {-1, 0, 1, -2, 0, 2, -1, 0, 1});
dpct::constant_memory<int, 1> soby(sycl::range<1>(9),
                                   {-1, -2, -1, 0, 0, 0, 1, 2, 1});

// https://github.com/smskelley/canny-opencl
// Gaussian Kernel
// data: image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out: image output data (8B1C)
void 
gaussian_kernel(const unsigned char *data, unsigned char *out, const int rows, const int cols,
                sycl::nd_item<3> item_ct1, uint8_t *dpct_local, float *gaus) {

    auto l_mem = (int *)dpct_local;
    int* l_data = l_mem;

    const int L_SIZE = item_ct1.get_local_range().get(2);
    int sum         = 0;
    const int l_row = item_ct1.get_local_id(1) + 1;
    const int l_col = item_ct1.get_local_id(2) + 1;
    const int g_row =
        item_ct1.get_group(1) * item_ct1.get_local_range().get(1) + l_row;
    const int g_col =
        item_ct1.get_group(2) * item_ct1.get_local_range().get(2) + l_col;

    const int pos = g_row * cols + g_col;

    // copy to local
    l_data[l_row * (L_SIZE + 2) + l_col] = data[pos];

    // top most row
    if(l_row == 1) {
        l_data[0 * (L_SIZE + 2) + l_col] = data[pos - cols];
        // top left
        if(l_col == 1)
            l_data[0 * (L_SIZE + 2) + 0] = data[pos - cols - 1];

        // top right
        else if(l_col == L_SIZE)
            l_data[0 * (L_SIZE + 2) + L_SIZE + 1] = data[pos - cols + 1];
    }
    // bottom most row
    else if(l_row == L_SIZE) {
        l_data[(L_SIZE + 1) * (L_SIZE + 2) + l_col] = data[pos + cols];
        // bottom left
        if(l_col == 1)
            l_data[(L_SIZE + 1) * (L_SIZE + 2) + 0] = data[pos + cols - 1];

        // bottom right
        else if(l_col == L_SIZE)
            l_data[(L_SIZE + 1) * (L_SIZE + 2) + L_SIZE + 1] = data[pos + cols + 1];
    }

    if(l_col == 1)
        l_data[l_row * (L_SIZE + 2) + 0] = data[pos - 1];
    else if(l_col == L_SIZE)
        l_data[l_row * (L_SIZE + 2) + L_SIZE + 1] = data[pos + 1];

    item_ct1.barrier();

    for(int i = 0; i < 3; i++) {
        for(int j = 0; j < 3; j++) {
            sum += gaus[i*3+j] * l_data[(i + l_row - 1) * (L_SIZE + 2) + j + l_col - 1];
        }
    }

    out[pos] = sycl::min(255, sycl::max(0, sum));
}

// Sobel kernel. Apply sobx and soby separately, then find the sqrt of their
//               squares.
// data:  image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out:   image output data (8B1C)
// theta: angle output data
void 
sobel_kernel(const unsigned char *data, unsigned char *out, unsigned char *theta, const int rows, const int cols,
             sycl::nd_item<3> item_ct1, uint8_t *dpct_local, int *sobx,
             int *soby) {

    auto l_mem = (int *)dpct_local;
    int* l_data = l_mem;

    // collect sums separately. we're storing them into floats because that
    // is what hypot and atan2 will expect.
    const int L_SIZE = item_ct1.get_local_range().get(2);
    const float PI    = 3.14159265f;
    const int l_row = item_ct1.get_local_id(1) + 1;
    const int l_col = item_ct1.get_local_id(2) + 1;
    const int g_row =
        item_ct1.get_group(1) * item_ct1.get_local_range().get(1) + l_row;
    const int g_col =
        item_ct1.get_group(2) * item_ct1.get_local_range().get(2) + l_col;

    const int pos = g_row * cols + g_col;

    // copy to local
    l_data[l_row * (L_SIZE + 2) + l_col] = data[pos];

    // top most row
    if(l_row == 1) {
        l_data[0 * (L_SIZE + 2) + l_col] = data[pos - cols];
        // top left
        if(l_col == 1)
            l_data[0 * (L_SIZE + 2) + 0] = data[pos - cols - 1];

        // top right
        else if(l_col == L_SIZE)
            l_data[0 * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos - cols + 1];
    }
    // bottom most row
    else if(l_row == L_SIZE) {
        l_data[(L_SIZE + 1) * (L_SIZE + 2) + l_col] = data[pos + cols];
        // bottom left
        if(l_col == 1)
            l_data[(L_SIZE + 1) * (L_SIZE + 2) + 0] = data[pos + cols - 1];

        // bottom right
        else if(l_col == L_SIZE)
            l_data[(L_SIZE + 1) * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + cols + 1];
    }

    // left
    if(l_col == 1)
        l_data[l_row * (L_SIZE + 2) + 0] = data[pos - 1];
    // right
    else if(l_col == L_SIZE)
        l_data[l_row * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + 1];

    item_ct1.barrier();

    float sumx = 0, sumy = 0, angle = 0;
    // find x and y derivatives
    for(int i = 0; i < 3; i++) {
        for(int j = 0; j < 3; j++) {
            sumx += sobx[i*3+j] * l_data[(i + l_row - 1) * (L_SIZE + 2) + j + l_col - 1];
            sumy += soby[i*3+j] * l_data[(i + l_row - 1) * (L_SIZE + 2) + j + l_col - 1];
        }
    }

    // The output is now the square root of their squares, but they are
    // constrained to 0 <= value <= 255. Note that hypot is a built in function
    // defined as: hypot(x,y) = sqrt(x*x, y*y).
    out[pos] = sycl::min(255, sycl::max(0, (int)sycl::hypot(sumx, sumy)));

    // Compute the direction angle theta in radians
    // atan2 has a range of (-PI, PI) degrees
    angle = sycl::atan2(sumy, sumx);

    // If the angle is negative,
    // shift the range to (0, 2PI) by adding 2PI to the angle,
    // then perform modulo operation of 2PI
    if(angle < 0) {
        angle = sycl::fmod((angle + 2 * PI), (2 * PI));
    }

    // Round the angle to one of four possibilities: 0, 45, 90, 135 degrees
    // then store it in the theta buffer at the proper position
    //theta[pos] = ((int)(degrees(angle * (PI/8) + PI/8-0.0001) / 45) * 45) % 180;
    if(angle <= PI / 8)
        theta[pos] = 0;
    else if(angle <= 3 * PI / 8)
        theta[pos] = 45;
    else if(angle <= 5 * PI / 8)
        theta[pos] = 90;
    else if(angle <= 7 * PI / 8)
        theta[pos] = 135;
    else if(angle <= 9 * PI / 8)
        theta[pos] = 0;
    else if(angle <= 11 * PI / 8)
        theta[pos] = 45;
    else if(angle <= 13 * PI / 8)
        theta[pos] = 90;
    else if(angle <= 15 * PI / 8)
        theta[pos] = 135;
    else
        theta[pos] = 0; // (angle <= 16*PI/8)
}

// Non-maximum Supression Kernel
// data: image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out: image output data (8B1C)
// theta: angle input data
void 
non_max_supp_kernel(const unsigned char *data, unsigned char *out, 
                    const unsigned char *theta, const int rows, const int cols,
                    sycl::nd_item<3> item_ct1, uint8_t *dpct_local) {

    auto l_mem = (int *)dpct_local;
    int* l_data = l_mem;

    // These variables are offset by one to avoid seg. fault errors
    // As such, this kernel ignores the outside ring of pixels
    const int L_SIZE = item_ct1.get_local_range().get(2);
    const int l_row = item_ct1.get_local_id(1) + 1;
    const int l_col = item_ct1.get_local_id(2) + 1;
    const int g_row =
        item_ct1.get_group(1) * item_ct1.get_local_range().get(1) + l_row;
    const int g_col =
        item_ct1.get_group(2) * item_ct1.get_local_range().get(2) + l_col;

    const int pos = g_row * cols + g_col;

    // copy to l_data
    l_data[l_row * (L_SIZE + 2) + l_col] = data[pos];

    // top most row
    if(l_row == 1) {
        l_data[0 * (L_SIZE + 2) + l_col] = data[pos - cols];
        // top left
        if(l_col == 1)
            l_data[0 * (L_SIZE + 2) + 0] = data[pos - cols - 1];

        // top right
        else if(l_col == L_SIZE)
            l_data[0 * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos - cols + 1];
    }
    // bottom most row
    else if(l_row == L_SIZE) {
        l_data[(L_SIZE + 1) * (L_SIZE + 2) + l_col] = data[pos + cols];
        // bottom left
        if(l_col == 1)
            l_data[(L_SIZE + 1) * (L_SIZE + 2) + 0] = data[pos + cols - 1];

        // bottom right
        else if(l_col == L_SIZE)
            l_data[(L_SIZE + 1) * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + cols + 1];
    }

    if(l_col == 1)
        l_data[l_row * (L_SIZE + 2) + 0] = data[pos - 1];
    else if(l_col == L_SIZE)
        l_data[l_row * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + 1];

    item_ct1.barrier();

    unsigned char my_magnitude = l_data[l_row * (L_SIZE + 2) + l_col];

    // The following variables are used to address the matrices more easily
    switch(theta[pos]) {
    // A gradient angle of 0 degrees = an edge that is North/South
    // Check neighbors to the East and West
    case 0:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[l_row * (L_SIZE + 2) + l_col + 1] || // east
            my_magnitude <= l_data[l_row * (L_SIZE + 2) + l_col - 1]) // west
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    // A gradient angle of 45 degrees = an edge that is NW/SE
    // Check neighbors to the NE and SW
    case 45:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[(l_row - 1) * (L_SIZE + 2) + l_col + 1] || // north east
            my_magnitude <= l_data[(l_row + 1) * (L_SIZE + 2) + l_col - 1]) // south west
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    // A gradient angle of 90 degrees = an edge that is E/W
    // Check neighbors to the North and South
    case 90:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[(l_row - 1) * (L_SIZE + 2) + l_col] || // north
            my_magnitude <= l_data[(l_row + 1) * (L_SIZE + 2) + l_col]) // south
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    // A gradient angle of 135 degrees = an edge that is NE/SW
    // Check neighbors to the NW and SE
    case 135:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[(l_row - 1) * (L_SIZE + 2) + l_col - 1] || // north west
            my_magnitude <= l_data[(l_row + 1) * (L_SIZE + 2) + l_col + 1]) // south east
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    default: out[pos] = my_magnitude; break;
    }
}

// Hysteresis Threshold Kernel
// data: image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out: image output data (8B1C)
void 
hyst_kernel(const unsigned char *data, unsigned char *out, const int rows, const int cols,
            sycl::nd_item<3> item_ct1) {
    // Establish our high and low thresholds as floats
    float lowThresh  = 10;
    float highThresh = 70;

    // These variables are offset by one to avoid seg. fault errors
    // As such, this kernel ignores the outside ring of pixels
    const int row = item_ct1.get_group(1) * item_ct1.get_local_range().get(1) +
                    item_ct1.get_local_id(1) + 1;
    const int col = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
                    item_ct1.get_local_id(2) + 1;
    const int pos = row * cols + col;

    const unsigned char EDGE = 255;

    unsigned char magnitude = data[pos];

    if(magnitude >= highThresh)
        out[pos] = EDGE;
    else if(magnitude <= lowThresh)
        out[pos] = 0;
    else {
        float med = (highThresh + lowThresh) / 2;

        if(magnitude >= med)
            out[pos] = EDGE;
        else
            out[pos] = 0;
    }
}

// Params ---------------------------------------------------------------------
struct Params {

  int         device;
  int         n_gpu_threads;
  int         n_threads;
  int         n_warmup;
  int         n_reps;
  float       alpha;
  const char *file_name;
  const char *comparison_file;
  int         display = 0;

  Params(int argc, char **argv) {
    device          = 0;
    n_gpu_threads   = 16;
    n_threads       = 4;
    n_warmup        = 10;
    n_reps          = 100;
    alpha           = 0.2;
    file_name       = "input/peppa/";
    comparison_file = "output/peppa/";
    int opt;
    while((opt = getopt(argc, argv, "hd:i:t:w:r:a:f:c:x")) >= 0) {
      switch(opt) {
        case 'h':
          usage();
          exit(0);
          break;
        case 'i': n_gpu_threads   = atoi(optarg); break;
        case 't': n_threads       = atoi(optarg); break;
        case 'w': n_warmup        = atoi(optarg); break;
        case 'r': n_reps          = atoi(optarg); break;
        case 'a': alpha           = atof(optarg); break;
        case 'f': file_name       = optarg; break;
        case 'c': comparison_file = optarg; break;
        case 'x': display         = 1; break;
        default:
            fprintf(stderr, "\nUnrecognized option!\n");
            usage();
            exit(0);
      }
    }
    if(alpha == 0.0) {
      assert(n_gpu_threads > 0 && "Invalid # of device threads!");
    } else if(alpha == 1.0) {
      assert(n_threads > 0 && "Invalid # of host threads!");
    } else if(alpha > 0.0 && alpha < 1.0) {
      assert(n_gpu_threads > 0 && "Invalid # of device threads!");
      assert(n_threads > 0 && "Invalid # of host threads!");
    } else {
      assert((n_gpu_threads > 0 || n_threads > 0) && "Invalid # of host + device workers!");
    }
#ifndef CHAI_OPENCV
    assert(display != 1 && "Compile with CHAI_OPENCV");
#endif
  }

  void usage() {
    fprintf(stderr,
        "\nUsage:  ./cedd [options]"
        "\n"
        "\nGeneral options:"
        "\n    -h        help"
        "\n    -i <I>    # of device threads per block (default=16)"
        "\n    -t <T>    # of host threads (default=4)"
        "\n    -w <W>    # of untimed warmup iterations (default=10)"
        "\n    -r <R>    # of timed repetition iterations (default=100)"
        "\n"
        "\nData-partitioning-specific options:"
        "\n    -a <A>    fraction of input elements to process on host (default=0.2)"
        "\n              NOTE: Dynamic partitioning used when <A> is not between 0.0 and 1.0"
        "\n"
        "\nBenchmark-specific options:"
        "\n    -f <F>    folder containing input video files (default=input/peppa/)"
        "\n    -c <C>    folder containing comparison files (default=output/peppa/)"
        "\n    -x        display output video (with CHAI_OPENCV)"
        "\n");
  }
};

// Input Data -----------------------------------------------------------------
void read_input(unsigned char** all_gray_frames, 
		int &rows, int &cols, int &in_size, const Params &p) {

  for(int task_id = 0; task_id < p.n_warmup + p.n_reps; task_id++) {

    char FileName[100];
    sprintf(FileName, "%s%d.txt", p.file_name, task_id);

    FILE *fp = fopen(FileName, "r");
    if(fp == NULL) {
      perror ("The following error occurred: ");
      exit(EXIT_FAILURE);
    }

    fscanf(fp, "%d\n", &rows);
    fscanf(fp, "%d\n", &cols);

    in_size = rows * cols * sizeof(unsigned char);
    all_gray_frames[task_id]    = (unsigned char *)malloc(in_size);
    for(int i = 0; i < rows; i++) {
      for(int j = 0; j < cols; j++) {
        fscanf(fp, "%u ", (unsigned int *)&all_gray_frames[task_id][i * cols + j]);
      }
    }
    fclose(fp);
  }
}

// Main ------------------------------------------------------------------------------------------
int main(int argc, char **argv) {
    dpct::device_ext &dev_ct1 = dpct::get_current_device();
    sycl::queue &q_ct1 = dev_ct1.default_queue();

  Params      p(argc, argv);

  // The maximum number of GPU threads is 1024 for certain GPUs
  const int max_gpu_threads = 256;
  assert(p.n_gpu_threads * p.n_gpu_threads <= max_gpu_threads && \
   "The thread block size is greater than the maximum thread block size");

  // read data from an 'input' directory which must be available
  const int n_frames = p.n_warmup + p.n_reps;
  unsigned char **all_gray_frames = 
    (unsigned char **)malloc(n_frames * sizeof(unsigned char *));
  int     rows, cols, in_size;
  read_input(all_gray_frames, rows, cols, in_size, p);

  unsigned char **all_out_frames = (unsigned char **)malloc(n_frames * sizeof(unsigned char *));
  for(int i = 0; i < n_frames; i++) {
    all_out_frames[i] = (unsigned char *)malloc(in_size);
  }
  std::atomic_int *worklist = (std::atomic_int *)malloc(sizeof(std::atomic_int));
  if(p.alpha < 0.0 || p.alpha > 1.0) { // Dynamic partitioning
    worklist[0].store(0);
  }
  std::atomic<int> next_frame;
  next_frame.store(0);

  unsigned char* cpu_in_out = (unsigned char *)malloc(in_size);
  unsigned char* gpu_in_out = (unsigned char *)malloc(in_size);

  unsigned char *h_interm_cpu_proxy = (unsigned char *)malloc(in_size);
  unsigned char *h_theta_cpu_proxy  = (unsigned char *)malloc(in_size);


  unsigned char* d_in_out;
    d_in_out = sycl::malloc_device<unsigned char>(in_size, q_ct1);

  unsigned char* d_interm_gpu_proxy;
    d_interm_gpu_proxy = sycl::malloc_device<unsigned char>(in_size, q_ct1);

  unsigned char* d_theta_gpu_proxy;
    d_theta_gpu_proxy = sycl::malloc_device<unsigned char>(in_size, q_ct1);

  CoarseGrainPartitioner partitioner = partitioner_create(n_frames, p.alpha, worklist);
  std::vector<std::thread> proxy_threads;

    proxy_threads.push_back(std::thread([&]() {
        dpct::device_ext &dev_ct1 = dpct::get_current_device();
        sycl::queue &q_ct1 = dev_ct1.default_queue();

      for(int task_id = gpu_first(&partitioner); gpu_more(&partitioner); task_id = gpu_next(&partitioner)) {

        // Next frame
        memcpy(gpu_in_out, all_gray_frames[task_id], in_size);

        // Copy to Device
            q_ct1.memcpy(d_in_out, gpu_in_out, in_size).wait();

        int threads = p.n_gpu_threads;
            sycl::range<3> grid((cols - 2) / threads, (rows - 2) / threads, 1);
            sycl::range<3> block(threads, threads, 1);
        int smem_size = (threads+2)*(threads+2)*sizeof(int); 

        // call GAUSSIAN KERNEL
            q_ct1.submit([&](sycl::handler &cgh) {
                auto gaus_ptr_ct1 = gaus.get_ptr();

                sycl::accessor<uint8_t, 1, sycl::access::mode::read_write,
                               sycl::access::target::local>
                    dpct_local_acc_ct1(sycl::range<1>(smem_size), cgh);

                auto dpct_global_range = grid * block;

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(dpct_global_range.get(2),
                                                     dpct_global_range.get(1),
                                                     dpct_global_range.get(0)),
                                      sycl::range<3>(block.get(2), block.get(1),
                                                     block.get(0))),
                    [=](sycl::nd_item<3> item_ct1) {
                        gaussian_kernel(
                            d_in_out, d_interm_gpu_proxy, rows, cols, item_ct1,
                            dpct_local_acc_ct1.get_pointer(), gaus_ptr_ct1);
                    });
            });

        // call SOBEL KERNEL
            q_ct1.submit([&](sycl::handler &cgh) {
                auto sobx_ptr_ct1 = sobx.get_ptr();
                auto soby_ptr_ct1 = soby.get_ptr();

                sycl::accessor<uint8_t, 1, sycl::access::mode::read_write,
                               sycl::access::target::local>
                    dpct_local_acc_ct1(sycl::range<1>(smem_size), cgh);

                auto dpct_global_range = grid * block;

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(dpct_global_range.get(2),
                                                     dpct_global_range.get(1),
                                                     dpct_global_range.get(0)),
                                      sycl::range<3>(block.get(2), block.get(1),
                                                     block.get(0))),
                    [=](sycl::nd_item<3> item_ct1) {
                        sobel_kernel(d_interm_gpu_proxy, d_in_out,
                                     d_theta_gpu_proxy, rows, cols, item_ct1,
                                     dpct_local_acc_ct1.get_pointer(),
                                     sobx_ptr_ct1, soby_ptr_ct1);
                    });
            });

        // call NON-MAXIMUM SUPPRESSION KERNEL
            q_ct1.submit([&](sycl::handler &cgh) {
                sycl::accessor<uint8_t, 1, sycl::access::mode::read_write,
                               sycl::access::target::local>
                    dpct_local_acc_ct1(sycl::range<1>(smem_size), cgh);

                auto dpct_global_range = grid * block;

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(dpct_global_range.get(2),
                                                     dpct_global_range.get(1),
                                                     dpct_global_range.get(0)),
                                      sycl::range<3>(block.get(2), block.get(1),
                                                     block.get(0))),
                    [=](sycl::nd_item<3> item_ct1) {
                        non_max_supp_kernel(d_in_out, d_interm_gpu_proxy,
                                            d_theta_gpu_proxy, rows, cols,
                                            item_ct1,
                                            dpct_local_acc_ct1.get_pointer());
                    });
            });

        // call HYSTERESIS KERNEL
            q_ct1.submit([&](sycl::handler &cgh) {
                auto dpct_global_range = grid * block;

                cgh.parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(dpct_global_range.get(2),
                                                     dpct_global_range.get(1),
                                                     dpct_global_range.get(0)),
                                      sycl::range<3>(block.get(2), block.get(1),
                                                     block.get(0))),
                    [=](sycl::nd_item<3> item_ct1) {
                        hyst_kernel(d_interm_gpu_proxy, d_in_out, rows, cols,
                                    item_ct1);
                    });
            });

        //cudaDeviceSynchronize();

        // Copy from Device
            q_ct1.memcpy(gpu_in_out, d_in_out, in_size).wait();

        memcpy(all_out_frames[task_id], gpu_in_out, in_size);
      }

      for(int task_id = cpu_first(&partitioner); cpu_more(&partitioner); task_id = cpu_next(&partitioner)) {

        // Next frame
        memcpy(cpu_in_out, all_gray_frames[task_id], in_size);

        // Launch CPU threads
        std::thread main_thread(run_cpu_threads, cpu_in_out, h_interm_cpu_proxy, h_theta_cpu_proxy,
            rows, cols, p.n_threads, task_id);
        main_thread.join();

        memcpy(all_out_frames[task_id], cpu_in_out, in_size);

      }
    }));
  std::for_each(proxy_threads.begin(), proxy_threads.end(), [](std::thread &t) { t.join(); });


#ifdef CHAI_OPENCV
  // Display the result
  if(p.display){
    for(int rep = 0; rep < p.n_warmup + p.n_reps; rep++) {
      cv::Mat out_frame = cv::Mat(rows, cols, CV_8UC1);
      memcpy(out_frame.data, all_out_frames[rep], in_size);
      if(!out_frame.empty())
        imshow("canny", out_frame);
      if(cv::waitKey(30) >= 0)
        break;
    }
  }
#endif

  // Verify answer
  int status = verify(all_out_frames, in_size, p.comparison_file, 
		  p.n_warmup + p.n_reps, rows, cols, rows, cols);

  // Release buffers
    sycl::free(d_in_out, q_ct1);
    sycl::free(d_interm_gpu_proxy, q_ct1);
    sycl::free(d_theta_gpu_proxy, q_ct1);

  free(gpu_in_out);
  free(cpu_in_out);
  free(h_interm_cpu_proxy);
  free(h_theta_cpu_proxy);
  for(int i = 0; i < n_frames; i++) {
    free(all_gray_frames[i]);
  }
  free(all_gray_frames);
  for(int i = 0; i < n_frames; i++) {
    free(all_out_frames[i]);
  }
  free(all_out_frames);
  free(worklist);

  if (status == 0) printf("Test Passed\n");
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/6: main.cu
// RELATIVE PATH: ced-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */
#include <unistd.h>
#include <thread>
#include <assert.h>
#include <chrono>
#include <cuda.h>

#include "kernel.h"
#include "support/partitioner.h"
#include "support/verify.h"

__constant__ float c_gaus[9] = {0.0625f, 0.125f, 0.0625f, 
                                0.1250f, 0.250f, 0.1250f, 
                                0.0625f, 0.125f, 0.0625f};
__constant__ int   c_sobx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
__constant__ int   c_soby[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};

// https://github.com/smskelley/canny-opencl
// Gaussian Kernel
// data: image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out: image output data (8B1C)
__global__ void 
gaussian_kernel(const unsigned char *__restrict__ data,
                unsigned char *__restrict__ out,
                const int rows, const int cols) 
{
  extern __shared__ int l_mem[];
  int* l_data = l_mem;

  const int L_SIZE = blockDim.x;
  int sum         = 0;
  const int l_row = threadIdx.y + 1;
  const int l_col = threadIdx.x + 1;
  const int g_row = blockIdx.y * blockDim.y + l_row;
  const int g_col = blockIdx.x * blockDim.x + l_col;

  const int pos = g_row * cols + g_col;

  // copy to local
  l_data[l_row * (L_SIZE + 2) + l_col] = data[pos];

  // top most row
  if(l_row == 1) {
      l_data[0 * (L_SIZE + 2) + l_col] = data[pos - cols];
      // top left
      if(l_col == 1)
          l_data[0 * (L_SIZE + 2) + 0] = data[pos - cols - 1];

      // top right
      else if(l_col == L_SIZE)
          l_data[0 * (L_SIZE + 2) + L_SIZE + 1] = data[pos - cols + 1];
  }
  // bottom most row
  else if(l_row == L_SIZE) {
      l_data[(L_SIZE + 1) * (L_SIZE + 2) + l_col] = data[pos + cols];
      // bottom left
      if(l_col == 1)
          l_data[(L_SIZE + 1) * (L_SIZE + 2) + 0] = data[pos + cols - 1];

      // bottom right
      else if(l_col == L_SIZE)
          l_data[(L_SIZE + 1) * (L_SIZE + 2) + L_SIZE + 1] = data[pos + cols + 1];
  }

  if(l_col == 1)
      l_data[l_row * (L_SIZE + 2) + 0] = data[pos - 1];
  else if(l_col == L_SIZE)
      l_data[l_row * (L_SIZE + 2) + L_SIZE + 1] = data[pos + 1];

  __syncthreads();

  for(int i = 0; i < 3; i++) {
      for(int j = 0; j < 3; j++) {
          sum += c_gaus[i*3+j] * l_data[(i + l_row - 1) * (L_SIZE + 2) + j + l_col - 1];
      }
  }

  out[pos] = min(255, max(0, sum));
}

// Sobel kernel. Apply sobx and soby separately, then find the sqrt of their
//               squares.
// data:  image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out:   image output data (8B1C)
// theta: angle output data
__global__ void 
sobel_kernel(const unsigned char *__restrict__ data,
             unsigned char *__restrict__ out,
             unsigned char *__restrict__ theta,
             const int rows, const int cols)
{
  extern __shared__ int l_mem[];
  int* l_data = l_mem;

  // collect sums separately. we're storing them into floats because that
  // is what hypot and atan2 will expect.
  const int L_SIZE = blockDim.x;
  const float PI    = 3.14159265f;
  const int   l_row = threadIdx.y + 1;
  const int   l_col = threadIdx.x + 1;
  const int   g_row = blockIdx.y * blockDim.y + l_row;
  const int   g_col = blockIdx.x * blockDim.x + l_col;

  const int pos = g_row * cols + g_col;

  // copy to local
  l_data[l_row * (L_SIZE + 2) + l_col] = data[pos];

  // top most row
  if(l_row == 1) {
      l_data[0 * (L_SIZE + 2) + l_col] = data[pos - cols];
      // top left
      if(l_col == 1)
          l_data[0 * (L_SIZE + 2) + 0] = data[pos - cols - 1];

      // top right
      else if(l_col == L_SIZE)
          l_data[0 * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos - cols + 1];
  }
  // bottom most row
  else if(l_row == L_SIZE) {
      l_data[(L_SIZE + 1) * (L_SIZE + 2) + l_col] = data[pos + cols];
      // bottom left
      if(l_col == 1)
          l_data[(L_SIZE + 1) * (L_SIZE + 2) + 0] = data[pos + cols - 1];

      // bottom right
      else if(l_col == L_SIZE)
          l_data[(L_SIZE + 1) * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + cols + 1];
  }

  // left
  if(l_col == 1)
      l_data[l_row * (L_SIZE + 2) + 0] = data[pos - 1];
  // right
  else if(l_col == L_SIZE)
      l_data[l_row * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + 1];

  __syncthreads();

  float sumx = 0, sumy = 0, angle = 0;
  // find x and y derivatives
  for(int i = 0; i < 3; i++) {
      for(int j = 0; j < 3; j++) {
          sumx += c_sobx[i*3+j] * l_data[(i + l_row - 1) * (L_SIZE + 2) + j + l_col - 1];
          sumy += c_soby[i*3+j] * l_data[(i + l_row - 1) * (L_SIZE + 2) + j + l_col - 1];
      }
  }

  // The output is now the square root of their squares, but they are
  // constrained to 0 <= value <= 255. Note that hypot is a built in function
  // defined as: hypot(x,y) = sqrt(x*x, y*y).
  out[pos] = min(255, max(0, (int)hypot(sumx, sumy)));

  // Compute the direction angle theta in radians
  // atan2 has a range of (-PI, PI) degrees
  angle = atan2(sumy, sumx);

  // If the angle is negative,
  // shift the range to (0, 2PI) by adding 2PI to the angle,
  // then perform modulo operation of 2PI
  if(angle < 0) {
      angle = fmod((angle + 2 * PI), (2 * PI));
  }

  // Round the angle to one of four possibilities: 0, 45, 90, 135 degrees
  // then store it in the theta buffer at the proper position
  //theta[pos] = ((int)(degrees(angle * (PI/8) + PI/8-0.0001) / 45) * 45) % 180;
  if(angle <= PI / 8)
      theta[pos] = 0;
  else if(angle <= 3 * PI / 8)
      theta[pos] = 45;
  else if(angle <= 5 * PI / 8)
      theta[pos] = 90;
  else if(angle <= 7 * PI / 8)
      theta[pos] = 135;
  else if(angle <= 9 * PI / 8)
      theta[pos] = 0;
  else if(angle <= 11 * PI / 8)
      theta[pos] = 45;
  else if(angle <= 13 * PI / 8)
      theta[pos] = 90;
  else if(angle <= 15 * PI / 8)
      theta[pos] = 135;
  else
      theta[pos] = 0; // (angle <= 16*PI/8)
}

// Non-maximum Supression Kernel
// data: image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out: image output data (8B1C)
// theta: angle input data
__global__ void 
non_max_supp_kernel(const unsigned char *__restrict__ data,
                          unsigned char *__restrict__ out, 
                    const unsigned char *__restrict__ theta,
                    const int rows, const int cols)
{
  extern __shared__ int l_mem[];
  int* l_data = l_mem;

  // These variables are offset by one to avoid seg. fault errors
  // As such, this kernel ignores the outside ring of pixels
  const int L_SIZE = blockDim.x;
  const int l_row = threadIdx.y + 1;
  const int l_col = threadIdx.x + 1;
  const int g_row = blockIdx.y * blockDim.y + l_row;
  const int g_col = blockIdx.x * blockDim.x + l_col;

  const int pos = g_row * cols + g_col;

  // copy to l_data
  l_data[l_row * (L_SIZE + 2) + l_col] = data[pos];

  // top most row
  if(l_row == 1) {
      l_data[0 * (L_SIZE + 2) + l_col] = data[pos - cols];
      // top left
      if(l_col == 1)
          l_data[0 * (L_SIZE + 2) + 0] = data[pos - cols - 1];

      // top right
      else if(l_col == L_SIZE)
          l_data[0 * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos - cols + 1];
  }
  // bottom most row
  else if(l_row == L_SIZE) {
      l_data[(L_SIZE + 1) * (L_SIZE + 2) + l_col] = data[pos + cols];
      // bottom left
      if(l_col == 1)
          l_data[(L_SIZE + 1) * (L_SIZE + 2) + 0] = data[pos + cols - 1];

      // bottom right
      else if(l_col == L_SIZE)
          l_data[(L_SIZE + 1) * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + cols + 1];
  }

  if(l_col == 1)
      l_data[l_row * (L_SIZE + 2) + 0] = data[pos - 1];
  else if(l_col == L_SIZE)
      l_data[l_row * (L_SIZE + 2) + (L_SIZE + 1)] = data[pos + 1];

  __syncthreads();

  unsigned char my_magnitude = l_data[l_row * (L_SIZE + 2) + l_col];

  // The following variables are used to address the matrices more easily
  switch(theta[pos]) {
    // A gradient angle of 0 degrees = an edge that is North/South
    // Check neighbors to the East and West
    case 0:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[l_row * (L_SIZE + 2) + l_col + 1] || // east
            my_magnitude <= l_data[l_row * (L_SIZE + 2) + l_col - 1]) // west
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    // A gradient angle of 45 degrees = an edge that is NW/SE
    // Check neighbors to the NE and SW
    case 45:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[(l_row - 1) * (L_SIZE + 2) + l_col + 1] || // north east
            my_magnitude <= l_data[(l_row + 1) * (L_SIZE + 2) + l_col - 1]) // south west
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    // A gradient angle of 90 degrees = an edge that is E/W
    // Check neighbors to the North and South
    case 90:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[(l_row - 1) * (L_SIZE + 2) + l_col] || // north
            my_magnitude <= l_data[(l_row + 1) * (L_SIZE + 2) + l_col]) // south
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    // A gradient angle of 135 degrees = an edge that is NE/SW
    // Check neighbors to the NW and SE
    case 135:
        // supress me if my neighbor has larger magnitude
        if(my_magnitude <= l_data[(l_row - 1) * (L_SIZE + 2) + l_col - 1] || // north west
            my_magnitude <= l_data[(l_row + 1) * (L_SIZE + 2) + l_col + 1]) // south east
        {
            out[pos] = 0;
        }
        // otherwise, copy my value to the output buffer
        else {
            out[pos] = my_magnitude;
        }
        break;

    default: out[pos] = my_magnitude; break;
  }
}

// Hysteresis Threshold Kernel
// data: image input data with each pixel taking up 1 byte (8Bit 1Channel)
// out: image output data (8B1C)
__global__ void 
hyst_kernel(const unsigned char *__restrict__ data,
                  unsigned char *__restrict__ out,
            const int rows, const int cols)
{
  // Establish our high and low thresholds as floats
  float lowThresh  = 10;
  float highThresh = 70;

  // These variables are offset by one to avoid seg. fault errors
  // As such, this kernel ignores the outside ring of pixels
  const int row = blockIdx.y * blockDim.y + threadIdx.y + 1;
  const int col = blockIdx.x * blockDim.x + threadIdx.x + 1;
  const int pos = row * cols + col;

  const unsigned char EDGE = 255;

  unsigned char magnitude = data[pos];

  if(magnitude >= highThresh)
      out[pos] = EDGE;
  else if(magnitude <= lowThresh)
      out[pos] = 0;
  else {
      float med = (highThresh + lowThresh) / 2;

      if(magnitude >= med)
          out[pos] = EDGE;
      else
          out[pos] = 0;
  }
}

// Params ---------------------------------------------------------------------
struct Params {

  int         device;
  int         n_gpu_threads;
  int         n_threads;
  int         n_warmup;
  int         n_reps;
  float       alpha;
  const char *file_name;
  const char *comparison_file;
  int         display = 0;

  Params(int argc, char **argv) {
    device          = 0;
    n_gpu_threads   = 16;
    n_threads       = 4;
    n_warmup        = 10;
    n_reps          = 100;
    alpha           = 0.2;
    file_name       = "input/peppa/";
    comparison_file = "output/peppa/";
    int opt;
    while((opt = getopt(argc, argv, "hd:i:t:w:r:a:f:c:x")) >= 0) {
      switch(opt) {
        case 'h':
          usage();
          exit(0);
          break;
        case 'i': n_gpu_threads   = atoi(optarg); break;
        case 't': n_threads       = atoi(optarg); break;
        case 'w': n_warmup        = atoi(optarg); break;
        case 'r': n_reps          = atoi(optarg); break;
        case 'a': alpha           = atof(optarg); break;
        case 'f': file_name       = optarg; break;
        case 'c': comparison_file = optarg; break;
        case 'x': display         = 1; break;
        default:
            fprintf(stderr, "\nUnrecognized option!\n");
            usage();
            exit(0);
      }
    }
    if(alpha == 0.0) {
      assert(n_gpu_threads > 0 && "Invalid # of device threads!");
    } else if(alpha == 1.0) {
      assert(n_threads > 0 && "Invalid # of host threads!");
    } else if(alpha > 0.0 && alpha < 1.0) {
      assert(n_gpu_threads > 0 && "Invalid # of device threads!");
      assert(n_threads > 0 && "Invalid # of host threads!");
    } else {
      assert((n_gpu_threads > 0 || n_threads > 0) && "Invalid # of host + device workers!");
    }
#ifndef CHAI_OPENCV
    assert(display != 1 && "Compile with CHAI_OPENCV");
#endif
  }

  void usage() {
    fprintf(stderr,
        "\nUsage:  ./cedd [options]"
        "\n"
        "\nGeneral options:"
        "\n    -h        help"
        "\n    -i <I>    # of device threads per block (default=16)"
        "\n    -t <T>    # of host threads (default=4)"
        "\n    -w <W>    # of untimed warmup iterations (default=10)"
        "\n    -r <R>    # of timed repetition iterations (default=100)"
        "\n"
        "\nData-partitioning-specific options:"
        "\n    -a <A>    fraction of input elements to process on host (default=0.2)"
        "\n              NOTE: Dynamic partitioning used when <A> is not between 0.0 and 1.0"
        "\n"
        "\nBenchmark-specific options:"
        "\n    -f <F>    folder containing input video files (default=input/peppa/)"
        "\n    -c <C>    folder containing comparison files (default=output/peppa/)"
        "\n    -x        display output video (with CHAI_OPENCV)"
        "\n");
  }
};

// Input Data -----------------------------------------------------------------
void read_input(unsigned char** all_gray_frames, 
		int &rows, int &cols, int &in_size, const Params &p) {

  for(int task_id = 0; task_id < p.n_warmup + p.n_reps; task_id++) {

    char FileName[100];
    sprintf(FileName, "%s%d.txt", p.file_name, task_id);

    FILE *fp = fopen(FileName, "r");
    if(fp == NULL) {
      fprintf (stderr, "Failed to open the file %s. Exit\n.", FileName);
      exit(EXIT_FAILURE);
    }

    fscanf(fp, "%d\n", &rows);
    fscanf(fp, "%d\n", &cols);

    in_size = rows * cols * sizeof(unsigned char);
    all_gray_frames[task_id]    = (unsigned char *)malloc(in_size);
    for(int i = 0; i < rows; i++) {
      for(int j = 0; j < cols; j++) {
        fscanf(fp, "%u ", (unsigned int *)&all_gray_frames[task_id][i * cols + j]);
      }
    }
    fclose(fp);
  }
}

int main(int argc, char **argv) {

  Params      p(argc, argv);

  // The maximum number of GPU threads is 1024 for certain GPUs
  const int max_gpu_threads = 256;
  assert(p.n_gpu_threads * p.n_gpu_threads <= max_gpu_threads && \
   "The thread block size is greater than the maximum thread block size");

  // read data from an 'input' directory which must be available
  const int n_frames = p.n_warmup + p.n_reps;
  unsigned char **all_gray_frames = 
    (unsigned char **)malloc(n_frames * sizeof(unsigned char *));
  int     rows, cols, in_size;
  read_input(all_gray_frames, rows, cols, in_size, p);

  unsigned char **all_out_frames = (unsigned char **)malloc(n_frames * sizeof(unsigned char *));
  for(int i = 0; i < n_frames; i++) {
    all_out_frames[i] = (unsigned char *)malloc(in_size);
  }
  std::atomic_int *worklist = (std::atomic_int *)malloc(sizeof(std::atomic_int));
  if(p.alpha < 0.0 || p.alpha > 1.0) { // Dynamic partitioning
    worklist[0].store(0);
  }

  unsigned char* cpu_in_out = (unsigned char *)malloc(in_size);

  unsigned char *h_interm_cpu_proxy = (unsigned char *)malloc(in_size);
  unsigned char *h_theta_cpu_proxy  = (unsigned char *)malloc(in_size);

  unsigned char* d_in_out;
  cudaMalloc((void**)&d_in_out, sizeof(unsigned char)*in_size);
  
  unsigned char* d_interm_gpu_proxy;
  cudaMalloc((void**)&d_interm_gpu_proxy, sizeof(unsigned char)*in_size);

  unsigned char* d_theta_gpu_proxy;
  cudaMalloc((void**)&d_theta_gpu_proxy, sizeof(unsigned char)*in_size);

  CoarseGrainPartitioner partitioner = partitioner_create(n_frames, p.alpha, worklist);
  std::vector<std::thread> proxy_threads;

  auto t1 = std::chrono::high_resolution_clock::now();

  proxy_threads.push_back(std::thread([&]() {

      for(int task_id = gpu_first(&partitioner); gpu_more(&partitioner); task_id = gpu_next(&partitioner)) {

        // Copy next frame to device
        cudaMemcpy(d_in_out, all_gray_frames[task_id], in_size, cudaMemcpyHostToDevice);
     
        int threads = p.n_gpu_threads;
        dim3 grid ((cols-2)/threads, (rows-2)/threads);
        dim3 block (threads, threads);
        int smem_size = (threads+2)*(threads+2)*sizeof(int); 

        // call GAUSSIAN KERNEL
        gaussian_kernel<<<grid, block, smem_size>>>(d_in_out, d_interm_gpu_proxy, rows, cols);

        // call SOBEL KERNEL
        sobel_kernel<<<grid, block, smem_size>>>(d_interm_gpu_proxy, d_in_out, d_theta_gpu_proxy, rows, cols);

        // call NON-MAXIMUM SUPPRESSION KERNEL
        non_max_supp_kernel<<<grid, block, smem_size>>>(d_in_out, d_interm_gpu_proxy, d_theta_gpu_proxy, rows, cols);

        // call HYSTERESIS KERNEL
        hyst_kernel<<<grid, block, smem_size>>>(d_interm_gpu_proxy, d_in_out, rows, cols);

        // Copy from Device
        cudaMemcpy(all_out_frames[task_id], d_in_out, in_size, cudaMemcpyDeviceToHost);
      }

      for(int task_id = cpu_first(&partitioner); cpu_more(&partitioner); task_id = cpu_next(&partitioner)) {

        // Next frame
        memcpy(cpu_in_out, all_gray_frames[task_id], in_size);

        // Launch CPU threads
        std::thread main_thread(run_cpu_threads, cpu_in_out, h_interm_cpu_proxy, h_theta_cpu_proxy,
            rows, cols, p.n_threads, task_id);
        main_thread.join();

        memcpy(all_out_frames[task_id], cpu_in_out, in_size);

      }
  }));
  std::for_each(proxy_threads.begin(), proxy_threads.end(), [](std::thread &t) { t.join(); });

  auto t2 = std::chrono::high_resolution_clock::now();
  double total_time = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
  printf("Total time %lf secs \n", total_time / 1.0e6);


#ifdef CHAI_OPENCV
  // Display the result
  if(p.display){
    for(int rep = 0; rep < p.n_warmup + p.n_reps; rep++) {
      cv::Mat out_frame = cv::Mat(rows, cols, CV_8UC1);
      memcpy(out_frame.data, all_out_frames[rep], in_size);
      if(!out_frame.empty())
        imshow("canny", out_frame);
      if(cv::waitKey(30) >= 0)
        break;
    }
  }
#endif

  // Verify answer
  int status = verify(all_out_frames, in_size, p.comparison_file, 
		  p.n_warmup + p.n_reps, rows, cols, rows, cols);

  // Release buffers
  cudaFree(d_in_out);
  cudaFree(d_interm_gpu_proxy);
  cudaFree(d_theta_gpu_proxy);

  free(cpu_in_out);
  free(h_interm_cpu_proxy);
  free(h_theta_cpu_proxy);
  for(int i = 0; i < n_frames; i++) {
    free(all_gray_frames[i]);
  }
  free(all_gray_frames);
  for(int i = 0; i < n_frames; i++) {
    free(all_out_frames[i]);
  }
  free(all_out_frames);
  free(worklist);

  if (status == 0) printf("PASS\n");
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/6: partitioner.h
// RELATIVE PATH: support/partitioner.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#ifndef _PARTITIONER_H_
#define _PARTITIONER_H_

#include <atomic>
#include <iostream>

#define STATIC_PARTITIONING 0
#define DYNAMIC_PARTITIONING 1

// Partitioner definition -----------------------------------------------------

typedef struct CoarseGrainPartitioner {

    int n_tasks;
    int strategy;
    union {
        int cut;                    // Used for static partitioning
        std::atomic_int *worklist;  // Used for dynamic partitioning
    };
    int cpu_current;
    int gpu_current;

} CoarseGrainPartitioner;

// Create a partitioner -------------------------------------------------------

inline CoarseGrainPartitioner partitioner_create(int n_tasks, float alpha, std::atomic_int *worklist) {
    CoarseGrainPartitioner p;
    p.n_tasks = n_tasks;
    if(alpha >= 0.0 && alpha <= 1.0) {
        p.strategy = STATIC_PARTITIONING;
        p.cut      = p.n_tasks * alpha;
    } else {
        p.strategy = DYNAMIC_PARTITIONING;
        p.worklist = worklist;
    }
    return p;
}

// Partitioner iterators: first() ---------------------------------------------

inline int cpu_first(CoarseGrainPartitioner *p) {
    if(p->strategy == DYNAMIC_PARTITIONING) {
        p->cpu_current = p->worklist->fetch_add(1);
    } else {
        p->cpu_current = 0;
    }
    return p->cpu_current;
}

inline int gpu_first(CoarseGrainPartitioner *p) {
    if(p->strategy == DYNAMIC_PARTITIONING) {
        p->gpu_current = p->worklist->fetch_add(1);
    } else {
        p->gpu_current = p->cut;
    }
    return p->gpu_current;
}

// Partitioner iterators: more() ----------------------------------------------

inline bool cpu_more(CoarseGrainPartitioner *p) {
    if(p->strategy == DYNAMIC_PARTITIONING) {
        return p->cpu_current < p->n_tasks;
    } else {
        return p->cpu_current < p->cut;
    }
}

inline bool gpu_more(CoarseGrainPartitioner *p) {
    return p->gpu_current < p->n_tasks;
}

// Partitioner iterators: next() ----------------------------------------------

inline int cpu_next(CoarseGrainPartitioner *p) {
    if(p->strategy == DYNAMIC_PARTITIONING) {
        p->cpu_current = p->worklist->fetch_add(1);
    } else {
        p->cpu_current += 1;
    }
    return p->cpu_current;
}

inline int gpu_next(CoarseGrainPartitioner *p) {
    if(p->strategy == DYNAMIC_PARTITIONING) {
        p->gpu_current = p->worklist->fetch_add(1);
    } else {
        p->gpu_current += 1;
    }
    return p->gpu_current;
}


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/6: verify.h
// RELATIVE PATH: support/verify.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

inline int compare_output(unsigned char **all_out_frames, int image_size, const char *file_name, int num_frames, int rowsc, int colsc, int rowsc_, int colsc_) {

    int count_error = 0;
    for(int i = 0; i < num_frames; i++) {

        // Compare to output file
        char FileName[100];
        sprintf(FileName, "%s%d.txt", file_name, i);
        FILE *out_file = fopen(FileName, "r");
        if(!out_file) {
            printf("Error Reading output file\n");
            return 1;
        }
#if VERBOSE
        printf("Reading Output: %s\n", file_name);
#endif

        for(int r = 0; r < rowsc; r++) {
            for(int c = 0; c < colsc; c++) {
                int pix;
                fscanf(out_file, "%d ", &pix);
                if((int)all_out_frames[i][r*colsc+c] != pix) {
                    if(r > 3 && r < rowsc-32 && c > 3 && c < colsc-32){
                        count_error++;
                    }
                }
            }
            // Scan until end of row
            if(colsc<colsc_) fscanf(out_file, "%*[^\n]\n");
        }
        // Scan until end of frame
        for(int rr=rowsc;rr<rowsc_;rr++) fscanf(out_file, "%*[^\n]\n");

        fclose(out_file);
    }

    if((float)count_error / (float)(image_size * num_frames) >= 1e-6){
        printf("Test failed with %d errors\n", count_error);
        return -1;
    }
    return 0;
}

int verify(unsigned char **all_out_frames, int image_size, const char *file_name, int num_frames, int rowsc, int colsc, int rowsc_, int colsc_) {
  return compare_output(all_out_frames, image_size, file_name, num_frames, rowsc, colsc, rowsc_, colsc_);
}


