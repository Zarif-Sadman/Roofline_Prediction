================================================================================
PROGRAM: hogbom-cuda
SOURCE FILES: 8
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/8: kernels.cu
// RELATIVE PATH: hogbom-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#include <vector>
#include <iostream>
#include <cmath>
#include <cassert>
#include <cstddef>
#include "kernels.h"
#include "timer.h"

// grids and blocks are constant for the findPeak kernel
#define findPeakNBlocks 128
#define findPeakWidth 256

struct Peak {
  size_t pos;
  float val;
};

struct Position {
  __host__ __device__
    Position(int _x, int _y) : x(_x), y(_y) { };
  int x;
  int y;
};

__host__ __device__
static Position idxToPos(const size_t idx, const int width)
{
  const int y = idx / width;
  const int x = idx % width;
  return Position(x, y);
}

__device__
static size_t posToIdx(const int width, const Position& pos)
{
  return (pos.y * width) + pos.x;
}

__global__
void k_findPeak(
  const float *__restrict__ image, 
  size_t size,
  Peak *__restrict__ absPeak)
{

  __shared__ float maxVal[findPeakWidth];
  __shared__ size_t maxPos[findPeakWidth];
  const int column = threadIdx.x + (blockIdx.x * blockDim.x);
  maxVal[threadIdx.x] = 0.f;
  maxPos[threadIdx.x] = 0;

  for (int idx = column; idx < size; idx += findPeakWidth*findPeakNBlocks) {
    if (fabsf(image[idx]) > fabsf(maxVal[threadIdx.x])) {
      maxVal[threadIdx.x] = image[idx];
      maxPos[threadIdx.x] = idx;
    }
  }

  __syncthreads();

  if (threadIdx.x == 0) {
    absPeak[blockIdx.x].val = 0.f;
    absPeak[blockIdx.x].pos = 0;
    for (int i = 0; i < findPeakWidth; ++i) {
      if (fabsf(maxVal[i]) > fabsf(absPeak[blockIdx.x].val)) {
        absPeak[blockIdx.x].val = maxVal[i];
        absPeak[blockIdx.x].pos = maxPos[i];
      }
    }
  }
}

static Peak findPeak(const float* d_image, Peak* d_peak, size_t size)
{
  const int nBlocks = findPeakNBlocks;
  Peak peaks[nBlocks];

  // Find peak
  k_findPeak<<<nBlocks, findPeakWidth>>>(d_image, size, d_peak);

  // Get the peaks array back from the device
  cudaMemcpy(&peaks, d_peak, nBlocks * sizeof(Peak), cudaMemcpyDeviceToHost);

  // Each thread block returned a peak, find the absolute maximum
  Peak p;
  p.val = 0.f;
  p.pos = 0;
  for (int i = 0; i < nBlocks; ++i) {
    if (fabsf(peaks[i].val) > fabsf(p.val)) {
      p.val = peaks[i].val;
      p.pos = peaks[i].pos;
    }
  }

  return p;
}

__global__
void k_subtractPSF(
    const float *__restrict__ d_psf,
    const int psfWidth,
          float *__restrict__ d_residual,
    const int residualWidth,
    const int startx, const int starty,
    const int stopx, const int stopy,
    const int diffx, const int diffy,
    const float absPeakVal, const float gain)
{   
  const int x = startx + threadIdx.x + blockIdx.x * blockDim.x;
  const int y = starty + threadIdx.y + blockIdx.y * blockDim.y;

  // thread blocks are of size 16, but the workload is not always a multiple of 16
  if (x <= stopx && y <= stopy) {
    d_residual[posToIdx(residualWidth, Position(x, y))] -= gain * absPeakVal
      * d_psf[posToIdx(psfWidth, Position(x - diffx, y - diffy))];
  }
}

static void subtractPSF(const float* d_psf, const int psfWidth,
    float* d_residual, const int residualWidth,
    const size_t peakPos, const size_t psfPeakPos,
    const float absPeakVal, const float gain)
{
  const int blockDim = 16;

  const int rx = idxToPos(peakPos, residualWidth).x;
  const int ry = idxToPos(peakPos, residualWidth).y;

  const int px = idxToPos(psfPeakPos, psfWidth).x;
  const int py = idxToPos(psfPeakPos, psfWidth).y;

  const int diffx = rx - px;
  const int diffy = ry - px;

  const int startx = std::max(0, rx - px);
  const int starty = std::max(0, ry - py);

  const int stopx = std::min(residualWidth - 1, rx + (psfWidth - px - 1));
  const int stopy = std::min(residualWidth - 1, ry + (psfWidth - py - 1));

  // Note: Both start* and stop* locations are inclusive.
  const int blocksx = (stopx-startx + blockDim) / blockDim;
  const int blocksy = (stopy-starty + blockDim) / blockDim;

  dim3 numBlocks(blocksx, blocksy);
  dim3 threadsPerBlock(blockDim, blockDim);
  k_subtractPSF<<<numBlocks,threadsPerBlock>>>(d_psf, psfWidth, d_residual, residualWidth,
      startx, starty, stopx, stopy, diffx, diffy, absPeakVal, gain);
}

HogbomTest::HogbomTest()
{
}

HogbomTest::~HogbomTest()
{
}

void HogbomTest::deconvolve(const std::vector<float>& dirty,
    const size_t dirtyWidth,
    const std::vector<float>& psf,
    const size_t psfWidth,
    std::vector<float>& model,
    std::vector<float>& residual)
{
  residual = dirty;

  // Initialise a peaks array on the device. Each thread block will return
  // a peak. Note:  the d_peaks array is not initialized (hence avoiding the
  // memcpy), it is up to the device function to do that
  Peak* d_peaks;
  cudaMalloc((void **) &d_peaks, findPeakNBlocks * sizeof(Peak));

  float* d_psf;
  float* d_residual;
  const size_t psf_size = psf.size();
  const size_t residual_size = residual.size();
  cudaMalloc((void **) &d_psf, psf_size * sizeof(float));
  cudaMalloc((void **) &d_residual, residual_size * sizeof(float));

  cudaMemcpy(d_psf, &psf[0], psf_size * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_residual, &residual[0], residual_size * sizeof(float), cudaMemcpyHostToDevice);

  // Find peak of PSF
  Peak psfPeak = findPeak(d_psf, d_peaks, psf_size);

  std::cout << "Found peak of PSF: " << "Maximum = " << psfPeak.val 
    << " at location " << idxToPos(psfPeak.pos, psfWidth).x << ","
    << idxToPos(psfPeak.pos, psfWidth).y << std::endl;
  assert(psfPeak.pos <= psf_size);

  cudaDeviceSynchronize();
  Stopwatch sw;
  sw.start();

  for (unsigned int i = 0; i < niters; ++i) {
    // Find peak in the residual image
    Peak peak = findPeak(d_residual, d_peaks, residual_size);

    assert(peak.pos <= residual_size);

    // Check if threshold has been reached
    if (fabsf(peak.val) < threshold) {
      std::cout << "Reached stopping threshold" << std::endl;
    }

    // Subtract the PSF from the residual image (this function will launch
    // an kernel asynchronously, need to sync later
    subtractPSF(d_psf, psfWidth, d_residual, dirtyWidth, peak.pos, psfPeak.pos, peak.val, gain);

    // Add to model
    model[peak.pos] += peak.val * gain;
  }

  cudaDeviceSynchronize();
  const double time = sw.stop();

  // Report on timings
  std::cout << "    Time " << time << " (s) " << std::endl;
  std::cout << "    Time per cycle " << time / niters * 1000 << " (ms)" << std::endl;
  std::cout << "    Cleaning rate  " << niters / time << " (iterations per second)" << std::endl;
  std::cout << "Done" << std::endl;

  // Copy device arrays back into the host 
  cudaMemcpy(&residual[0], d_residual, residual.size() * sizeof(float), cudaMemcpyDeviceToHost);

  // Free device memory
  cudaFree(d_peaks);
  cudaFree(d_psf);
  cudaFree(d_residual);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/8: kernels.h
// RELATIVE PATH: hogbom-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

#ifndef HOGBOM_TEST_H
#define HOGBOM_TEST_H

#include <vector>
#include <cstddef>

extern unsigned int niters;
extern const float gain;
extern const float threshold;

class HogbomTest {
  public:
    HogbomTest();
    ~HogbomTest();

    void deconvolve(const std::vector<float>& dirty,
        const size_t dirtyWidth,
        const std::vector<float>& psf,
        const size_t psfWidth,
        std::vector<float>& model,
        std::vector<float>& residual);
  private:
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/8: main.cpp
// RELATIVE PATH: hogbom-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <vector>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cstddef>
#include <cmath>
#include <sys/stat.h>

#include "utils.h"
#include "timer.h"
#include "reference.h"
#include "kernels.h"

unsigned int niters;
const float gain = 0.1f;
const float threshold = 0.00001f;

int main(int argc, char* argv[])
{
  if (argc != 4) {
    std::cout << "Usage: " << argv[0]
              << " <dirty image> <PSF file> <repeat>" << std::endl;
    return 1;
  }

  // Load dirty image and psf
  const char* dirtyFile = argv[1];  // dirty.img
  const char* psfFile = argv[2];    // psf.img
  niters = atoi(argv[3]);           // iterations

  std::cout << "Reading dirty image and psf image" << std::endl;
  std::vector<float> dirty = readImage(dirtyFile);
  const size_t dim = checkSquare(dirty);

  std::vector<float> psf = readImage(psfFile);
  const size_t psfDim = checkSquare(psf);

  // Reports some numbers
  std::cout << "Iterations = " << niters << std::endl;
  std::cout << "Image dimensions = " << dim << "x" << dim << std::endl;

#ifdef VERIFY
  // Run the golden version of the code
  std::vector<float> goldenResidual;
  std::vector<float> goldenModel(dirty.size());
  zeroInit(goldenModel);
  {
    // Time the serial (Golden) CPU implementation (may take a while)
    std::cout << "+++++ Serial processing on a CPU +++++" << std::endl;
    HogbomGolden golden;

    Stopwatch sw;
    sw.start();
    golden.deconvolve(dirty, dim, psf, psfDim, goldenModel, goldenResidual);
    const double time = sw.stop();

    // Report timings
    std::cout << "    Time " << time << " (s) " << std::endl;
    std::cout << "    Time per cycle " << time / niters * 1000 << " (ms)" << std::endl;
    std::cout << "    Cleaning rate  " << niters / time << " (iterations per second)" << std::endl;
    std::cout << "Done" << std::endl;
  }
#endif

#ifdef OUTPUT
  // Write images out
  writeImage("residual.img", goldenResidual);
  writeImage("model.img", goldenModel);
#endif

  // Run the device version of the code
  std::vector<float> deviceResidual;
  std::vector<float> deviceModel(dirty.size());
  zeroInit(deviceModel);
  {
    // Time for the implementation targeting a device
    std::cout << "+++++ Offload processing on a device +++++" << std::endl;
    HogbomTest device;
    device.deconvolve(dirty, dim, psf, psfDim, deviceModel, deviceResidual);
  }

#ifdef VERIFY
  std::cout << "Verifying model...";
  const bool modelDiff = compare(goldenModel, deviceModel);
  if (!modelDiff) {
    std::cout << "FAIL" << std::endl;
  } else {
    std::cout << "PASS" << std::endl;
  }

  std::cout << "Verifying residual...";
  const bool residualDiff = compare(goldenResidual, deviceResidual);
  if (!residualDiff) {
    std::cout << "FAIL" << std::endl;
  } else {
    std::cout << "PASS" << std::endl;
  }
#endif

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/8: reference.cpp
// RELATIVE PATH: hogbom-cuda/reference.cpp
////////////////////////////////////////////////////////////////////////////////

#include <vector>
#include <iostream>
#include <cmath>
#include "reference.h"

HogbomGolden::HogbomGolden()
{
}

HogbomGolden::~HogbomGolden()
{
}

void HogbomGolden::deconvolve(const std::vector<float>& dirty,
    const size_t dirtyWidth,
    const std::vector<float>& psf,
    const size_t psfWidth,
    std::vector<float>& model,
    std::vector<float>& residual)
{
  residual = dirty;

  // Find the peak of the PSF
  float psfPeakVal = 0.0;
  size_t psfPeakPos = 0;
  findPeak(psf, psfPeakVal, psfPeakPos);
  std::cout << "Found peak of PSF: " << "Maximum = " << psfPeakVal
    << " at location " << idxToPos(psfPeakPos, psfWidth).x << ","
    << idxToPos(psfPeakPos, psfWidth).y << std::endl;

  for (unsigned int i = 0; i < niters; ++i) {
    // Find the peak in the residual image
    float absPeakVal = 0.0;
    size_t absPeakPos = 0;
    findPeak(residual, absPeakVal, absPeakPos);
    //printf("%d %f\n", absPeakPos, absPeakVal);

    // Check if threshold has been reached
    if (fabsf(absPeakVal) < threshold) {
      std::cout << "Reached stopping threshold" << std::endl;
      break;
    }

    // Add to model
    model[absPeakPos] += absPeakVal * gain;

    // Subtract the PSF from the residual image
    subtractPSF(psf, psfWidth, residual, dirtyWidth, absPeakPos, psfPeakPos, absPeakVal, gain);
  }
}

void HogbomGolden::subtractPSF(const std::vector<float>& psf,
    const size_t psfWidth,
    std::vector<float>& residual,
    const size_t residualWidth,
    const size_t peakPos, const size_t psfPeakPos,
    const float absPeakVal,
    const float gain)
{
  const int rx = idxToPos(peakPos, residualWidth).x;
  const int ry = idxToPos(peakPos, residualWidth).y;

  const int px = idxToPos(psfPeakPos, psfWidth).x;
  const int py = idxToPos(psfPeakPos, psfWidth).y;

  const int diffx = rx - px;
  const int diffy = ry - px;

  const int startx = std::max(0, rx - px);
  const int starty = std::max(0, ry - py);

  const int stopx = std::min(residualWidth - 1, rx + (psfWidth - px - 1));
  const int stopy = std::min(residualWidth - 1, ry + (psfWidth - py - 1));

  for (int y = starty; y <= stopy; ++y) {
    for (int x = startx; x <= stopx; ++x) {
      residual[posToIdx(residualWidth, Position(x, y))] -= gain * absPeakVal
        * psf[posToIdx(psfWidth, Position(x - diffx, y - diffy))];
    }
  }
}

void HogbomGolden::findPeak(const std::vector<float>& image,
    float& maxVal, size_t& maxPos)
{
  maxVal = 0.0;
  maxPos = 0;
  const size_t size = image.size();
  for (size_t i = 0; i < size; ++i) {
    if (fabsf(image[i]) > fabsf(maxVal)) {
      maxVal = image[i];
      maxPos = i;
    }
  }
}

HogbomGolden::Position HogbomGolden::idxToPos(const int idx, const size_t width)
{
  const int y = idx / width;
  const int x = idx % width;
  return Position(x, y);
}

size_t HogbomGolden::posToIdx(const size_t width, const HogbomGolden::Position& pos)
{
  return (pos.y * width) + pos.x;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/8: reference.h
// RELATIVE PATH: hogbom-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

#ifndef HOGBOM_GOLDEN_H
#define HOGBOM_GOLDEN_H

#include <vector>
#include <cstddef>

extern unsigned int niters;
extern const float gain;
extern const float threshold;

class HogbomGolden {
  public:
    HogbomGolden();
    ~HogbomGolden();

    void deconvolve(const std::vector<float>& dirty,
        const size_t dirtyWidth,
        const std::vector<float>& psf,
        const size_t psfWidth,
        std::vector<float>& model,
        std::vector<float>& residual);

  private:

    struct Position {
      Position(int _x, int _y) : x(_x), y(_y) { };
      int x;
      int y;
    };

    void findPeak(const std::vector<float>& image,
        float& maxVal, size_t& maxPos);

    void subtractPSF(const std::vector<float>& psf,
        const size_t psfWidth,
        std::vector<float>& residual,
        const size_t residualWidth,
        const size_t peakPos, const size_t psfPeakPos,
        const float absPeakVal, const float gain);

    Position idxToPos(const int idx, const size_t width);

    size_t posToIdx(const size_t width, const Position& pos);
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/8: timer.cpp
// RELATIVE PATH: hogbom-cuda/timer.cpp
////////////////////////////////////////////////////////////////////////////////

#include <unistd.h>
#include <sys/times.h>
#include <stdexcept>
#include "timer.h"

Stopwatch::Stopwatch() : m_start(static_cast<clock_t>(-1))
{
}

Stopwatch::~Stopwatch()
{
}

void Stopwatch::start()
{
  struct tms t;
  m_start = times(&t);

  if (m_start == static_cast<clock_t>(-1)) {
    throw std::runtime_error("Error calling times()");
  }
}

double Stopwatch::stop()
{
  struct tms t;
  clock_t stop = times(&t);

  if (m_start == static_cast<clock_t>(-1)) {
    throw std::runtime_error("Start time not set");
  }

  if (stop == static_cast<clock_t>(-1)) {
    throw std::runtime_error("Error calling times()");
  }

  return (static_cast<double>(stop - m_start)) / (static_cast<double>(sysconf(_SC_CLK_TCK)));
}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/8: timer.h
// RELATIVE PATH: hogbom-cuda/timer.h
////////////////////////////////////////////////////////////////////////////////

#ifndef STOPWATCH_H
#define STOPWATCH_H

#include <sys/times.h>

class Stopwatch {
  public:
    Stopwatch();
    ~Stopwatch();
    void start();
    double stop();

  private:
    clock_t m_start;
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 8/8: utils.h
// RELATIVE PATH: hogbom-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

std::vector<float> readImage(const std::string& filename)
{
  struct stat results;
  if (stat(filename.c_str(), &results) != 0) {
    std::cerr << "Error: Could not stat " << filename << std::endl;
    exit(1);
  }

  std::vector<float> image(results.st_size / sizeof(float));
  std::ifstream file(filename.c_str(), std::ios::in | std::ios::binary);
  file.read(reinterpret_cast<char *>(&image[0]), results.st_size);
  file.close();
  return image;
}

#ifdef OUTPUT
void writeImage(const std::string& filename, std::vector<float>& image)
{
  std::ofstream file(filename.c_str(), std::ios::out | std::ios::binary | std::ios::trunc);
  file.write(reinterpret_cast<char *>(&image[0]), image.size() * sizeof(float));
  file.close();
}
#endif

size_t checkSquare(std::vector<float>& vec)
{
  const size_t size = vec.size();
  const size_t singleDim = sqrt(size);
  if (singleDim * singleDim != size) {
    std::cerr << "Error: Image is not square" << std::endl;
    exit(1);
  }

  return singleDim;
}

void zeroInit(std::vector<float>& vec)
{
  for (std::vector<float>::size_type i = 0; i < vec.size(); ++i) {
    vec[i] = 0.0;
  }
}

bool compare(const std::vector<float>& expected, const std::vector<float>& actual)
{
  if (expected.size() != actual.size()) {
    std::cout << "Fail (Vector sizes differ)" << std::endl;
    return false;
  }

  const size_t len = expected.size();
  for (size_t i = 0; i < len; ++i) {
    if (fabs(expected[i] - actual[i]) > 1e-3) {
      std::cout << "Fail (Expected " << expected[i] << " got "
        << actual[i] << " at index " << i << ")" << std::endl;
      return false;
    }
  }

  return true;
}



