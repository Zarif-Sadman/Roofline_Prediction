================================================================================
PROGRAM: gamma-correction-cuda
SOURCE FILES: 8
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/8: main.cpp
// RELATIVE PATH: gamma-correction-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#include <iomanip>
#include <iostream>
#include <cuda.h>
#include "utils.hpp"

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

using namespace std;

__global__ 
void gamma_correction(ImgPixel* pixel) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;

	// Lambda to process image with gamma = 2
	const float v = (0.3f * pixel[i].r + 0.59f * pixel[i].g + 0.11f * pixel[i].b) / 255.0;

	std::uint8_t gamma_pixel = static_cast<std::uint8_t>(255 * v * v);
	if (gamma_pixel > 255) gamma_pixel = 255;
	pixel[i].set(gamma_pixel, gamma_pixel, gamma_pixel, gamma_pixel);
}


int main() {
	// Image size is width x height
	int width = 2560;
	int height = 1600;

	Img<ImgFormat::BMP> image{width, height};
	ImgFractal fractal{width, height};

	// Lambda to process image with gamma = 2
	auto gamma_f = [](ImgPixel& pixel) {
		float v = (0.3f * pixel.r + 0.59f * pixel.g + 0.11f * pixel.b) / 255.0;

		std::uint8_t gamma_pixel = static_cast<std::uint8_t>(255 * v * v);
		if (gamma_pixel > 255) gamma_pixel = 255;
		pixel.set(gamma_pixel, gamma_pixel, gamma_pixel, gamma_pixel);
	};

	// fill image with created fractal
	int index = 0;
	image.fill([&index, width, &fractal](ImgPixel& pixel) {
			int x = index % width;
			int y = index / width;

			auto fractal_pixel = fractal(x, y);
			if (fractal_pixel < 0) fractal_pixel = 0;
			if (fractal_pixel > 255) fractal_pixel = 255;
			pixel.set(fractal_pixel, fractal_pixel, fractal_pixel, fractal_pixel);

			++index;
			});

	Img<ImgFormat::BMP> image2 = image;
#ifdef DEBUG
	image.write("fractal_original.bmp");
#endif

	// call standard serial function for correctness check
	image.fill(gamma_f);
#ifdef DEBUG
	image.write("fractal_gamma_serial.bmp");
#endif

	ImgPixel* pixel;
	cudaMalloc((void**)&pixel, sizeof(ImgPixel) * image2.width() * image2.height());
	cudaMemcpy(pixel, image2.data(), sizeof(ImgPixel) * image2.width() * image2.height(), cudaMemcpyHostToDevice);
	gamma_correction <<< dim3(width * height / BLOCK_SIZE), dim3(BLOCK_SIZE) >>> (pixel); 
	cudaMemcpy(image2.data(), pixel, sizeof(ImgPixel) * image2.width() * image2.height(), cudaMemcpyDeviceToHost);

	// check correctness
	if (check(image.begin(), image.end(), image2.begin())) {
		std::cout << "Pass";
	} else {
		std::cout << "Fail";
	}

	cudaDeviceProp props;
	cudaGetDeviceProperties(&props, 0);

	std::cout << ". Run on " << props.name << std::endl;

#ifdef DEBUG
	image.write("fractal_gamma_parallel.bmp");
#endif
	cudaFree(pixel); 

	return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/8: main.cu
// RELATIVE PATH: gamma-correction-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#include <iomanip>
#include <iostream>
#include <chrono>
#include <cuda.h>
#include "utils.hpp"

__global__ 
void gamma_correction(ImgPixel* pixel) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  // Lambda to process image with gamma = 2
  const float v = (0.3f * pixel[i].r + 0.59f * pixel[i].g + 0.11f * pixel[i].b) / 255.f;

  std::uint8_t gamma_pixel = static_cast<std::uint8_t>(255.f * v * v);
  if (gamma_pixel > 255) gamma_pixel = 255;
  pixel[i].set(gamma_pixel, gamma_pixel, gamma_pixel, gamma_pixel);
}

int main(int argc, char* argv[]) {
  if (argc != 5) {
    printf("Usage: %s <image width> <image height> <block size> <repeat>\n", argv[0]);
    return 1;
  }
  const int width = atoi(argv[1]);
  const int height = atoi(argv[2]);
  const int block_size = atoi(argv[3]);
  const int repeat = atoi(argv[4]);

  Img<ImgFormat::BMP> image{width, height};
  ImgFractal fractal{width, height};

  // Lambda to process image with gamma = 2
  auto gamma_f = [](ImgPixel& pixel) {
    float v = (0.3f * pixel.r + 0.59f * pixel.g + 0.11f * pixel.b) / 255.f;

    std::uint8_t gamma_pixel = static_cast<std::uint8_t>(255.f * v * v);
    if (gamma_pixel > 255) gamma_pixel = 255;
    pixel.set(gamma_pixel, gamma_pixel, gamma_pixel, gamma_pixel);
  };

  // fill image with created fractal
  int index = 0;
  image.fill([&index, width, &fractal](ImgPixel& pixel) {
      int x = index % width;
      int y = index / width;

      auto fractal_pixel = fractal(x, y);
      if (fractal_pixel < 0) fractal_pixel = 0;
      if (fractal_pixel > 255) fractal_pixel = 255;
      pixel.set(fractal_pixel, fractal_pixel, fractal_pixel, fractal_pixel);

      ++index;
  });

  Img<ImgFormat::BMP> image2 = image;
#ifdef DEBUG
  image.write("fractal_original.bmp");
#endif

  // call standard serial function for correctness check
  image.fill(gamma_f);
#ifdef DEBUG
  image.write("fractal_gamma_serial.bmp");
#endif

  ImgPixel* pixel;
  cudaMalloc((void**)&pixel, sizeof(ImgPixel) * image2.width() * image2.height());
  
  dim3 grids (width * height / block_size);
  dim3 blocks (block_size); 

  float total_time = 0.f;

  for (int i = 0; i < repeat; i++) {
    cudaMemcpy(pixel, image2.data(), sizeof(ImgPixel) * image2.width() * image2.height(), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();

    gamma_correction <<<grids, blocks>>> (pixel); 

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;
  }
  printf("Average kernel execution time %f (s)\n", (total_time * 1e-9f) / repeat);

  cudaMemcpy(image2.data(), pixel, sizeof(ImgPixel) * image2.width() * image2.height(), cudaMemcpyDeviceToHost);

  // check correctness
  if (check(image.begin(), image.end(), image2.begin())) {
    std::cout << "PASS\n";
  } else {
    std::cout << "FAIL\n";
  }

#ifdef DEBUG
  image.write("fractal_gamma_parallel.bmp");
#endif
  cudaFree(pixel); 

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/8: Img.hpp
// RELATIVE PATH: utils/Img.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _GAMMA_UTILS_IMG_HPP
#define _GAMMA_UTILS_IMG_HPP

#include "ImgPixel.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>

// Image class definition
template <typename Format>
class Img {
 private:
  Format _format;
  std::int32_t _width;
  std::int32_t _height;
  std::vector<ImgPixel> _pixels;

  using Iterator = std::vector<ImgPixel>::iterator;
  using ConstIterator = std::vector<ImgPixel>::const_iterator;

 public:
  /////////////////////
  // SPECIAL METHODS //
  /////////////////////

  Img(std::int32_t width, std::int32_t height);

  void reset(std::int32_t width, std::int32_t height);

  ///////////////
  // ITERATORS //
  ///////////////

  Iterator begin() noexcept;
  Iterator end() noexcept;
  ConstIterator begin() const noexcept;
  ConstIterator end() const noexcept;
  ConstIterator cbegin() const noexcept;
  ConstIterator cend() const noexcept;

  /////////////
  // GETTERS //
  /////////////

  std::int32_t width() const noexcept;
  std::int32_t height() const noexcept;

  ImgPixel const* data() const noexcept;
  ImgPixel* data() noexcept;

  ///////////////////
  // FUNCTIONALITY //
  ///////////////////

  void write(std::string const& filename) const;

  template <typename Functor>
  void fill(Functor f);
  void fill(ImgPixel pixel);
  void fill(ImgPixel pixel, std::int32_t row, std::int32_t col);
};

///////////////////////////////////////////////
// IMG CLASS IMPLEMENTATION: SPECIAL METHODS //
///////////////////////////////////////////////

template <typename Format>
Img<Format>::Img(std::int32_t width, std::int32_t height)
    : _format(width, height) {
  _pixels.resize(width * height);

  _width = width;
  _height = height;
}

template <typename Format>
void Img<Format>::reset(std::int32_t width, std::int32_t height) {
  _pixels.resize(width * height);

  _width = width;
  _height = height;

  _format.reset(width, height);
}

/////////////////////////////////////////
// IMG CLASS IMPLEMENTATION: ITERATORS //
/////////////////////////////////////////

template <typename Format>
typename Img<Format>::Iterator Img<Format>::begin() noexcept {
  return _pixels.begin();
}

template <typename Format>
typename Img<Format>::Iterator Img<Format>::end() noexcept {
  return _pixels.end();
}

template <typename Format>
typename Img<Format>::ConstIterator Img<Format>::begin() const noexcept {
  return _pixels.begin();
}

template <typename Format>
typename Img<Format>::ConstIterator Img<Format>::end() const noexcept {
  return _pixels.end();
}

template <typename Format>
typename Img<Format>::ConstIterator Img<Format>::cbegin() const noexcept {
  return _pixels.begin();
}

template <typename Format>
typename Img<Format>::ConstIterator Img<Format>::cend() const noexcept {
  return _pixels.end();
}

///////////////////////////////////////
// IMG CLASS IMPLEMENTATION: GETTERS //
///////////////////////////////////////

template <typename Format>
std::int32_t Img<Format>::width() const noexcept {
  return _width;
}

template <typename Format>
std::int32_t Img<Format>::height() const noexcept {
  return _height;
}

template <typename Format>
ImgPixel const* Img<Format>::data() const noexcept {
  return _pixels.data();
}

template <typename Format>
ImgPixel* Img<Format>::data() noexcept {
  return _pixels.data();
}

/////////////////////////////////////////////
// IMG CLASS IMPLEMENTATION: FUNCTIONALITY //
/////////////////////////////////////////////

template <typename Format>
void Img<Format>::write(std::string const& filename) const {
  if (_pixels.empty()) {
    std::cerr << "Img::write:: image is empty" << std::endl;
    return;
  }

  std::ofstream filestream(filename, std::ios::binary);

  _format.write(filestream, *this);
}

template <typename Format>
template <typename Functor>
void Img<Format>::fill(Functor f) {
  if (_pixels.empty()) {
    std::cerr << "Img::fill(Functor): image is empty" << std::endl;
    return;
  }

  for (auto& pixel : _pixels) f(pixel);
}

template <typename Format>
void Img<Format>::fill(ImgPixel pixel) {
  if (_pixels.empty()) {
    std::cerr << "Img::fill(ImgPixel): image is empty" << std::endl;
    return;
  }

  std::fill(_pixels.begin(), _pixels.end(), pixel);
}

template <typename Format>
void Img<Format>::fill(ImgPixel pixel, int row, int col) {
  if (_pixels.empty()) {
    std::cerr << "Img::fill(ImgPixel): image is empty" << std::endl;
    return;
  }

  if (row >= _height || row < 0 || col >= _width || col < 0) {
    std::cerr << "Img::fill(ImgPixel, int, int): out of range" << std::endl;
    return;
  }

  _pixels.at(row * _width + col) = pixel;
}

#endif  // _GAMMA_UTILS_IMG_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 4/8: ImgAlgorithm.hpp
// RELATIVE PATH: utils/ImgAlgorithm.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _GAMMA_UTILS_IMGALGORITHM_HPP
#define _GAMMA_UTILS_IMGALGORITHM_HPP

#include <cmath>
#include <cstdint>

// struct to store fractal that image will fill from
class ImgFractal {
 private:
  const std::int32_t _width;
  const std::int32_t _height;

  double _cx = -0.7436;
  double _cy = 0.1319;

  double _magn = 2000000.0;
  int _maxIterations = 1000;

 public:
  ImgFractal(std::int32_t width, std::int32_t height)
      : _width(width), _height(height) {}

  double operator()(std::int32_t x, std::int32_t y) const {
    double fx = (double(x) - double(_width) / 2) * (1 / _magn) + _cx;
    double fy = (double(y) - double(_height) / 2) * (1 / _magn) + _cy;

    double res = 0;
    double nx = 0;
    double ny = 0;
    double val = 0;

    for (int i = 0; nx * nx + ny * ny <= 4 && i < _maxIterations; ++i) {
      val = nx * nx - ny * ny + fx;
      ny = 2 * nx * ny + fy;
      nx = val;

      res += std::exp(-std::sqrt(nx * nx + ny * ny));
    }

    return res;
  }
};

#endif  // _GAMMA_UTILS_IMGALGORITHM_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 5/8: ImgFormat.hpp
// RELATIVE PATH: utils/ImgFormat.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _GAMMA_UTILS_IMGFORMAT_HPP
#define _GAMMA_UTILS_IMGFORMAT_HPP

#include "ImgPixel.hpp"

#include <fstream>

namespace ImgFormat {

// struct to store an image in BMP format
struct BMP {
 private:
  using FileHeader = struct {
    // not from specification
    // was added for alignemt
    // store size of rest of the fields
    std::uint16_t sizeRest;  // file header size in bytes

    std::uint16_t type;
    std::uint32_t size;  // file size in bytes
    std::uint32_t reserved;
    std::uint32_t offBits;  // cumulative header size in bytes
  };

  using InfoHeader = struct {
    // from specification
    // store size of rest of the fields
    std::uint32_t size;  // info header size in bytes

    std::int32_t width;   // image width in pixels
    std::int32_t height;  // image height in pixels
    std::uint16_t planes;
    std::uint16_t bitCount;      // color depth
    std::uint32_t compression;   // compression
    std::uint32_t sizeImage;     // image map size in bytes
    std::int32_t xPelsPerMeter;  // pixel per metre (y axis)
    std::int32_t yPelsPerMeter;  // pixel per metre (y axis)
    std::uint32_t clrUsed;       // color pallete (0 is default)
    std::uint32_t clrImportant;
  };

  FileHeader _fileHeader;
  InfoHeader _infoHeader;

 public:
  BMP(std::int32_t width, std::int32_t height) noexcept {
    reset(width, height);
  }

  void reset(std::int32_t width, std::int32_t height) noexcept {
    uint32_t padSize = (4 - (width * sizeof(ImgPixel)) % 4) % 4;
    uint32_t mapSize = width * height * sizeof(ImgPixel) + height * padSize;
    uint32_t allSize = mapSize + _fileHeader.sizeRest + _infoHeader.size;

    _fileHeader.sizeRest = 14;  // file header size in bytes
    _fileHeader.type = 0x4d42;
    _fileHeader.size = allSize;  // file size in bytes
    _fileHeader.reserved = 0;
    _fileHeader.offBits = 54;  // sizeRest + size -> 14 + 40 -> 54

    _infoHeader.size = 40;        // info header size in bytes
    _infoHeader.width = width;    // image width in pixels
    _infoHeader.height = height;  // image height in pixels
    _infoHeader.planes = 1;
    _infoHeader.bitCount = 32;        // color depth
    _infoHeader.compression = 0;      // compression
    _infoHeader.sizeImage = mapSize;  // image map size in bytes
    _infoHeader.xPelsPerMeter = 0;    // pixel per metre (x axis)
    _infoHeader.yPelsPerMeter = 0;    // pixel per metre (y axis)
    _infoHeader.clrUsed = 0;          // color pallete (0 is default)
    _infoHeader.clrImportant = 0;
  }

  template <template <class> class Image, typename Format>
  void write(std::ofstream& ostream, Image<Format> const& image) const {
    ostream.write(reinterpret_cast<char const*>(&_fileHeader.type),
                  _fileHeader.sizeRest);

    ostream.write(reinterpret_cast<char const*>(&_infoHeader),
                  _infoHeader.size);

    ostream.write(reinterpret_cast<char const*>(image.data()),
                  image.width() * image.height() * sizeof(image.data()[0]));
  }

  FileHeader const& fileHeader() const noexcept { return _fileHeader; }
  InfoHeader const& infoHeader() const noexcept { return _infoHeader; }
};

}  // namespace ImgFormat

#endif  // _GAMMA_UTILS_IMGFORMAT_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 6/8: ImgPixel.hpp
// RELATIVE PATH: utils/ImgPixel.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _GAMMA_UTILS_IMGPIXEL_HPP
#define _GAMMA_UTILS_IMGPIXEL_HPP

#include <cstdint>
#include <ostream>

// struct to store a pixel of image
struct ImgPixel {
  std::uint8_t b;
  std::uint8_t g;
  std::uint8_t r;
  std::uint8_t a;

  bool operator==(ImgPixel const& other) const {
    return (b == other.b) && (g == other.g) && (r == other.r) && (a == other.a);
  }

  bool operator!=(ImgPixel const& other) const { return !(*this == other); }

  __host__ __device__
  void set(std::uint8_t blue, std::uint8_t green, std::uint8_t red,
           std::uint8_t alpha) {
    b = blue;
    g = green;
    r = red;
    a = alpha;
  }
};

std::ostream& operator<<(std::ostream& output, ImgPixel const& pixel) {
  return output << "(" << unsigned(pixel.r) << ", " << unsigned(pixel.g) << ", "
                << unsigned(pixel.b) << ", " << unsigned(pixel.a) << ")";
}

#endif  // _GAMMA_UTILS_IMGPIXEL_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 7/8: Other.hpp
// RELATIVE PATH: utils/Other.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _GAMMA_UTILS_OTHER_HPP
#define _GAMMA_UTILS_OTHER_HPP

#include <chrono>

// function for time measuring
inline double get_time_in_sec() {
  namespace ch = std::chrono;
  return ch::time_point_cast<ch::milliseconds>(ch::steady_clock::now())
             .time_since_epoch()
             .count() *
         1.e-3;
}

// function to check correctness
template <typename It>
bool check(It begin1, It end1, It begin2) {
  for (; begin1 != end1; ++begin1, ++begin2) {
    if (*begin1 != *begin2) return false;
  }

  return true;
}

#endif  // _GAMMA_UTILS_OTHER_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 8/8: utils.hpp
// RELATIVE PATH: gamma-correction-cuda/utils.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _GAMMA_UTILS_HPP
#define _GAMMA_UTILS_HPP

#include "utils/Img.hpp"
#include "utils/ImgAlgorithm.hpp"
#include "utils/ImgFormat.hpp"
#include "utils/ImgPixel.hpp"

#include "utils/Other.hpp"

#endif  // _GAMMA_UTILS_HPP


