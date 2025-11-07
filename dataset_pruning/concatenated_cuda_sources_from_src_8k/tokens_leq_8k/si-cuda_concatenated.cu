================================================================================
PROGRAM: si-cuda
SOURCE FILES: 6
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/6: helpers.cuh
// RELATIVE PATH: include/helpers.cuh
////////////////////////////////////////////////////////////////////////////////

#ifndef HELPERS_CUH
#define HELPERS_CUH

#pragma once

#define errorCheck(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
    if (code != cudaSuccess)
    {
        fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

#endif //HELPERS_CUH



////////////////////////////////////////////////////////////////////////////////
// FILE 2/6: host_timer.hpp
// RELATIVE PATH: include/host_timer.hpp
////////////////////////////////////////////////////////////////////////////////


#ifndef HOST_TIMER_HPP
#define HOST_TIMER_HPP

#pragma once

#include <chrono>
#include <algorithm>
#include <fmt/core.h>

struct Interval {
    typedef std::chrono::high_resolution_clock::time_point interval_point;
    interval_point begin;
    interval_point end;
    std::string name;
    Interval(const std::string& name) : name(name) {}
};

struct HostTimer {
    std::vector<Interval*> intervals;
    Interval* add(const std::string& name) {
        auto* interval = new Interval(name);
        interval->begin = std::chrono::high_resolution_clock::now();
        intervals.push_back(interval);
        return interval;
    }
    static void finish(Interval * interval) {
        interval->end = std::chrono::high_resolution_clock::now();
    }
    double sum(std::string const& name) const {
        double sum = 0.0;
        for(auto& interval : intervals) {
            if (interval->name == name) {
                sum += (std::chrono::duration_cast<std::chrono::microseconds>
                               (interval->end - interval->begin).count() / 1000.0);
            }
        }
        return sum;
    }
    double total() const {
        double total = 0.0;
        for(auto& interval : intervals) {
            total += (std::chrono::duration_cast<std::chrono::microseconds>
                             (interval->end - interval->begin).count() / 1000.0);
        }
        return total;
    }
    void print() {
        fmt::print("┌{0:─^{1}}┐\n", "Host Timings (in ms)", 51);
        std::vector<std::string> distinctNames;
        for(auto& interval : intervals) {
            if (std::find(distinctNames.begin(), distinctNames.end(), interval->name) == distinctNames.end())
                distinctNames.push_back(interval->name);
        }
        for(auto& name : distinctNames) {
            fmt::print("│{1: ^{0}}|{2: ^{0}}│\n", 25, name, sum(name));
        }
        fmt::print("└{1:─^{0}}┘\n", 51, "");
        fmt::print("│{1: ^{0}}|{2: ^{0}}│\n", 25, "Total", total());
        fmt::print("└{1:─^{0}}┘\n", 51, "");
    }
    ~HostTimer() {
        auto it = intervals.begin();
        for(; it != intervals.end(); ++it) delete *it;
    }
};


#endif // HOST_TIMER_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 3/6: io.hpp
// RELATIVE PATH: include/io.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef IO_HPP
#define IO_HPP

#pragma once

#include <fstream>
#include <string>
#include <fmt/ostream.h>
#include "util.hpp"

struct Dataset {
    unsigned int cardinality; // k
    unsigned int universe;
    unsigned long totalElements;
    unsigned int* sizes;
    unsigned int* elements;
    unsigned int* offsets;

    ~Dataset() {
        delete[] sizes;
        delete[] elements;
    }
};

Dataset* readDataset(std::string& path)
{
    Dataset* d = new Dataset;

    std::ifstream infile;
    infile.open(path, std::ios::binary | std::ios::in);
    infile.read((char*)&(d->cardinality), sizeof(d->cardinality));
    infile.read((char*)&(d->universe), sizeof(d->universe));
    infile.read((char*)&(d->totalElements), sizeof(d->totalElements));

    d->sizes = new unsigned int[d->cardinality];

    for (unsigned int i = 0; i < d->cardinality; ++i) {
        unsigned int tmp;
        infile.read((char*)&tmp, sizeof(tmp));
        d->sizes[i] = tmp;
    }

    d->elements = new unsigned int[d->totalElements];

    for (unsigned long i = 0; i < d->totalElements; ++i) {
        unsigned int tmp;
        infile.read((char*)&tmp, sizeof(tmp));
        d->elements[i] = tmp;
    }

    infile.close();

    return d;
}

std::vector<std::vector<unsigned int>> datasetToCollection(Dataset* d) {
    std::vector<std::vector<unsigned int>>  sets(d->cardinality);
    unsigned long offset = 0;
    // initialize sets
    for (unsigned int i = 0; i < d->cardinality; ++i) {
        sets[i].reserve(d->sizes[i]);
        for (unsigned int j = 0; j < d->sizes[i]; ++j) {
            sets[i].push_back(d->elements[offset + j]);
        }
        offset += d->sizes[i];
    }
    return sets;
}

void writeDataset(unsigned int k, unsigned int universe, unsigned long totalElements,
                  std::vector<std::vector<unsigned int>>& dataset, std::string& path)
{
    std::ofstream outfile;
    outfile.open(path, std::ios::binary | std::ios::out);
    outfile.write((char*)&k, sizeof(k));
    outfile.write((char*)&universe, sizeof(universe));
    outfile.write((char*)&totalElements, sizeof(totalElements));
    // write set lengths
    for (const auto& set : dataset) {
        unsigned int tmp = set.size();
        outfile.write((char*)&tmp, sizeof(tmp));
    }
    for (const auto& set : dataset) {
        for (unsigned int tmp : set) {
            outfile.write((char*)&tmp, sizeof(tmp));
        }
    }
    outfile.close();
}

void writeResult(unsigned int k, std::vector<unsigned int> counts, std::string& output) {
    std::ofstream file;
    file.open(output.c_str());

    for (unsigned int a = 0; a < k; a++) {
        for (unsigned int b = a + 1; b < k; b++) {
            fmt::print(file, "({},{}): {}\n", a + 1, b + 1, counts[triangular_index(k, a, b)]);
        }
    }

    file.close();
}

template <typename T, bool mm = false>
void writeResult(std::vector<tile_pair>& runs, unsigned int partition,
                 std::vector<T>& counts, std::string& output) {
    std::ofstream file;
    file.open(output.c_str());

    unsigned int iter = 0;

    for (auto& run : runs) {
        tile& A = run.first;
        tile& B = run.second;
        bool selfJoin = (A.id == B.id);
        unsigned int partitionOffset = iter * partition * partition;


        for (unsigned int i = A.start; i < A.end; ++i) {
            for (unsigned int j = (selfJoin ? i + 1 : B.start); j < B.end; ++j) {
                unsigned long pairOffset;
                if (selfJoin && !mm) {
                    pairOffset = triangular_index(partition, i - A.id * partition, j - B.id * partition);
                } else {
                    pairOffset = quadratic_index(partition, i - A.id * partition, j - B.id * partition);
                }

                fmt::print(file, "({},{}): {}\n", i + 1, j + 1,
                           (&counts[0] + partitionOffset)[pairOffset]);
            }
        }
        iter++;
    }

    file.close();
}

#endif //IO_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 4/6: util.hpp
// RELATIVE PATH: include/util.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef UTIL_HPP
#define UTIL_HPP

#pragma once

#include <string>
#include <sstream>
#include <iomanip>
#include <vector>

struct tile {
    unsigned int id;
    unsigned int start;
    unsigned int end;
    unsigned int length;

    tile(unsigned int id, unsigned int start, unsigned int end) : id(id), start(start), end(end) {
        length = end - start;
    }
};

typedef std::pair<tile, tile> tile_pair;

std::vector<tile> splitToTiles(unsigned int cardinality, unsigned int partition)
{
    std::vector<tile> tiles;

    unsigned int numOfTiles = std::ceil((double) cardinality / (double) partition);

    for (unsigned int i = 0; i < numOfTiles; ++i) {
        unsigned int start = i * partition;
        unsigned int end = start + partition;
        if (end >= cardinality) end -= (end - cardinality);
        tiles.push_back(tile(i, start, end));
    }

    return tiles;
}

std::vector<tile_pair> findTilePairs(unsigned int cardinality, unsigned int partition)
{
    std::vector<tile_pair> pairs;
    std::vector<tile> tiles = splitToTiles(cardinality, partition);

    for (unsigned int i = 0; i < tiles.size(); ++i) {
        for (unsigned int j = i; j < tiles.size(); ++j) {
            pairs.push_back(std::make_pair(tiles[i], tiles[j]));
        }
    }

    return pairs;
}

unsigned long long combination(unsigned int n, unsigned int k)
{
    if (k > n) return 0;
    if (k * 2 > n) k = n-k;
    if (k == 0) return 1;

    unsigned long long result = n;
    for( unsigned long long i = 2; i <= k; ++i ) {
        result *= (n-i+1);
        result /= i;
    }
    return result;
}

unsigned long long triangular_index(unsigned long long n, unsigned long long i, unsigned long long j) {
    return (n * (n - 1) / 2) - (n - i) * ((n - i) - 1) / 2 + j - i - 1;
}

unsigned long long quadratic_index(unsigned long long n, unsigned long long i, unsigned long long j) {
    return i * n + j;
}

std::string formatBytes(size_t bytes)
{
    size_t gb = 1073741824;
    size_t mb = 1048576;
    size_t kb = 1024;

    std::stringstream stream;
    stream << std::fixed << std::setprecision(3);

    if (bytes >= gb) {
        stream << ((double) bytes / (double) gb) << " GB";
    } else if (bytes >= mb) {
        stream << ((double) bytes / (double) mb) << " MB";
    } else if (bytes >= kb) {
        stream << ((double) bytes / (double) kb) << " KB";
    } else {
        stream << bytes << " bytes";
    }

    return stream.str();
}

#endif //UTIL_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 5/6: generate_dataset.cpp
// RELATIVE PATH: src/generate_dataset.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <vector>
#include <random>
#include <fmt/core.h>
#include <cxxopts.hpp>
#include <boost/dynamic_bitset.hpp>
#include <zipfian_int_distribution.h>
#include <ProgressBar.hpp>
#include "io.hpp"

boost::dynamic_bitset<> generateBitset(unsigned int universe,
                                       unsigned int iterations,
                                       std::string& distribution,
                                       double param,
                                       zipfian_int_distribution<unsigned int>::param_type p);
std::vector<unsigned int> bitsetToVector(boost::dynamic_bitset<>& bitset);

// taken from zipfian_int_distribution.h (it's private)
double zeta(unsigned long __n, double __theta);

int main(int argc, char** argv)
{
    try {
        std::string outputPath;
        std::string distribution = "uniform";
        unsigned int iterations = 10000000;
        double bernoulliP = 0.5; // bernoulli probability
        double stddev = 2.0; // standard deviation
        unsigned int k = 100; // dataset cardinality
        double skew = 0.9;

        cxxopts::Options options(argv[0], "Generate dataset");

        options.add_options()
                ("distribution", "Set element distribution {uniform|normal|bernoulli|zipf} (default: uniform)", cxxopts::value<std::string>(distribution))
                ("output", "Output prefix name for the generated dataset", cxxopts::value<std::string>(outputPath))
                ("prob", "Bernoulli probability", cxxopts::value<double>(bernoulliP))
                ("stdev", "Standard Deviation for normal distribution (default: 2)", cxxopts::value<double>(stddev))
                ("skew", "Theta (i.e. skew factor for zipf distribution)", cxxopts::value<double>(skew))
                ("iterations", "Number of iterations (i.e. approximate set size, default: 10000000)", cxxopts::value<unsigned int>(iterations))
                ("universe", "Universe cardinality", cxxopts::value<unsigned long>())
                ("k", "Dataset size (i.e. number of sets)", cxxopts::value<unsigned int>(k))
                ("help", "Print help");

        auto result = options.parse(argc, argv);

        if (result.count("help")) {
            fmt::print("{}\n", options.help());
            return 0;
        }

        if (!result.count("universe")) {
            fmt::print("{}\n", "No universe given! Exiting...");
            return 1;
        }

        unsigned long universe = result["universe"].as<unsigned long>();

        if (!result.count("output")) {
            outputPath = "out";
        }

        // construct output name
        std::string tmp = distribution + "_" + std::to_string(k) + "_" + std::to_string(universe);

        double param = 0;

        if (distribution == "uniform") {
            tmp += "_" + std::to_string(iterations);
        } else if (distribution == "normal") {
            tmp += "_" + std::to_string(iterations) + "_" + std::to_string(stddev);
            param = stddev;
        } else if (distribution == "bernoulli") {
            tmp += "_" + std::to_string(bernoulliP);
            param = bernoulliP;
        } else { // zipf
            tmp += "_" + std::to_string(iterations) + "_" + std::to_string(skew);
            param = skew;
        }

        tmp.append(".bin");

        // construct dataset
        std::vector<std::vector<unsigned int>> dataset;
        dataset.reserve(k);

        progresscpp::ProgressBar progressBar(k, 70, '#', '-');

        unsigned long totalElements = 0;


        zipfian_int_distribution<unsigned int>::param_type p;

        if (distribution == "zipf") {
            // calculate zeta just once
            p = zipfian_int_distribution<unsigned int>::param_type(1, universe, param, zeta(universe, param));
        }

        for (unsigned int i = 0; i < k; ++i) {
            boost::dynamic_bitset<> bitset = generateBitset(universe, iterations, distribution, param, p);
            std::vector<unsigned int> set = bitsetToVector(bitset);
            dataset.push_back(set);
            totalElements += set.size();
            ++progressBar;
            progressBar.display();
        }

        progressBar.done();

        fmt::print("Sorting sets in ascending order\n");

        std::sort(dataset.begin(), dataset.end(), [](const std::vector<unsigned int>& a, const std::vector<unsigned int>& b) {
            return a.size() < b.size();
        });

        std::string outname = outputPath + "_asc_" + tmp;
        fmt::print("Writing dataset to {}\n", outname);
        writeDataset(k, universe, totalElements, dataset, outname);

        fmt::print("Sorting sets in descending order\n");

        std::sort(dataset.begin(), dataset.end(), [](const std::vector<unsigned int>& a, const std::vector<unsigned int>& b) {
            return a.size() > b.size();
        });

        outname = outputPath + "_desc_" + tmp;
        fmt::print("Writing dataset to {}\n", outname);
        writeDataset(k, universe, totalElements, dataset, outname);


        fmt::print("Finished!\n");

    } catch (const cxxopts::OptionException& e) {
        fmt::print("{}\n", e.what());
        return 1;
    }
    return 0;
}

boost::dynamic_bitset<> generateBitset(unsigned int universe,
                                       unsigned int iterations,
                                       std::string& distribution,
                                       double param,
                                       zipfian_int_distribution<unsigned int>::param_type p)
{
    boost::dynamic_bitset<> bitset(universe);

    std::mt19937_64 gen(19937);

    if (distribution == "uniform") {
        std::uniform_int_distribution<> ud(1, universe);

        for (unsigned int i = 0; i < iterations; ++i) {
            bitset.set(std::round(ud(gen)));
        }
    } else if (distribution == "normal") {
        std::normal_distribution<> nd(universe / 2, param);

        for (unsigned int i = 0; i < iterations; ++i) {
            bitset.set(std::round(nd(gen)));
        }
    } else if (distribution == "bernoulli") {
        std::bernoulli_distribution bd(param);
        for (unsigned int i = 0; i < universe; ++i) {
            if (bd(gen)) {
                bitset.set(i);
            }
        }
    } else { // zipf distribution
        zipfian_int_distribution<unsigned int> zipf(p);

        for (unsigned int i = 0; i < iterations; ++i) {
            bitset.set(zipf(gen));
        }
    }

    return bitset;
}

double zeta(unsigned long __n, double __theta)
{
    double ans = 0.0;
    for(unsigned long i = 1; i <= __n; ++i)
        ans += std::pow(1.0 / i, __theta);
    return ans;
}

std::vector<unsigned int> bitsetToVector(boost::dynamic_bitset<>& bitset)
{
    std::vector<unsigned int> set;
    set.reserve(bitset.count());
    for (unsigned int i = 0; i < bitset.size(); ++i) {
        if (bitset[i]) {
            set.push_back(i + 1);
        }
    }
    return set;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 6/6: main.cu
// RELATIVE PATH: src/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <cxxopts.hpp>
#include <fmt/core.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <thrust/scan.h>
#include "io.hpp"
#include "helpers.cuh"
#include "util.hpp"
#include "host_timer.hpp"

void populateBinaryMatrix(float* input, Dataset* dataset, unsigned int start, unsigned int end);
void populateBinaryTransposeMatrix(float* input, Dataset* dataset, unsigned int partition, unsigned int start, unsigned int end);

int main(int argc, char** argv) {
    try {
        fmt::print(
                "┌{0:─^{1}}┐\n"
                "│{2: ^{1}}|\n"
                "└{0:─^{1}}┘\n", "", 51, "GPU Matrix multiplication set intersection"
        );

        int multiprocessorCount;
        int maxThreadsPerBlock;

        cudaDeviceGetAttribute(&multiprocessorCount, cudaDevAttrMultiProcessorCount, 0);
        cudaDeviceGetAttribute(&maxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, 0);

        size_t freeDeviceMemory, totalDeviceMemory;

        cudaMemGetInfo(&freeDeviceMemory, &totalDeviceMemory);

        // arguments
        std::string input;
        std::string output;
        unsigned int partition = 10000;

        cxxopts::Options options(argv[0], "Help");

        options.add_options()
                ("input", "Input dataset path", cxxopts::value<std::string>(input))
                ("output", "Output result path", cxxopts::value<std::string>(output))
                ("partition", "Number of sets to be processed per GPU invocation", cxxopts::value<unsigned int>(partition))
                ("help", "Print help");

        auto result = options.parse(argc, argv);

        if (result.count("help")) {
            fmt::print("{}\n", options.help());
            return 0;
        }

        if (!result.count("input")) {
            fmt::print("{}\n", "No input dataset given! Exiting...");
            return 1;
        }

        Dataset* d = readDataset(input);

        fmt::print(
                "┌{0:─^{1}}┐\n"
                "│{3: ^{2}}|{4: ^{2}}│\n"
                "│{5: ^{2}}|{6: ^{2}}│\n"
                "│{7: ^{2}}|{8: ^{2}}│\n"
                "└{9:─^{1}}┘\n", "Dataset characteristics", 51, 25,
                "Cardinality", d->cardinality,
                "Universe", d->universe,
                "Total elements", d->totalElements, ""
        );

        d->universe++;
        partition = std::min(d->cardinality, partition);

        d->offsets = new unsigned int[d->cardinality];

        // calculate offsets
        thrust::exclusive_scan(d->sizes, d->sizes + d->cardinality, d->offsets, 0);

        std::vector<tile> tiles = splitToTiles(d->cardinality, partition);
        std::vector<tile_pair> runs = findTilePairs(d->cardinality, partition);

        size_t combinations = partition * partition;

        unsigned long long outputMemory = runs.size() * combinations * sizeof(float);

        unsigned long long deviceMemory = (sizeof(float) * d->universe * partition * 2)
                                          + (sizeof(float) * combinations);

        fmt::print(
                "┌{0:─^{1}}┐\n"
                "│{3: ^{2}}|{4: ^{2}}│\n"
                "│{5: ^{2}}|{6: ^{2}}│\n"
                "│{7: ^{2}}|{8: ^{2}}│\n"
                "│{9: ^{2}}|{10: ^{2}}│\n"
                "└{11:─^{1}}┘\n", "Launch info", 51, 25,
                "Partition", partition,
                "GPU invocations", runs.size(),
                "Required memory (Output)", formatBytes(outputMemory),
                "Required memory (GPU)", formatBytes(deviceMemory),
                ""
        );

        if (deviceMemory > freeDeviceMemory) {
            fmt::print("Error not enough GPU memory ({})!\nExiting...", formatBytes(freeDeviceMemory));
            return 1;
        }

        std::vector<float> counts(runs.size() * combinations);
        float* hostInput = new float[d->universe * partition];
        float* hostInvInput = new float[d->universe * partition];

        memset(hostInput, 0, d->universe * partition * sizeof(float));
        memset(hostInvInput, 0, d->universe * partition * sizeof(float));

        HostTimer hostTimer;
        Interval* device_offload = hostTimer.add("Device offload");

        float* devInput;
        float* devInvInput;
        float* devOutput;

        errorCheck(cudaMalloc((void**) &devInput, d->universe * partition * sizeof(float)))
        errorCheck(cudaMalloc((void**) &devInvInput, d->universe * partition * sizeof(float)))
        errorCheck(cudaMalloc((void**) &devOutput, combinations * sizeof(float)))

        cublasHandle_t handle;
        cublasCreate_v2(&handle);

        float alpha = 1.f;
        float beta = 0.f;

        unsigned int iter = 0;
        for (unsigned int i = 0; i < tiles.size(); ++i) {
            tile& A = tiles[i];

            populateBinaryMatrix(hostInput, d, A.start, A.end);

            errorCheck(cudaMemcpy(devInput, hostInput, d->universe * partition * sizeof(float), cudaMemcpyHostToDevice))

            for (unsigned int j = i; j < tiles.size(); ++j) {
                tile& B = tiles[j];
                populateBinaryTransposeMatrix(hostInvInput, d, partition, B.start, B.end);

                errorCheck(cudaMemcpy(devInvInput, hostInvInput, d->universe * partition * sizeof(float), cudaMemcpyHostToDevice))

                auto status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                          B.length, A.length, d->universe,
                                          &alpha, devInvInput, B.length,
                                          devInput, d->universe,
                                          &beta, devOutput, B.length);

                // transfer result back to host
                errorCheck(cudaMemcpy(&counts[0] + (iter * combinations), devOutput, sizeof(float) * combinations,
                                      cudaMemcpyDeviceToHost))

                // clear binary matrix to ensure correctness
                memset(hostInvInput, 0, d->universe * partition * sizeof(float));

                iter++;
            }
            // clear binary matrix to ensure correctness
            memset(hostInput, 0, d->universe * partition * sizeof(float));
        }

        errorCheck(cudaFree(devInput))
        errorCheck(cudaFree(devInvInput))
        errorCheck(cudaFree(devOutput))
        cublasDestroy_v2(handle);

        cudaDeviceSynchronize();

        HostTimer::finish(device_offload);
        hostTimer.print();

        if (!output.empty()) {
            fmt::print("Writing result to file {}\n", output);
            writeResult<float, true>(runs, partition, counts, output);
            fmt::print("Finished\n");
        }

        delete [] hostInput; 
        delete [] hostInvInput; 
        delete [] d->offsets; 

    } catch (const cxxopts::OptionException& e) {
        fmt::print("{}\n", e.what());
        return 1;
    }
    return 0;
}

void populateBinaryMatrix(float* input, Dataset* d, unsigned int start, unsigned int end)
{
    unsigned int idx = 0;
    for (unsigned int i = start; i < end; ++i) {
        for (size_t j = d->offsets[i]; j < d->offsets[i] + d->sizes[i]; ++j) {
            input[idx * d->universe + d->elements[j]] = 1.0f;
        }
        idx++;
    }
}

void populateBinaryTransposeMatrix(float* input, Dataset* d, unsigned int partition, unsigned int start, unsigned int end)
{
    unsigned int idx = 0;
    for (unsigned int i = start; i < end; ++i) {
        for (size_t j = d->offsets[i]; j < d->offsets[i] + d->sizes[i]; ++j) {
            input[d->elements[j] * partition + idx] = 1.0f;
        }
        idx++;
    }
}


