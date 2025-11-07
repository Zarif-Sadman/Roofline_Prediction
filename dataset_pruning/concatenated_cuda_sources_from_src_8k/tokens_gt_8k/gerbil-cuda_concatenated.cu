================================================================================
PROGRAM: gerbil-cuda
SOURCE FILES: 45
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/45: _CountingHashTable.h
// RELATIVE PATH: CountingHashTable/_CountingHashTable.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef _COUNTINGHASHTABLE_H_
#define _COUNTINGHASHTABLE_H_

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <stdexcept>

#include "_KeyValuePair.h"

namespace cuda_ds {
	namespace internal {

		template<class KeyType>
		constexpr uint32_t intsPerKey() {
			return sizeof(KeyType) / sizeof(uint32_t);
		}

		/*****************************************************************
		 * External Declaration of CUDA Procedures.
		 * Needed to keep cuda code separated from cpp code.
		 ******************************************************************/

		/**
		 * Add key bundle to hash table.
		 */
		template<uint32_t intsPerKey>
		extern void addToTable(KeyValuePair<intsPerKey> *table, // pointer to the hash table
		                       const uint64_t numEntries,    // maximum number of entries in table
		                       const Key<intsPerKey> *keyBundle,// pointer to the keys that shall be insert
		                       const uint64_t numKeys,                // number of keys to be inserted
		                       cudaStream_t &stream,                // cuda stream to use
		                       Key<intsPerKey> *noSuccessArea,    // pointer to no success area (aka area of shame)
		                       uint64_t *numNoSuccessPtr,// pointer to number of unsuccessful inserted keys
		                       const uint64_t maxNumNoSuccess// maximum number of keys that can be inserted unsuccessfully
		);

		template<uint32_t intsPerKey>
		extern uint64_t _compress(KeyValuePair<intsPerKey> *table,
		                      const uint64_t numEntries, uint64_t *result);

		/**
		 * Sort Keys in gpu memory.
		 */
		template<uint32_t intsPerKey>
		extern void sortKeys(Key<intsPerKey> *keys, const uint64_t numKeys);

		/**
		 * A Data Structure for Counting keys. It is based on the idea
		 * of a counting hash table.
		 * To add method inserts a bundle of keys into the hash table.
		 * The key counts can be determined by calling the count method.
		 *
		 * @param KeyType The type of the keys. The only condition on the
		 * KeyType is that its size must be smaller then 32*4 byte.
		 * @param keyBufferSize The size of a bundle of keys in bytes.
		 * @param countBufferSize The size of the count Buffer in bytes.
		 */
		template<uint32_t intsPerKey, uint64_t keyBufferSize>
		class CountingHashTable {

		protected:

			// constants and tuning parameters
			const static uint32_t numStreams = 4;
			const static uint64_t minNoSuccessAreaSize = 32 * 1024 * 1024;  // 32 MB

			/**************************************************************************
			 * Data in global memory and pointers to it
			 *************************************************************************/
			char *data;                            // hash table data in raw form
			Key<intsPerKey> *keyBuffer;    // pointer to segment with keys to be inserted
			KeyValuePair<intsPerKey> *table;    // pointer to hash table segment
			Key<intsPerKey> *noSuccessArea;        // pointer to area of shame
			uint64_t *numNoSuccessPtr;// number of unsuccessful inserted kmers in current run
			uint64_t *tmp;                        // temporary memory

			/**************************************************************************
			 * Sizes of Segments, etc.
			 *************************************************************************/
			uint64_t size;                // number of bytes allocated to the hash table
			uint64_t maxNumNoSuccess;    // maximal capacity of the no-success-area
			uint64_t numEntries;        // maximal number of entries in hash table
			uint64_t numNoSuccess;        // number of free slots in noSuccessArea
			uint64_t keysProcessed;        // number of keys processed since last check

			// auxilliary data
			cudaStream_t stream[numStreams];    // cuda streams
			uint32_t currentStream;                // stream id
			uint32_t devID;                        // devide ID of cuda device

			/**
			 * Create a new hash table which can use up to size bytes of device memory.
			 *
			 * @param devID The id of the device that is to be used.
			 */
			CountingHashTable(const uint32_t devID = 0) :
					data(nullptr), keyBuffer(nullptr), table(nullptr), noSuccessArea(
					nullptr), numNoSuccessPtr(nullptr), size(0), maxNumNoSuccess(
					0), numEntries(0), numNoSuccess(0), keysProcessed(0), currentStream(
					0), devID(devID) {

				// set device id
				cudaSetDevice(devID);

				// determine amount of memory
				uint64_t freeMem, totalMem;
				cudaMemGetInfo(&freeMem, &totalMem);

				// allocate gpu memory
				size = (uint64_t) (0.8 * freeMem);

				// hash table
				cudaError_t err;
				err = cudaMalloc(&data, size);
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string(
									std::string("cuda_ds::CountingHashTable::CountingHashTable::exception1: ")
									+ cudaGetErrorName(err)) + std::string(": ")
							+ std::string(cudaGetErrorString(err)));
				}

				// create cuda streams
				for (uint32_t i = 0; i < numStreams; i++) {
					err = cudaStreamCreate(&stream[i]);
					if (err != cudaSuccess) {
						throw std::runtime_error(
								std::string(
										std::string("cuda_ds::CountingHashTable::CountingHashTable::exception2: ")
										+ cudaGetErrorName(err))
								+ std::string(": ")
								+ std::string(cudaGetErrorString(err)));
					}
				}

				// do dummy-init
				init(0);
			}

			virtual ~CountingHashTable() {

				// set device id
				cudaSetDevice(devID);

				cudaError_t err;

				// wait for synchronize
				err = cudaDeviceSynchronize();
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string(
									std::string("cuda_ds::~CountingHashTable::exception1: ")
									+ cudaGetErrorName(err)) + std::string(": ")
							+ std::string(cudaGetErrorString(err)));
				}

				// free data
				err = cudaFree(data);
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string(
									std::string("cuda_ds::~CountingHashTable::exception2: ")
									+ cudaGetErrorName(err)) + std::string(": ")
							+ std::string(cudaGetErrorString(err)));
				}

				// destroy streams
				for (int i = 0; i < numStreams; ++i) {
					err = cudaStreamDestroy(stream[i]);
					if (err != cudaSuccess) {
						throw std::runtime_error(
								std::string(
										std::string("cuda_ds::CountingHashTable::~CountingHashTable::exception3: ")
										+ cudaGetErrorName(err))
								+ std::string(": ")
								+ std::string(cudaGetErrorString(err)));
					}
				}
			}

			/**
			 * Add a bundle of keys to the hash table.
			 * @param keyBundle A bundle of keys of size keyBufferSize.
			 * @return True, if keys could be inserted without problems.
			 * False, if there is not enough free space to ensure the
			 * insertion of all keys. In this case, no key of this bundle
			 * will be inserted.
			 */
			bool add(const Key<intsPerKey> *keyBundle, const uint64_t numKeys) {

				/*printf("add: numkeys         = %lu\n", numKeys);
				printf("add: numNoSuccess    = %lu\n", numNoSuccess);
				printf("add: keysProcessed   = %lu\n", keysProcessed);
				printf("add: maxNumNoSuccess = %lu\n", maxNumNoSuccess);*/

				// set device id
				cudaSetDevice(devID);

				// if there is not enough room to insert all keys safely
				if (numNoSuccess + keysProcessed + numKeys > maxNumNoSuccess) {

					// refresh the number of kmers that could not be inserted in the hash table
					cudaMemcpy(&numNoSuccess, numNoSuccessPtr, sizeof(uint64_t),
					           cudaMemcpyDeviceToHost);

					// reset keysProcessed
					keysProcessed = 0;

					// if there is still not enough room to insert all keys safely
					if (numNoSuccess + keysProcessed + numKeys > maxNumNoSuccess) {
						// return false and do not insert anything. extract required!
						return false;
					}
				}

				// buffered copy the keys to gpu and launch add kernel
				uint64_t itemsPerBuffer = keyBufferSize / sizeof(Key<intsPerKey>);

				// for all keys in chunks of size itemsPerBuffer
				for (uint64_t i = 0; i < numKeys; i += itemsPerBuffer) {

					// number of keys in this chunk
					const uint64_t numKeysInChunk =
							(i + 1) * itemsPerBuffer <= numKeys ?
							itemsPerBuffer : (numKeys % itemsPerBuffer);

					// pointer to key buffer (gpu side)
					Key<intsPerKey> *keyBufferPtr =
							(Key<intsPerKey> *) ((char *) keyBuffer
							                     + currentStream * keyBufferSize);

					// copy to gpu
					cudaError_t err = cudaMemcpyAsync(keyBufferPtr, &keyBundle[i],
					                numKeysInChunk * sizeof(Key<intsPerKey>),
					                cudaMemcpyHostToDevice, stream[currentStream]);
					if (err != cudaSuccess) {
						throw std::runtime_error(
								std::string("cuda_ds::CountingHashTable::add::exception1: ")
								+ std::string(cudaGetErrorName(err)) + " "
								+ std::string(cudaGetErrorString(err)));
					}

					// launch Kernel to do the cuda stuff
					addToTable<intsPerKey>(table, numEntries, keyBufferPtr,
					                       numKeysInChunk, stream[currentStream], noSuccessArea,
					                       numNoSuccessPtr, maxNumNoSuccess);

					// switch to next stream
					currentStream++;
					if (currentStream == numStreams)
						currentStream = 0;
				}

				// update number of processed keys
				keysProcessed += numKeys;

				return true;
			}

		public:

			/**
			 * Initialize the hash table for a certain number of
			 * expected distinct keys.
			 *
			 * @param expectedNumberOfDistinctKeys The number of entries is set to be
			 * this number. Note that this number should neither be set to be too large
			 * nor to small.
			 */
			void init(const uint64_t expectedNumberOfDistinctKeys) {

				const size_t maxcap = getMaxCapacity();
				numEntries = std::min(maxcap, expectedNumberOfDistinctKeys);

				// set device id
				cudaSetDevice(devID);

				// wait for synchronize
				cudaError_t err = cudaDeviceSynchronize();
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string("cuda_ds::CountingHashTable::init::exception1: ")
							+ std::string(cudaGetErrorName(err)) + " "
							+ std::string(cudaGetErrorString(err)));
				}

				// distribute pre-allocated memory:
				uint64_t offset = 0;

				// hash table
				table = (KeyValuePair<intsPerKey> *) &data[offset];
				offset += numEntries * sizeof(KeyValuePair<intsPerKey>);

				// kmer bundles to be inserted
				offset = 256 * ((offset + 255) / 256);    // round to next multiple of 256
				keyBuffer = (Key<intsPerKey> *) &data[offset];
				offset += numStreams * keyBufferSize;

				// numNoSuccess
				offset = 256 * ((offset + 255) / 256);    // round to next multiple of 256
				numNoSuccessPtr = (uint64_t *) &data[offset];
				offset += sizeof(uint64_t);

				// tmp
				offset = 256 * ((offset + 255) / 256);    // round to next multiple of 256
				tmp = (uint64_t *) &data[offset];
				offset += sizeof(uint64_t);

				// noSuccess Area
				offset = 256 * ((offset + 255) / 256);    // round to next multiple of 256
				noSuccessArea = (Key<intsPerKey> *) &data[offset];
				maxNumNoSuccess = (size - offset) / sizeof(Key<intsPerKey>);

				if (offset + minNoSuccessAreaSize > size)
					throw std::runtime_error(
							std::string(
									"cuda_ds::CountingHashTable::init::exception2: Allocated Device Memory not sufficient for hash table with ")
							+ std::to_string(numEntries)
							+ std::string(" entries (max. capacity is ")
							+ std::to_string(getMaxCapacity())
							+ std::string(")!"));

				if (maxNumNoSuccess < keyBufferSize / sizeof(Key<intsPerKey>))
					throw std::runtime_error(
							std::string(
									"cuda_ds::CountingHashTable::init::exception3: Not enough free memory available for key bundles of size  ")
							+ std::to_string(keyBufferSize) + "!");

				// do the initialization of the memory
				clear();
			}

			/**
			 * Clears the Hash Table. Do not change the size of the table.
			 */
			void clear() {

				// set device id
				cudaSetDevice(devID);

				cudaError_t err;

				// init hash table with zero
				err = cudaMemset(table, 0,
				                 numEntries * sizeof(KeyValuePair<intsPerKey>));
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string(
									"cuda_ds::CountingHashTable::clear::exception1: ")
							+ std::string(cudaGetErrorName(err)) + " "
							+ std::string(cudaGetErrorString(err)));
				}

				// init numNoSuccess
				err = cudaMemset(numNoSuccessPtr, 0, sizeof(uint64_t));
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string(
									"cuda_ds::CountingHashTable::clear::exception2: ")
							+ std::string(cudaGetErrorName(err)) + " "
							+ std::string(cudaGetErrorString(err)));
				}

				keysProcessed = 0;
				numNoSuccess = 0;
			}

			/**
			 * Wait for current threads to success.
			 */
			void join() const {

				// wait for threads to success
				cudaError_t err = cudaDeviceSynchronize();
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string("gerbil::exception: ")
							+ std::string(cudaGetErrorName(err)) + " "
							+ std::string(cudaGetErrorString(err)));
				}

			}

			/**
			 * Returns the number of table entries of the current configuration.
			 * This number can be changed by calling init().
			 */
			uint64_t getNumEntries() const {
				return numEntries;
			}

			/**
			 * Returns the maximum number of distinct keys that can be inserted
			 * into the hash table (including no success area).
			 */
			uint64_t getMaxNumKeys() const {
				return numEntries + maxNumNoSuccess;
			}

			/**
			 * Returns the maximal number of entries that could be inserted.
			 */
			uint64_t getMaxCapacity() const {

				uint64_t usableSize = size;
				usableSize -= numStreams * keyBufferSize;
				usableSize -= 2 * sizeof(uint64_t);
				usableSize -= minNoSuccessAreaSize;
				usableSize -= 256 * 10;                      // padding

				// maximal number of key-value-pairs that fits in remaining memory
				uint64_t maxNumEntries = usableSize / sizeof(KeyValuePair<intsPerKey>);

				return maxNumEntries;
			}

			/**
			 * Compresses the entries of the hash table such that non-zero entries
			 * are stored subsequently after each other.
			 * @return The number of non-zero entries in the hash table.
			 */
			uint64_t compressEntries() const {
				const uint64_t numEntries = this->getNumEntries();
				if(numEntries>0) {
					return _compress<intsPerKey>(table, numEntries, tmp);
				} else {
					return 0;
				}
			}

		};

	}
}

#endif /* COUNTINGHASHTABLE_HPP_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 2/45: _Key.h
// RELATIVE PATH: CountingHashTable/_Key.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef KEY_H_
#define KEY_H_

#include <cstdint>

namespace cuda_ds {
namespace internal {

#define C_0  453569
#define C_1  5696063


		/**
 * A generic key class that size can be controlled by the template parameter.
 * @param intsPerKey The number of ints per key.
 */
template<uint32_t intsPerKey>
class Key {

private:
	uint32_t data[intsPerKey];

public:

	/**
	 * Hash function based on byte-wise interpretation of the data
	 */
	__device__ uint64_t hash(const uint32_t trial) const {

		// interpret data as uint16_t
		uint16_t* bytes = (uint16_t*) &data;

		uint64_t h1 = 0;
		for (uint32_t i = 0; i < intsPerKey * 2; i++) {
			h1 += C_0 * h1 + bytes[i];
		}
		return h1 + C_1 * trial * trial;
	}

	/**
	 * Simple int-wise Comparison.
	 */
	__device__ bool operator<(const Key<intsPerKey>& other) const {

		for (uint32_t i = 0; i < intsPerKey; i++) {
			if (data[i] < other.data[i])
				return true;
			else if (data[i] > other.data[i])
				return false;
		}
		return false;
	}

	__device__ __host__ bool operator==(const Key<intsPerKey>& other) const {
		for (uint32_t i = 0; i < intsPerKey; i++) {
			if (data[i] != other.data[i])
				return false;
		}

		return true;
	}

	__device__ __host__ bool operator!=(const Key<intsPerKey>& other) const {
		return !operator ==(other);
	}

};

}
}

#endif /* KEY_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 3/45: _KeyValuePair.h
// RELATIVE PATH: CountingHashTable/_KeyValuePair.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef KEYVALUEPAIR_HPP_
#define KEYVALUEPAIR_HPP_

#include <string>
#include <sstream>

#include "_Key.h"

namespace cuda_ds {
namespace internal {

/**
 * This Structure encapsulates a key together with a counter.
 */
template<uint32_t intsPerKey>
class KeyValuePair {
public:
	Key<intsPerKey> key;
	uint32_t count;

public:
	__device__ __host__
	KeyValuePair() :
			count(0) {

	}

	/*KeyValuePair(const KeyType& key) :
			key(key), count(0) {

	}*/

	KeyValuePair(const Key<intsPerKey>& key, const uint32_t count) :
			key(key), count(count) {

	}

	const Key<intsPerKey>& getKey() const {
		return key;
	}

	uint32_t getCount() const {
		return count;
	}

	__device__ __host__
	bool operator<(const KeyValuePair<intsPerKey>& kv) const {
		return key < kv.key;
	}

};

}
}

#endif /* KEYVALUEPAIR_HPP_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 4/45: CountingHashTable.h
// RELATIVE PATH: cuda_ds/CountingHashTable.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef COUNTINGHASHTABLE_H_
#define COUNTINGHASHTABLE_H_

#include "CountingHashTable/_CountingHashTable.h"

namespace cuda_ds {

//#define internal::intsPerKey<KeyType>() sizeof(KeyType) / sizeof(uint32_t)

/**
 * A Data Structure for Counting keys. It is based on the idea
 * of a counting hash table.
 * To add insert inserts a bundle of keys into the hash table.
 * The key counts can be determined by calling the count method.
 *
 * @param KeyType The type of the keys. Attention! KeyType's size
 * has to be a multiple of sizeof(int) and has to be smaller than
 * 32*sizeof(int).
 * @param keyBufferSize Insert the keys in chunks of size keyBufferSize.
 */
template<class KeyType, uint64_t keyBufferSize = 512 * 1024>
class CountingHashTable: public internal::CountingHashTable<
		internal::intsPerKey<KeyType>(), keyBufferSize> {

public:

	/**
	 * Constructor. Just a Wrapper to the internal type.
	 */
	CountingHashTable(const uint32_t devID = 0) :
			internal::CountingHashTable<internal::intsPerKey<KeyType>(),
					keyBufferSize>(devID) {

		// check whether size of KeyType is a multiple of sizeof(uint32_t)
		if (sizeof(KeyType) % sizeof(uint32_t) != 0) {
			std::runtime_error(
					std::string(
							"cuda_ds::CountingHashTable::exception: size of keytype is not a multiple of sizeof(int)."));
		}
	}

	/**
	 * Insert a bundle of keys to the hash table.
	 * @param keyBundle A bundle of keys.
	 * @param numKeys The number of keys to insert into the table.
	 * @return True, if all keys could be insert safely.
	 *         False, if there is not enough room to insert this
	 *         number of keys safely. In this case, no keys are
	 *         insert. An extract is required.
	 */
	bool insert(const KeyType* keyBundle, const uint64_t numKeys) {

		// cast to internal Key type and call internal add
		return this->add(
				(const internal::Key<internal::intsPerKey<KeyType>()>*) keyBundle,
				numKeys);
	}

	/**
	 * Wait until all keys are inserted and count the result.
	 */
	template<uint64_t countBufferSize = 16 * 1024 * 1024>
	void extract(std::vector<std::pair<KeyType, uint32_t>>& counts) const {

		// set device id
		cudaSetDevice(this->devID);

		// wait for threads to success
		/*cudaError_t err;
		 err = cudaDeviceSynchronize();
		 if (err != cudaSuccess) {
		 throw std::runtime_error(
		 std::string(
		 std::string("cuda_ds::exception: ")
		 + cudaGetErrorName(err)) + std::string(": ")
		 + std::string(cudaGetErrorString(err)));
		 }*/

		// compress table. this is a bad idea (worse performance)
		//uint32_t numDifferentKeys = this->compressEntries();
		//printf("keys in hash table: %u\n", numDifferentKeys);
		// Load table to host memory in small chunks
		uint64_t itemsPerBuffer =
				countBufferSize
						/ sizeof(internal::KeyValuePair<
								internal::intsPerKey<KeyType>()>);
		internal::KeyValuePair<internal::intsPerKey<KeyType>()> *hostTable =
				new internal::KeyValuePair<internal::intsPerKey<KeyType>()>[itemsPerBuffer];

		for (uint32_t i = 0; i * itemsPerBuffer < this->getNumEntries(); i++) {

			uint64_t itemsToFetch =
					(i + 1) * itemsPerBuffer < this->getNumEntries() ?
							itemsPerBuffer :
							this->getNumEntries() % itemsPerBuffer;

			cudaMemcpy(hostTable, this->table + i * itemsPerBuffer,
					itemsToFetch
							* sizeof(internal::KeyValuePair<
									internal::intsPerKey<KeyType>()>),
					cudaMemcpyDeviceToHost);

			// copy kmer counts to result vector
			for (int j = 0; j < itemsToFetch; j++) {
				if (hostTable[j].getCount() > 0) {
					//std::pair<KeyType, uint32_t> kv = std::make_pair(*((KeyType*) &hostTable[j].getKey()), hostTable[j].getCount());
					//counts.push_back(kv);
					counts.push_back(
							*((std::pair<KeyType, uint32_t>*) &hostTable[j]));
				}
			}
		}

		delete[] hostTable;

		// Determine if there are any unsuccessfully inserted kmers
		uint64_t numNoSuccess;
		cudaMemcpy(&numNoSuccess, this->numNoSuccessPtr, sizeof(uint64_t),
				cudaMemcpyDeviceToHost);

		printf("keys in free area: %u\n", numNoSuccess);

		assert(numNoSuccess <= this->maxNumNoSuccess);

		// if there are some
		if (numNoSuccess > 0) {

			// sort area of shame
			sortKeys(this->noSuccessArea, numNoSuccess);

			// Load keys (in small chunks)
			internal::Key<internal::intsPerKey<KeyType>()> *hostArea;
			itemsPerBuffer = countBufferSize
					/ sizeof(internal::Key<internal::intsPerKey<KeyType>()>);
			hostArea =
					new internal::Key<internal::intsPerKey<KeyType>()>[itemsPerBuffer];

			// load first buffer
			uint32_t itemsToFetch =
					itemsPerBuffer <= numNoSuccess ?
							itemsPerBuffer : numNoSuccess % itemsPerBuffer;

			cudaMemcpy(hostArea, this->noSuccessArea,
					itemsToFetch
							* sizeof(internal::Key<
									internal::intsPerKey<KeyType>()>),
					cudaMemcpyDeviceToHost);

			// compare with last seen key
			internal::Key<internal::intsPerKey<KeyType>()> lastKey = hostArea[0];
			uint32_t count = 1;

			// compress and add to result vector
			for (uint32_t j = 1; j < itemsToFetch; j++) {
				if (hostArea[j] != lastKey) {
					counts.push_back(
							std::make_pair(*(KeyType*) &lastKey, count));
					lastKey = hostArea[j];
					count = 1;
				} else
					count++;
			}

			// load other buffers (if any)
			for (uint32_t i = 1; i * itemsPerBuffer < numNoSuccess; i++) {

				itemsToFetch =
						(i + 1) * itemsPerBuffer < numNoSuccess ?
								itemsPerBuffer : numNoSuccess % itemsPerBuffer;

				cudaMemcpy(hostArea, this->noSuccessArea + i * itemsPerBuffer,
						itemsToFetch
								* sizeof(internal::Key<
										internal::intsPerKey<KeyType>()>),
						cudaMemcpyDeviceToHost);

				// compress and add to result vector
				for (uint32_t j = 0; j < itemsToFetch; j++) {
					if (hostArea[j] != lastKey) {
						counts.push_back(
								std::make_pair(*(KeyType*) &lastKey, count));
						lastKey = hostArea[j];
						count = 1;
					} else
						count++;
				}
			}

			// insert last seen kmer
			counts.push_back(std::make_pair(*(KeyType*) &lastKey, count));

			delete[] hostArea;
		}

	}

	/**
	 * Print the table.
	 */
	std::string toString() const {
		std::stringstream ss;
		ss << "Table:\n";
		internal::KeyValuePair<internal::intsPerKey<KeyType>()> *hostTable =
				new internal::KeyValuePair<internal::intsPerKey<KeyType>()>[this->numEntries];

		cudaMemcpy(hostTable, this->table,
				this->numEntries
						* sizeof(internal::KeyValuePair<
								internal::intsPerKey<KeyType>()>),
				cudaMemcpyDeviceToHost);

		for (int i = 0; i < this->numEntries; i++) {
			ss << *((KeyType*) &hostTable[i].getKey()) << ": "
					<< hostTable[i].getCount() << "\n";
		}
		delete[] hostTable;
		return ss.str();
	}

};

}

template<class KeyType, uint64_t keyBufferSize>
std::ostream &operator<<(std::ostream &os,
		cuda_ds::CountingHashTable<KeyType, keyBufferSize> const & table) {
	return os << table.toString();
}

#endif /* COUNTINGHASHTABLE_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 5/45: Application.h
// RELATIVE PATH: gerbil/Application.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef APPLICATION_H_
#define APPLICATION_H_

#include "global.h"
#include "FastReader.h"
#include "FastParser.h"
#include "SequenceSplitter.h"
#include "SuperWriter.h"
#include "SuperReader.h"
#include "KmerHasher.h"
#include "KmcWriter.h"
#include "TempFileStatistic.h"

namespace gerbil {

/*
 * Prog
 */
class Application {
	uint32_t _k;							// size of k-mers
	uint8 _m;								// size of minimizers
	uint_tfn _tempFilesNumber;				// number of tempFiles
	uint8 _sequenceSplitterThreadsNumber;	// number of threads for SequenceSplitter
	uint8 _superSplitterThreadsNumber;		// number of threads for SuperSplitter
	uint8 _hasherThreadsNumber;				// number of hash/extract threads
	std::string _fastFileName;				// filename of fast[a/q] (with path)
	std::string _tempFolderName;			// foldername of temp (with path)
	std::string _kmcFileName;				// filename of kmc (with path)
	uint32 _thresholdMin;					// min k-mer counter to store
	uint64 _memSize;						// size of ram in MB
	uint8 _threadsNumber;					// total number of threads
	uint8 _readerParserThreadsNumber;		// number of readers and parsers
	uint8_t _numGPUs;						// number of gpu's to use
	TOutputFormat  _outputFormat;           // which output format to use
	bool _norm;								// normalization of kmers enabled
	uint _singleStep;						// processes only one step (default: 0 => all steps)
	bool _leaveBinStat;						// leaves binStatFile
	bool _histogram;						// prints histogram

	TempFile* _tempFiles;					// bin files (step1 --> step2)

	double _rtRun1;							// realtime for run1
	double _rtRun2;							// realtime for run2

	uint64 _memoryUsage1;					// memory usage for step1
	uint64 _memoryUsage2;					// memory usage for step2

	void checkSystem();

	void autocompleteParams();
	void checkParams();
	void printParamsInfo();

	void printSummary();

	void distributeMemory1(uint32 &frBlocksNumber, uint32 &readBundlesNumber,
			uint32 &superBundlesNumber, uint64 &superWriterBufferSize);
	void distributeMemory2(TempFileStatistic* tempFileStatistic,
			uint32 &superBundlesNumber, uint32 &kmcBundlesNumber,
			uint64 &maxKmcHashtableSize, uint32 &kMerBundlesNumber);

	void saveBinStat();
	void loadBinStat();
public:
	Application();
	~Application();

	void process(const int &argc, char** argv);

	void parseParams(const int &argc, char** argv);

	void run1();

	void run2();
};

}

#endif /* APPLICATION_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 6/45: Bundle.h
// RELATIVE PATH: gerbil/Bundle.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef BUNDLE_H_
#define BUNDLE_H_

#include "KMer.h"

namespace gerbil {


//#define USE_MEM_COPY

	class FastBundle {
	public:
		char data[FAST_BUNDLE_DATA_SIZE_B + 1];
		uint32 size;
		TFileCompr compressType;

		FastBundle() :
				size(0) {
		}

		bool isFull() {
			return size + FAST_BLOCK_SIZE_B > FAST_BUNDLE_DATA_SIZE_B;
		}

		void inline finalize(const TFileCompr& pFileCompr) {
			data[size] = '\0';
			compressType = pFileCompr;
		}

		void inline clear() {
			size = 0;
		}
	};

/*
 * Bundle for single reads
 */
	class ReadBundle {
		static uint K;
	public:
		byte *data;                // data (header + reads)
		uint32 *readsCount;        // number of reads
		uint32 *readOffsets;// offset of reads in data, mark start (inclusive) and end (exclusive)

		ReadBundle();

		~ReadBundle();

		bool isEmpty() const;

		// reset ReadBundle
		void clear();

		// adds a single read to a ReadBundle
		bool add(const uint32 &length, char *read);

		// expands last read, returns false on failure
		bool expand(const uint32 &expLength, char *expRead);

		// transfers last read from this to readBundle
		// Cond.: readsCount > 0
		bool transfer(ReadBundle *readBundle);

		// transfers the last k-1 bases from the last of this bundle to readBundle
		// Cond.: readsCount > 0
		bool transferKm1(ReadBundle *readbundle);

		void print();

		static void setK(uint k) { K = k; }
	};

/*
 * Bundle for s-mers
 */
	class SuperBundle {

	private:
		byte *_next;
		bool _finalized;
	public:
		byte data[SUPER_BUNDLE_DATA_SIZE_B];                // data
		uint_tfn tempFileId;                                // id of tempFile
		uint_tfn tempFileRun;                               // run of TempFile

		uint64 sMerNumber;                                    // number of s-mers
		uint64 kMerNumber;                                    // number of k-mers

		SuperBundle();

		~SuperBundle();

		void finalize();

		void clear();

		bool add(const byte *smer, const uint16 &length, const uint32_t &k);

		bool next(byte *&smer, uint16 &length);

		bool isEmpty() const;

		bool merge(const SuperBundle &sb);

//debugging, working only with "add"
		uint32 getSize() {
			return _next - data + 1;
		}
	};

/*
 * bundle for k-mers
 */
	template<uint32_t K, uint32_t bufferSize>
	class KMerBundle {
	private:
		KMer<K> *_data;            // data (k-mers)
		KMer<K> *_next;            // next place for reading k-mers
		KMer<K> *_last;            // next place for writing k-mers
		KMer<K> *_end;            // end of data (exclusive)
		uint_tfn _tempFileId;    // id of TempFile
		uint_tfn _tempFileRun;  // run of TempFile

		static constexpr size_t dataSize() { return bufferSize / sizeof(KMer<K>); }

		static constexpr size_t dataSize_B() { return dataSize() * sizeof(KMer<K>); }

	public:
		KMerBundle() :
				_tempFileId(TEMPFILEID_NONE), _tempFileRun(0) {
			size_t l = bufferSize / sizeof(KMer<K>);
			_data = new KMer<K>[dataSize()];
			_last = _next = _data;
			_end = _data + dataSize();
		}

		~KMerBundle() {
			delete[] _data;
		}

		inline bool isEmpty() const {
			return _last == _data;
		}

		inline void setTempFileId(const uint_tfn &binId) {
			_tempFileId = binId;
		}

		inline void setTempFileRun(const uint_tfn &run) {
			_tempFileRun = run;
		}

		inline uint_tfn getTempFileId() const {
			return _tempFileId;
		}

		inline uint_tfn getTempFileRun() const {
			return _tempFileRun;
		}

		inline KMer<K> *getData() {
			return _data;
		}

		inline void clear() {
			_next = _data;
			_last = _data;
			_tempFileId = TEMPFILEID_NONE;
			_tempFileRun = 0;
		}

		inline void store(FILE *&file) {
			assert(_last == _end);
			fwrite((char *) _data, 1, dataSize_B(), file);
		}

		inline void load(FILE *&file) {
			clear();
			if (fread((char *) _data, 1, dataSize_B(), file) != dataSize_B()) {
				std::cerr << "ERROR: reload of k-mers failed\n";
				exit(7);
			}
			_last = _end;
		}

		inline bool add(const KMer<K> &kMer) {
			if (_last < _end) {
				(_last++)->set(kMer);
				return true;
			}
			return false;
		}

		inline uint32_t count() const {
			return (uint32_t) (((uint64_t) _last - (uint64_t) _data) / sizeof(KMer<K>));
		}

		inline bool next(KMer<K> *&kMer) {
			if (_next < _last) {
				kMer = (_next++);
				return true;
			}
			return false;
		}

		inline void copyAndInc(KMer<K> *&kMer) {
			while (_next < _last)
				(kMer++)->set(*(_next++));
		}

		void print() const {
			const KMer<K> *i = _data;
			while (i < _last)
				printKMer(*(i++));
		}
	};

// declare KmerBundles for CPU
	namespace cpu {
		template<uint32_t K>
		class KMerBundle : public ::gerbil::KMerBundle<K, KMER_BUNDLE_DATA_SIZE_B> {
		};
	}

// declare KmerBundles for GPU
	namespace gpu {
		template<uint32_t K>
		class KMerBundle : public ::gerbil::KMerBundle<K, GPU_KMER_BUNDLE_DATA_SIZE> {
		};
	}

/*
 * bundle for k-mer counts
 */
	class KmcBundle {
		byte *_data;            // data
		byte *_next;            // next free place
	public:
		KmcBundle();

		~KmcBundle();

		// reset KmcBundle
		void clear();

		// add k-mer with count
		template<unsigned K>
		bool add(const KMer<K> &kMer, const uint32 &val);

		bool isEmpty() const;

		uint32 getSize() const;

		const byte *getData() const;
	};

	template<unsigned K>
	bool KmcBundle::add(const KMer<K> &kMer, const uint32 &val) {
		if (_next + sizeof(KMer<K>) + 1
		    + (val < 255 ? 1 : 5) >= _data + KMC_BUNDLE_DATA_SIZE_B)
			return false;
		if (val < 255)    // 1 byte for counts < 255
			*(_next++) = val;
		else {            // 1 byte (Count greater than 254) + 4 bytes for count
			*(_next++) = 0xff;
			*((uint32 *) _next) = val;
			_next += 4;
		}
		// add kMer after count
		kMer.toByte(_next);
		_next += getKMerCompactByteNumbers<K>();
		return true;
	}

	inline bool KmcBundle::isEmpty() const {
		return _next == _data;
	}

	inline uint32 KmcBundle::getSize() const {
		return _next - _data;
	}

	inline const byte *KmcBundle::getData() const {
		return _data;
	}

}

#endif /* BUNDLE_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 7/45: CpuHasher.h
// RELATIVE PATH: gerbil/CpuHasher.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef KMCHASHTABLE_H_
#define KMCHASHTABLE_H_

#include "FailureBuffer.h"
#include "SyncQueue.h"
#include "TempFile.h"
#include "KmerDistributer.h"
#include <algorithm>
#include <chrono>

namespace gerbil {
	namespace cpu {

//#define HT_JUMPS
#ifdef HT_JUMPS
#define IF_HT_JUMPS(x) x
#else
#define IF_HT_JUMPS(x)
#endif

//#define HT_FAILS

#ifdef HT_FAILS
#define IF_HT_FAILS(x) x
#else
#define IF_HT_FAILS(x)
#endif


/**
 * A HashTable for Counting of Kmers.
 */
		template<unsigned K>
		class HasherTask {

			//stat
			IF_HT_FAILS(std::atomic <uint64> _fKMersNumber;)
			IF_HT_JUMPS(std::atomic <uint64> _jumps;)

			uint64 _maxPartSize;        // number of entries in hash table
			uint64 _maxSizeUsage;        // ?

			SyncSwapQueueMPSC<KmcBundle> *_kmcSyncSwapQueue;    // output queue

			// distributes kmers to various hash tables
			KmerDistributer *distributor;

			TempFile *_tempFiles;        // array of temporary files?
			std::string _tempPath;        // path to temporary files

			uint_cv _thresholdMin;        // minimal number of occurrences to be output

			byte _threadsNumber;        // number of threads
			std::thread **_threads;        // array of threads

			// for statistic
			std::atomic<uint64> _kMersNumber;
			std::atomic<uint64> _uKMersNumber;
			std::atomic<uint64> _btUKMersNumber;

			std::atomic<uint64> _histogram[HISTOGRAM_SIZE];

			uint32 getMaxSteps() const;

		public:
			HasherTask(const byte &threadsNumber, KmerDistributer *distributor,
			           SyncSwapQueueMPSC<KmcBundle> *kmcSyncSwapQueues,
			           TempFile *tempFiles, const uint_cv &thresholdMin,
			           const uint64 &maxSize, std::string tempPath);

			~HasherTask();

			inline uint64 getKMersNumber() const {
				return _kMersNumber.load();
			}

			inline uint64 getUKMersNumber() const {
				return _uKMersNumber.load();
			}

			inline uint64 getBtUKMersNumber() const {
				return _btUKMersNumber.load();
			}

			uint64 getHistogramEntry(const uint i) {
				return _histogram[i].load();
			}

			void print();

			void printStat();

			void hash(SyncSwapQueueMPSC<cpu::KMerBundle<K>> **kMerQueue);

			void join();
		};

		template<unsigned K>
		HasherTask<K>::HasherTask(const byte &threadsNumber,
		                          KmerDistributer *distributor,
		                          SyncSwapQueueMPSC<KmcBundle> *kmcSyncSwapQueue, TempFile *tempFiles,
		                          const uint_cv &thresholdMin, const uint64 &maxSize,
		                          std::string tempPath
		) :
				_kmcSyncSwapQueue(kmcSyncSwapQueue), _tempFiles(tempFiles),
				_thresholdMin(thresholdMin), _threads(NULL), _tempPath(tempPath), _maxSizeUsage(0),
				_kMersNumber(0), _uKMersNumber(0), _btUKMersNumber(0), _threadsNumber(threadsNumber),
				distributor(distributor) {
			_maxPartSize = maxSize / _threadsNumber;

			for (uint32_t tId = 0; tId < _threadsNumber; tId++)
				distributor->updateCapacity(false, tId, _maxPartSize);

			distributor->setRdy();

			//stat
			IF_HT_FAILS(_fKMersNumber.store(0);)
			IF_HT_JUMPS(_jumps.store(0);)
			for (uint i(0); i < HISTOGRAM_SIZE; ++i)
				_histogram[i].store(0);
		}

		template<unsigned K>
		HasherTask<K>::~HasherTask() {
		}

		template<unsigned K>
		inline void HasherTask<K>::printStat() {
			puts("");
			IF_HT_FAILS(printf("fkmers          : %12lu\n", _fKMersNumber.load());)
			IF_HT_FAILS(printf("fkmers/kmer     : %15.2f\n", (double) _fKMersNumber.load() / _kMersNumber);)
			IF_HT_JUMPS(printf("jumps           : %12lu\n", _jumps.load());)
			IF_HT_JUMPS(printf("jumps/kmer      : %15.2f\n", (double) _jumps.load() / _kMersNumber);)

			double r = (double) (sizeof(KMer<K>) + sizeof(uint_cv)) / 1024 / 1024;
			uint64 maxSize = _maxPartSize * _threadsNumber;
//printf("size unused    : %12lu of %lu\n", maxSize - _maxSizeUsage, maxSize);
//printf("memory unused  : %.0f MB of %.0f MB\n", (maxSize - _maxSizeUsage) * r, maxSize * r);
		}

#define KMCHT_fill() {                                                                \
    if(HYBRID_COUNTER && useSort) {                                                    \
        kmb->copyAndInc(nextKey);                                                    \
        kmb->clear();                                                                \
    } else {                                                                        \
    while(kmb->next(nkMer)) {                                                        \
        hPos = nkMer->getHash() % partSize;                                            \
        i = 0;                                                                        \
        KMer<K>* curKey;                                                            \
        while(true) {                                                                \
            if((curKey = keys + hPos)->isEmpty()) {                                    \
                values[hPos] = 1;                                                    \
                curKey->set(*nkMer);                                                \
                ++binUKMers;                                                        \
                break;                                                                \
            }                                                                        \
            if(curKey->isEqual(*nkMer)) {                                            \
                ++values[hPos];                                                        \
                break;                                                                \
            }                                                                        \
            if(++i > maxSteps) {                                                    \
                outBuffer->addKMer(*nkMer);                                            \
                ++binFKMers;                                                        \
                break;                                                                \
            }                                                                        \
            hPos += i * i;                                                            \
            hPos %= partSize;                                                        \
        }                                                                            \
        IF_HT_JUMPS(jumps += i;)                                                    \
    }                                                                                \
    kmb->clear();                                                                    \
}}

#define KMCHT_extract() {                                                                    \
    if(HYBRID_COUNTER && useSort) {                                                            \
        std::sort(keys, nextKey);                                                            \
        KMer<K>* endKey_p = nextKey;                                                        \
        KMer<K> key;                                                                        \
        key.clear();                                                                        \
        uint64 val = 0;                                                                        \
        for(KMer<K>* curKey = keys; curKey < endKey_p; ++curKey) {                            \
            if(curKey->isEqual(key)) {                                                        \
                ++val;                                                                        \
            } else {                                                                        \
                if(val) {/* key not empty*/                                                    \
                    ++binUKMers;                                                            \
                    binKMers += val;                                                        \
                    ++histogram[val < HISTOGRAM_SIZE ? val : 0];                            \
                    if(_thresholdMin > val)                                                    \
                        ++btUKMersNumber;                                                    \
                    else if(!curKmcBundle->add<K>(key, val)) {                                \
                            IF_MESS_SUPERREADER(sw.hold();)                                    \
                            _kmcSyncSwapQueue->swapPush(curKmcBundle);                        \
                            IF_MESS_SUPERREADER(sw.proceed();)                                \
                            curKmcBundle->add<K>(key, val);                                    \
                    }                                                                        \
                }                                                                    \
                key.set(*curKey);                                                    \
                val = 1;                                                            \
            }                                                                        \
            curKey->clear();                                                        \
        }                                                                            \
        if(val) {/* key not empty*/\
            ++binUKMers;                                                            \
            binKMers += val;                                                        \
            ++histogram[val < HISTOGRAM_SIZE ? val : 0];                            \
            if(_thresholdMin > val)                                                    \
                ++btUKMersNumber;                                                    \
            else if(!curKmcBundle->add<K>(key, val)) {                                \
                    IF_MESS_SUPERREADER(sw.hold();)                                    \
                    _kmcSyncSwapQueue->swapPush(curKmcBundle);                        \
                    IF_MESS_SUPERREADER(sw.proceed();)                                \
                    curKmcBundle->add<K>(key, val);                                    \
            }                                                                        \
        }                                                                            \
    } else {                                                                            \
        uint_cv val;                                                                    \
        KMer<K>* endKey = keys + partSize;                                                \
        KMer<K>* curKey = keys;                                                            \
        for(; curKey < endKey; ++curKey) {                                                \
            if(!curKey->isEmpty()) {                                                    \
                binKMers += (val = *(values + (curKey - keys)));                        \
                ++histogram[val < HISTOGRAM_SIZE ? val : 0];                            \
                if(_thresholdMin > val)                                                    \
                    ++btUKMersNumber;                                                    \
                else if(!curKmcBundle->add<K>(*curKey, val)) {                            \
                        IF_MESS_SUPERREADER(sw.hold();)                                    \
                        _kmcSyncSwapQueue->swapPush(curKmcBundle);                        \
                        IF_MESS_SUPERREADER(sw.proceed();)                                \
                        curKmcBundle->add<K>(*curKey, val);                                \
                }                                                                        \
                curKey->clear();                                                        \
            }                                                                            \
        }                                                                                \
    }                                                                                    \
}

// compute next size for hashtable (one thread)
#define KMCHT_setPartSize() {                                                                    \
    useSort = _tempFiles[curTempFileId].getKMersNumber() / _tempFiles[curTempFileId].getNumberOfRuns() <= _maxPartSize;                        \
    if(HYBRID_COUNTER && useSort)                                                                \
        nextKey = keys;                                                                            \
    else {                                                                                        \
        partSize = apprUKMersNumber / FILL;                                                        \
        if(partSize < 128)                                                                        \
            partSize = 128;                                                                        \
        if(partSize > _maxPartSize)                                                                \
            partSize = _maxPartSize;                                                            \
        if(maxPartSizeUsage < partSize)    {                                                        \
            keysEnd = keys + partSize;                                                            \
            for(KMer<K>* p = keys + maxPartSizeUsage; p < keysEnd; ++p)                            \
                p->clear();                                                                        \
            maxPartSizeUsage = partSize;                                                        \
        }                                                                                          \
	}                                                                                            \
}

		template<unsigned K>
		void HasherTask<K>::hash(SyncSwapQueueMPSC<cpu::KMerBundle<K>> **kMerQueues) {
			_threads = new std::thread *[_threadsNumber];
			for (uint8_t i(0); i < _threadsNumber; ++i) {
				_threads[i] =
						new std::thread(
								[this](const byte tId, SyncSwapQueueMPSC<KMerBundle<K>> **kMerQueues) {
									IF_MESS_HASHER(
											StopWatch sw(CLOCK_THREAD_CPUTIME_ID);
											sw.start();
									)

									// initialize histogram
									uint64 histogram[HISTOGRAM_SIZE];
									for (size_t i(0); i < HISTOGRAM_SIZE; ++i)
										histogram[i] = 0;

									KMerBundle<K> *kmb = new KMerBundle<K>();
									KMerBundle<K> *skmb = new KMerBundle<K>();
									KmcBundle *curKmcBundle = new KmcBundle();
									const uint64 maxSteps(getMaxSteps());

									FailureBuffer<K> *inBuffer = new FailureBuffer<K>(
											FAILUREBUFFER_KMER_BUNDLES_NUMBER_PER_THREAD, _tempPath, tId, 0);
									FailureBuffer<K> *outBuffer = new FailureBuffer<K>(
											FAILUREBUFFER_KMER_BUNDLES_NUMBER_PER_THREAD, _tempPath, tId, 1);

									SyncSwapQueueMPSC<KMerBundle<K>> *kMerQueue = kMerQueues[tId];
									KMer<K> *nkMer;
									KMer<K> *keys = new KMer<K>[_maxPartSize];
									uint_cv *values = new uint_cv[_maxPartSize];

									KMer<K> *keysEnd;

									uint64 i;
									uint64 hPos;

									uint64 binKMers = 0;
									uint64 binUKMers = 0;
									uint64 binFKMers = 0;

									uint64 kMersNumber = 0;
									uint64 uKMersNumber = 0;
									uint64 fKMersNumber = 0;
									uint64 btUKMersNumber = 0;

									uint64 maxPartSizeUsage = 0;

									IF_HT_JUMPS(uint64 jumps = 0; uint64 oldJumps = 0;)

									bool notEmpty = kMerQueue->swapPop(kmb);
									uint_tfn curTempFileId = notEmpty ? kmb->getTempFileId() : 0;
									uint_tfn curTempRun = notEmpty ? kmb->getTempFileRun() : 0;
									uint64 partSize;
									float ratio = distributor->getSplitRatio(false, tId, curTempFileId);
									//printf("cpu hasher thread %i: my ratio is %f\n", tId, ratio);
									uint64 apprUKMersNumber =
											_tempFiles[curTempFileId].approximateUniqueKmers(START_RATIO) * ratio / _tempFiles[curTempFileId].getNumberOfRuns();
									bool useSort;
									KMer<K> *nextKey;

									KMCHT_setPartSize();

									// for time measurement
									typedef std::chrono::microseconds ms;
									std::chrono::steady_clock::time_point start, stop;
									ms duration(0);

									while (notEmpty) {

										//printf("cpu hasher thread %i: not empty\n", tId);

										if (curTempFileId == kmb->getTempFileId() && curTempRun == kmb->getTempFileRun()) {

											// insert kmers into hash table
											start = std::chrono::steady_clock::now();
											KMCHT_fill();
											stop = std::chrono::steady_clock::now();
											duration += std::chrono::duration_cast<ms>(stop - start);

											IF_MESS_SUPERREADER(sw.hold();)
											if (kMerQueue->swapPop(kmb)) {
												IF_MESS_SUPERREADER(sw.proceed();)
												continue;
											} else
												notEmpty = false;
											IF_MESS_SUPERREADER(sw.proceed();)
										}

										/* New File! Extract all kmers from Table */

										// measure time for extracting all kmers
										start = std::chrono::steady_clock::now();
										KMCHT_extract();

										// handle failures
										std::swap(skmb, kmb);
										bool firstFails = true;

#if false
										/////////////////////////
										uint64 oldbinUKMer = 0;
										unsigned int xxxxg = 0;
										/////////////////////////

										printf("%2lu[%3lu, %1lu, %1u]:   ikmers=%9lu    fkmer=%9lu    partSize=%9lu  r=%8.6f   jumps=%9lu r_j=%8.6f\n",
										       (uint64)tId, curTempFileId, curTempRun, xxxxg, binUKMers - oldbinUKMer,
										       binFKMers, partSize, ((double)binUKMers - oldbinUKMer) / partSize,
										       (jumps - oldJumps), (jumps - oldJumps) / (double) (binUKMers - oldbinUKMer + binFKMers)
										);
										oldbinUKMer = binUKMers;
										IF_HT_JUMPS(oldJumps = jumps;)
										++xxxxg;
#endif

										while (!outBuffer->isEmpty()) {
											std::swap(inBuffer, outBuffer);
											IF_DEB_DEV(
													if (firstFails)
														putchar('.');
													else
														putchar('!');
											)
											// fill failures
											if (firstFails && binFKMers > 1024) {
												apprUKMersNumber =
														binFKMers * ((double) binUKMers / binKMers) * 1.2; // +20% space
												firstFails = false;
											} else
												apprUKMersNumber = binFKMers;

											fKMersNumber += binFKMers;
											KMCHT_setPartSize();
											//printf("%1u, %4u: %9lu, %9lu, %9lu => %9lu ==> %9lu\n", tId, curTempFileId, binKMers, binUKMers, binFKMers, apprUKMersNumber, partSize);


											binFKMers = 0;

											while (inBuffer->getNextKMerBundle(kmb)) KMCHT_fill();

											KMCHT_extract();

#if false

											printf("%2lu[%3lu, %1lu, %1u]:   ikmers=%9lu    fkmer=%9lu    partSize=%9lu  r=%8.6f   jumps=%9lu r_j=%8.6f\n",
											       (uint64)tId, curTempFileId, curTempRun, xxxxg, binUKMers - oldbinUKMer,
											       binFKMers, partSize, ((double)binUKMers - oldbinUKMer) / partSize,
											       (jumps - oldJumps), (jumps - oldJumps) / (double) (binUKMers - oldbinUKMer + binFKMers)
											);
											oldbinUKMer = binUKMers;
											IF_HT_JUMPS(oldJumps = jumps;)
											++xxxxg;
#endif

											inBuffer->clear();
										}
										std::swap(skmb, kmb);

										// stop timing
										stop = std::chrono::steady_clock::now();
										duration += std::chrono::duration_cast<ms>(stop - start);

										// report throughput to the kmer distributor
										float throughput = duration.count() == 0 ? 0 : binKMers / duration.count();
										this->distributor->updateThroughput(false, tId, throughput);

										kMersNumber += binKMers;
										uKMersNumber += binUKMers;
										fKMersNumber += binFKMers;

										this->distributor->updateUKmerRatio(false, tId, kMersNumber, uKMersNumber);

										_tempFiles[curTempFileId].incUKMersNumber(binUKMers);

										// preparation next bin
										if (notEmpty) {
											binKMers = 0;
											binUKMers = 0;
											binFKMers = 0;
											ratio = distributor->getSplitRatio(false, tId, curTempFileId);
											//printf("cpu hasher thread %i: my ratio is %f\n", tId, ratio);
											curTempFileId = kmb->getTempFileId();
											curTempRun = kmb->getTempFileRun();
											apprUKMersNumber = _tempFiles[curTempFileId].approximateUniqueKmers(
													kMersNumber ? (double) uKMersNumber / kMersNumber : START_RATIO) * ratio / _tempFiles[curTempFileId].getNumberOfRuns();
											//std::cout << "curTempFileId : " << curTempFileId << " curTempRun: " << curTempRun << std::endl;
											KMCHT_setPartSize();
											// reset timer
											duration = ms(0);
										}
									}
									if (!curKmcBundle->isEmpty())
										_kmcSyncSwapQueue->swapPush(curKmcBundle);

									for (size_t i(0); i < HISTOGRAM_SIZE; ++i)
										_histogram[i] += histogram[i];

									delete kmb;
									delete skmb;
									delete curKmcBundle;
									delete[] keys;
									delete[] values;
									delete inBuffer;
									delete outBuffer;

									_kMersNumber += kMersNumber;
									_uKMersNumber += uKMersNumber;
									_btUKMersNumber += btUKMersNumber;

									//printf("Hasher[%2u]: kmers: %12lu    ukmers: %12lu\n", tId, kMersNumber, uKMersNumber);

									__sync_add_and_fetch(&_maxSizeUsage, maxPartSizeUsage);

									IF_HT_FAILS(_fKMersNumber += fKMersNumber;)
									IF_HT_JUMPS(_jumps += jumps;)
									IF_MESS_SUPERREADER(
											sw.stop();
											printf("Hasher[%2u]: %.3f s\n", tId, sw.get_s());
									)

								}, i, kMerQueues);
			}
		}

		template<unsigned K>
		inline void HasherTask<K>::join() {
			for (uint i = 0; i < _threadsNumber; ++i) {
				_threads[i]->join();
				delete _threads[i];
			}
			delete[] _threads;
/*
IF_HT_HISTO(
	printf("-------------------------------------\n");
	printf("count\tnumber\n");
	for(uint i(1); i < HT_HISTO_SIZE; ++i)
	printf("%u\t%lu\n", i, _histo[i].load());
	printf(">=%u\t%lu\n", HT_HISTO_SIZE, _histo[0].load());
	printf("-------------------------------------\n");
)
*/
		}

// private
		template<unsigned K>
		uint32 HasherTask<K>::getMaxSteps() const {
			uint32 ms = 5;
			uint64 mp = _maxPartSize;
			while (mp >>= 1)
				++ms;
			return ms;
		}

	}
}

#endif /* KMCHASHTABLE_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 8/45: FailureBuffer.h
// RELATIVE PATH: gerbil/FailureBuffer.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef FAILUREBUFFER_H_
#define FAILUREBUFFER_H_

#include "Bundle.h"

namespace gerbil {
namespace cpu {

/**
 * Failure Buffer for cpu kmer bundles.
 * unsafe (single thread only)
 */
template<unsigned K>
class FailureBuffer {
	const size_t _maxBufferSize;	// max size of buffer in number of KMerBundle
	KMerBundle<K>** _buffer;		// buffer
	KMerBundle<K>** _top;			// top, next free item in buffer
	KMerBundle<K>** _end;			// end of buffer
	KMerBundle<K>* _currentBundle;	// current bundle
	FILE* _file;					// outsourcing file
	uint64 _amount;					// amount
	std::string _filePath;			// file path for outsourcing file

	typedef enum {fs_close, fs_rom, fs_wom} TFileState;
	TFileState _fileState;
	uint64 _storedNumber;

	void storeCurrentBundleToDisk();
	bool loadCurrentBundleFromDisk();
public:
	FailureBuffer(const size_t &maxBufferSize, std::string pPath, const uint &pId, const uint &pNr);
	~FailureBuffer();

	bool isEmpty();

	void clear();
	inline uint64 getAmount() const;

	// store
	void addKMer(const KMer<K> &kMer);

	// read
	bool getNextKMerBundle(KMerBundle<K>* &kMerBundle);
};

template<unsigned K>
void FailureBuffer<K>::storeCurrentBundleToDisk() {
	if(_fileState == fs_close) {
		_file = fopen (_filePath.c_str() , "wb+" );
		setbuf(_file, NULL);
		_fileState = fs_wom;
	}
	assert(_fileState == fs_wom);
	_currentBundle->store(_file);
	_currentBundle->clear();
	++_storedNumber;
}

template<unsigned K>
bool FailureBuffer<K>::loadCurrentBundleFromDisk() {
	if(!_storedNumber)
		return false;
	if(_fileState == fs_wom) {
		fclose(_file);
		_file = fopen (_filePath.c_str() , "rb" );
		setbuf(_file, NULL);
		_fileState = fs_rom;
	}
	assert(_fileState == fs_rom);
	// load stored bundle
	_currentBundle->load(_file);
	--_storedNumber;
	return true;
}

template<unsigned K>
FailureBuffer<K>::FailureBuffer(const size_t &maxBufferSize, std::string pPath, const uint &pId, const uint &pNr)
	:_maxBufferSize(maxBufferSize){
	_buffer = new KMerBundle<K>*[_maxBufferSize];
	_top = _buffer;
	_end = _buffer + _maxBufferSize;
	for(KMerBundle<K>** p(_buffer); p < _end; ++p)
		*p = new KMerBundle<K>();
	_currentBundle = new KMerBundle<K>();
	_file = 0;
	_filePath = pPath + "fails" + std::to_string(pId) + "_" + std::to_string(pNr);
	_fileState = fs_close;
	clear();
}

template<unsigned K>
FailureBuffer<K>::~FailureBuffer() {
	for(KMerBundle<K>** p(_buffer); p < _end; ++p)
			delete *p;
	delete[] _buffer;
}

template<unsigned K>
inline bool FailureBuffer<K>::isEmpty() {
	return (_top == _buffer) && _currentBundle->isEmpty();
}

template<unsigned K>
inline void FailureBuffer<K>::clear() {
	_amount = 0;
	_storedNumber = 0;
	///////////////
	while(_top > _buffer)
		(*(--_top))->clear();
	_currentBundle->clear();
	///////////////
	if(_fileState != fs_close) {
		fclose(_file);
		std::remove(_filePath.c_str());
		_fileState = fs_close;
	}
}

template<unsigned K>
inline uint64 FailureBuffer<K>::getAmount() const {
	return _amount;
}

// save kMer
template<unsigned K>
void FailureBuffer<K>::addKMer(const KMer<K> &kMer) {
	if(!_currentBundle->add(kMer)) {
		if(_top != _end) {	// save in buffer
			std::swap(*_top, _currentBundle);
			++_top;
		}
		else	// save on disk
			storeCurrentBundleToDisk();
		_currentBundle->add(kMer);
	}
	++_amount;
}

template<unsigned K>
bool FailureBuffer<K>::getNextKMerBundle(KMerBundle<K>* &kMerBundle) {
	if(_top != _buffer) { //from buffer
		kMerBundle = *(--_top);
		return true;
	}
	if(_currentBundle->isEmpty()) // load from disk
		if(!loadCurrentBundleFromDisk())
			return false;
	kMerBundle = _currentBundle;
	//printf("#");
	return true;

}

}


/**
 * Failure Buffer for gpu kmer bundles.
 */

namespace gpu {

// buffer for failure kMers
// unsafe (single thread only)
template<unsigned K>
class FailureBuffer {
	const size_t _maxBufferSize;	// max size of buffer in number of KMerBundle
	KMerBundle<K>** _buffer;		// buffer
	KMerBundle<K>** _top;			// top, next free item in buffer
	KMerBundle<K>** _end;			// end of buffer
	KMerBundle<K>* _currentBundle;	// current bundle
	FILE* _file;
	uint64 _amount;
	std::string _filePath;

	typedef enum {fs_close, fs_rom, fs_wom} TFileState;
	TFileState _fileState;
	uint64 _storedNumber;

	void storeCurrentBundleToDisk();
	bool loadCurrentBundleFromDisk();
public:
	FailureBuffer(const size_t &maxBufferSize, std::string pPath, const uint &pId, const uint &pNr);
	~FailureBuffer();

	bool isEmpty();

	void clear();
	inline uint64 getAmount() const;

	// store
	void addKMer(const KMer<K> &kMer);

	// read
	bool getNextKMerBundle(KMerBundle<K>* &kMerBundle);
};

template<unsigned K>
void FailureBuffer<K>::storeCurrentBundleToDisk() {
	//printf("-------store to disk\n");
	if(_fileState == fs_close) {
		_file = fopen (_filePath.c_str() , "wb+" );
		setbuf(_file, NULL);
		_fileState = fs_wom;
	}
	assert(_fileState == fs_wom);
	_currentBundle->store(_file);
	_currentBundle->clear();
	++_storedNumber;
}

template<unsigned K>
bool FailureBuffer<K>::loadCurrentBundleFromDisk() {
	if(!_storedNumber)
		return false;
	//printf("-------load from disk\n");
	if(_fileState == fs_wom) {
		fclose(_file);
		_file = fopen (_filePath.c_str() , "rb" );
		setbuf(_file, NULL);
		_fileState = fs_rom;
	}
	assert(_fileState == fs_rom);
	// load stored bundle
	_currentBundle->load(_file);
	--_storedNumber;
	return true;
}

template<unsigned K>
FailureBuffer<K>::FailureBuffer(const size_t &maxBufferSize, std::string pPath, const uint &pId, const uint &pNr)
	:_maxBufferSize(maxBufferSize){
	_top = _buffer = new KMerBundle<K>*[_maxBufferSize];
	_end = _buffer + _maxBufferSize;
	for(KMerBundle<K>** p(_buffer); p != _end; ++p)
		*p = new KMerBundle<K>();
	_currentBundle = new KMerBundle<K>;
	_file = 0;
	_filePath = pPath + "fails" + std::to_string(pId) + "_" + std::to_string(pNr);
	_fileState = fs_close;
	clear();
}

template<unsigned K>
FailureBuffer<K>::~FailureBuffer() {
	for(KMerBundle<K>** p(_buffer); p < _end; ++p)
		delete *p;
	delete[] _buffer;
	//delete _currentBundle;
}

template<unsigned K>
inline bool FailureBuffer<K>::isEmpty() {
	return (_top == _buffer) && _currentBundle->isEmpty();
}

template<unsigned K>
inline void FailureBuffer<K>::clear() {
	_amount = 0;
	_storedNumber = 0;
	///////////////
	while(_top > _buffer)
		(*(--_top))->clear();
	_currentBundle->clear();
	///////////////
	if(_fileState != fs_close) {
		fclose(_file);
		std::remove(_filePath.c_str());
		_fileState = fs_close;
	}
}

template<unsigned K>
inline uint64 FailureBuffer<K>::getAmount() const {
	return _amount;
}

// save kMer
template<unsigned K>
void FailureBuffer<K>::addKMer(const KMer<K> &kMer) {
	if(!_currentBundle->add(kMer)) {
		if(_top != _end) {	// save in buffer
			std::swap(*_top, _currentBundle);
			++_top;
		}
		else	// save on disk
			storeCurrentBundleToDisk();
		_currentBundle->add(kMer);
	}
	++_amount;
}

template<unsigned K>
bool FailureBuffer<K>::getNextKMerBundle(KMerBundle<K>* &kMerBundle) {
	if(_top != _buffer) { //from buffer
		kMerBundle = *(--_top);
		return true;
	}
	if(_currentBundle->isEmpty()) // load from disk
		if(!loadCurrentBundleFromDisk())
			return false;
	kMerBundle = _currentBundle;
	//printf("#");
	return true;

}

}


}

#endif /* FAILUREBUFFER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 9/45: FastFile.h
// RELATIVE PATH: gerbil/FastFile.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef FASTFILE_H_
#define FASTFILE_H_

#include <boost/filesystem.hpp>
#include "types.h"

namespace bfs = boost::filesystem;

namespace gerbil {

class FastFile {
	bfs::path _path;
	TFileType _type;
	TFileCompr _compr;
	uint64 _size;
	void init();
public:
	FastFile(const bfs::path &path);
	~FastFile();

	const bfs::path& getPath() const;
	const TFileCompr& getCompr() const;
	const TFileType& getType() const;
	const uint64& getSize() const;
};

}

#endif /* FASTFILE_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 10/45: FastParser.h
// RELATIVE PATH: gerbil/FastParser.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef FASTPARSER_H_
#define FASTPARSER_H_

#include "SyncQueue.h"
#include "Bundle.h"
#include "global.h"

#include <zlib.h>
#include <bzlib.h>

namespace gerbil {

	class Decompressor {

	private:
		int ret;
		z_stream strm;
		FastBundle* _compressedFastBundle;
		bool _resetable;

	public:
		FastBundle fastBundle;

		void reset() {
			if(!_resetable) {
				_resetable = true;
				return;
			}
			//std::cout << "reset Decompressor" << std::endl;
			/* allocate inflate state */
			strm.zalloc = Z_NULL;
			strm.zfree = Z_NULL;
			strm.opaque = Z_NULL;
			strm.avail_in = 0;
			strm.next_in = Z_NULL;
			//ret = inflateReset(&strm);
			ret = inflateReset2(&strm, 16+MAX_WBITS);
			if (ret != Z_OK) {
				std::cerr << "decompress stream: unkown error" << std::endl;
				exit(1);
			}
			fastBundle.clear();
			fastBundle.compressType = fc_DECOMPRESSOR;
		}

		Decompressor() {
			//std::cout << "init Decompressor" << std::endl;
			/* allocate inflate state */
			strm.zalloc = Z_NULL;
			strm.zfree = Z_NULL;
			strm.opaque = Z_NULL;
			strm.avail_in = 0;
			strm.next_in = Z_NULL;
			//ret = inflateInit(&strm);
			ret = inflateInit2(&strm, 16+MAX_WBITS);
			if (ret != Z_OK) {
				std::cerr << "decompress stream: unkown error" << std::endl;
				exit(1);
			}
			_resetable = false;
			fastBundle.compressType = fc_DECOMPRESSOR;
		}

		void setCompressedFastBundle(FastBundle* pCompressedFastBundle);


		FastBundle* getCompressedFastBundle() {
			if(!_compressedFastBundle) {
				std::cerr << "ERROR " << __FILE__ << " " << __LINE__ << std::endl;
				return NULL;
			}
			else {
				FastBundle* s = _compressedFastBundle;
				_compressedFastBundle = NULL;
				//std::cout << "getCompressedFastBundle" << std::endl;
				return s;
			}

		}

		bool decompress(uint tId);


	};

	/*
	 * extracts reads from each FastBundle and stores them in ReadBundles
	 */
	class FastParser {
	private:
		TSeqType _seqType;                          // sequence type
		TFileType _fileType;                        // file type

		uint64 _readsNumber;                        // number of reads
		SyncSwapQueueMPMC<ReadBundle> _syncQueue;   // SyncSwapQueue for ReadBundles

		uint32_t _threadsNumber;                       // number of threads
		std::thread **_processThreads;              // list of threads

		SyncSwapQueueSPSC<FastBundle> **_fastSyncSwapQueues;  // SyncSwapQueue for FastBundles

		FastBundle **_curFastBundles;                         // current FastBundles
		Decompressor **_decompressors;                         // decompressors for each thread

		inline void skipLineBreak(char *&bp, char *&bp_end, const size_t &tId);

		inline void skipLine(char *&bp, char *&bp_end, const size_t &tId);

		inline void skipLine(char *&bp, char *&bp_end, const size_t &l, const size_t &tId);

		inline void storeLine(
				char *&bp, char *&bp_end, size_t &l,
				ReadBundle *&readBundle, ReadBundle *&rbs, const size_t &tId, const char &skip
		);

		inline void storeSequence(
				char *&bp, char *&bp_end, size_t &l,
				ReadBundle *&readBundle, ReadBundle *&rbs, const size_t &tId, const char &skip
		);

		void nextPart(char *&bp, char *&bp_end, const size_t &tId);

		void processFastq(const size_t &tId);

		void processFasta(const size_t &tId);

		void processMultiline(const size_t &tId);

		StopWatch *_sw;
	public:
		SyncSwapQueueMPMC<ReadBundle> *getSyncQueue();          // returns SyncSwapQueue of ReadBundles

		inline uint64 getReadsNumber() { return _readsNumber; } // returns total number of reads

		/*
		 * constructor
		 */
		FastParser(
				uint32 &readBundlesNumber, TFileType fileType, TSeqType seqType,
				SyncSwapQueueSPSC<FastBundle> **_fastSyncSwapQueues,
				const uint32_t &_readerParserThreadsNumber
		);

		/*
		 * starts the entire working process
		 */
		void process();

		/*
		 * joins all threads
		 */
		void join();

		/*
		 * prints some statistical outputs
		 */
		void print();

		/*
		 * destructor
		 */
		~FastParser();
	};

}


#endif /* FASTPARSER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 11/45: FastReader.h
// RELATIVE PATH: gerbil/FastReader.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef FASTREADER_H_
#define FASTREADER_H_

#include "global.h"
#include "SyncQueue.h"
#include "Bundle.h"
#include "FastFile.h"

#include <fstream>
#include <zlib.h>
#include <bzlib.h>

namespace gerbil {

/*
 * reads files from disk and stored the data as byte blocks
 * decompresses the files if necessary
 */
	class FastReader {

	private:
		uint64 _totalReadBytes;                            // total number of bytes which have been read
		bfs::path _path;                                   // file path
		TFileType _fileType;                               // file type

		FastFile **_fastFiles;                             // list of FastFiles
		uint_fast32_t _fastFilesNumber;                    // number of FastFiles

		SyncSwapQueueSPSC<FastBundle> **_syncSwapQueues;   // SyncSwapQueues for FastBundles

		std::thread **_processThreads;                     // worker threads

		std::atomic<uint64> _totalBlocksRead;              // total number of blocks which have been read

		uint8 _threadsNumber;                              // number of threads

		std::atomic<uint64> _fastFileNr;                   // number of recently processed file

		/*
		 * reads a single file and pushes the FastBundles in the SyncSwapQueue
		 */
		void readFile(
				const uint tId,
				const FastFile &fastFile,
                SyncSwapQueueSPSC<FastBundle> &syncSwapQueue
#ifdef DEB_MESS_FASTREADER
				, StopWatch* sw
#endif
		);

		/*
		 * starts the working process of a single thread
		 */
		void processThread(const size_t tId,
		                   SyncSwapQueueSPSC<FastBundle> &syncSwapQueue);

	public:
		/*
		 * constructor
		 */
		FastReader(const uint32 &frBlocksNumber, std::string pPath,
		           uint8 &_readerParserThreadsNumber);

		SyncSwapQueueSPSC<FastBundle> **getSyncSwapQueues(); // returns the list of SyncSwapQueues
		TFileType getFileType() const;                       // returns the file type

		/*
		 * starts the entire working process
		 */
		void process();

		/*
		 * prints some statistical outputs
		 */
		void print();

		/*
		 * joins all threads
		 */
		void join();

		/*
		 * destructor
		 */
		~FastReader();
	};

}

#endif /* FASTREADER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 12/45: GpuHasher.h
// RELATIVE PATH: gerbil/GpuHasher.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef GPUKMCHASHTABLE_CUH_
#define GPUKMCHASHTABLE_CUH_

#include "KMer.h"
#include "Bundle.h"
#include "SyncQueue.h"
#include <chrono>

#ifdef GPU
#include "KmerCountingHashTable.h"
#endif

namespace gerbil {
namespace gpu {

/**
 * A hash table for counting of Kmers based on gpu memory.
 * This is merely a wrapper to a generic hash table.
 */
template<uint32_t K>
class HasherTask {

private:

	// output queue
	SyncSwapQueueMPSC<KmcBundle>* _kmcSyncSwapQueue;

#ifdef GPU
	// thread own hash tables
	KmerCountingHashTable<K>** tables;
#endif

	uint32_t _thresholdMin;		// minimal number of occurrences to be output
	uint8_t _numThreads;		// number of gpu hasher threads

	KmerDistributer* distributor;
	std::thread** _threads;		// array of threads

	TempFile* _tempFiles;	// pointer to addional information about the files
	std::string _tempPath;		// path to temporary files

	// for statistic
	std::atomic<uint64_t> _kMersNumber;		// number of kmers processed
	std::atomic<uint64_t> _uKMersNumber;	// number of unique kmers processed
	std::atomic<uint64_t> _btUKMersNumber;// number of unique kmers below threshold

	std::atomic<uint64> _histogram[HISTOGRAM_SIZE];

public:

	/**
	 * Initialize the Hash Table.
	 *
	 * @param numThreads The number of gpu devices to be used.
	 * @param kmcSyncSwapQueue The output queue where kmc bundles are inserted to.
	 * @param thresholdMin The minimal number of kmer counts to be considered.
	 */
	HasherTask(const uint8_t numThreads, KmerDistributer* distributor,
			SyncSwapQueueMPSC<KmcBundle>* kmcSyncSwapQueue, TempFile* tempFiles,
			std::string tempPath, const uint32_t thresholdMin) :
			_kmcSyncSwapQueue(kmcSyncSwapQueue), _thresholdMin(thresholdMin), _numThreads(
					numThreads), distributor(distributor), _tempFiles(
					tempFiles), _tempPath(tempPath), _kMersNumber(0), _uKMersNumber(
					0), _btUKMersNumber(0) {

		_threads = new std::thread*[_numThreads];

		for(uint i(0); i < HISTOGRAM_SIZE; ++i)
			_histogram[i].store(0);

#ifdef GPU
		tables = new KmerCountingHashTable<K>*[_numThreads];
		// crate thread-own gpu hash tables
		for (uint32_t i = 0; i < numThreads; i++) {
			_threads[i] = nullptr;
			tables[i] = new KmerCountingHashTable<K>(i, _kmcSyncSwapQueue,
					_thresholdMin, _tempPath);
			// report capacities to kmer distributor
			distributor->updateCapacity(true, i, (const uint64_t) (tables[i]->getMaxCapacity() * FILL_GPU));
		}
#endif
	}

	~HasherTask() {

#ifdef GPU
		for (uint32_t i = 0; i < _numThreads; i++) {
			delete tables[i];
		}
		delete[] tables;
#endif
		delete[] _threads;
	}

	/**
	 * Reads from kmer bundle queue and inserts bundles into the hash table
	 * until queue is empty.
	 *
	 * Attention: It is vital that the size of the temp files used to fill
	 * 		the table is not larger than determined by the method
	 *		KmerCountingHashTable::maxNumKmers(). Otherwise it
	 *		could be the case that not all kmers can be inserted.
	 *
	 */
	void hash(SyncSwapQueueMPSC<gpu::KMerBundle<K>>** kMerQueues) {

		// spawn threads
		for (uint32_t devID = 0; devID < _numThreads; devID++) {
#ifdef GPU
			_threads[devID] =
			new std::thread(

					// each thread has its own kmerQueue and its own hash table
					[this](const uint32_t devID, SyncSwapQueueMPSC<gpu::KMerBundle<K>>** kMerQueues) {

						// thread-own input queue
						SyncSwapQueueMPSC<gpu::KMerBundle<K>>* kMerQueue = kMerQueues[devID];

						// thread own hash table
						KmerCountingHashTable<K>* table = tables[devID];

						gpu::KMerBundle<K>* kmb = new gpu::KMerBundle<K>;// Working KMer Bundle
						uint_tfn curTempFileId = (uint_tfn) -1;    // current file id
						uint_tfn curTempFileRun = (uint_tfn) -1;   // current run through temp file
						uint64_t binKMers = 0;  // number of kmers inserted by this hasher
						uint64_t binUKMers = 0; // number of processed ukmers of this hasher thread

						// for time measurement
						typedef std::chrono::microseconds ms;
						std::chrono::steady_clock::time_point start, stop;
						ms duration(0);

						// extract kmer bundles from queue until queue is empty
						while (kMerQueue->swapPop(kmb)) {

							// if the kmer bundle does not belong the the current file or the current run
							if(curTempFileId != kmb->getTempFileId() || curTempFileRun != kmb->getTempFileRun()) {

								// Extract kmer counts from table
								start = std::chrono::steady_clock::now();
								table->extract();
								stop = std::chrono::steady_clock::now();

								// measure time since last extraction and  determine throughput
								duration += std::chrono::duration_cast<ms>(stop-start);
								uint64_t processedKMers = table->getKMersNumber() - binKMers;
								uint64_t processedUKMers = table->getUKMersNumber() - binUKMers;

								// report throughput to the kmer distributor
								float throughput = duration.count() != 0 ? processedKMers / duration.count() : 0;
								distributor->updateThroughput(true, devID, throughput);

								// update new file id
								curTempFileId = kmb->getTempFileId();
								curTempFileRun = kmb->getTempFileRun();

								// request new ratio of kmers and determine expected number of distinct kmers
								double mySplitRatio = distributor->getSplitRatio(true, devID, curTempFileId);
								double ukmerKmerRatio = processedKMers ? (double) processedUKMers / (double) processedKMers : START_RATIO;
								uint64_t approxUkMers = _tempFiles[curTempFileId].approximateUniqueKmers(ukmerKmerRatio);
								uint64_t numRuns = _tempFiles[curTempFileId].getNumberOfRuns();
								uint64_t newSize = (uint64_t) (approxUkMers * mySplitRatio / ((double) numRuns * FILL_GPU));

                                //printf("gpu thread %i: throughput =%f myRatio=%f\n", devID, throughput, mySplitRatio);

								// resize the hash table
                                start = std::chrono::steady_clock::now();
                                table->init(newSize);
								stop = std::chrono::steady_clock::now();

								// reset timer and kmer counter
								duration = std::chrono::duration_cast<ms>(stop-start);
                                binKMers = table->getKMersNumber();
								binUKMers = table->getUKMersNumber();
							}

							// insert bundle into table
							start = std::chrono::steady_clock::now();
							table->addBundle(kmb);
							stop = std::chrono::steady_clock::now();
							duration += std::chrono::duration_cast<ms>(stop-start);
						}

						// After the queue is empty:
						// Extract kmer counts from table (a last time)
						table->extract();

						_kMersNumber += table->getKMersNumber();
						_uKMersNumber += table->getUKMersNumber();
						_btUKMersNumber += table->getUKMersNumberBelowThreshold();

						for(uint i = 0; i < HISTOGRAM_SIZE; ++i)
							_histogram[i] += table->getHistogramEntry(i);

						// clean up
						delete kmb;

					}, devID, kMerQueues);
#else
			throw std::runtime_error(
					std::string(
							"Gerbil Error! Method not callable without GPU support!"));
#endif
		}
	}

	/**
	 * Wait for Threads to be finished
	 */
	void join() {
		for (int i = 0; i < _numThreads; i++) {
			_threads[i]->join();
			delete _threads[i];
		}
	}

	inline uint64_t getKMersNumber() const {
		return _kMersNumber.load();
	}
	inline uint64_t getUKMersNumber() const {
		return _uKMersNumber.load();
	}
	inline uint64_t getBtUKMersNumber() const {
		return _btUKMersNumber.load();
	}

	uint64 getHistogramEntry(const uint i) {
		return _histogram[i].load();
	}
};

}
}

#endif /* GPUKMCHASHTABLE_CUH_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 13/45: KMer.h
// RELATIVE PATH: gerbil/KMer.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef KMER_H_
#define KMER_H_

#include "types.h"
#include <atomic>
#include <xmmintrin.h>
#include <algorithm>

namespace gerbil {

// number of bytes for k-mer
#define GET_KMER_B(k) (k / 4 + 1)

// k-mer type, use of 32 Bit structures if b <= 4, else 64 Bit structures
#define GET_KMER_T(b) (b <= 4 ? 4 : 8)

// number of necessary t-bytes-structures to store a single k-mer
#define GET_KMER_C(b, t) ((b - 1) / t + 1)

// empty k-mer, k > 4  (T == 8)
#define KMER_EMPTY_T8 0x0000000000000001

// empty k-mer, k <= 4 (T == 4)
#define KMER_EMPTY_T4 0x00000001

	/*
	 * empty template
	 * general structure of KMers
	 */
	template<unsigned K, unsigned B = GET_KMER_B(K), unsigned T = GET_KMER_T(B),
			unsigned C = GET_KMER_C(B, T)>
	struct KMer {
	};

	/*
	 * KMer for k >= 32
	 * --> T == 8
	 * --> C >  1
	 */
	template<unsigned K, unsigned B, unsigned C>
	struct KMer<K, B, 8, C> {
		uint64_t data[C];
		static constexpr uint64_t _c_offset = 64 - (2 * (K % 32));
		static constexpr uint64_t _c_mask = 0xffffffffffffffff << _c_offset;
	public:
		/*
		 * clears this KMer
		 */
		inline void clear() {
			*data = KMER_EMPTY_T8;
		}

		/*
		 * copy function
		 */
		inline void set(const KMer<K> &kMer) {
			for (uint c = 0; c < C; ++c)
				data[c] = kMer.data[c];
		}

		/*
		 * fills the data of this KMer in dependence of the passed bytes (== sequence of bases, e.g. s-mer)
		 */
		inline void set(const byte *const &bytes) {
			const byte *cb(bytes);
			for (uint c(C); --c;) {
				uint64 &cd(data[c]);
				cd = *cb;
				cd <<= 8;
				cd |= *(++cb);
				cd <<= 8;
				cd |= *(++cb);
				cd <<= 8;
				cd |= *(++cb);
				cd <<= 8;
				cd |= *(++cb);
				cd <<= 8;
				cd |= *(++cb);
				cd <<= 8;
				cd |= *(++cb);
				cd <<= 8;
				cd |= *((++cb)++);
			}
			// first block (some unused space)
			uint64 &cd(*data);
			cd = *cb;
			cd <<= 8;
			cd |= *(++cb);
			cd <<= 8;
			cd |= *(++cb);
			cd <<= 8;
			cd |= *(++cb);
			cd <<= 8;
			cd |= *(++cb);
			cd <<= 8;
			cd |= *(++cb);
			cd <<= 8;
			cd |= *(++cb);
			cd <<= 8;
			cd |= *(++cb);
			// cleaning up unused space
			cd &= _c_mask;
		}

		/*
		 * fills the data of this KMer in dependence of the passed bytes (== sequence of bases, e.g. s-mer)
		 * INVERSE k-mer
		 */
		inline void setInv(const byte *const &bytes) {
			uint64 *p;
			for (uint c = 0; c < C; ++c) {
				// inverts the bases and swaps every two adjacent 8-bit blocks
				*(p = data + c) = ~((((((((((((((((uint64) bytes[8 * c + 7]) << 8)
				                                | bytes[8 * c + 6]) << 8) | bytes[8 * c + 5]) << 8)
				                            | bytes[8 * c + 4]) << 8) | bytes[8 * c + 3]) << 8)
				                        | bytes[8 * c + 2]) << 8) | bytes[8 * c + 1]) << 8)
				                    | bytes[8 * c + 0]);
				// swaps every two adjacent 4-bit blocks
				*p = ((*p & 0xf0f0f0f0f0f0f0f0) >> 4)
				     | ((*p & 0x0f0f0f0f0f0f0f0f) << 4);
				//swaps every two adjacent 2-bit blocks (== single bases)
				*p = ((*p & 0xcccccccccccccccc) >> 2)
				     | ((*p & 0x3333333333333333) << 2);
			}
			if (K % 32) { // just ignore warnings...
#pragma warning(push, 0)
				for (uint c = C; --c;) {
					data[c] <<= _c_offset;
					data[c] |= (data[c - 1] >> (2 * (K % 32)));
				}
				data[0] <<= _c_offset;
#pragma warning(pop)
			} else {
				for (uint c = C; --c;)
					data[c] = data[c - 1];
				*data = 0;
			}
		}

		/*
		 * sets the k-mer and the inverse k-mer
		 */
		static inline void set(const byte *const &bytes, KMer<K> &kMer,
		                       KMer<K> &iKMer) {
			kMer.set(bytes);
			iKMer.setInv(bytes);
		}

		/*
		 * returns a reference to the normalized KMer
		 */
		inline const KMer<K> &getNormalized(const KMer<K> &invKMer) const {
			for (uint i = C - 1; i; i--)
				if (data[i] < invKMer.data[i])
					return *this;
				else if (data[i] > invKMer.data[i])
					return invKMer;
			return data[0] < invKMer.data[0] ? *this : invKMer;
		}

		/*
		 * shifts the whole k-mer and adds a new base
		 */
		inline void next(const uint8_t &b) {
			if (K % 32) {
				for (uint c = C - 1; c > 0; --c)
					data[c] = (data[c] << 2) | (data[c - 1] >> 62);
				data[0] = (data[0] << 2) | (((uint64) b) << _c_offset);
			} else {
				// entire first block is unused
				for (uint c = C - 1; c > 1; --c)
					data[c] = (data[c] << 2) | (data[c - 1] >> 62);
				data[1] = (data[1] << 2) | b;
			}
		}

		/*
		 * shifts the whole inverse k-mer and adds a new base
		 */
		inline void nextInv(const uint8_t &b) {
			data[0] = ((data[0] >> 2) | ((data[1] & 0x3) << 62)) & _c_mask;
			for (uint c = 1; c < C - 1; ++c)
				data[c] = (data[c] >> 2) | ((data[c + 1] & 0x3) << 62);
			data[C - 1] >>= 2;
			data[C - 1] |= ((uint64) (~b)) << 62;
		}

		/*
		 * checks, whether data are equal or not
		 */
		inline bool isEqual(const KMer<K> &kMer) const {
			if (*data != *kMer.data)
				return false;
			for (uint c = 1; c < C; ++c)
				if (data[c] != kMer.data[c])
					return false;
			return true;
		}

		/*
		 * checks, whether it is empty
		 * DEPRECATED
		 */
		inline bool isEmpty() const {
			return *data == KMER_EMPTY_T8;
		}

		/*
		 * magic hash function for counting
		 */
		inline uint64_t getHash() const {
			/*if (C == 2)
				return ((data[0] + data[1]) * C_0 + C_1);
			else if(C == 3)
				return ((data[0] + data[1] + data[2]) * C_0 + C_1);
			else {
				uint64_t x = (((uint64) data[0] << (K % 32)) ^ data[1]) * C_0 + C_1;
				for (uint c = 2; c < C; ++c)
					x ^= (data[c] << ((K % 32) * (c & 0x1)));
				return x;
			}*/

			uint64_t x = 0;
			for(int c = 0; c<C; ++c) {
				x += C_0 * x + data[c];
			}
			return x;
			//return std::accumulate(data, data+C, (uint64_t) 0) * C_0;
		}

		/*
		 * second magic hash function for distribution on threads
		 */
		inline uint64_t getPartHash() const {


			const uint16_t * bytes = (uint16_t*) (data + (C == 2 ? 0 : 1));
			uint64_t x = 0;
			for(int i=0; i<8; i++) {
				x += C_0 * x + bytes[i];
			}
			return x;

			//return (data[1] >> 1) ^ data[C == 2 ? 0 : 2];
			//return (data[1] * C_1 + data[C == 2 ? 0 : 2]) * C_2;
		}

		/*
		 * opposite of set
		 * returns a simple byte representation of this KMer
		 */
		inline void toByte(byte *const bytes) const {
			byte *bs(bytes);
			for (uint64_t c(C); --c;) {
				const uint64 &cd(data[c]);
				*bs = cd >> 56;
				*(++bs) = cd >> 48;
				*(++bs) = cd >> 40;
				*(++bs) = cd >> 32;
				*(++bs) = cd >> 24;
				*(++bs) = cd >> 16;
				*(++bs) = cd >> 8;
				*((++bs)++) = cd;
			}
			const uint64 &cd(*data);
			if ((K & 0x1f) > 0) {
				*bs = cd >> 56;
				if ((K & 0x1f) > 4) {
					*(++bs) = cd >> 48;
					if ((K & 0x1f) > 8) {
						*(++bs) = cd >> 40;
						if ((K & 0x1f) > 12) {
							*(++bs) = cd >> 32;
							if ((K & 0x1f) > 16) {
								*(++bs) = cd >> 24;
								if ((K & 0x1f) > 20) {
									*(++bs) = cd >> 16;
									if ((K & 0x1f) > 24) {
										*(++bs) = cd >> 8;
										if ((K & 0x1f) > 28) {
											*(++bs) = cd;
										}
									}
								}
							}
						}
					}
				}
			}
		}

		/*
		 * returns true if the data are equal
		 */
		inline bool operator==(const KMer<K, B, 8, C> &other) const {
			for (int i = 0; i < C; i++) {
				if (data[i] != other.data[i])
					return false;
			}
			return true;
		}

		/*
		 * returns true if the data are not equal
		 */
		inline bool operator!=(const KMer<K, B, 8, C> &other) const {
			return !operator==(other);
		}
	};


/*
 * KMer for 16 <= k <= 31
 * --> 5 <= B <= 8
 * --> T == 8
 * --> C == 1
 */
	template<unsigned K, unsigned B>
	struct KMer<K, B, 8, 1> {
		uint64_t data;
		static constexpr uint64_t _c_offset = 64 - (2 * K);
		static constexpr uint64_t _c_mask = 0xffffffffffffffff << _c_offset;
	public:
		/*
		 * clears this KMer
		 */
		inline void clear() {
			data = KMER_EMPTY_T8;
		}

		/*
		 * simple copy function
		 */
		inline void set(const KMer<K> &kMer) {
			data = kMer.data;
		}


		/*
		 * fills the data of this KMer in dependence of the passed bytes (== sequence of bases, e.g. s-mer)
		 */
		inline void set(const byte *const &bytes) {
			data = *bytes;
			data <<= 8;
			data |= bytes[1];
			data <<= 8;
			data |= bytes[2];
			data <<= 8;
			data |= bytes[3];
			if (B >= 5) {
				data <<= 8;
				data |= bytes[4];
				if (B >= 6) {
					data <<= 8;
					data |= bytes[5];
					if (B >= 7) {
						data <<= 8;
						data |= bytes[6];
						data <<= 8;
						if (B == 8)
							data |= bytes[7];
					} else
						data <<= 16;
				} else
					data <<= 24;
			} else
				data <<= 32;
			data &= _c_mask;
		}

		/*
		 * fills the data of this KMer in dependence of the passed bytes (== sequence of bases, e.g. s-mer)
		 * INVERSE k-mer
		 */
		inline void setInv(const KMer<K> &kMer) {
			data = ~kMer.data;
			data = (data >> 32) | (data << 32);
			data = ((data >> 16) & 0x0000ffff0000ffff)
			       | ((data & 0x0000ffff0000ffff) << 16);
			data = ((data >> 8) & 0x00ff00ff00ff00ff)
			       | ((data & 0x00ff00ff00ff00ff) << 8);
			data = ((data >> 4) & 0x0f0f0f0f0f0f0f0f)
			       | ((data & 0x0f0f0f0f0f0f0f0f) << 4);
			data = ((data >> 2) & 0x3333333333333333)
			       | ((data & 0x3333333333333333) << 2);
			data <<= _c_offset;
		}


		/*
		 * sets the k-mer and the inverse k-mer
		 */
		static inline void set(const byte *const &bytes, KMer<K> &kMer,
		                       KMer<K> &iKMer) {
			kMer.set(bytes);
			iKMer.setInv(kMer);
		}

		/*
		 * shifts the whole k-mer and adds a new base
		 */
		inline void next(const uint8_t &b) {
			data <<= 2;
			data |= (static_cast<uint64>(b) << _c_offset);
		}

		/*
		 * shifts the whole inverse k-mer and adds a new base
		 */
		inline void nextInv(const uint8_t &b) {
			data >>= 2;
			data |= (~static_cast<uint64>(b)) << 62;
			data &= _c_mask;
		}

		/*
		 * returns a reference to the normalized KMer
		 */
		inline const KMer<K> &getNormalized(const KMer<K> &invKMer) const {
			return data < invKMer.data ? *this : invKMer;
		}

		/*
		 * checks, whether data are equal or not
		 */
		inline bool isEqual(const KMer<K> &kMer) const {
			return data == kMer.data;
		}

		/*
		 * checks, whether it is empty
		 * DEPRECATED
		 */
		inline bool isEmpty() const {
			return data == KMER_EMPTY_T8;
		}

		/*
		 * magic hash function for counting
		 */
		inline uint64_t getHash() const {
			return ((data >> _c_offset) * C_0 + C_1) % 849399569653;
		}

		/*
		 * second magic hash function for distribution on threads
		 */
		inline uint64_t getPartHash() const {
			return ((data >> _c_offset) * C_3 + C_4) % 849399569653;
			//uint64_t x = (data >> _c_offset) & 0x5555555555555555;
			//return x | (x >> ((K - 1) | 0x1));
		}

		/*
		 * opposite of set
		 * returns a simple byte representation of this KMer
		 */
		inline void toByte(byte *const bytes) const {
			bytes[0] = data >> 56;
			bytes[1] = data >> 48;
			bytes[2] = data >> 40;
			bytes[3] = data >> 32;
			if (B >= 5)
				bytes[4] = data >> 24;
			if (B >= 6)
				bytes[5] = data >> 16;
			if (B >= 7)
				bytes[6] = data >> 8;
			if (B == 8)
				bytes[7] = data;
		}

		/*
		 * returns true if the data are equal
		 */
		inline bool operator==(const KMer<K, B, 8, 1> &other) const {
			return data == other.data;
		}

		/*
		 * returns true if the data are not equal
		 */
		inline bool operator!=(const KMer<K, B, 8, 1> &other) const {
			return !operator==(other);
		}
	};

	/*
	 * KMer for k <= 15
	 * --> B <= 4
	 * --> T == 4
	 * --> C == 1
	 */
	template<unsigned K, unsigned B>
	struct KMer<K, B, 4, 1> {
		uint32 data;
		static constexpr uint32 _c_offset = 32 - (2 * K);
		static constexpr uint32 _c_mask = 0xffffffff << _c_offset;
	public:
		/*
		 * clears this KMer
		 */
		inline void clear() {
			data = KMER_EMPTY_T4;
		}

		/*
		 * simple copy function
		 */
		inline void set(const KMer<K> &kMer) {
			data = kMer.data;
		}

		/*
		 * fills the data of this KMer in dependence of the passed bytes (== sequence of bases, e.g. s-mer)
		 */
		inline void set(const byte *const &bytes) {
			data = *bytes;
			data <<= 8;
			data |= bytes[1];
			data <<= 8;
			data |= bytes[2];
			data <<= 8;
			data |= bytes[3];
			data &= _c_mask;
		}

		/*
		 * fills the data of this KMer in dependence of the passed bytes (== sequence of bases, e.g. s-mer)
		 * INVERSE k-mer
		 */
		inline void setInv(const KMer<K> &kMer) {
			data = ~kMer.data;
			data = (data >> 16) | (data << 16);
			data = ((data >> 8) & 0x00ff00ff) | ((data & 0x00ff00ff) << 8);
			data = ((data >> 4) & 0x0f0f0f0f) | ((data & 0x0f0f0f0f) << 4);
			data = ((data >> 2) & 0x33333333) | ((data & 0x33333333) << 2);
			data <<= _c_offset;
		}

		/*
		 * sets the k-mer and the inverse k-mer
		 */
		static inline void set(const byte *const &bytes, KMer<K> &kMer,
		                       KMer<K> &iKMer) {
			kMer.set(bytes);
			iKMer.setInv(kMer);
		}

		/*
		 * shifts the whole k-mer and adds a new base
		 */
		inline void next(const uint8_t &b) {
			data <<= 2;
			data |= (static_cast<uint32>(b) << _c_offset);
		}

		/*
		 * shifts the whole inverse k-mer and adds a new base
		 */
		inline void nextInv(const uint8_t &b) {
			data >>= 2;
			data |= (~static_cast<uint32>(b)) << 30;
			data &= _c_mask;
		}

		/*
		 * returns a reference to the normalized KMer
		 */
		inline const KMer<K> &getNormalized(const KMer<K> &invKMer) const {
			return data < invKMer.data ? *this : invKMer;
		}

		/*
		 * checks, whether data are equal or not
		 */
		inline bool isEqual(const KMer<K> &kMer) const {
			return data == kMer.data;
		}

		/*
		 * checks, whether it is empty
		 * DEPRECATED
		 */
		inline bool isEmpty() const {
			return data == KMER_EMPTY_T4;
		}

		/*
		 * magic hash function for counting
		 */
		inline uint64_t getHash() const {
			return ((uint64) (data >> _c_offset) * C_0 + C_1) % C_2;
		}

		/*
		 * second magic hash function for distribution on threads
		 */
		inline uint64_t getPartHash() const {
			uint64_t x((data >> _c_offset) & 0x55555555);
			return x | (x >> ((K - 1) | 0x1));
		}

		/*
		 * opposite of set
		 * returns a simple byte representation of this KMer
		 */
		inline void toByte(byte *const bytes) const {
			bytes[0] = data >> 24;
			bytes[1] = data >> 16;
			bytes[2] = data >> 8;
			bytes[3] = data;
		}

		/*
		 * returns true if the data are equal
		 */
		inline bool operator==(const KMer<K, B, 4, 1> &other) const {
			return data == other.data;
		}

		/*
		 * returns true if the data are not equal
		 */
		inline bool operator!=(const KMer<K, B, 4, 1> &other) const {
			return !operator==(other);
		}
	};

	template<unsigned K, unsigned B, unsigned C>
	bool operator<(const KMer<K, B, 8, C> &l, const KMer<K, B, 8, C> &r) {
		for (uint i(1); i < C; ++i)
			if (l.data[i] < r.data[i])
				return true;
		return *(l.data) < *(r.data);
	}

	template<unsigned K, unsigned B>
	bool operator<(const KMer<K, B, 8, 1> &l, const KMer<K, B, 8, 1> &r) {
		return l.data < r.data;
	}

	template<unsigned K, unsigned B>
	bool operator<(const KMer<K, B, 4, 1> &l, const KMer<K, B, 4, 1> &r) {
		return l.data < r.data;
	}

/*
 * returns the minimum number of bytes to save this KMer
 * --> 4 bpB
 */
	template<unsigned K>
	constexpr uint16 getKMerCompactByteNumbers() {
		return (K + 3) >> 2;
	}

/*
 * prints a readable representation of this KMer
 * DEBUG ONLY!
 */
	template<unsigned K>
	void printKMer(const KMer<K> &kMer) {
		byte *a = new byte[sizeof(KMer<K>)];
		kMer.toByte(a);
		printByteCodedSeqN(a, K);
		delete[] a;
	}

/*
 * equal to sizeof(KMer<K>)
 * DEPRECATED
 */
	inline uint32 getKMerByteNumbers(const uint32_t &k) {
		uint32 b = GET_KMER_B(k);
		uint32 t = GET_KMER_T(b);
		return GET_KMER_C(b, t) * t;
	}

/*
 * equal to getKMerCompactByteNumbers<K>
 */
	inline uint32_t getKMerCompactByteNumbers(const uint32_t &k) {
		return (k + 3) / 4;
	}

}

#endif /* KMER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 14/45: KmcWriter.h
// RELATIVE PATH: gerbil/KmcWriter.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef KMCWRITER_H_
#define KMCWRITER_H_

#include "SyncQueue.h"
#include "Bundle.h"

namespace gerbil {

class KmcWriter {
	std::string _fileName;
	std::thread* _processThread;
	FILE* _file;
	uint32_t _k;
	TOutputFormat _outputFormat;

	SyncSwapQueueMPSC<KmcBundle>* _kmcSyncSwapQueue;

	uint64_t _fileSize;
public:
	KmcWriter(std::string fileName,
			SyncSwapQueueMPSC<KmcBundle>* kmcSyncSwapQueue, const uint32_t &k, const TOutputFormat pOutputFormat);
	~KmcWriter();

	void process();
	void join();
	void print();
};

}

#endif /* KMCWRITER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 15/45: KmerCountingHashTable.h
// RELATIVE PATH: gerbil/KmerCountingHashTable.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef KMERCOUNTINGHASHTABLE_H_
#define KMERCOUNTINGHASHTABLE_H_

#include "../cuda_ds/CountingHashTable.h"
#include "KMer.h"
#include "SyncQueue.h"
#include "Bundle.h"

namespace gerbil {
	namespace gpu {

		namespace cd = ::cuda_ds;
		namespace cdi = ::cuda_ds::internal;

/**
 * Extend the cuda_ds::CountingHashTable to specialize the counting of KMers.
 * Just wrapped the constructor, the add method and added an additional
 * extracting method.
 *
 * @param K K
 * @param intsPerKMer The number of ints per KMer
 */
		template<uint32_t K>
		class KmerCountingHashTable : public cd::CountingHashTable<KMer < K>,
		GPU_KMER_BUNDLE_DATA_SIZE> {

		private:
		typedef cdi::KeyValuePair<cdi::intsPerKey<KMer < K>>()>
		_KeyValuePair;

		SyncSwapQueueMPSC <KmcBundle> *kmcQueue;    // output queue
		uint32_t threshold;                        // minimal number of kmer occurence
		uint64_t kMersNumber;                    // number of inserted kmers
		uint64_t uKMersNumber;                    // number of inserted unique kmers
		uint64_t btUKMersNumber;                // number of inserted unique kmers below threshold

		char *rawbuffer;                        // buffer for copy jobs

		// buffers needed for emergency evacuation of the noSuccessArea of the Hash table
		FailureBuffer <K> *failureBuffer;
		FailureBuffer <K> *tempBuffer;
		KMerBundle <K> *_kmb;               // working kmer bundle
		KmcBundle *curKmcBundle;            // working kmc bundle

		uint64 _histogram[HISTOGRAM_SIZE];

		public:

		/**
		 * Main Constructor.
		 * @param devID the cuda device id on which the table should be allocated.
		 * @param kmcQueue The output queue where kmer counts are stored.
		 * @param threshold The minimal number of counts to be output.
		 */
		KmerCountingHashTable(const uint32_t devID,
		                      SyncSwapQueueMPSC <KmcBundle> *kmcQueue, uint32_t threshold,
		                      std::string tempPath) :
				cd::CountingHashTable<KMer < K>,GPU_KMER_BUNDLE_DATA_SIZE>(devID),

		kmcQueue (
		kmcQueue), threshold(threshold), kMersNumber(0), uKMersNumber(
				0), btUKMersNumber(0), rawbuffer(nullptr), failureBuffer(
				nullptr), tempBuffer(nullptr), _kmb(nullptr), curKmcBundle(
				nullptr) {

			// allocate host memory buffer
			rawbuffer = (char *) malloc(GPU_COPY_BUFFER_SIZE);
			failureBuffer = new FailureBuffer<K>(
					FAILUREBUFFER_KMER_BUNDLES_NUMBER_PER_THREAD, tempPath, 1024 + devID,
					0);
			tempBuffer = new FailureBuffer<K>(
					FAILUREBUFFER_KMER_BUNDLES_NUMBER_PER_THREAD, tempPath, 1024 + devID,
					1);
			_kmb = new KMerBundle<K>();
			curKmcBundle = new KmcBundle();

			// initialize histogram
			uint64 histogram[HISTOGRAM_SIZE];
			for (size_t i(0); i < HISTOGRAM_SIZE; ++i)
				histogram[i] = 0;
		}

		~KmerCountingHashTable() {
			free(rawbuffer);
			delete failureBuffer;
			delete tempBuffer;
			delete _kmb;
			delete curKmcBundle;
		}

		uint64 getHistogramEntry(const uint i) {
			return _histogram[i];
		}

		/**
		 * Get number of kmers inserted until last call of extract().
		 */
		uint64_t getKMersNumber() const {
			return kMersNumber;
		}

		/**
		 * Get number of distinct kmers inserted until last call of extract().
		 */
		uint64_t getUKMersNumber() const {
			return uKMersNumber;
		}

		/**
		 * Get number of distinct kmers below the threshold until last call of extract().
		 */
		uint64_t getUKMersNumberBelowThreshold() const {
			return btUKMersNumber;
		}

		/**
		 * Add a bundle of kmers to the table.
		 * @param kmb Pointer to the kmer bundle to be inserted.
		 * @return True, if the kmers in this bundle could be stored successfully.
		 * False, if an emergency extract is neccessary.
		 */
		void addBundle(gpu::KMerBundle<K> *kmb) {

			const KMer<K> *data = (const KMer<K> *) kmb->getData();
			uint64_t kmb_count = kmb->count();

			// try to insert the bundle into the hash table
			bool success = this->insert(data, kmb_count);

			if (!success) {

				printf("EMERGENCY!\n");
				emergencyExtract();

				// try to add again
				this->insert((const KMer<K> *) kmb->getData(), kmb->count());
			}

			kmb->clear();
		}

		/**
		 * Extract the kmers with their counts and push them into the kmc bundle queue.
		 */
		void extract() {

			uint64_t extractedUKmers = uKMersNumber;

			// define pointers and sizes
			KMer<K> *kmers = (KMer<K> *) rawbuffer;                         // kmer-based view on the buffer
			_KeyValuePair *kmerCounts = (_KeyValuePair * )rawbuffer;        // entry-based view on the buffer
			const uint32_t kmersPerBuffer = GPU_COPY_BUFFER_SIZE / sizeof(KMer<K>);     // number of kmers that fit in the buffer
			const uint64_t sizeOfEntry = sizeof(_KeyValuePair);
			const uint32_t entriesPerBuffer = GPU_COPY_BUFFER_SIZE / sizeOfEntry;

			// temporary working variables
			KMer<K> *curKey;
			_KeyValuePair * curKeyValuePair;
			uint32_t curCount;

			bool done = false;
			while(!done) {    // run as long as some failures exist

				// set device id
				cudaSetDevice(this->devID);

				// wait for current threads to finish their work
				this->join();

				/**
				 * 1. Extract kmers and counts in hash table.
				 * Copy the whole content of the hash table back to main memory.
				 */

				// compress table entries
				//const uint64_t numEntries = this->compressEntries();
				//printf("before compression: num entries=%lu\n", this->getNumEntries());
				//printf("after compression: numEntries=%lu\n", numEntries);
				const uint64_t numEntries = this->getNumEntries();

				// Load table to host memory in small chunks of size GPU_COPY_BUFFER_SIZE
				for (uint32_t i = 0; i * entriesPerBuffer < numEntries;  i++) {

					const uint64_t itemsToFetch =
							(i + 1) * entriesPerBuffer <= numEntries ?
							entriesPerBuffer :
							numEntries % entriesPerBuffer;

					// copy chunk of data
					cudaMemcpy(rawbuffer, &this->table[i * entriesPerBuffer],
					           itemsToFetch * sizeOfEntry, cudaMemcpyDeviceToHost);

					// copy kmer counts to result vector
					for (uint32_t j = 0; j < itemsToFetch; j++) {

						curKeyValuePair = (_KeyValuePair * ) & kmerCounts[j];
						curKey = (KMer<K> *) &curKeyValuePair->getKey();
						curCount = curKeyValuePair->getCount();

						if (!curKey->isEmpty() && curCount > 0) {
							++_histogram[curCount < HISTOGRAM_SIZE ? curCount : 0];
							if (curCount >= threshold) {

								// copy kmer count to output queue
								if (!curKmcBundle->add<K>(*curKey, curCount)) {
									kmcQueue->swapPush(curKmcBundle);
									curKmcBundle->add<K>(*curKey, curCount);
								}
								curKey->clear();
							} else {
								++btUKMersNumber;
							}

							++uKMersNumber;
							kMersNumber += curCount;
						}
					}
				}

				/**
				 * 2. Extract kmers in noSuccess area.
				 * First, try to sort them in gpu memory and copy them back to main memory.
				 * If something goes wrong with sorting, copy the whole thing back,
				 * reset the table and insert them again.
				 */

				// Determine if there are any unsuccessfully inserted kmers
				uint64_t numNoSuccess;
				cudaMemcpy(&numNoSuccess, this->numNoSuccessPtr, sizeof(uint64_t), cudaMemcpyDeviceToHost);

				//printf("numNoSuccess=%lu\n", numNoSuccess);

				// if there are some kmer in the noSuccess area
				if (numNoSuccess > 0) {

					// the flag allgood is true, if entries in noSuccess area are free to copy
					// them back to main memory
					bool allgood = failureBuffer->isEmpty();

					// problem occur when sorting to many keys (kernel is being killed)
					if(numNoSuccess > 50*1000*1000) {
						allgood = false;
					}
					else {
						// try to sort keys and copy them back to kmc bundle
						try {
							cdi::sortKeys<cdi::intsPerKey<KMer<K>>()>(this->noSuccessArea, numNoSuccess);
						} catch (...) {
							// clear cuda Error stack
							if(cudaGetLastError() != cudaSuccess) {
								allgood = false;  // if kmers could not be sorted by any reason
							}
							// if kmers could not be sorted by any reason
							allgood = false;
						}
					}

					if(allgood) {   // area is clean and could be sorted

						// working variables
						uint32_t curCount;

						// load first buffer
						uint64_t itemsToFetch =
								kmersPerBuffer <= numNoSuccess ?
								kmersPerBuffer : numNoSuccess % kmersPerBuffer;

						cudaMemcpy(rawbuffer, this->noSuccessArea,
						           itemsToFetch * sizeof(KMer<K>), cudaMemcpyDeviceToHost);

						// compare with last seen key
						KMer<K> lastKey = kmers[0];
						curCount = 1;

						// compress and add to result vector
						for (uint64_t j = 1; j < itemsToFetch; j++) {

							if (kmers[j] != lastKey) {

								if (!lastKey.isEmpty()) {
									++_histogram[curCount < HISTOGRAM_SIZE ? curCount : 0];
									if (curCount >= threshold) {

										// copy kmer count to output queue
										if (!curKmcBundle->add<K>(lastKey, curCount)) {
											kmcQueue->swapPush(curKmcBundle);
											curKmcBundle->add<K>(lastKey, curCount);
										}
									} else {
										++btUKMersNumber;
									}

									++uKMersNumber;
									kMersNumber += curCount;
								}

								lastKey = kmers[j];
								curCount = 1;
							} else
								curCount++;
						}

						// load other buffers (if any)
						for (uint64_t i = 1; i * kmersPerBuffer < numNoSuccess; i++) {

							itemsToFetch =
									(i + 1) * kmersPerBuffer <= numNoSuccess ?
									kmersPerBuffer : numNoSuccess % kmersPerBuffer;

							cudaMemcpy(rawbuffer, &this->noSuccessArea[i * kmersPerBuffer],
							           itemsToFetch * sizeof(KMer<K>),
							           cudaMemcpyDeviceToHost);

							// compress and add to result vector
							for (uint64_t j = 0; j < itemsToFetch; j++) {
								if (kmers[j] != lastKey) {

									// put out kmer count
									if (!lastKey.isEmpty()) {
										++_histogram[curCount < HISTOGRAM_SIZE ? curCount : 0];
										if (curCount >= threshold) {

											// copy kmer count to output queue
											if (!curKmcBundle->add<K>(lastKey, curCount)) {
												kmcQueue->swapPush(curKmcBundle);
												curKmcBundle->add<K>(lastKey, curCount);
											}
										} else {
											btUKMersNumber++;
										}

										uKMersNumber++;
										kMersNumber += curCount;
									}

									lastKey = kmers[j];
									curCount = 1;
								} else
									curCount++;
							}
						}

						// insert last seen kmer
						if (!lastKey.isEmpty()) {
							++_histogram[curCount < HISTOGRAM_SIZE ? curCount : 0];
							if (curCount >= threshold) {
								// copy kmer count to output queue
								if (!curKmcBundle->add<K>(lastKey, curCount)) {
									kmcQueue->swapPush(curKmcBundle);
									curKmcBundle->add<K>(lastKey, curCount);
								}
							} else {
								btUKMersNumber++;
							}

							uKMersNumber++;
							kMersNumber += curCount;
						}

					}
					else {

						// if kmers could not be sorted or a failure occurred during insertion

						// copy the whole noSuccess area back to main memory
						// and store the kmers in failure buffers

						// for all chunks
						for (uint64_t i = 0; i * kmersPerBuffer < numNoSuccess; i++) {

							const uint64_t itemsToFetch =
									(i + 1) * kmersPerBuffer <= numNoSuccess ?
									kmersPerBuffer : numNoSuccess % kmersPerBuffer;

							// copy back to host memory
							cudaMemcpy(kmers, &this->noSuccessArea[i * kmersPerBuffer],
							           itemsToFetch * sizeof(KMer<K>),
							           cudaMemcpyDeviceToHost);

							// store kmers in failure buffer
							for (uint32_t j = 0; j < itemsToFetch; j++) {
								failureBuffer->addKMer(kmers[j]);
							}
						}
					}
				}

				// submit last kmc bundle
				if (!curKmcBundle->isEmpty()) {
					kmcQueue->swapPush(curKmcBundle);
				}

				/**
				 * 3. Handle failures.
				 */

				if (!failureBuffer->isEmpty()) {

					//printf("extractAndClear: handle failures\n");

					// clear table
					const uint64_t size = (uint64_t) (failureBuffer->getAmount() / FILL_GPU);
					this->init(size);

					// the original failureBuffer may be filled again
					std::swap(tempBuffer, failureBuffer);

					// for all kmer bundles in failure buffer
					while (tempBuffer->getNextKMerBundle(_kmb)) {
						// add bundle to the table
						addBundle(_kmb);
					}

					// all kmer are read from failure buffer
					tempBuffer->clear();
				}
				else {
					// table has been completely extracted
					done = true;
				}
			}
		}

		void emergencyExtract() {

			// set device id
			cudaSetDevice(this->devID);

			// wait for all threads to finish their work
			this->join();

			// entry-based view on the buffer
			KMer<K> *kmers = (KMer<K> *) rawbuffer;

			// Determine if there are any unsuccessfully inserted kmers
			uint64_t numNoSuccess;
			cudaMemcpy(&numNoSuccess, this->numNoSuccessPtr, sizeof(uint64_t),
			           cudaMemcpyDeviceToHost);

			//printf("copy %u kmers back to host\n", numNoSuccess);

			// if there are some
			if (numNoSuccess > 0) {

				// Load kmers (in small chunks) to host memory
				const uint64_t kmersPerBuffer = GPU_COPY_BUFFER_SIZE / sizeof(KMer<K>);

				// for all chunks
				for (uint32_t i = 0; i * kmersPerBuffer < numNoSuccess; i++) {

					const uint64_t itemsToFetch =
							(i + 1) * kmersPerBuffer <= numNoSuccess ?
							kmersPerBuffer : numNoSuccess % kmersPerBuffer;

					// copy back to host memory
					cudaMemcpy(kmers, &this->noSuccessArea[i * kmersPerBuffer],
					           itemsToFetch * sizeof(KMer<K>),
					           cudaMemcpyDeviceToHost);

					// store kmers in failure buffer
					for (uint32_t j = 0; j < itemsToFetch; j++) {
						failureBuffer->addKMer(kmers[j]);
					}
				}

				// reset the no Success counter
				cudaError_t err = cudaMemset(this->numNoSuccessPtr, 0, sizeof(uint64_t));
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string("cuda_ds::emergencyExtract::exception: ")
							+ std::string(cudaGetErrorName(err)) + " "
							+ std::string(cudaGetErrorString(err)));
				}
			}
		}

#if false
		/**
		 * Extract, compress and output the entries stored at the noSuccessArea
		 * and push them as kmer counts into the kmc bundle queue.
		 */
		void extractNoSuccessArea() {

			// set device id
			cudaSetDevice(this->devID);

			// entry-based view on the buffer
			KMer<K>* kmers = (KMer<K>*) rawbuffer;

			// working variables
			uint32_t curCount;

			// Determine if there are any unsuccessfully inserted kmers
			uint64_t numNoSuccess;
			cudaMemcpy(&numNoSuccess, this->numNoSuccessPtr, sizeof(uint64_t), cudaMemcpyDeviceToHost);

			printf("numNoSuccess=%lu\n", numNoSuccess);

			// if there are some
			if (numNoSuccess > 0) {

				try {
					// sort area of shame
					cdi::sortKeys<cdi::intsPerKey<KMer<K>>()>(this->noSuccessArea, numNoSuccess);
				} catch(std::bad_alloc) {
					emergencyExtract();
					return;
				}

				// Load kmers (in small chunks)
				const uint32_t kmersPerBuffer = GPU_COPY_BUFFER_SIZE
						/ sizeof(KMer<K> );

				// load first buffer
				uint64_t itemsToFetch =
						kmersPerBuffer <= numNoSuccess ?
								kmersPerBuffer : numNoSuccess % kmersPerBuffer;

				cudaMemcpy(rawbuffer, this->noSuccessArea,
						itemsToFetch * sizeof(KMer<K> ), cudaMemcpyDeviceToHost);

				// compare with last seen key
				KMer<K> lastKey = kmers[0];
				curCount = 1;

				// compress and add to result vector
				for (uint64_t j = 1; j < itemsToFetch; j++) {

					if (kmers[j] != lastKey) {

						if (!lastKey.isEmpty()) {
							++_histogram[curCount < HISTOGRAM_SIZE ? curCount : 0];
							if (curCount >= threshold) {

								// copy kmer count to output queue
								if (!curKmcBundle->add<K>(lastKey, curCount)) {
									kmcQueue->swapPush(curKmcBundle);
									curKmcBundle->add<K>(lastKey, curCount);
								}
							} else {
								++btUKMersNumber;
							}

							++uKMersNumber;
							kMersNumber += curCount;
						}

						lastKey = kmers[j];
						curCount = 1;
					} else
						curCount++;
				}

				// load other buffers (if any)
				for (uint64_t i = 1; i * kmersPerBuffer < numNoSuccess; i++) {

					itemsToFetch =
							(i + 1) * kmersPerBuffer <= numNoSuccess ?
									kmersPerBuffer : numNoSuccess % kmersPerBuffer;

					cudaMemcpy(rawbuffer, &this->noSuccessArea[i * kmersPerBuffer],
							itemsToFetch * sizeof(KMer<K> ),
							cudaMemcpyDeviceToHost);

					// compress and add to result vector
					for (uint64_t j = 0; j < itemsToFetch; j++) {
						if (kmers[j] != lastKey) {

							// put out kmer count
							if (!lastKey.isEmpty()) {
								++_histogram[curCount < HISTOGRAM_SIZE ? curCount : 0];
								if (curCount >= threshold) {

									// copy kmer count to output queue
									if (!curKmcBundle->add<K>(lastKey, curCount)) {
										kmcQueue->swapPush(curKmcBundle);
										curKmcBundle->add<K>(lastKey, curCount);
									}
								} else {
									btUKMersNumber++;
								}

								uKMersNumber++;
								kMersNumber += curCount;
							}

							lastKey = kmers[j];
							curCount = 1;
						} else
							curCount++;
					}
				}

				// insert last seen kmer
				if (!lastKey.isEmpty()) {
					++_histogram[curCount < HISTOGRAM_SIZE ? curCount : 0];
					if (curCount >= threshold) {
						// copy kmer count to output queue
						if (!curKmcBundle->add<K>(lastKey, curCount)) {
							kmcQueue->swapPush(curKmcBundle);
							curKmcBundle->add<K>(lastKey, curCount);
						}
					} else {
						btUKMersNumber++;
					}

					uKMersNumber++;
					kMersNumber += curCount;
				}
			}
		}

		/**
		 * Extract kmer counts from the hash table and insert them
		 * as kmc bundles into the output queue. In the end, the
		 * table is empty again and has same size.
		 */
		void extractAndClear() {

			printf("extractAndClear\n");

			// wait for threads to success
			cudaError_t err = cudaDeviceSynchronize();
			if (err != cudaSuccess) {
				throw std::runtime_error(
						std::string("gerbil::exception: ")
						+ std::string(cudaGetErrorName(err)) + " "
						+ std::string(cudaGetErrorString(err)));
			}

			extractTableEntries();
			extractNoSuccessArea();

			printf("extractAndClear: clear the table\n");

			// clear the table
			this->clear();

			// handle failures as long as some exist
			while (!failureBuffer->isEmpty()) {

				printf("extractAndClear: handle failures\n");

				// the original failureBuffer may be filled again
				std::swap(tempBuffer, failureBuffer);

				// for all kmer bundles in failure buffer
				while (tempBuffer->getNextKMerBundle(_kmb)) {
					// add bundle to the table
					addBundle(_kmb);
				}

				printf("extractAndClear: all bundles added\n");

				// wait for threads to success
				cudaError_t err = cudaDeviceSynchronize();
				if (err != cudaSuccess) {
					throw std::runtime_error(
							std::string("gerbil::exception: ")
							+ std::string(cudaGetErrorName(err)) + " "
							+ std::string(cudaGetErrorString(err)));
				}

				// extract kmer counts
				extractTableEntries();
				extractNoSuccessArea();

				this->clear();

				// all kmer are read from failure buffer
				tempBuffer->clear();
			}

			// submit last kmc bundle
			if (!curKmcBundle->isEmpty()) {
				kmcQueue->swapPush(curKmcBundle);
			}

			printf("extractAndClear done\n");
		}
#endif
	};

}
}

#endif /* KMERCOUNTINGHASHTABLE_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 16/45: KmerDistributer.h
// RELATIVE PATH: gerbil/KmerDistributer.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef KMERDISTRIBUTER_H_
#define KMERDISTRIBUTER_H_

#include <cstdint>
#include <unistd.h>
#include <atomic>
#include "KMer.h"

namespace gerbil {

/**
 * Attention! Not thread-safe!
 * This class oversees the distribution of kmers to various hasher threads.
 * It calculates the number of kmers for each thread for certain files.
 */
class KmerDistributer {

private:

	// constants
	const uint32_t BUCKETSIZE = 512;		// should be a power of two
	const uint32_t numThreadsCPU;			// number of CPU hasher threads
	const uint32_t numThreadsGPU;			// number of GPU hasher threads

	// global statistic information
	uint64_t *capacity;						// the maximal number of kmers for each hasher thread
	double* throughput;						// the throughput of each hasher thread

	// working memory
	double *prefixSum;						// the prefix sums of the ratio field
	double* tmp;								// working memory
	uint32_t lastFileId = -1;

	// file-specific variables
	std::vector<uint32_t*> buckets;			// distribution of kmers over the various hasher threads
	std::vector<int> lock;					// whether or not the distribution for file i has beeen computed yet
	std::vector<double*> ratio;				// a ratio between 0 and 1 for each hasher thread and file

	uint64 _ukmerNumber;
	uint64 _kmerNumber;
	double _ukmerRatio;

	std::atomic<uint> _totalCapacity;

	bool _rdy = false;

public:
	KmerDistributer(const uint32_t numCPUHasherThreads,
			const uint32_t numGPUHasherThreads, const uint32_t maxNumFiles);
	virtual ~KmerDistributer();

	inline const double& getUkmerRatio() const{ return _ukmerRatio; }
	inline double getTotalCapacity() const{ return _totalCapacity; }

	inline void setRdy(){ _rdy = true; }
	inline void waitUntilRdy() const{
		while(!_rdy)
			usleep(10);
	}

	/**
	 * Construct a kmer distribution for a new temporary file.
	 */
	void updateFileInformation(const uint32_t curFileId, const uint32_t curRun, const uint32_t maxRunsPerFile,
			const uint64_t kmersInFile);

	/**
	 * Updates the Throughput of a hasher thread.
	 */
	void updateThroughput(const bool gpu, const uint32_t tId, const double throughput);

	/**
	 * Updates the kmer capacity of a hasher thread.
	 */
	void updateCapacity(const bool gpu, const uint32_t tId, const uint64_t cap);


	void updateUKmerRatio(const bool gpu, const uint32_t tId, const uint64 binkmernumber, const uint64 binukmernumber) {
		if(tId || gpu)
			return;
		_ukmerNumber += binukmernumber;
		_kmerNumber += binkmernumber;
		_ukmerRatio = _kmerNumber == 0 ? 0 : ((double)_ukmerNumber) / _kmerNumber;
	//	std::cout << "ratio etc.: " << _ukmerNumber << "  " << _kmerNumber << "   " << _ukmerRatio << std::endl;
	}

	/**
	 * Returns the ratio of each hasher thread for a certain file
	 */
	double getSplitRatio(const bool gpu, const uint32_t tId,
			const uint_tfn curTempFileId) const;

	/**
	 * Determines the bucket id of a kmer.
	 * @param kmer The Kmer that should be hashed
	 * @return A number betweeen zero and the total number
	 * of hasher threads.
	 */
	template<uint32_t K>
	uint32_t inline distributeKMer(const KMer<K>& kmer,
			const uint32_t curFileId) const {

		//	return numThreadsCPU;

		// wait until updates are complete
		/*while (lock[curFileId]) {
			std::cout << "LOCK!!!" << std::endl;
			usleep(10);
		}*/

		// Determine hash value of kmer by table lookup
		const uint64_t hash = kmer.getPartHash() % BUCKETSIZE;
		//const uint32_t hash = kmer.getPartHash() & (BUCKETSIZE-1);
		return buckets[curFileId][hash];
	}
};

} /* namespace gerbil */

#endif /* KMERDISTRIBUTER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 17/45: KmerHasher.h
// RELATIVE PATH: gerbil/KmerHasher.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
 Copyright (c) 2016 Marius Erbert, Steffen Rechner

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 of the Software, and to permit persons to whom the Software is furnished to do
 so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *********************************************************************************/

#ifndef KMERHASHER_H_
#define KMERHASHER_H_

#include "ThreadBarrier.h"
#include "Bundle.h"
#include "CpuHasher.h"
#include "GpuHasher.h"
#include "KmerDistributer.h"

namespace gerbil {

/*
 * This class does the counting of the kmers. It reads SuperBundles and stores
 * counting results as KmcBundles. The class starts a number of threads that
 * use hash tables for counting.
 */
	class KmerHasher {

	private:

		// input queue for super bundles
		SyncSwapQueueSPMC<SuperBundle> *_superBundleQueue;

		// output queue for kmer count bundles
		SyncSwapQueueMPSC<KmcBundle> _kmcSyncSwapQueue;

		// threading stuff
		std::thread **_processSplitterThreads;
		std::thread *_processThread;
		uint8 _processSplitterThreadsNumber;
		uint8 _numCPUHasher;
		uint8 _numGPUHasher;
		Barrier *barrier;                                // a thread barrier

		// The kmer distributor observes throughput of the hash tables and
		// determines the ratio of kmers of a file for each hash table
		KmerDistributer *_distributor;

		// auxilliary variables
		const uint32_t _k;
		const uint_tfn _tempFilesNumber;    // number of temporary files
		TempFile *_tempFiles;                // array of temporary files
		const uint32 _thresholdMin;        // minimal occurance of kmers to be output
		uint_tfn *_tempFilesOrder;            // processing order of temporary files
		std::string _tempFolder;            // directory of temporary files ?
		const bool _norm;                    // whether to use normalized kmers

		// for synchronization
		uint32 _syncSplitterCounter;
		std::mutex _mtx;
		std::condition_variable _cv_barrier;

		// for statistic
		uint64 _kMersNumberCPU, _kMersNumberGPU;
		uint64 _uKMersNumberCPU, _uKMersNumberGPU;
		uint64 _btUKMersNumberCPU, _btUKMersNumberGPU;

		uint64 _maxKmcHashtableSize;
		uint32 _kMerBundlesNumber;

		uint64 _histogram[HISTOGRAM_SIZE];

#if false
		std::atomic<uint64> _test_kmerCounter;
		std::atomic<uint64> _testS_kmerCounter;
		std::atomic<uint64> _test_smerCounter;
#endif

		/**
		 * Spawns Splitter Threads.
		 */
		template<uint32_t K>
		void processSplit(SyncSwapQueueMPSC<cpu::KMerBundle<K>> **cpuKMerQueues,
		                  SyncSwapQueueMPSC<gpu::KMerBundle<K>> **gpuKMerQueues) {

			// spawn new threads that do the splitting
			for (uint8_t tId = 0; tId < _processSplitterThreadsNumber; ++tId) {
				_processSplitterThreads[tId] =

						new std::thread(
								[this](const uint8_t &tId, SyncSwapQueueMPSC<cpu::KMerBundle<K>> **cpuKMerQueues,
								       SyncSwapQueueMPSC<gpu::KMerBundle<K>> **gpuKMerQueues) {

									if (_norm) {
										// use normalized kmers
										processThreadSplit<K, true>(tId, cpuKMerQueues, gpuKMerQueues);
									} else {
										// do not use normalized kmers
										processThreadSplit<K, false>(tId, cpuKMerQueues, gpuKMerQueues);
									}
								}, tId, cpuKMerQueues, gpuKMerQueues);
			}
		}

		template<uint32_t K>
		void process_template() {

			_processThread =
					new std::thread([this]() {
#ifdef DEB
						printf("KmerHasher start...\n");
						StopWatch swr;
						StopWatch swt(CLOCK_THREAD_CPUTIME_ID);
						swr.start();
						swt.start();
#endif

						// create Hash Tables (CPU-side)
						cpu::HasherTask<K> cpuHasher(_numCPUHasher,
						                             _distributor,
						                             &_kmcSyncSwapQueue, _tempFiles, _thresholdMin,
						                             _maxKmcHashtableSize, _tempFolder);

						// create  Hash Tables (GPU-side)
						gpu::HasherTask<K> gpuHasher(_numGPUHasher,
						                             _distributor,
						                             &_kmcSyncSwapQueue, _tempFiles, _tempFolder, _thresholdMin);

						// Create Queues for kmer bundles
						SyncSwapQueueMPSC<cpu::KMerBundle<K>> **cpuKMerQueues;
						SyncSwapQueueMPSC<gpu::KMerBundle<K>> **gpuKMerQueues;

						cpuKMerQueues = new SyncSwapQueueMPSC<cpu::KMerBundle<K>> *[_numCPUHasher];
						gpuKMerQueues = new SyncSwapQueueMPSC<gpu::KMerBundle<K>> *[_numGPUHasher];

						const uint32_t total_threads = _numCPUHasher + _numGPUHasher;

						for (uint8 i = 0; i < _numCPUHasher; ++i) {
							// TODO: Calibrate the argument here
							cpuKMerQueues[i] = new SyncSwapQueueMPSC<cpu::KMerBundle<K>>(
									_kMerBundlesNumber / total_threads);
						}

						for (uint8 i = 0; i < _numGPUHasher; ++i) {
							// TODO: Calibrate the argument here
							gpuKMerQueues[i] = new SyncSwapQueueMPSC<gpu::KMerBundle<K>>(
									_kMerBundlesNumber / total_threads);
						}

						// start splitting
						processSplit<K>(cpuKMerQueues, gpuKMerQueues);

						// start hashing
						cpuHasher.hash(cpuKMerQueues);
						gpuHasher.hash(gpuKMerQueues);

						// wait for splitters to finalize
						joinSplitterThreads();

						// wait for queues to finalize
						for (uint8_t i = 0; i < _numCPUHasher; i++)
							cpuKMerQueues[i]->finalize();

						for (uint8_t i = 0; i < _numGPUHasher; i++)
							gpuKMerQueues[i]->finalize();

						// wait for hashtables to finalize
						cpuHasher.join();
						gpuHasher.join();

						// wait for kmc queue to finalize
						_kmcSyncSwapQueue.finalize();

						// clean up
						for (uint8 i = 0; i < _numCPUHasher; ++i)
							delete cpuKMerQueues[i];

						for (uint8 i = 0; i < _numGPUHasher; ++i)
							delete gpuKMerQueues[i];

						delete[] cpuKMerQueues;
						delete[] gpuKMerQueues;

						// statistical / debug output
						cpuHasher.printStat();
						for (uint i = 0; i < HISTOGRAM_SIZE; ++i)
							_histogram[i] = cpuHasher.getHistogramEntry(i) + gpuHasher.getHistogramEntry(i);

						_kMersNumberCPU = cpuHasher.getKMersNumber();
						_uKMersNumberCPU = cpuHasher.getUKMersNumber();
						_btUKMersNumberCPU = cpuHasher.getBtUKMersNumber();
						_kMersNumberGPU = gpuHasher.getKMersNumber();
						_uKMersNumberGPU = gpuHasher.getUKMersNumber();
						_btUKMersNumberGPU = gpuHasher.getBtUKMersNumber();
					});

		}

		/**
		 * * This macro distributes the kmer to one of the kmer bundle queues.
		 */
#define ADD_KMER_TO_BUNDLE(kmer, curTempFileId, curTempRun)                                                    \
    {                                                                                            \
        /* 																						\
		 * determine id of hash table according to current										\
		 * split ratio.																			\
		 */                                                                                        \
        const uint32_t h = _distributor->distributeKMer<K>(kmer, curTempFileId);                    \
        if(h != NULL_BUCKET_VALUE) {                                                            \
            /* assign kmer to bundle cpu or gpu */                                                    \
            if(h >= _numCPUHasher) {                                                                \
                /* add to gpu */                                                                    \
                if (!gpuKMerBundles[h-_numCPUHasher]->add(kmer)) {                                    \
                    gpuKMerBundles[h-_numCPUHasher]->setTempFileId(curTempFileId);                    \
                    gpuKMerBundles[h-_numCPUHasher]->setTempFileRun(curTempRun);                    \
                    gpuKMerQueues[h-_numCPUHasher]->swapPush(gpuKMerBundles[h-_numCPUHasher]);        \
                    gpuKMerBundles[h-_numCPUHasher]->add(kmer);                                        \
                }                                                                                    \
            }                                                                                        \
            else {                                                                                    \
                /* add to cpu */                                                                    \
                if (!cpuKMerBundles[h]->add(kmer)) {                                                \
                    cpuKMerBundles[h]->setTempFileId(curTempFileId);                                \
                    cpuKMerBundles[h]->setTempFileRun(curTempRun);                                \
                    cpuKMerQueues[h]->swapPush(cpuKMerBundles[h]);                                    \
                    cpuKMerBundles[h]->add(kmer);                                                    \
                }                                                                                    \
            }                                                                                        \
        }                                                                                             \
    }

		/**
		 * The Task of each Splitter Thread:
		 * Split SuperMers into kmers and store them into parameter queues.
		 */
		template<uint32_t K, bool NORM>
		void processThreadSplit(const uint8_t &threadId,
		                        SyncSwapQueueMPSC<cpu::KMerBundle<K>> **cpuKMerQueues,
		                        SyncSwapQueueMPSC<gpu::KMerBundle<K>> **gpuKMerQueues) {
#ifdef DEB_MESS_SUPERSPLITTER
			// do timing stuff
			StopWatch sw(CLOCK_THREAD_CPUTIME_ID);
			sw.start();
#endif

			uint64 temp_sbc(0);
			uint64 temp_kmerc(0);
			uint64 temp_kmerc2(0);

			// temporary variables
			SuperBundle *sb = new SuperBundle();// the current super bundle in use
			KMer<K> kMer, iKMer;        // the current k-mer/ inverse k-mer in use
			const KMer<K> *nKMer;                    // the current normalized k-mer
			uint16 l;                                // size of current super s-mer
			byte *b;                        // byte representation of current s-mer.
			size_t h;                // current hash value of k-mer (see distributor)
			byte nextBase;                            // next base of current s-mer
			uint_tfn curTempFileId;    // id of temp file, note: each temp file has its own id

			// Kmer bundles
			cpu::KMerBundle<K> **cpuKMerBundles =
					new cpu::KMerBundle<K> *[_numCPUHasher];
			gpu::KMerBundle<K> **gpuKMerBundles =
					new gpu::KMerBundle<K> *[_numGPUHasher];

			// init Kmer bundles
			for (uint8_t i = 0; i < _numCPUHasher; i++)
				cpuKMerBundles[i] = new cpu::KMerBundle<K>();
			for (uint8_t i = 0; i < _numGPUHasher; i++)
				gpuKMerBundles[i] = new gpu::KMerBundle<K>();

#ifdef DEB_MESS_SUPERSPLITTER
			sw.hold();	// timing
#endif

			// take next superbundle out of superbundle queue
			_superBundleQueue->swapPop(sb);

			// timing
#ifdef DEB_MESS_SUPERSPLITTER
			sw.proceed();
#endif

			uint curTempRun = 0;

#if false
			uint64 test_kmerCounter = 0;
			uint64 testS_kmerCounter = 0;
			uint64 test_smerCounter = 0;
#endif

			// for each temporary file
			for (uint rdyNmbs(0); rdyNmbs < _tempFilesNumber; ++rdyNmbs) {

				// not clear what is going on here?
				curTempFileId = _tempFilesOrder[rdyNmbs];
				if(_tempFiles[curTempFileId].isEmpty())
					continue;
				if (curTempRun + 1 < _tempFiles[curTempFileId].getNumberOfRuns()) {
					--rdyNmbs;
				}
				// get number of kmers in this file
				uint64_t kmersInFile = _tempFiles[curTempFileId].getKMersNumber();

				/* Update the distributor that controls the ratio of
				 *  kmers distributed the various hash tables. */
				if (threadId == 0)
					_distributor->updateFileInformation(curTempFileId, curTempRun,
					                                    _tempFiles[curTempFileId].getNumberOfRuns(), kmersInFile);
				this->barrier->sync();

				// Some sort of progress bar
				if (threadId == 0)
					putchar('*');

				// if super bundle is not yet empty and belongs the the current file
				if (!sb->isEmpty() && sb->tempFileId == curTempFileId && sb->tempFileRun == curTempRun) {

#ifdef DEB_MESS_SUPERSPLITTER
					// timing stuff
					sw.hold();
#endif

					// while superbundle is not yet empty and next supermer belongs
					// to the current file: read next superbundle, jump over if next binId
					while ((!sb->isEmpty() || _superBundleQueue->swapPop(sb))
					       && sb->tempFileId == curTempFileId && sb->tempFileRun == curTempRun) {

						// timing
#ifdef DEB_MESS_SUPERSPLITTER
						sw.proceed();
#endif


						// while ?
						while (sb->next(b, l)) {

#if false
							if(curTempRun == _tempFiles[curTempFileId].getNumberOfRuns() - 1) test_smerCounter++;
							if(curTempRun == _tempFiles[curTempFileId].getNumberOfRuns() - 1) testS_kmerCounter += l - K + 1;
#endif

							// extract first kmer out of supermer and add to kmer bundle
							if (NORM) {
								// normalize first
								KMer<K>::set(b, kMer, iKMer);
								nKMer = &kMer.getNormalized(iKMer);
								ADD_KMER_TO_BUNDLE((*nKMer), curTempFileId, curTempRun)

							} else {
								// just add to bundle
								kMer.set(b);
								ADD_KMER_TO_BUNDLE(kMer, curTempFileId, curTempRun);
							}

							// extract all other kmers from supermer
							for (uint i = K; i < l; ++i) {
								nextBase = (*(b + (i >> 2))
										>> (6 - ((i & 0x3) << 1))) & 0x3;
								kMer.next(nextBase);

								// add to bundle
								if (NORM) {
									iKMer.nextInv(nextBase);
									nKMer = &kMer.getNormalized(iKMer);
									ADD_KMER_TO_BUNDLE((*nKMer), curTempFileId, curTempRun);
								} else {
									ADD_KMER_TO_BUNDLE(kMer, curTempFileId, curTempRun);
								}
							}
						}

						// clean up?
						sb->clear();

						// timing
#ifdef DEB_MESS_SUPERSPLITTER
						sw.hold();
#endif
					}

					// set current file id to kmer bundles and push them to the queues
					for (uint8_t i(0); i < _numCPUHasher; ++i) {
						if (!cpuKMerBundles[i]->isEmpty()) {
							cpuKMerBundles[i]->setTempFileId(curTempFileId);
							cpuKMerBundles[i]->setTempFileRun(curTempRun);
							cpuKMerQueues[i]->swapPush(cpuKMerBundles[i]);
						}
					}

					// for gpu: set current file id to kmer bundles and push them to the queues
					for (uint8_t i(0); i < _numGPUHasher; ++i) {
						if (!gpuKMerBundles[i]->isEmpty()) {
							gpuKMerBundles[i]->setTempFileId(curTempFileId);
							gpuKMerBundles[i]->setTempFileRun(curTempRun);
							gpuKMerQueues[i]->swapPush(gpuKMerBundles[i]);
						}
					}

					if (!sb->isEmpty()) {
						curTempRun = sb->tempFileRun;
						//std::cout << "next run: " << curTempRun << std::endl;
						//std::cout << "next tfid: " << sb->tempFileId << std::endl;
					}

					// timing
#ifdef DEB_MESS_SUPERSPLITTER
					sw.proceed();
#endif
				}

				//MEMORY_BARRIER
				memoryBarrier();

				this->barrier->sync();
			}

#if false
			_test_kmerCounter += test_kmerCounter;
			_testS_kmerCounter += testS_kmerCounter;
			_test_smerCounter += test_smerCounter;
#endif

			// clean up
			delete sb;

			// free kmer bundles
			for (uint8_t i = 0; i < _numCPUHasher; i++)
				delete cpuKMerBundles[i];
			for (uint8_t i = 0; i < _numGPUHasher; i++)
				delete gpuKMerBundles[i];

			delete[] cpuKMerBundles;
			delete[] gpuKMerBundles;

// timing
#ifdef DEB_MESS_SUPERSPLITTER
			sw.stop();
			printf("superplitter[%2u]: %.3f s\n", threadId, sw.get_s());
#endif
		}

		/**
		 * Wait for all splitter threads to finalize.
		 */
		void joinSplitterThreads() {
			for (uint8_t i = 0; i < _processSplitterThreadsNumber; i++) {
				_processSplitterThreads[i]->join();
				delete _processSplitterThreads[i];
			}
		}

	public:

		/**
		 * Constructor.
		 */
		KmerHasher(const uint32_t &k, const uint32 &kmcBundlesNumber,
		           SyncSwapQueueSPMC<SuperBundle> *const superBundleQueue,
		           const uint8 &processSplitterThreadsNumber,
		           const uint8 &processHasherThreadsNumber,
		           const uint8 &processGPUHasherThreadsNumber, TempFile *tempFiles,
		           const uint_tfn &tempFilesNumber, const uint32 &thresholdMin,
		           const bool &norm, std::string pTempFolder,
		           const uint64 &maxKmcHashtableSize, const uint32 &kMerBundlesNumber,
		           uint_tfn *tempFilesOrder,
		           KmerDistributer *distributor
		) :
				_kmcSyncSwapQueue(kmcBundlesNumber),
				_processSplitterThreadsNumber(processSplitterThreadsNumber),
				_numCPUHasher(processHasherThreadsNumber),
				_numGPUHasher(processGPUHasherThreadsNumber),
				barrier(nullptr), _k(k), _tempFilesNumber(tempFilesNumber),
				_thresholdMin(thresholdMin), _norm(norm), _tempFolder(pTempFolder),
				_superBundleQueue(superBundleQueue), _tempFiles(
				tempFiles), _processThread(NULL), _kMersNumberCPU(0), _kMersNumberGPU(
				0), _uKMersNumberCPU(0), _uKMersNumberGPU(0), _btUKMersNumberCPU(
				0), _btUKMersNumberGPU(0), _maxKmcHashtableSize(
				maxKmcHashtableSize), _syncSplitterCounter(0), _kMerBundlesNumber(
				kMerBundlesNumber), _tempFilesOrder(tempFilesOrder), _distributor(distributor) {

			// create array of threads
			_processSplitterThreads =
					new std::thread *[_processSplitterThreadsNumber];

			barrier = new Barrier(_processSplitterThreadsNumber);

#if false
			_test_kmerCounter = 0;
			_testS_kmerCounter = 0;
			_test_smerCounter = 0;
#endif
		}

		/**
		 * Clean up.
		 */
		~KmerHasher() {
			delete[] _processSplitterThreads;
			delete barrier;

#if false
			printf("kmerHasher kmers: %lu\n", _test_kmerCounter.load());
			printf("kmerHasher S kmers: %lu\n", _testS_kmerCounter.load());
			printf("kmerHasher smers: %lu\n", _test_smerCounter.load());
#endif
		}

		void saveHistogram() {
			FILE *file;
			file = fopen((_tempFolder + "histogram.csv").c_str(), "wb");
			fprintf(file, "counter; number of uk-mers\n");
			for (uint i = 1; i < HISTOGRAM_SIZE; ++i)
				fprintf(file, "  %3u; %9lu\n", i, _histogram[i]);
			fprintf(file, ">=%3u; %9lu\n", HISTOGRAM_SIZE, _histogram[0]);
			fclose(file);
		}

		/** Main working procedure for this class. */
		void process() {

#define C_PROC(x) case x: process_template<x>(); break

			// decide which template specialization to use
			switch (_k) {

					//LOOP512(MAX_KMER_SIZE, C_PROC);
					LOOP128(MAX_KMER_SIZE, C_PROC);
					//C_PROC(28);
					//C_PROC(40);
					//C_PROC(56);
					//C_PROC(65);
				default:
					throw std::runtime_error(
							std::string("Gerbil Error: Unsupported k"));
			}
		}

		void join() {
			_processThread->join();
			delete _processThread;
			IF_DEB(printf("all KmerHashers are rdy...\n"));
		}

		void print() {
			printf("kmers (CPU)     : %12lu\n", _kMersNumberCPU);
			printf("kmers (GPU)     : %12lu\n", _kMersNumberGPU);
			printf("ukmers (CPU)    : %12lu\n", _uKMersNumberCPU);
			printf("ukmers (GPU)    : %12lu\n", _uKMersNumberGPU);
			printf("below th (CPU)  : %12lu\n", _btUKMersNumberCPU);
			printf("below th (GPU)  : %12lu\n", _btUKMersNumberGPU);
		}

		SyncSwapQueueMPSC<KmcBundle> *getKmcSyncSwapQueue() {
			return &_kmcSyncSwapQueue;
		}
	};

}

#endif /* KMERHASHER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 18/45: SequenceSplitter.h
// RELATIVE PATH: gerbil/SequenceSplitter.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef SUPERSPLITTER_H_
#define SUPERSPLITTER_H_

#include "SyncQueue.h"
#include "Bundle.h"

namespace gerbil {

/*
 * splits reads of ReadBundles to s-mers and stores them into several SuperBundleQueues
 */
class SequenceSplitter{
	SyncSwapQueueMPMC<ReadBundle>* _readBundleSyncQueue;   // ReadBundleQueue
	SyncSwapQueueMPSC<SuperBundle>** _superBundleQueues;   // SuperBundleQueues

    byte _splitterThreadCount;         // number of splitter threads
    std::thread** _splitterThreads;    // list of splitter threads

	uint32_t _k;                       // size of k-mer
	byte _m;                           // size of minimizer
	uint_tfn _tempFilesNumber;         // number of temporary files

	uint32* _mVal;                     // minimizer values for the ranking
	uint_tfn* _mToBin;                 // assignment of minimizer to temporary files
	const bool _norm;                  // checked if the normalization is enabled

	SuperBundle*** _leftSuperBundles;  // incomplete SuperBundles

	std::atomic<uint64> _baseNumbers;  // total number of bases

	uint32_t invMMer(const uint32_t &mmer);    // inverts a minimizer
	bool isAllowed(uint32 mmer);               // checks whether a minimizer is allowed (special, tested strategies)
	void detMMerHisto();                       // calculation of a histogram (special, tested strategies)

	void processThread(const uint &id);        // starts a single thread

public:
    SyncSwapQueueMPSC<SuperBundle>** getSuperBundleQueues();    // returns the SuperBundleQueues

    /*
     * constructor
     */
	SequenceSplitter(
			const uint32 &superBundlesNumber,						// size of superBundleQueue
			SyncSwapQueueMPMC<ReadBundle>* readBundleSyncQueue,		// Queue with Bundles of reads
			const uint8 &splitterThreadsNumber,						// Number of SplitterThreads
			const uint32_t &k,										// size of k-mer
			const uint8 &m,											// Size of m-mer (minimizer)
			const uint_tfn &tempFilesNumber,						// Number of Bin-Files
			const bool &norm										// normalized k-mers
	);

    /*
     * starts the entire working process
     */
	void process();

    /*
     * joins all threads
     */
	void join();
    
    /*
     * prints some statistical outputs
     */
    void print();

    /*
     * destructor
     */
    ~SequenceSplitter();
};


}


#endif /* SUPERSPLITTER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 19/45: SuperReader.h
// RELATIVE PATH: gerbil/SuperReader.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef SUPERREADER_H_
#define SUPERREADER_H_

#include "Bundle.h"
#include "SyncQueue.h"
#include "TempFile.h"
#include "KmerDistributer.h"

namespace gerbil {

/*
 * reads SuperBundles from disk
 */
class SuperReader {
	SyncSwapQueueSPMC<SuperBundle> _syncSwapQueue;	// SuperBundleQueue

	TempFile* _tempFiles;							// temporary files
	uint_tfn _tempFilesNumber;						// number of temporary files
	uint_tfn* _tempFilesOrder;						// processing order of temporary files

	std::thread* _processThread;					// process thread

	KmerDistributer* _distributor;
	
	/*
	 * starts the working process of a single thread
	 */
	void processThread();
public:

	uint_tfn* getTempFilesOrder();							// returns the order of temporary files
	SyncSwapQueueSPMC<SuperBundle>* getSuperBundleQueue();	// returns the SuperBundleQueue

	/*
	 * constructor
	 */
	SuperReader(
			const uint32 &superBundlesNumber,
			TempFile* tempFiles,
			const uint_tfn& tempFilesNumber,
			KmerDistributer* distributor
	);

    /*
     * starts the entire working process
     */
	void process();

  	/*
   	 * joins all threads
   	 */
	void join();

	/*
	 * constructor
	 */
	~SuperReader();
};

}


#endif /* SUPERREADER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 20/45: SuperWriter.h
// RELATIVE PATH: gerbil/SuperWriter.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef SUPERWRITER_HPP_
#define SUPERWRITER_HPP_

#include "SyncQueue.h"
#include "TempFile.h"

namespace gerbil {

/*
 * writes SuperBundles to disk
 */
class SuperWriter {
	SyncSwapQueueMPSC<SuperBundle>** _superBundleQueues;

	std::thread** _processThreads;	// number of worker threads

	TempFile* _tempFiles;			// number of temporary files
	uint_tfn _tempFilesNumber;		// number of temporary files

	uint64 _maxBufferSize;			// maximum buffer size

	uint64 _superBundlesNumber;		// number of SuperBundles
	uint64 _tempFilesFilledSize;	// real use of space
	uint64 _sMersNumber;			// number of s-mers
	uint64 _kMersNumber;			// number of k-mers

public:
	TempFile* getTempFiles();	// returns the temporary files

	/*
	 * constructor
	 */
	SuperWriter(std::string pTempFolder,
			SyncSwapQueueMPSC<SuperBundle>** superBundleQueues,
			const uint_tfn &tempFilesNumber, const uint64 &maxBufferSize);

    /*
     * starts the entire working process
     */
	void process();

  	/*
   	 * joins all threads
   	 */
	void join();

	/*
     * prints some statistical outputs
     */
	void print();

	/*
	 * destructor
	 */
	~SuperWriter();
};


////////////////////////////////////////////////////////////////////////
// beginning of the test region
////////////////////////////////////////////////////////////////////////

//#define SWB_HEAP

class SuperBundleStackItem {
public:
	SuperBundle* superBundle;
	SuperBundleStackItem* next;
	SuperBundleStackItem(SuperBundle* sb) :
			superBundle(sb), next(NULL) {
	}
	~SuperBundleStackItem() {
		delete superBundle;
	}
};

class SuperBundleStack {
	SuperBundleStackItem* _top;
	uint64 _size;
public:
#ifdef SWB_HEAP
	SuperBundleStack* parent;
	SuperBundleStack* leftChild;
	SuperBundleStack* rightChild;
#endif
	SuperBundleStack() :
			_top(NULL), _size(0)
#ifdef SWB_HEAP
	,parent(NULL)
	,leftChild(NULL)
	,rightChild(NULL)
#endif
	{
	}

	inline const uint64& size() const {
		return _size;
	}

	inline void push(SuperBundleStackItem* &superBundleStackItem) {
		superBundleStackItem->next = _top;
		_top = superBundleStackItem;
		++_size;
	}

	inline void push(SuperBundle* superBundle) {
		SuperBundleStackItem* superBundleStackItem = new SuperBundleStackItem(
				superBundle);
		push(superBundleStackItem);
	}

	inline bool pop(SuperBundleStackItem* &superBundleStackItem) {
		if (_top) {
			superBundleStackItem = _top;
			_top = _top->next;
			superBundleStackItem->next = NULL;
			--_size;
			return true;
		}
		return false;
	}

	inline void swap(SuperBundleStack* &other) {
		uint64 s(other->_size);
		other->_size = _size;
		_size = s;
		SuperBundleStackItem* sbsi(other->_top);
		other->_top = _top;
		_top = sbsi;
	}
};

class SuperBundleConcatenator {
	SuperBundleStack* superBundleStacks;		// by id of Tempfiles
	SuperBundleStack emptySuperBundleStack;		// stack for empty SuperBundles
	const uint_tfn _tempFilesNumber;			// number of TempFiles
	uint64 _maxEmptySuperBundlesNumber;		// max number of empty SuperBundles
	uint64 _emptySuperBundlesNumber;

#ifdef SWB_HEAP
	SuperBundleStack* _root;

	void setupHeap(SuperBundleStack* parent, const uint64 &pId) {
		uint64 childId = (pId << 1) | 1;
		if(childId < _tempFilesNumber) {
			parent->leftChild = superBundleStacks + childId;
			parent->leftChild->parent = parent;
			setupHeap(parent->leftChild, childId);
		}
		if(++childId < _tempFilesNumber) {
			parent->rightChild = superBundleStacks + childId;
			parent->rightChild->parent = parent;
			setupHeap(parent->rightChild, childId);
		}
	}
#else
	uint64 _lastStackNr;
#endif
public:
	SuperBundleConcatenator(const uint_tfn &tempFilesNumber,
			uint64 maxEmptySuperBundlesNumber) :
			_tempFilesNumber(tempFilesNumber), _maxEmptySuperBundlesNumber(
					maxEmptySuperBundlesNumber), _emptySuperBundlesNumber(0) {
		superBundleStacks = new SuperBundleStack[_tempFilesNumber];

#ifdef SWB_HEAP
		_root = superBundleStacks;
		setupHeap(_root, 0);
#else
		_lastStackNr = 0;
#endif

		uint64 t = std::min(_tempFilesNumber << 1, _maxEmptySuperBundlesNumber >> 4);
		do {
			emptySuperBundleStack.push(new SuperBundle);
			++_emptySuperBundlesNumber;
		} while (_emptySuperBundlesNumber < t);
	}
	~SuperBundleConcatenator() {
		std::printf("||||||||||||||||||||||%7lu / %7lu\n",
				_emptySuperBundlesNumber, _maxEmptySuperBundlesNumber);

		SuperBundleStackItem* sbsi;
		while (emptySuperBundleStack.size()) {
			emptySuperBundleStack.pop(sbsi);
			delete sbsi;
		}

		delete[] superBundleStacks;
	}

	inline bool notFull() {
		if (emptySuperBundleStack.size())
			return true;
		else if (_emptySuperBundlesNumber >= _maxEmptySuperBundlesNumber)
			return false;
		uint64 t = std::min(_emptySuperBundlesNumber + _tempFilesNumber,
				_maxEmptySuperBundlesNumber);
		do {
			emptySuperBundleStack.push(new SuperBundle);
			++_emptySuperBundlesNumber;
		} while (_emptySuperBundlesNumber < t);
		return true;
	}

	// with respect to _root
	inline bool notEmpty() {
#ifdef SWB_HEAP
		return _root->size();
#else
		return _emptySuperBundlesNumber != emptySuperBundleStack.size();
#endif
	}

	// with respect to _root
	inline bool isEmpty() {
		return !notEmpty();
	}

	// Cond.: notFull()
	bool swapPush(SuperBundle* &superBundle) {
		SuperBundleStackItem* sbsi;
		if (!emptySuperBundleStack.pop(sbsi))
			return false;
		uint64 tid = superBundle->tempFileId;

		// swap SuperBundle (full <--> empty)
		SuperBundle* sb = sbsi->superBundle;
		sbsi->superBundle = superBundle;
		superBundle = sb;

		SuperBundleStack* sbs = superBundleStacks + tid;

		// add SuperBundle to Stack
		sbs->push(sbsi);

#ifdef SWB_HEAP
		SuperBundleStack* psbs = sbs->parent;

		// update heap
		while(psbs && sbs->size() > psbs->size()) {
			sbs->swap(psbs);
			sbs = psbs;
			psbs = psbs->parent;
		}
#endif

		return true;
	}

	// Cond.: notEmpty()
	bool swapPop(SuperBundle* &superBundle) {
		if (isEmpty())
			return false;

		SuperBundleStackItem* sbsi;

		// pop item from stack
#ifdef SWB_HEAP
		_root->pop(sbsi);
#else
		SuperBundleStack* sbs;
		while (!(sbs = superBundleStacks + (_lastStackNr++ % _tempFilesNumber))->size())
			;
		sbs->pop(sbsi);
#endif

		// swap SuperBundle (empty <--> full)
		SuperBundle* sb = sbsi->superBundle;
		sbsi->superBundle = superBundle;
		superBundle = sb;

		// push empty superBundle to stack
		emptySuperBundleStack.push(sbsi);

		return true;
	}

#ifdef SWB_HEAP
	// update key for root (after each swapPop series)
	void updateHeap() {
		SuperBundleStack* sbs = _root;
		SuperBundleStack* lcsbs = sbs->leftChild;
		SuperBundleStack* rcsbs = sbs->rightChild;

		// update
		do {
			// left child greater
			if(lcsbs && lcsbs->size() > sbs->size()) {
				sbs->swap(lcsbs);
				sbs = lcsbs;
				rcsbs = lcsbs->rightChild;
				lcsbs = lcsbs->leftChild;
			}
			// right child greater
			else if(rcsbs && rcsbs->size() > sbs->size()) {
				sbs->swap(rcsbs);
				sbs = rcsbs;
				lcsbs = rcsbs->leftChild;
				rcsbs = rcsbs->rightChild;
			}
			else
			break;
		}while(true);
	}
#endif

	void print() {
#ifdef SWB_HEAP
		printf("HEAP:\n");
		_print(_root, 0);
#endif
	}
private:
#ifdef SWB_HEAP
	void _print(SuperBundleStack* node, uint64 depth) {
		if(!node)
		return;
		for(uint64 i = 0; i < depth; ++i)
		printf("\t");
		printf("[%5lu]\n", node->size());
		++depth;
		_print(node->leftChild, depth);
		_print(node->rightChild, depth);

	}
#endif
};

}

#endif /* SUPERWRITER_HPP_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 21/45: SyncQueue.h
// RELATIVE PATH: gerbil/SyncQueue.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef SYNCQUEUE_H_
#define SYNCQUEUE_H_

#include "types.h"
#include <queue>
#include <thread>
#include <mutex>
#include <unistd.h>
#include <condition_variable>
#include <boost/thread/thread.hpp>
#include <atomic>
#include <cstddef>

namespace gerbil {

// base class for special synchronized queues
class SyncSwapQueue {
protected:
	bool _isFinalized;

	std::atomic<size_t>  _tail;
	std::atomic<size_t>  _head;

	const uint64 _size;
	uint64 _mask;

	SyncSwapQueue(const uint64 size):_isFinalized(false), _tail(0), _head(0), _size(size), _mask(size - 1){
		assert(_size > 1);
		// 2^x size only
		//assert((_size & _mask) == 0);
		assert(_tail.is_lock_free());
		assert(_head.is_lock_free());
	};
	~SyncSwapQueue() {
	};

	inline size_t increment(const size_t& idx) const {
	  return (idx + 1) % _size; // & _mask
	}

public:
	inline bool empty() const{
	  return _head.load() == _tail.load();
	}

	//prod only
	inline void finalize() {
		_isFinalized = true;
	}

	inline void reset() {
		assert(_isFinalized);
		_isFinalized = false;
	}

	inline const bool& isFinalized() const {
		return _isFinalized;
	}
};


#define SSQ_SPSC_WAIT sched_yield()
//#define SSQ_SPSC_WAIT usleep(1);
template <typename T>
class SyncSwapQueueSPSC: public SyncSwapQueue{
	T** _data;
	IF_QUEUE_STAT(
		uint64 _wPush;
		uint64 _wPop;
		uint64 _ops;
		StopWatch _swPop;
		StopWatch _swPush;
		uint64 _maxUsedSize;
	)
public:
	SyncSwapQueueSPSC(const uint64 size)
		:SyncSwapQueue(size)
	{
		_data = new T*[_size];
		T** p_end(_data + _size);
		for(T** p(_data); p < p_end; ++p)
			*p = new T;
		IF_QUEUE_STAT(
			_wPush = _wPop = _ops = 0;
			_maxUsedSize = 0;
			_swPop.start();
			_swPop.hold();
			_swPush.start();
			_swPush.hold();
		)
	}

	~SyncSwapQueueSPSC(){
		T** p_end = _data + _size;
		for(T** p(_data); p < p_end; ++p)
			delete *p;
		delete[] _data;
		IF_QUEUE_STAT(
			_swPop.proceed();
			_swPush.proceed();
			_swPop.stop();
			_swPush.stop();
			printf("SPSC:   ");
			printf("max: %5lu/%5lu\t", _maxUsedSize, _size);
			printf("push: %.3f s   pop: %.3f s    | ", _swPush.get_s(), _swPop.get_s());
			printf("wPush=%9lu  wPop=%9lu  ops=%9lu\n", _wPush, _wPop, _ops);
		)
	}

	void swapPush(T* &item) {
		IF_QUEUE_STAT(_swPush.proceed();)
		assert(!_isFinalized);
		const auto current_head = _head.load(std::memory_order_relaxed);
		const size_t next_head = increment(current_head);
		IF_QUEUE_STAT(++_ops;)
		while(next_head == _tail.load(std::memory_order_acquire)){
			IF_QUEUE_STAT(++_wPush;)
			SSQ_SPSC_WAIT;
		}
		std::swap(_data[current_head], item);
		_head.store(next_head, std::memory_order_release);
		IF_QUEUE_STAT(
			uint64 size((_size + _head.load() - _tail.load()) % _size);
			if(_maxUsedSize < size)
				_maxUsedSize = size;
		)
		IF_QUEUE_STAT(_swPush.hold();)
	}


	//tauscht die Elemente aus und rueckt eins weiter
	bool swapPop(T* &item) {
		IF_QUEUE_STAT(_swPop.proceed();)
		const auto current_tail = _tail.load(std::memory_order_relaxed);
		std::atomic<size_t> current_head;
		while(current_tail == (current_head = _head.load(std::memory_order_acquire)) && !_isFinalized) {
			IF_QUEUE_STAT(++_wPop;)
			//SSQ_SPSC_WAIT;
			usleep(FAST_BLOCK_SIZE_B / 1024 * (MIN_FASTBUNDLEBUFFER_SIZE_B / FAST_BLOCK_SIZE_B / 32));
		}
		if(current_tail == current_head) {
			assert(_isFinalized);
			IF_QUEUE_STAT(_swPop.hold();)
			return false;
		}
		std::swap(_data[current_tail], item);

		_tail.store(increment(current_tail), std::memory_order_release);
		IF_QUEUE_STAT(_swPop.hold();)
		return true;
	}
};


template <typename T>
class SyncSwapQueueMPSC{
	typedef enum {sq_empty, sq_fill} TSQState;

	T** _data;
	T** _prod_d_p;
	T** _cons_d_p;

	byte* _state;
	byte* _prod_s_p;
	byte* _cons_s_p;
	uint64 _maxSize;
	uint64 _size;

	std::mutex _mtx;
	std::condition_variable _cv_empty;
	std::condition_variable _cv_full;
	bool _finalize;

	IF_QUEUE_STAT(
		uint64 _wPush;
		uint64 _wPop;
		uint64 _ops;
		StackStopWatch _swPush;
		StopWatch _swPop;
		uint64 _maxUsedSize;
	)
public:
	SyncSwapQueueMPSC(const uint64 maxSize){
		_finalize = false;
		_maxSize = maxSize;
		_size = 0;
		_data = new T*[_maxSize];
		_prod_d_p = _cons_d_p = _data;
		_state = new byte[_maxSize];
		_prod_s_p = _cons_s_p = _state;
		for(uint i = 0; i < _maxSize; i++) {
			_state[i] = sq_empty;
			_data[i] = new T();
		}

		IF_QUEUE_STAT(
			_wPush = _ops = 0;
			_wPop = 0;
			_maxUsedSize = 0;
			_swPop.start();
			_swPop.hold();
			_swPush.start();
			_swPush.hold();
		)
	}

	~SyncSwapQueueMPSC(){
		for(uint i = 0; i < _maxSize; i++)
			delete _data[i];

		delete[] _state;
		delete[] _data;
		IF_QUEUE_STAT(
			_swPop.proceed();
			_swPush.proceed();
			_swPop.stop();
			_swPush.stop();
			printf("MPSC:   ");
			printf("max: %5lu/%5lu\t", _maxUsedSize, _maxSize);
			printf("push: %.3f s   pop: %.3f s    | ", _swPush.get_s(), _swPop.get_s());
			printf("wPush=%9lu  wPop=%9lu  ops=%9lu\n", _wPush, _wPop, _ops);
		)
	}
	void clear() {
		_finalize = false;
		_prod_d_p = _cons_d_p = _data;
		_prod_s_p = _cons_s_p = _state;
		for(uint i = 0; i < _maxSize; i++)
			_state[i] = sq_empty;
	}

	void reset() {
		_finalize = false;
	}

	inline bool empty() {
	  return !_size;
	}

	void finalize() {
		_finalize = true;
		_cv_empty.notify_one();
	}

	void swapPush(T* &item) {
		if(_finalize)
			return;

		std::unique_lock<std::mutex> ulock(_mtx);
		IF_QUEUE_STAT(
			++_ops;
		)
		while(*_prod_s_p == sq_fill){
			IF_QUEUE_STAT(
				++_wPush;
				_swPush.proceed();
			)
			_cv_full.wait(ulock);
			IF_QUEUE_STAT(
				_swPush.hold();
			)
		}

		T* swap = *_prod_d_p;
		*(_prod_d_p++) = item;
		item = swap;

		*(_prod_s_p++) = sq_fill;
		if(_prod_d_p >= _data + _maxSize) {
			_prod_d_p -= _maxSize;
			_prod_s_p -= _maxSize;
		}
		++_size;
		IF_QUEUE_STAT(
			if(_maxUsedSize < _size)
				_maxUsedSize = _size;
		)
		ulock.unlock();
		_cv_empty.notify_one();
	}

	/**
	 * It is completely unclear what the return value of this method is.
	 */
	bool swapPop(T* &item) {
		std::unique_lock<std::mutex> ulock(_mtx);
		while(!_finalize && !_size) {
			IF_QUEUE_STAT(
				++_wPop;
				_swPop.proceed();
			)
			_cv_empty.wait(ulock);
			IF_QUEUE_STAT(
				_swPop.hold();
			)
		}
		if(!_size)
			return false;
		T* swap = *_cons_d_p;
		*(_cons_d_p++) = item;
		item = swap;
		*(_cons_s_p++) = sq_empty;
		if(_cons_d_p >= _data + _maxSize) {
			_cons_d_p -= _maxSize;
			_cons_s_p -= _maxSize;
		}
		--_size;
		ulock.unlock();
		_cv_full.notify_one();

		return true;
	}

	bool swapPop_nl(T* &item) {
		std::unique_lock<std::mutex> ulock(_mtx);
		if(!_size)
			return false;

		T* swap = *_cons_d_p;
		*(_cons_d_p++) = item;
		item = swap;

		*(_cons_s_p++) = sq_empty;
		if(_cons_d_p >= _data + _maxSize) {
			_cons_d_p -= _maxSize;
			_cons_s_p -= _maxSize;
		}
		--_size;
		ulock.unlock();
		_cv_full.notify_one();

		return true;
	}

	inline bool isFinalized() {
		return _finalize;
	}
};

template <typename T>
class SyncSwapQueueSPMC{
	typedef enum {sq_empty, sq_fill} TSQState;

	T** _data;
	T** _prod_d_p;
	T** _cons_d_p;

	byte* _state;
	byte* _prod_s_p;
	byte* _cons_s_p;
	uint64 _maxSize;
	uint64 _size;

	std::mutex _mtx;
	std::condition_variable _cv_empty;
	std::condition_variable _cv_full;

	bool _finalize;

	IF_QUEUE_STAT(
		uint64 _wPush;
		uint64 _wPop;
		uint64  _ops;
		StopWatch _swPush;
		StackStopWatch _swPop;
		uint64 _maxUsedSize;
	)
public:
	SyncSwapQueueSPMC(const uint64 maxSize){
		_finalize = false;
		_maxSize = maxSize;
		_size = 0;
		_data = new T*[_maxSize];
		_prod_d_p = _cons_d_p = _data;
		_state = new byte[_maxSize];
		_prod_s_p = _cons_s_p = _state;
		for(uint i = 0; i < _maxSize; ++i) {
			_state[i] = sq_empty;
			_data[i] = new T();
		}
		IF_QUEUE_STAT(
			_wPop = _ops = 0;
			_wPush = 0;
			_maxUsedSize = 0;
			_swPop.start();
			_swPop.hold();
			_swPush.start();
			_swPush.hold();
		)
	}

	~SyncSwapQueueSPMC(){
		/*for(_cons_d_p = _data, _prod_d_p = _data + _maxSize; _cons_d_p < _prod_d_p; _cons_d_p++)
			if(*_cons_d_p)
				delete *_cons_d_p;*/
		for(uint i = 0; i < _maxSize; ++i)
			delete _data[i];
		delete[] _state;
		delete[] _data;
		IF_QUEUE_STAT(
			_swPop.proceed();
			_swPush.proceed();
			_swPop.stop();
			_swPush.stop();
			printf("SPMC:   ");
			printf("max: %5lu/%5lu\t", _maxUsedSize, _maxSize);
			printf("push: %.3f s   pop: %.3f s    | ", _swPush.get_s(), _swPop.get_s());
			printf("wPush=%9lu  wPop=%9lu  ops=%9lu\n", _wPush, _wPop, _ops);
		)
	}

	inline bool empty() {
	  return !_size;
	}

	void finalize() {
		_finalize = true;
		_cv_empty.notify_all();
	}

	void swapPush(T* &item) {
		if(_finalize)
			return;

		std::unique_lock<std::mutex> ulock(_mtx);
		IF_QUEUE_STAT(
			++_ops;
		)
		while(*_prod_s_p == sq_fill) {
			IF_QUEUE_STAT(
				++_wPush;
				_swPush.proceed();
			)
			_cv_full.wait(ulock);
			IF_QUEUE_STAT(
				_swPush.hold();
			)
		}

		T* swap = *_prod_d_p;
		*(_prod_d_p++) = item;
		item = swap;

		*(_prod_s_p++) = sq_fill;
		if(_prod_d_p >= _data + _maxSize) {
			_prod_d_p -= _maxSize;
			_prod_s_p -= _maxSize;
		}
		++_size;
		IF_QUEUE_STAT(
			if(_maxUsedSize < _size)
				_maxUsedSize = _size;
		)
		ulock.unlock();
		_cv_empty.notify_one();
	}

	bool swapPop(T* &item) {
		std::unique_lock<std::mutex> ulock(_mtx);
		while(!_finalize && !_size) {
			IF_QUEUE_STAT(
				++_wPop;
				_swPop.proceed();
			)
			_cv_empty.wait(ulock);
			IF_QUEUE_STAT(
				_swPop.hold();
			)
		}
		if(!_size)
			return false;

		T* swap = *_cons_d_p;
		*(_cons_d_p++) = item;
		item = swap;

		*(_cons_s_p++) = sq_empty;
		if(_cons_d_p >= _data + _maxSize) {
			_cons_d_p -= _maxSize;
			_cons_s_p -= _maxSize;
		}
		--_size;
		ulock.unlock();
		_cv_full.notify_one();

		return true;
	}

	//Zugriff auf das i. item, NICHT gleichzeitig mit Konsumenten verwenden
	bool top(const uint64 i, T* &item) {
		std::unique_lock<std::mutex> ulock(_mtx);
		while(!_finalize && _size <= i)
			_cv_empty.wait(ulock);
		if(_size <= i)
			return false;
		T** p = _cons_d_p + i;
		if(p >= _data + _maxSize)
			p -= _maxSize;
		item = *p;
		return true;
	}

	inline bool isFinalized() {
		return _finalize;
	}
};

template <typename T>
class SyncSwapQueueMPMC{
	typedef enum {sq_empty, sq_fill} TSQState;

	T** _data;
	T** _prod_d_p;
	T** _cons_d_p;

	byte* _state;
	byte* _prod_s_p;
	byte* _cons_s_p;
	uint64 _maxSize;
	uint64 _size;

	std::mutex _mtx;
	std::condition_variable _cv_empty;
	std::condition_variable _cv_full;

	bool _finalize;

	IF_QUEUE_STAT(
		uint64 _wPush;
		uint64 _wPop;
		uint64  _ops;
		StackStopWatch _swPush;
		StackStopWatch _swPop;
		uint64 _maxUsedSize;
	)
public:
	SyncSwapQueueMPMC(const uint64 maxSize){
		_finalize = false;
		_maxSize = maxSize;
		_size = 0;
		_data = new T*[_maxSize];
		_prod_d_p = _cons_d_p = _data;
		_state = new byte[_maxSize];
		_prod_s_p = _cons_s_p = _state;
		for(uint i = 0; i < _maxSize; ++i) {
			_state[i] = sq_empty;
			_data[i] = new T();
		}
		IF_QUEUE_STAT(
			_wPop = _ops = 0;
			_wPush = 0;
			_maxUsedSize = 0;
			_swPop.start();
			_swPop.hold();
			_swPush.start();
			_swPush.hold();
		)
	}

	~SyncSwapQueueMPMC(){
		/*for(_cons_d_p = _data, _prod_d_p = _data + _maxSize; _cons_d_p < _prod_d_p; _cons_d_p++)
			if(*_cons_d_p)
				delete *_cons_d_p;*/
		for(uint i = 0; i < _maxSize; ++i)
			delete _data[i];
		delete[] _state;
		delete[] _data;
		IF_QUEUE_STAT(
			_swPop.proceed();
			_swPush.proceed();
			_swPop.stop();
			_swPush.stop();
			printf("MPMC:   ");
			printf("max: %5lu/%5lu\t", _maxUsedSize, _maxSize);
			printf("push: %.3f s   pop: %.3f s    | ", _swPush.get_s(), _swPop.get_s());
			printf("wPush=%9lu  wPop=%9lu  ops=%9lu\n", _wPush, _wPop, _ops);
		)
	}

	inline bool empty() {
	  return !_size;
	}

	void finalize() {
		_finalize = true;
		_cv_empty.notify_all();
	}

	void swapPush(T* &item) {
		if(_finalize)
			return;

		std::unique_lock<std::mutex> ulock(_mtx);
		IF_QUEUE_STAT(
			++_ops;
		)
		while(*_prod_s_p == sq_fill) {
			IF_QUEUE_STAT(
				++_wPush;
				_swPush.proceed();
			)
			_cv_full.wait(ulock);
			IF_QUEUE_STAT(
				_swPush.hold();
			)
		}

		T* swap = *_prod_d_p;
		*(_prod_d_p++) = item;
		item = swap;

		*(_prod_s_p++) = sq_fill;
		if(_prod_d_p >= _data + _maxSize) {
			_prod_d_p -= _maxSize;
			_prod_s_p -= _maxSize;
		}
		++_size;
		IF_QUEUE_STAT(
			if(_maxUsedSize < _size)
				_maxUsedSize = _size;
		)
		ulock.unlock();
		_cv_empty.notify_one();
	}

	bool swapPop(T* &item) {
		std::unique_lock<std::mutex> ulock(_mtx);
		while(!_finalize && !_size) {
			IF_QUEUE_STAT(
				++_wPop;
				_swPop.proceed();
			)
			_cv_empty.wait(ulock);
			IF_QUEUE_STAT(
				_swPop.hold();
			)
		}
		if(!_size)
			return false;

		T* swap = *_cons_d_p;
		*(_cons_d_p++) = item;
		item = swap;

		*(_cons_s_p++) = sq_empty;
		if(_cons_d_p >= _data + _maxSize) {
			_cons_d_p -= _maxSize;
			_cons_s_p -= _maxSize;
		}
		--_size;
		ulock.unlock();
		_cv_full.notify_one();

		return true;
	}

	//Zugriff auf das i. item, NICHT gleichzeitig mit Konsumenten verwenden
	bool top(const uint64 i, T* &item) {
		std::unique_lock<std::mutex> ulock(_mtx);
		while(!_finalize && _size <= i)
			_cv_empty.wait(ulock);
		if(_size <= i)
			return false;
		T** p = _cons_d_p + i;
		if(p >= _data + _maxSize)
			p -= _maxSize;
		item = *p;
		return true;
	}

	inline bool isFinalized() {
		return _finalize;
	}

	inline const uint64& getMaxSize() {
		return _maxSize;
	}
};

}

#endif /* SYNCQUEUE_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 22/45: TempFile.h
// RELATIVE PATH: gerbil/TempFile.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef BINFILE_H_
#define BINFILE_H_

#include "Bundle.h"

namespace gerbil {

	class TempFile {
		static uint_tfn __nextId;       // guaranteed unique ids

		uint_tfn _id;                   // id of bin file

		std::string _filename;          // filename
		FILE *_file;                    // file
		uint64 _size;                   // total size of file
		uint64 _filled;                 // in fact required size of file

		uint64 _smers;                  // number of s-mers
		uint64 _kmers;                  // number of k-mers
		uint64 _ukmers;                 // number of u-mers

		uint64 _numberOfRuns;           // number of runs

	public:

		TempFile();

		void loadStats(std::string path, FILE *file);

		~TempFile();

		bool openW(const std::string filename);

		bool openR();

		bool write(SuperBundle *superBundle);

		bool write(char *data, const uint64 &size, const uint64 &smers, const uint64 &kmers, const uint64 &filled);

		bool read(SuperBundle *superBundle);

		uint64 approximateUniqueKmers(const double ratio) const;

		const uint64 &getKMersNumber() const;

		const uint64 &getSMersNumber() const;

		const uint64 &getUKMersNumber() const;

		const uint64 &getSize() const;

		inline const void calcNumberOfRuns(const double ratio, const uint64 maxUkmers);
		inline const void initNumberOfRuns() { _numberOfRuns = 1; }

		const uint64 &getNumberOfRuns() const;

		void incUKMersNumber(const uint64 &v);

		bool isEmpty();

		bool remove();

		void reset();

		void close();

		void fprintStat(FILE *file) const;
	};

	inline uint64 TempFile::approximateUniqueKmers(const double ratio) const {
		return _kmers * ratio;
	}

	inline const uint64 &TempFile::getKMersNumber() const {
		return _kmers;
	}

	inline const uint64 &TempFile::getSMersNumber() const {
		return _smers;
	}

	inline const uint64 &TempFile::getUKMersNumber() const {
		return _ukmers;
	}

	inline const uint64 &TempFile::getSize() const {
		return _size;
	}

	inline const uint64 &TempFile::getNumberOfRuns() const {
		return _numberOfRuns;
	}

	inline const void TempFile::calcNumberOfRuns(const double ratio, const uint64 maxUkmers) {
		uint64 x = approximateUniqueKmers(ratio);
		//_numberOfRuns = 1;
		_numberOfRuns = (x / (maxUkmers + 1)) + 1;
		//printf("calcNumberOfRuns: ratio=%f  maxUkMers= %lu  approximateUniqueKmers=%lu  _numberOfRuns=%lu\n", ratio, maxUkmers, x, _numberOfRuns);
	}

	inline void TempFile::incUKMersNumber(const uint64 &v) {
		__sync_add_and_fetch(&_ukmers, v);
	}

}

#endif /* BINFILE_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 23/45: TempFileStatistic.h
// RELATIVE PATH: gerbil/TempFileStatistic.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef TEMPFILESTATISTIC_H_
#define TEMPFILESTATISTIC_H_

#include <cmath>
#include "TempFile.h"

namespace gerbil {

class TempFileStatistic {
	const TempFile* const _tempFiles;
	const uint_tfn _tempFilesNumber;
	uint64 _minKMersNumber, _maxKMersNumber, _avgKMersNumber, _varKMersNumber, _sdKMersNumber, _sumKMersNumber;
	uint64 _maxSize,  _avgSize, _varSize, _sdSize, _sumSize;

	// tempFilesNumber > 2
	void calcStatistic() {
		_minKMersNumber = _maxKMersNumber = _avgKMersNumber = _sumKMersNumber = _tempFiles[0].getKMersNumber();
		_maxSize = _avgSize = _sumSize = _tempFiles[0].getSize();

		uint64 curKMersNumber, curSize;
		const TempFile* const tempFile_p_end = _tempFiles + _tempFilesNumber;
		for(const TempFile* tempFile_p(_tempFiles + 1); tempFile_p < tempFile_p_end; ++tempFile_p){
			curKMersNumber = tempFile_p->getKMersNumber();
			_sumKMersNumber += curKMersNumber;
			if(curKMersNumber > _maxKMersNumber)
				_maxKMersNumber = curKMersNumber;
			else if(curKMersNumber < _minKMersNumber)
				_minKMersNumber = curKMersNumber;

			curSize = tempFile_p->getSize();
			_sumSize += curSize;
			if(curSize > _maxSize)
				_maxSize = curSize;
		}
		_avgKMersNumber = _sumKMersNumber / _tempFilesNumber;
		_avgSize = _sumSize / _tempFilesNumber;

		_varKMersNumber = 0;
		_varSize = 0;
		int64 tfn_s1 = _tempFilesNumber - 1;
		int64 diffKMersNumber, diffSize;
		for(const TempFile* tempFile_p(_tempFiles); tempFile_p < tempFile_p_end; ++tempFile_p){
			diffKMersNumber = tempFile_p->getKMersNumber();
			diffKMersNumber -= _avgKMersNumber;
			_varKMersNumber += diffKMersNumber / tfn_s1 * diffKMersNumber;

			diffSize = tempFile_p->getSize();
			diffSize -= _avgSize;
			_varSize += diffSize / tfn_s1 * _varSize;
		}

		_sdKMersNumber = sqrt(_varKMersNumber);
		_sdSize = sqrt(_varSize);
	}
public:
	TempFileStatistic(TempFile* pTempFiles, uint_tfn pTempFilesNumber)
	: _tempFiles(pTempFiles), _tempFilesNumber(pTempFilesNumber){
		calcStatistic();
	}

	inline const uint64& getMinKMersNumber() const {
		return _minKMersNumber;
	}

	inline const uint64& getMaxKMersNumber() const {
		return _maxKMersNumber;
	}

	inline const uint64& getAvgKMersNumber() const {
		return _avgKMersNumber;
	}

	inline const uint64& getVarKMersNumber() const {
		return _varKMersNumber;
	}

	inline const uint64& getSdKMersNumber() const {
		return _sdKMersNumber;
	}

	inline const uint64& getSumKMersNumber() const {
		return _sumKMersNumber;
	}

	inline uint64 getAvg1SdKMersNumber() const {
		return _avgKMersNumber + _sdKMersNumber;
	}

	inline uint64 getAvg2SdKMersNumber() const {
		return _avgKMersNumber + 2 * _sdKMersNumber;
	}

	inline uint64 getAvg3SdKMersNumber() const {
		return _avgKMersNumber + 3 * _sdKMersNumber;
	}

	inline const uint64& getSumSize() const {
		return _sumSize;
	}

	inline uint64 getAvg2SdSize() const {
		return _avgSize + 2 * _sdSize;
	}
};

}

#endif /* TEMPFILESTATISTIC_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 24/45: ThreadBarrier.h
// RELATIVE PATH: gerbil/ThreadBarrier.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef THREADBARRIER_H_
#define THREADBARRIER_H_

#include <mutex>
#include <condition_variable>

namespace gerbil {

/**
 * @brief Represents a CPU thread barrier
 * @note The barrier automatically resets after all threads are synced
 */
class Barrier {
private:
	std::mutex m_mutex;
	std::condition_variable m_cv;

	size_t m_count;
	const size_t m_initial;

	enum State
		: unsigned char {
			Up, Down
	};
	State m_state;

public:
	explicit Barrier(std::size_t count) :
			m_count { count }, m_initial { count }, m_state { State::Down } {
	}

	/// Blocks until all N threads reach here
	void sync() {
		std::unique_lock < std::mutex > lock { m_mutex };

		if (m_state == State::Down) {
			// Counting down the number of syncing threads
			if (--m_count == 0) {
				m_state = State::Up;
				m_cv.notify_all();
			} else {
				m_cv.wait(lock, [this] {return m_state == State::Up;});
			}
		}

		else // (m_state == State::Up)
		{
			// Counting back up for Auto reset
			if (++m_count == m_initial) {
				m_state = State::Down;
				m_cv.notify_all();
			} else {
				m_cv.wait(lock, [this] {return m_state == State::Down;});
			}
		}
	}
};

}

#endif /* THREADBARRIER_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 25/45: config.h
// RELATIVE PATH: gerbil/config.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef CONFIG_H_
#define CONFIG_H_

#include <assert.h>
#include <climits>

namespace gerbil {


#define VERSION_MAJOR 1
#define VERSION_MINOR 12

//#define DEB
//#define DEV
#define REL

#define HYBRID_COUNTER false

#ifdef GPU
#define IF_GPU(x) x
#else
#define IF_GPU(x)
#endif


#ifdef REL
#undef DEB
#undef DEV
#define IF_REL(x) x
#endif

#ifdef DEV
#undef DEB
#define IF_DEV(x) x
#define IF_DEB_DEV(x) x
#endif

#ifdef DEB
#define IF_DEB(x) x
#define IF_DEB_DEV(x) x
#endif

#ifndef REL
#define IF_REL(x)
#endif

#ifndef DEV
#define IF_DEV(x)
#endif

#ifndef DEB
#define IF_DEB(x)
#endif

#if !(defined(DEB) || defined(DEV))
#define IF_DEB_DEV(x)
#endif


#define FILL 0.4
#define FILL_MAX 0.8
#define FILL_GPU 0.5
#define START_RATIO FILL

#define HISTOGRAM_SIZE 512


/*
 * default parameters
 */
#define DEF_MINIMIZER_SIZE 7
#define MIN_MINIMIZER_SIZE 5
#define MAX_MINIMIZER_SIZE 9

#define DEF_KMER_RANGE 128
#define DEF_KMER_SIZE 28
#define MIN_KMER_SIZE 8
#define MAX_KMER_SIZE DEF_KMER_RANGE+MIN_KMER_SIZE-1

#define DEF_MEMORY_SIZE ((uint64_t)  4 * 1024)
#define MIN_MEMORY_SIZE ((uint64_t)       512)
#define MAX_MEMORY_SIZE ((uint64_t) 1024 * 1024 * 1024)

#define DEF_TEMPFILES_NUMBER 512
#define MIN_TEMPFILES_NUMBER 2
#define MAX_TEMPFILES_NUMBER 4 * 1024

#define DEF_THREADS_NUMBER 8
#define MIN_THREADS_NUMBER 4
#define MAX_THREADS_NUMBER 128

#define DEF_THRESHOLD_MIN 3
#define MIN_THRESHOLD_MIN 1
#define MAX_THRESHOLD_MIN (1 << 30)

#define DEF_NORM true
#define DEF_VERBOSE IF_DEB_DEV(true)IF_REL(false)


#define FAILUREBUFFER_KMER_BUNDLES_NUMBER_PER_THREAD 1

#define SB_WRITER_THREADS_NUMBER 1


#define GB_TO_B(x) ((uint64_t)x << 30)
#define MB_TO_B(x) ((uint64_t)x << 20)
#define KB_TO_B(x) ((uint64_t)x << 10)

#define B_TO_GB(x) ((uint64_t)x >> 30)
#define B_TO_MB(x) ((uint64_t)x >> 20)
#define B_TO_KB(x) ((uint64_t)x >> 10)

// sizes of bundles
#define FAST_BLOCK_SIZE_B                KB_TO_B( 64)
#define FAST_BUNDLE_DATA_SIZE_B        KB_TO_B(512)
#define READ_BUNDLE_SIZE_B                KB_TO_B(128)
#define SUPER_BUNDLE_DATA_SIZE_B        KB_TO_B( 32)
#define KMER_BUNDLE_DATA_SIZE_B            KB_TO_B(128)
#define KMC_BUNDLE_DATA_SIZE_B            KB_TO_B(256)
#define GPU_KMER_BUNDLE_DATA_SIZE        KB_TO_B(256)

// step1: size of memory
#define RUN1_MEMORY_GENERAL_B            MB_TO_B( 32)
#define MIN_FASTBUNDLEBUFFER_SIZE_B        MB_TO_B( 64)
#define MIN_READBUNDLEBUFFER_SIZE_B        MB_TO_B( 64)
#define MIN_SUPERBUNDLEBUFFER_SIZE_B    MB_TO_B( 64)
#define MIN_SUPERWRITERBUFFER_SIZE_B    MB_TO_B( 64)
#define MAX_FASTBUNDLEBUFFER_SIZE_B        MB_TO_B(128)
#define MAX_READBUNDLEBUFFER_SIZE_B        MB_TO_B(256)
#define MAX_SUPERBUNDLEBUFFER_SIZE_B    MB_TO_B(256)

// step2: size of memory
#define RUN2_MEMORY_GENERAL_B            MB_TO_B( 48)
#define MIN_SUPERBUNDLEBUFFER2_SIZE_B    MB_TO_B( 32)
#define MIN_KMERBUNDLEBUFFER_SIZE_B    MB_TO_B( 32)
#define MIN_KMCHASHTABLE_SIZE_B        MB_TO_B( 32)
#define MIN_KMCBUNDLEBUFFER_SIZE_B        MB_TO_B( 32)
#define GPU_COPY_BUFFER_SIZE            MB_TO_B( 16)

#define MEM_KEY_HT    0.8

#define NULL_BUCKET_VALUE UINT_MAX


#define LOOP2(N, X) X(N - 1); X(N)
#define LOOP4(N, X) LOOP2(N-2, X); LOOP2(N, X)
#define LOOP8(N, X) LOOP4(N-4, X); LOOP4(N, X)
#define LOOP16(N, X) LOOP8(N-8, X); LOOP8(N, X)
#define LOOP32(N, X) LOOP16(N-16, X); LOOP16(N, X)
#define LOOP64(N, X) LOOP32(N-32, X); LOOP32(N, X)
#define LOOP128(N, X) LOOP64(N-64, X); LOOP64(N, X)
#define LOOP256(N, X) LOOP128(N-128, X); LOOP128(N, X)
#define LOOP512(N, X) LOOP256(N-256, X); LOOP256(N, X)

}

#endif /* CONFIG_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 26/45: debug.h
// RELATIVE PATH: gerbil/debug.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef DEBUG_H_
#define DEBUG_H_

#include <iostream>
#include <queue>
#include "config.h"

namespace gerbil {

//#define DEB_CHECK
//#define DEB_MESS

//#define QUEUE_STAT

#ifdef QUEUE_STAT
#define IF_QUEUE_STAT(x) x
#else
#define IF_QUEUE_STAT(x)
#endif

//CLOCK_PROCESS_CPUTIME_ID
//CLOCK_REALTIME
//CLOCK_THREAD_CPUTIME_ID
class StopWatch {
	struct timespec _start;
	struct timespec _end;
	clockid_t _mode;

	__syscall_slong_t _nsec;
	__time_t _sec;
public:
	StopWatch(const clockid_t mode) :
			_mode(mode), _nsec(0), _sec(0) {
	}
	StopWatch() :
			_mode(CLOCK_REALTIME), _nsec(0), _sec(0) {
	}
	void setMode(const clockid_t mode) {
		_mode = mode;
	}

	void start() {
		clock_gettime(_mode, &_start);
		_nsec = 0;
		_sec = 0;
	}
	void stop() {
		clock_gettime(_mode, &_end);
		_nsec += _end.tv_nsec - _start.tv_nsec;
		_sec += _end.tv_sec - _start.tv_sec;
	}
	void hold() {
		clock_gettime(_mode, &_end);
		_nsec += _end.tv_nsec - _start.tv_nsec;
		_sec += _end.tv_sec - _start.tv_sec;
	}
	void proceed() {
		clock_gettime(_mode, &_start);
	}
	double get_s() {
		return _sec + ((double) _nsec / 1000000000);
	}
	double get_ms() {
		return get_s() * 1000;
	}
	double get_us() {
		return get_ms() * 1000;
	}
};

class StackStopWatch {
	std::queue<struct timespec> _starts;
	struct timespec _start;
	struct timespec _end;
	clockid_t _mode;

	bool _inProgress;

	__syscall_slong_t _nsec;
	__time_t _sec;

public:
	StackStopWatch(const clockid_t mode) :
			_mode(mode), _nsec(0), _sec(0), _inProgress(false) {
	}
	StackStopWatch() :
			_mode(CLOCK_REALTIME), _nsec(0), _sec(0), _inProgress(false) {
	}

	void start() {
		clock_gettime(_mode, &_start);
		_starts.push(_start);
		_nsec = 0;
		_sec = 0;
	}
	void stop() {
		clock_gettime(_mode, &_end);
		_start = _starts.front();
		_starts.pop();
		_nsec += _end.tv_nsec - _start.tv_nsec;
		_sec += _end.tv_sec - _start.tv_sec;
	}
	void hold() {
		clock_gettime(_mode, &_end);
		_start = _starts.front();
		_starts.pop();
		_nsec += _end.tv_nsec - _start.tv_nsec;
		_sec += _end.tv_sec - _start.tv_sec;
	}
	void proceed() {
		clock_gettime(_mode, &_start);
		_starts.push(_start);
	}
	double get_s() {
		return _sec + ((double) _nsec / 1000000000);
	}
	double get_ms() {
		return get_s() * 1000;
	}
	double get_us() {
		return get_ms() * 1000;
	}
};

#ifdef DEB
#define DEB_LOG
#define DEB_CHECK

#define DEB_ONLY(x) x
#else
#define DEB_ONLY(x)
#endif

#ifdef DEB_LOG
#define DEB_SS_LOG
#define DEB_KH_LOG
#endif

#ifdef DEB_CHECK
#define CHECK(cond, message) if(!(cond)) printf("CHECK: %s\n\t\t%s (line %d)\n", message, __FILE__, __LINE__);
#else
#define CHECK(cond, message)
#endif

#ifdef DEB_SS_LOG
#define DEB_SS_LOG_RB
#define DEB_SS_LOG_VAL
#define DEB_SS_LOG_SPLIT
#define DEB_SS_LOG_SMER
#endif

#ifdef DEB_MESS
#define DEB_MESS_FASTREADER
#define DEB_MESS_FASTPARSER
#define DEB_MESS_SEQUENCESPLITTER
#define DEB_MESS_SUPERWRITER
#define DEB_MESS_SUPERREADER
#define DEB_MESS_SUPERSPLITTER
#define DEB_MESS_HASHER
#define DEB_MESS_KMCWRITER
#endif

#ifdef DEB_MESS_FASTPARSER
#define IF_MESS_FASTPARSER(x) x
#else
#define IF_MESS_FASTPARSER(x)
#endif

#ifdef DEB_MESS_FASTREADER
#define IF_MESS_FASTREADER(x) x
#else
#define IF_MESS_FASTREADER(x)
#endif

#ifdef DEB_MESS_SEQUENCESPLITTER
#define IF_MESS_SEQUENCESPLITTER(x) x
#else
#define IF_MESS_SEQUENCESPLITTER(x)
#endif

#ifdef DEB_MESS_SUPERWRITER
#define IF_MESS_SUPERWRITER(x) x
#else
#define IF_MESS_SUPERWRITER(x)
#endif

#ifdef DEB_MESS_SUPERREADER
#define IF_MESS_SUPERREADER(x) x
#else
#define IF_MESS_SUPERREADER(x)
#endif

#ifdef DEB_MESS_SUPERSPLITTER
#define IF_MESS_SUPERSPLITTER(x) x
#else
#define IF_MESS_SUPERSPLITTER(x)
#endif

#ifdef DEB_MESS_HASHER
#define IF_MESS_HASHER(x) x
#else
#define IF_MESS_HASHER(x)
#endif

#ifdef DEB_MESS_KMCWRITER
#define IF_MESS_KMCWRITER(x) x
#else
#define IF_MESS_KMCWRITER(x)
#endif

void printChars(char* const a, const uint32_t &l);

void printCharsN(char* const a, const uint32_t &l);

void printByteCodedSeq(const unsigned char* a, const unsigned int &l);

void printByteCodedSeqN(unsigned char* a, const unsigned int &l);

void printByteCodedSeqNT(unsigned char* a, const unsigned int &l,
		const unsigned int &t);

char* getByteCodedSeq(const unsigned char* a, const unsigned int &l);

char* getInt32CodedSeq(const unsigned int &a, const unsigned int &l);
void printInt32CodedSeq(const unsigned int &a, const unsigned int &l);

#define DEB_startThreadClock() struct timespec start_thread, end_thread;\
clock_gettime(CLOCK_THREAD_CPUTIME_ID, &start_thread) ;

#define DEB_stopThreadClock(s) clock_gettime(CLOCK_THREAD_CPUTIME_ID, &end_thread) ; \
double dtime_thread = (end_thread.tv_sec - start_thread.tv_sec) + ((double)(end_thread.tv_nsec - start_thread.tv_nsec) / 1000000000); \
printf("Time_%s: %16.6fs\n", s, dtime_thread);

#define DEB_stopThreadIDClock(s, id) clock_gettime(CLOCK_THREAD_CPUTIME_ID, &end_thread) ; \
double dtime_thread = (end_thread.tv_sec - start_thread.tv_sec) + ((double)(end_thread.tv_nsec - start_thread.tv_nsec) / 1000000000); \
printf("Time_%s[%2d]: %16.6fs\n", s, id, dtime_thread);

}

#endif /* DEBUG_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 27/45: global.h
// RELATIVE PATH: gerbil/global.h
////////////////////////////////////////////////////////////////////////////////

//
// Created by rechner on 7/18/17.
//

#ifndef GERBIL_GLOBAL_H
#define GERBIL_GLOBAL_H

namespace gerbil {

	extern bool verbose;               // show info/progress

}

#endif //GERBIL_GLOBAL_H



////////////////////////////////////////////////////////////////////////////////
// FILE 28/45: types.h
// RELATIVE PATH: gerbil/types.h
////////////////////////////////////////////////////////////////////////////////

/*********************************************************************************
Copyright (c) 2016 Marius Erbert, Steffen Rechner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*********************************************************************************/

#ifndef TYPES_H_
#define TYPES_H_

#include <iostream>
#include <cstdio>
#include "debug.h"
#include "config.h"

namespace gerbil {

typedef int int32;
typedef long int64;
typedef short int16;
typedef char int8;

typedef unsigned char uchar;
typedef uchar byte;				// Alias for uchar
typedef uchar uint8;			// Alias for uchar
typedef unsigned short ushort;
typedef ushort uint16;			// Alias for ushort
typedef unsigned int uint;
typedef uint uint32;			// Alias for uint
typedef unsigned long ulong;
typedef ulong uint64;			// Alias for ulong

typedef uint_fast16_t uint_tfn;	// uint for tempFilesNumber
typedef uint32 uint_cv;			// uint for counterValue
typedef uint_fast8_t uint_tid;	// uint for threadIds

#define TEMPFILEID_NONE static_cast<uint_fast16_t>(0xffff)

typedef enum {
	st_genome, st_reads
} TSeqType;

typedef enum {
	ft_unknown, ft_fasta, ft_fastq, ft_multiline
} TFileType;

typedef enum {
	fc_none, fc_gzip, fc_bz2, fc_DECOMPRESSOR
} TFileCompr;

typedef enum {
	ht_free, ht_locked, ht_occupied
} THashtableLockState;

typedef enum {
	of_none, of_gerbil, of_fasta
} TOutputFormat;

#define C_0  453569
#define C_1  5696063
#define C_2  3947602847
#define C_3  342971
#define C_4  6127577

//#define MEMORY_BARRIER asm volatile("" ::: "memory");
inline void memoryBarrier() {
	asm volatile("" ::: "memory");
}

#define CAS(addr, old, val) __sync_val_compare_and_swap(addr, old, val)

#if __BYTE_ORDER == __LITTLE_ENDIAN
//supported
#elif __BYTE_ORDER == __BIG_ENDIAN
#error unsupported byte order
#else
#error unknown byte order
#endif

}

#endif /* TYPES_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 29/45: AddKernel.cu
// RELATIVE PATH: cuda_ds/AddKernel.cu
////////////////////////////////////////////////////////////////////////////////

#include "../../include/cuda_ds/CountingHashTable/_CountingHashTable.h"

#include <iostream>
#include <stdexcept>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>

namespace cuda_ds {
namespace internal {

//#define DEBUG

// constants
const uint32_t MAXTRIALS = 30;
const uint32_t STATUS_LOCKED = 1;
const uint32_t STATUS_FREE = 2;
const uint32_t STATUS_OCCUPIED = 3;

/**
 * This Kernel inserts a block of keys into the hash table.
 * For each keys, it computes a hash position and locates entries
 * with same key within a range of 128 byte after the hash position
 * in parallel.
 *
 * If no match is found, the kernel tries to create a new entry.
 * Therefore, it linear probes the scanned range of 128 byte to find
 * an empty position. If no position has been found, a new hash position
 * will be determined. After MAXTRIALS unsuccessful trials, it inserts
 * the keys into the "noSuccessArea" and continues with the next keys.
 */
template<uint32_t intsPerKey,		// number of ints per key
		uint32_t blocksize,			// number of threads in block
		uint32_t keysPerBlock		// number of keys from bundle processed by this block
>
__global__ void addKernel(
		volatile KeyValuePair<intsPerKey>* table,	// pointer to hash table
		const uint64_t numEntries,			// number of entries in hash table
		const Key<intsPerKey>* keyBundle,	// pointer to keys which are to be inserted
		const uint64_t numKeys,				// number of keys in key bundle
		Key<intsPerKey>* noSuccessArea,		// pointer to area where keys are copied to when they
											// cannot be inserted after MAXTRIALS trials
		uint64_t* numNoSuccessPtr,			// number of unsuccessfully inserted keys
		const uint64_t maxNumNoSuccess		// maximal number of keys in noSuccessArea
		) {

	/**************************************************************************
	 * Declare Variables
	 *************************************************************************/

	// sizes of structures, etc.
	const uint32_t intsPerEntry = intsPerKey + 1;
	const uint32_t entriesPerBlock = blocksize / intsPerEntry;
	const uint32_t counterPosition = intsPerKey;

	// integer-wise interpretation of hash table and kmerBundle
	volatile uint32_t* tableInts = (volatile uint32_t*) table;
	const uint32_t* keyBundleInts = (const uint32_t*) keyBundle;

	// Thread-Indices, etc.
	const uint32_t blockID = blockIdx.x;
	const uint32_t threadID = threadIdx.x;
	const uint32_t subBlockID = threadID % intsPerEntry;
	const uint32_t subBlock = threadID / intsPerEntry;

	// shared variables and pointers to it
	__shared__ uint32_t sharedData[2 + 2 * entriesPerBlock
			+ intsPerKey * keysPerBlock];
	volatile uint32_t* success = &sharedData[0];
	uint32_t* matchOffset = &sharedData[1];
	uint32_t* matchStatus = &sharedData[2];
	uint32_t* lockStatus = &sharedData[2 + entriesPerBlock];
	uint32_t* keyInts = &sharedData[2 + 2 * entriesPerBlock];

	// Local Variables
	uint32_t x;
	uint32_t basePosition;
	uint32_t numEntriesLoaded, probingOffset, numTrials, i;
	uint32_t currentKey;
	volatile uint32_t* addr;
	Key<intsPerKey>* key;

	/**********************************************************************
	 * Load kmers into shared memory
	 *********************************************************************/
	i = threadID;
	while (i < intsPerKey * keysPerBlock && blockID * keysPerBlock * intsPerKey + i < numKeys * intsPerKey) {
		keyInts[i] = keyBundleInts[intsPerKey * blockID * keysPerBlock + i];
#ifdef DEBUG
		printf("blockID=%i threadID=%i loading kmer %i, i=%i, bundlesize=%i\n",
				blockID, threadID, keyInts[i], i, numKeys);
#endif
		i += blocksize;
	}

	/************************************************************************
	 * Try to add keys into hash table
	 ***********************************************************************/

	// for each key in this bundle
	for (currentKey = 0;
			currentKey < keysPerBlock
					&& blockID * keysPerBlock + currentKey < numKeys;
			currentKey++) {

		// Kmer-View on the data in shared memory
		key = (Key<intsPerKey>*) &keyInts[currentKey * intsPerKey];

		if (threadID == 0)
			*success = false;

		/**************************************************************************
		 * Try to add currentKey to hash table
		 *************************************************************************/
		for(numTrials = 0; numTrials < MAXTRIALS && !(*success); numTrials++) {

			// determine probing position
			basePosition = key->hash(numTrials) % numEntries;

#ifdef DEBUG
			printf(
					"blockID=%i, threadID=%i, currentKeyCounter=%i, key[0]=%i, basePosition=%u\n",
					blockID, threadID, currentKey, *((int*) key), basePosition);
#endif

			// number of entries probed in this trial
			numEntriesLoaded = min(entriesPerBlock, (uint32_t) (numEntries - basePosition));

			// thread-own probing address
			addr = &tableInts[basePosition * intsPerEntry + threadID];

			// init flags
			if (threadID < entriesPerBlock) {
				matchStatus[threadID] = true;
			}

			if (threadID == 0)
				*matchOffset = (uint32_t) -1;

#ifdef DEBUG
			printf(
					"blockID=%i, threadID=%i, currentKeyCounter=%i, success=%i, numTrials=%i, basePosition=%i, numEntriesLoaded=%i\n",
					blockID, threadID, currentKey, *success, numTrials,
					basePosition, numEntriesLoaded);
#endif

			// almost all threads participate
			if (threadID < intsPerEntry * numEntriesLoaded) {

				// Coalesced reading of a stripe of memory from hash table:
				// Each Thread reads one integer starting at basePosition
				x = *addr;

#ifdef DEBUG
				printf(
						"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i: x=%i, subwarpFlags=%i, trial=%i, currentKey=%i\n",
						blockID, threadID, subBlock, subBlockID, x,
						matchStatus[subBlock], numTrials, currentKey);
#endif

				/**************************************************************
				 * See if any position matches currentKey
				 *************************************************************/

				// parallel int-wise comparision with shared kmer
				if (subBlockID < counterPosition) {
					if (x != keyInts[currentKey * intsPerKey + subBlockID])
						matchStatus[subBlock] = false;
				}
				// the last thread of each subwarp checks the counter
				else {

					// determine lock status
					if (x == 0)
						lockStatus[subBlock] = STATUS_FREE;
					else if (x == 0xffffffff)
						lockStatus[subBlock] = STATUS_LOCKED;
					else
						lockStatus[subBlock] = STATUS_OCCUPIED;
				}

				// if match has been found
				if (subBlockID
						== 0 && matchStatus[subBlock] && lockStatus[subBlock] == STATUS_OCCUPIED) {
					*matchOffset = subBlock;
				}


#ifdef DEBUG
				printf(
						"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i: matchOffset=%i\n",
						blockID, threadID, subBlock, subBlockID, *matchOffset);
#endif

				/**************************************************************
				 * If matching kmer has been found: increase counter
				 *************************************************************/

				// found existing entry in hash table
				if (*matchOffset != (uint32_t) -1) {

					// increase counter
					if (subBlock == *matchOffset
							&& subBlockID == counterPosition) {

						atomicAdd((uint32_t*) addr, 1);
						//*addr = *addr + 1;
#ifdef DEBUG
						printf(
								"blockID = %i: found match at offset = %i (addr=%p)\n",
								blockID, *matchOffset, addr);
#endif

						*success = true;
					}
				}
#ifdef DEBUG
				else {
					if (threadID == 0)
					printf("blockID = %i: no match found\n", blockID);
				}
#endif

				/**************************************************************
				 * If no matching position has been found:
				 * Try to add entry to hash table by linear probing of the
				 * scanned part.
				 **************************************************************/
				for(probingOffset = 0; probingOffset < numEntriesLoaded && !(*success); probingOffset++) {

#ifdef DEBUG
					if (threadID == 0) {
						printf("blockID=%i: probing position %i\n", blockID,
								basePosition + probingOffset);
					}
#endif

					//__threadfence();

					// wait until entry becomes unlocked
					while (lockStatus[probingOffset] == STATUS_LOCKED) {
						
						// re-load table entries from global memory
						x = *addr;

						// init flags
						if (subBlockID == counterPosition)
							matchStatus[subBlock] = true;

#ifdef DEBUG
						printf(
								"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i: re-loading table address: %p, x=%i, subwarpFlags=%i, trial=%i, currentKey=%i\n",
								blockID, threadID, subBlock, subBlockID, addr, x,
								matchStatus[subBlock], numTrials, currentKey);
#endif

						// parallel int-wise comparision with shared kmer
						if (subBlockID < counterPosition) {
							if (x != keyInts[currentKey * intsPerKey
											+ subBlockID])
								matchStatus[subBlock] = false;
						}
						// the last thread of each subwarp checks the counter
						else {
							// determine lock status
							if (x == 0)
								lockStatus[subBlock] = STATUS_FREE;
							else if (x == 0xffffffff)
								lockStatus[subBlock] = STATUS_LOCKED;
							else
								lockStatus[subBlock] = STATUS_OCCUPIED;
						}
					}

					// entry is now free or occupied

					// entry is occupied by...
					if (lockStatus[probingOffset] == STATUS_OCCUPIED) {

						// ...matching key
						if(matchStatus[probingOffset]) {

							// increase counter by 1
							if (subBlock == probingOffset && subBlockID == counterPosition) {

								atomicAdd((uint32_t*) addr, 1);

#ifdef DEBUG
                	            printf(
           	                 		"blockID = %i: found match at position = %i while reprobing\n",
                                     blockID, basePosition + probingOffset);
#endif

								*success = true;
 							}
						}
						// ...non-matching key
						else {
							// probe next position
						}
					}

					// if entry is free
					else if (lockStatus[probingOffset] == STATUS_FREE) {

						//  try to lock entry
						if (subBlock == probingOffset
								&& subBlockID == counterPosition) {

							if (atomicCAS((uint32_t*) addr, 0, 0xffffffff) == 0) {
								lockStatus[probingOffset] = STATUS_OCCUPIED;
							} else {
								lockStatus[probingOffset] = STATUS_LOCKED;
							}
#ifdef DEBUG
							// if lock was successful
							if (lockStatus[probingOffset] == STATUS_OCCUPIED) {
								printf(
										"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i, currentKeyCounter=%i: position %i (address %p) was locked\n",
										blockID, threadID, subBlock, subBlockID,
										currentKey,
										basePosition + probingOffset, addr);
							} else {
								printf(
										"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i, currentKeyCounter=%i: position %i (address %p) was NOT locked\n",
										blockID, threadID, subBlock, subBlockID,
										currentKey,
										basePosition + probingOffset, addr);
							}
#endif
						}

						// if entry could be locked
						if (lockStatus[probingOffset] == STATUS_OCCUPIED) {

							if (subBlock == probingOffset) {

								// copy shared kmer to global memory
								if (subBlockID < counterPosition) {
									*addr = keyInts[currentKey * intsPerKey
											+ subBlockID];
#ifdef DEBUG
									printf(
											"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i, currentKeyCounter=%i: add entry at position %i (address %p): x=%i\n",
											blockID, threadID, subBlock,
											subBlockID, currentKey,
											basePosition + probingOffset, addr,
											keyInts[currentKey * intsPerKey
											+ subBlockID]);
#endif
								}

								__threadfence();

								if(subBlockID == counterPosition) {

									// set counter to one
									*addr = 1;

									*success = true;
#ifdef DEBUG
									printf(
											"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i currentKeyCounter=%i, : set counter at position %i (address %p) to 1 -> %i\n",
											blockID, threadID, subBlock,
											subBlockID, currentKey,
											basePosition + probingOffset, addr, *addr);
#endif
								}
							}
						}
						// if entry could not be locked
						else {
							// probe the same entry again
							probingOffset--;
						}
					}
					// error
					else {
						printf("ERROR CASE: %i\n", lockStatus[probingOffset]);
					}
				}

			}
		}
		// if kmer could not be insered after MAXTRIALS trials
		if (!*success) {

			// write kmer to area of shame
			if (threadID == 0) {
#ifdef DEBUG
				printf(
						"blockID=%i, threadID=%i, subwarp=%i, subwarpID=%i:, currentKeyCounter=%i no success after %i trials\n",
						blockID, threadID, subBlock, subBlockID, currentKey,
						numTrials);
#endif

				// get address where to write kmer
				uint64_t numNoSucces = atomicAdd((unsigned long long int*) numNoSuccessPtr, (unsigned long long int) 1);
				if (numNoSucces < maxNumNoSuccess) {
					addr = (uint32_t*) (noSuccessArea + numNoSucces);
					// write kmer to area
					for (uint32_t i = 0; i < intsPerKey; i++)
						addr[i] = keyInts[currentKey * intsPerKey + i];
				}
			}
		}
	}
}

template<uint32_t intsPerKey>
void addToTable(
		KeyValuePair<intsPerKey>* table,	// pointer to the hash table
		const uint64_t numEntries,			// maximum number of entries in table
		const Key<intsPerKey>* keyBundle,	// pointer to the keys that shall be insert
		const uint64_t numKeys,				// number of keys to be inserted
		cudaStream_t& stream,				// cuda stream to use
		Key<intsPerKey>* noSuccessArea,		// pointer to no success area (aka area of shame)
		uint64_t* numNoSuccessPtr,			// pointer to number of unsuccessful inserted keys
		const uint64_t maxNumNoSuccess		// maximum number of keys that can be inserted unsuccessfully
		) {

	// kernel launch parameters
	// number of threads per block is smallest multiple of 32 that is larger than (intsPerKey+1)
	const uint32_t blocksize = ((intsPerKey + 32) / 32) * 32;
	//const uint32_t processKeysPerBlock = 128 / sizeof(Key<intsPerKey>);
	const uint32_t processKeysPerBlock = 32;
	const uint64_t gridsize = (numKeys + processKeysPerBlock - 1)
			/ processKeysPerBlock;

	/*printf("processKeysPerBlock = %i\n", processKeysPerBlock);
	printf("gridsize            = %lu\n", gridsize);
	printf("numEntries          = %lu\n", numEntries);
	printf("numKeys             = %lu\n", numKeys);
	printf("maxNumNoSuccess     = %lu\n", maxNumNoSuccess);
	printf("sharedMemory        = %lu\n", (sizeof(uint32_t)* (2 + 2 * blocksize / (intsPerKey+1)
	                                      + intsPerKey * processKeysPerBlock)));*/

	// launch kernel
	addKernel
	<intsPerKey, blocksize, processKeysPerBlock>	// template arguments
	<<<gridsize, blocksize, 0, stream>>>			// cuda arguments
	(table, numEntries, keyBundle, numKeys,			// parameters
			noSuccessArea, numNoSuccessPtr, maxNumNoSuccess);

	// check error message
	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		throw std::runtime_error(
				std::string(
						std::string("cuda_ds::addToTable::exception1: ")
								+ cudaGetErrorName(err)) + std::string(": ")
						+ std::string(cudaGetErrorString(err)));
	}
}

template<uint32_t intsPerKey>
void sortKeys(Key<intsPerKey>* keys, const uint64_t numKeys) {
	thrust::device_ptr<Key<intsPerKey> > ptr(keys);
	thrust::sort(ptr, ptr + numKeys);
}


/**
 * Export Templates for meaningful ints per key.
 */
#define EXPORT(intsPerKey) 																\
	template void addToTable<intsPerKey>(KeyValuePair<intsPerKey>*, const uint64_t,				\
		const Key<intsPerKey>*, const uint64_t, cudaStream_t&,							\
		Key<intsPerKey>*, uint64_t*, const uint64_t); 									\
	template void sortKeys<intsPerKey>(Key<intsPerKey>*, const uint64_t);

EXPORT(1)
EXPORT(2)
EXPORT(4)
EXPORT(6)
EXPORT(8)
EXPORT(10)
EXPORT(12)
EXPORT(14)
EXPORT(16)
EXPORT(18)
EXPORT(20)
EXPORT(22)
EXPORT(24)
EXPORT(26)
EXPORT(28)
EXPORT(30)
EXPORT(32)
EXPORT(34)

}
}



////////////////////////////////////////////////////////////////////////////////
// FILE 30/45: CompressKernel.cu
// RELATIVE PATH: cuda_ds/CompressKernel.cu
////////////////////////////////////////////////////////////////////////////////

#include "../../include/cuda_ds/CountingHashTable/_CountingHashTable.h"

#include <iostream>
#include <stdexcept>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>

namespace cuda_ds {
namespace internal {

/**
 * Determines the first free position i in the hash table with i >= l.
 */
template<uint32_t intsPerKey, uint32_t blocksize>
__device__  inline uint64_t firstFreePosition(KeyValuePair<intsPerKey>* table, const uint64_t numEntries,
		const uint64_t l, const uint64_t r, uint32_t* shared) {

	const uint32_t intsPerEntry = intsPerKey + 1;
	const uint32_t entriesPerBlock = blocksize / intsPerEntry;
	const uint32_t tId = threadIdx.x;

	// Shared Memory and views on it.
	// This is the same physical memory as defined in compressKernel!
	uint32_t* leftPart = &shared[0];
	volatile uint64_t *result = (volatile uint64_t*) &shared[2 * blocksize];

	if (tId == 0)
		*result = (uint64_t) -1;
	__syncthreads();

	uint64_t i = l;
	while (i < r) {

		uint64_t j = i % entriesPerBlock;

		if(j == 0) {

			// read the next stripe of hash table from global memory
			const uint32_t* startAddr = (uint32_t*) (table + i);
			const uint32_t* stopAddr = (uint32_t*) min((uint64_t) (table + i + entriesPerBlock), (uint64_t) (table + numEntries));
			const uint32_t* addr = startAddr + tId;
			if(addr < stopAddr) {
				leftPart[tId] = *addr;
				//printf("thread %u: i=%u loading memory: %u\n", tId, i, leftPart[tId]);
			}
			__syncthreads();
		}

		// linear scan of the part of the hash table
		for (; j < entriesPerBlock && i < r && (*result) == (uint64_t) -1; j++, i++) {
			// only one thread participates
			if (tId == 0) {
				// the first free position is returned
				if (leftPart[j * intsPerEntry + intsPerKey] == 0)
					*result = i;
			}
			__syncthreads();
		}

		if (*result != (uint64_t) -1)
			return *result;
	}

	// no free position found
	return r;
}

/**
 * Determines the last free position i in the hash table with i <= r.
 */
template<uint32_t intsPerKey, uint32_t blocksize>
__device__  inline uint64_t lastOccupiedPosition(KeyValuePair<intsPerKey>* table, const uint64_t numEntries, const uint64_t l,
		const uint64_t r, uint32_t* shared) {

	const uint32_t intsPerEntry = intsPerKey + 1;
	const uint32_t entriesPerBlock = blocksize / intsPerEntry;
	const uint32_t tId = threadIdx.x;

	// Views on the shared memory
	volatile uint32_t* rightPart = &shared[blocksize];
	volatile uint64_t *result = (volatile uint64_t*) &shared[2 * blocksize + 3];

	if (tId == 0)
		*result = (uint64_t) -1;
	__syncthreads();

	// the position from the end of the table
	uint64_t i = numEntries - r - 1;

	// Run to front
	while (numEntries-i-1 > l) {

		uint64_t j = i % entriesPerBlock;

		if(j == 0) {

			const uint64_t numEntriesLoaded = min((uint64_t) entriesPerBlock, numEntries-i);
			const uint32_t* startAddr = (uint32_t*) (table + numEntries - i - numEntriesLoaded);
			const uint32_t* stopAddr = (uint32_t*) (table + numEntries - i);
			const uint32_t* addr = (uint32_t*) (table + numEntries - i - entriesPerBlock) + tId;

			// read the next stripe of hash table from global memory
			if(addr >= startAddr && addr < stopAddr) {
				rightPart[tId] = *addr;
				//printf("thread %u: i=%u loading memory: %u\n", tId, i, rightPart[tId]);
			}
			__syncthreads();
		}

		// linear scan of the part of the hash table
		for (; j < entriesPerBlock && numEntries-i-1 > l && *result == (uint64_t) -1; j++, i++) {
			// only one thread participates
			if (tId == 0) {
				// the last occupied position is returned
				if (rightPart[(entriesPerBlock - j - 1) * intsPerEntry + intsPerKey] != 0)
					*result = numEntries - i -1;
			}
			__syncthreads();
		}

		if (*result != (uint64_t) -1) {
			//printf("r is %u\n", *result);
			return *result;
		}
	}

	// no free position found
	return l;
}

template<uint32_t intsPerKey, uint32_t blocksize>
__device__ inline void my_swap(KeyValuePair<intsPerKey>* table, const uint64_t numEntries,
		const uint64_t l, const uint64_t r, uint32_t* shared) {

	const uint32_t tId = threadIdx.x;
	const uint32_t intsPerEntry = intsPerKey + 1;
	const uint32_t entriesPerBlock = blocksize / intsPerEntry;
	uint32_t* tableInts = (uint32_t*) table;

	//if(tId == 0)
	//	printf("swap %u %u\n", l, r);

	// Views on the shared memory
	uint32_t* leftPart = &shared[0];
	uint32_t* rightPart = &shared[blocksize];

	if (tId < intsPerEntry) {

		// swap in global memory
		const uint64_t x = numEntries - r - 1;
		const uint64_t pos = entriesPerBlock - (x % entriesPerBlock) - 1;
		tableInts[intsPerEntry * l + tId] = rightPart[pos * intsPerEntry + tId];
		tableInts[intsPerEntry * r + tId] = leftPart[(l % entriesPerBlock) * intsPerEntry + tId];
	}
	__syncthreads();

}

/**
 * Compresses the table content to have nonzero entries at the beginning of the table.
 * The number of nonzero entries is stored in *res.
 */
template<uint32_t intsPerKey, uint32_t blocksize>
__global__ void compressKernel(KeyValuePair<intsPerKey>* table,
		const uint64_t numEntries, uint64_t* res) {

	// prepare shared memory to hold parts of the hash table containing l and r
	__shared__ uint32_t shared[2 * blocksize + 4];

	// init left and right marker
	uint64_t l = firstFreePosition<intsPerKey, blocksize>(table, numEntries, 0, numEntries - 1, shared);	// l points to first zero position
	uint64_t r = lastOccupiedPosition<intsPerKey, blocksize>(table, numEntries, 0, numEntries - 1, shared);	// r points to last nonzero position

	/* invariant:
	 *   l points to first zero position.
	 *   r points to last nonzero position.
	 */

	while (l < r) {

	//	printf("l=%u, r=%u\n", l, r);

		// swap table[l] with table[r])
		my_swap<intsPerKey, blocksize>(table, numEntries, l, r, shared);

		// repair invariant
		l = firstFreePosition<intsPerKey, blocksize>(table, numEntries, l+1, r, shared);
		r = lastOccupiedPosition<intsPerKey, blocksize>(table, numEntries, l, r-1, shared);
	}

//	printf("l=%u, r=%u\n", l, r);

	*res = l;
}

template<uint32_t intsPerKey>
uint64_t _compress(KeyValuePair<intsPerKey>* table, const uint64_t numEntries,
		uint64_t* result) {

	const uint32_t blocksize = 1024;

	// launch kernel
	compressKernel<intsPerKey, blocksize> <<<1, blocksize>>>(table, numEntries, result);
	auto err = cudaGetLastError();
	if(err != cudaSuccess) {
		throw std::runtime_error(
				std::string(
						std::string("cuda_ds::compress::exception1: ")
						+ cudaGetErrorName(err)) + std::string(": ")
				+ std::string(cudaGetErrorString(err)));
	}

	uint64_t res;
	cudaMemcpy(&res, result, sizeof(uint64_t), cudaMemcpyDeviceToHost);

	return res;
}

/**
 * Export Templates for meaningful ints per key.
 */
#define EXPORT(x) 																\
	template uint64_t _compress<x>(KeyValuePair<x>*, const uint64_t, uint64_t*);

EXPORT(1)
EXPORT(2)
EXPORT(3)
EXPORT(4)
EXPORT(5)
EXPORT(6)

}
}



////////////////////////////////////////////////////////////////////////////////
// FILE 31/45: Application.cpp
// RELATIVE PATH: gerbil/Application.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * Application.cpp
 *
 *  Created on: 10.06.2015
 *      Author: marius
 */

#include "../../include/gerbil/Application.h"
#include <boost/regex.hpp>
#include <boost/lexical_cast.hpp>

#ifdef __linux__
#include <sys/sysinfo.h>
#elif _WIN32
#include <windows.h>
#else
// is there another OS?
#endif

#ifdef GPU
#include <cuda_runtime.h>
#endif


/**
 * Detect the total amount of memory at the system.
 * @return
 */
unsigned long long getTotalSystemMemory()  {
#ifdef __linux__
	struct sysinfo info;
	if(sysinfo(&info) == -1)
		return DEF_MEMORY_SIZE;
	return info.totalram;
#elif _WIN32
	MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    return status.ullTotalPhys;
#else
	return DEF_MEMORY_SIZE;
#endif
}


/**
 * Detect the amount of free memory at the system.
 * @return
 */
unsigned long long getFreeSystemMemory()  {
#ifdef __linux__
	struct sysinfo info;
	if(sysinfo(&info) == -1)
		return DEF_MEMORY_SIZE;
	return info.freeram;
#elif _WIN32
	MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    return status.ullAvailPhys;
#else
	return DEF_MEMORY_SIZE;
#endif
}



/*
 * Constructor
 * default for params
 */
// TODO: Reorder attributes
gerbil::Application::Application() :
		_k(0), _m(0), _tempFilesNumber(0), _sequenceSplitterThreadsNumber(0),
		_superSplitterThreadsNumber(0), _hasherThreadsNumber(0), _thresholdMin(0), _memSize(0),
		_threadsNumber(0), _norm(DEF_NORM),
		_fastFileName(""), _tempFolderName(""), _kmcFileName(""), _tempFiles(NULL),
		_rtRun1(0.0), _rtRun2(0.0), _memoryUsage1(0), _memoryUsage2(0),
		_readerParserThreadsNumber(1), _numGPUs(0),
		_singleStep(0), _leaveBinStat(false), _histogram(0), _outputFormat(of_gerbil)
{

}

gerbil::Application::~Application() {
#ifdef GPU
	cudaDeviceReset();
#endif
}

void gerbil::Application::parseParams(const int &argc, char** argv) {
	uint i;
	for (i = 1; i < argc && argv[i][0] == '-'; i++) {
		switch (argv[i][1]) {
		case 'k':
			_k = atoi(argv[++i]);
			break;
		case 'm':
			_m = atoi(argv[++i]);
			break;
		case 'f':
			_tempFilesNumber = atoi(argv[++i]);
			break;
		case 'l':
			_thresholdMin = atoi(argv[++i]);
			break;
		case 't':
			_threadsNumber = atoi(argv[++i]);
			break;
		case 'e': {
			std::string s(argv[++i]);
			boost::regex rgx("(0*[1-9][0-9]*)(M|G)B?");
			boost::smatch match;
			if (!boost::regex_match(s, match, rgx)) {
				std::cout
						<< "invalid value for parameter -e\nuse -h for help\n";
				exit(0);
			}
			_memSize = atoi(match.str(1).c_str());
			if (match.str(2) == "G")
				_memSize *= 1024;
			break;
		}
		case 'd':
			_norm = false;
			break;
		case 'i':
			verbose = true;
			break;
		case 'o': {
			std::string s(argv[++i]);
			if (s == "fasta")
				_outputFormat = of_fasta;
			else if (s == "none")
				_outputFormat = of_none;
			else
				_outputFormat = of_gerbil;
			break;
		}
		case 'x':
			switch(argv[++i][0]) {
			case '1': _singleStep = 1; break;
			case '2': _singleStep = 2; break;
			case 'b': _leaveBinStat = true; break;
			case 'h': _histogram = true; break;
			}
			break;
#ifdef GPU
		case 'g': {
			// determine number of gpus to use
			int num;
			auto err = cudaGetDeviceCount(&num);
			if (err != cudaSuccess) {
				std::cerr << "Error while searching for GPU's: " << cudaGetErrorString(err) << std::endl;
				std::cerr << "Disabling GPU support." << std::endl;
				_numGPUs = 0;
			} else {
				_numGPUs = (uint8_t) std::min(num, 2);
			}
			break;
		}
#endif
		case 's':
			checkSystem();
			exit(0);
		case 'v':
			std::cout << VERSION_MAJOR << "." << VERSION_MINOR << std::endl;
			exit(0);
		case 'h':
			printf("_________________________________________________________________\n");
			printf("Gerbil version %i.%i\n", VERSION_MAJOR, VERSION_MINOR);
			printf("-----------------------------------------------------------------\n");
			printf("usage: gerbil [<option>|<flag>]* <input> <temp> <output>\n");
			printf("<option>:\n");
			printf("  -k <size>             size of kmers (default: 28)\n");
			printf("  -m <size>             size of minimizers (default: auto)\n");
			printf("  -e <size>(M|G)B       size of ram usage (default: auto)\n");
			printf("  -f <number>           number of temporary files (default: %u)\n",
					DEF_TEMPFILES_NUMBER);
			printf("  -t <number>           number of threads (default: auto)\n");
			printf("  -l <count>            minimal count of k-mers (default: %u)\n",
					DEF_THRESHOLD_MIN);
			printf("<flag>:\n");
			printf("  -h                    show help\n");
			printf("  -v                    version\n");
			printf("  -h                    help\n");
			printf("  -d                    disable normalization\n");
			printf("  -i                    verbose output\n");
			printf("  -s                    system check\n");
			printf("  -o <outputFormat>     output format\n");
			printf("      outputFormat:\n");
			printf("         gerbil         gerbil format\n");
			printf("         fasta          fasta format\n");
			printf("         none           no output\n");
#ifdef GPU
			printf("  -g                    enable gpu\n");
#endif
			printf("  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  \n");
			printf("  -x <mode>             Debugging and testing purposes\n");
			printf("                        (can be specified multiple times)\n");
			printf("     modes:\n");
			printf("        1               only step 1, leaves temporary files and a\n");
			printf("                        binStatFile (with statistical stuff)\n");
			printf("                        !Watch out: no <output>\n");
			printf("        2               only step 2, requires temporary files and\n");
			printf("                        the binStatFile\n");
			printf("                        !Watch out: no <input>\n");
			printf("        b               leaves the binStatFile\n");
			printf("        h               saves the data for a histogram of the\n");
			printf("                        uk-mers in the output folder\n");
			printf("-----------------------------------------------------------------\n");
			exit(0);
		}
	}
	IF_REL(if (argc < 4) {
		std::cout << "missing parameters\nuse -h for help\n"
		;
		exit(0)
		;
	});

	if (i + (_singleStep ? 2 : 3) <= argc) {
		if (_singleStep != 2)
			_fastFileName = std::string(argv[i++]);
		_tempFolderName = std::string(argv[i++]);
		if(_singleStep != 1)
			_kmcFileName = std::string(argv[i++]);
	}
		IF_REL(
				else { std::cerr << "missing parameters (-h for help)\n"; exit(1); })

	autocompleteParams();
	if (verbose)
		printParamsInfo();
	checkParams();
}

void gerbil::Application::process(const int &argc, char** argv) {

	parseParams(argc, argv);

	ReadBundle::setK(_k);

	if (_singleStep != 2)
		run1();
	else
		loadBinStat();

	if (_singleStep != 1)
		run2();

	if(_singleStep != 1 && !_leaveBinStat)
		std::remove((_tempFolderName + "binStatFile.txt").c_str());
}

void gerbil::Application::run1() {
	// no buffer for output stream
	setbuf(stdout, NULL);

	// time
	StopWatch sw(CLOCK_REALTIME);
	sw.start();

	// calculate memory
	uint32 frBlocksNumber, readBundlesNumber, superBundlesNumber;
	uint64 superWriterBufferSize;
	distributeMemory1(frBlocksNumber, readBundlesNumber, superBundlesNumber,
			superWriterBufferSize);



	// init pipeline
	FastReader fastReader(frBlocksNumber, _fastFileName,
			_readerParserThreadsNumber);
	FastParser fastParser(readBundlesNumber, fastReader.getFileType(), st_reads,
			fastReader.getSyncSwapQueues(), _readerParserThreadsNumber);
	SequenceSplitter sequenceSplitter(superBundlesNumber,
			fastParser.getSyncQueue(), _sequenceSplitterThreadsNumber, _k, _m,
			_tempFilesNumber, _norm);
	SuperWriter superWriter(_tempFolderName,
			sequenceSplitter.getSuperBundleQueues(), _tempFilesNumber,
			superWriterBufferSize);

	// start pipepline
	fastReader.process();
	fastParser.process();
	sequenceSplitter.process();
	superWriter.process();

	// join all
	fastReader.join();
	fastParser.join();
	sequenceSplitter.join();
	superWriter.join();

	// save bin statistic
	_tempFiles = superWriter.getTempFiles();
	saveBinStat();

	sw.stop();
	_rtRun1 = sw.get_s();

	// verbose output
	if (verbose) {
		printf("================== STAGE 1 ==================\n");
		fastReader.print();
		fastParser.print();
		sequenceSplitter.print();
		superWriter.print();
		printf("memory usage           : %12lu MB\n", B_TO_MB(_memoryUsage1));
		printf("---------------------------------------------\n");
	}
}

void gerbil::Application::run2() {
	// no buffer for output stream
	setbuf(stdout, NULL);

	// time
	StopWatch sw(CLOCK_REALTIME);
	sw.start();

	// calculate statistic for tempFiles
	TempFileStatistic tempFileStatistic(_tempFiles, _tempFilesNumber);

	// distribute number of hashers to number of gpu and cpu hashers
	uint8_t hasherThreadsGPU = std::min(_numGPUs, _hasherThreadsNumber);
	uint8_t hasherThreadsCPU = std::max(0,_hasherThreadsNumber-hasherThreadsGPU);

	// calculate memory
	uint32 superBundlesNumber, kmcBundlesNumber, kMerBundlesNumber;
	uint64 maxKmcHashtableSize;
	distributeMemory2(&tempFileStatistic, superBundlesNumber, kmcBundlesNumber,
			maxKmcHashtableSize, kMerBundlesNumber);

	// init distributor
	KmerDistributer distributor(hasherThreadsCPU, hasherThreadsGPU, _tempFilesNumber);

	// init pipeline
	SuperReader superReader(superBundlesNumber, _tempFiles, _tempFilesNumber, &distributor);
	KmerHasher kmerHasher(_k, kmcBundlesNumber, superReader.getSuperBundleQueue(),
			_superSplitterThreadsNumber, hasherThreadsCPU, hasherThreadsGPU,
			_tempFiles, _tempFilesNumber, _thresholdMin, _norm, _tempFolderName,
			maxKmcHashtableSize, kMerBundlesNumber,
			superReader.getTempFilesOrder(), &distributor);
	KmcWriter kmcWriter(_kmcFileName, kmerHasher.getKmcSyncSwapQueue(), _k, _outputFormat);

	// start pipeline
	superReader.process();
	kmerHasher.process();
	kmcWriter.process();

	// join all
	superReader.join();
	kmerHasher.join();
	kmcWriter.join();

	sw.stop();
	_rtRun2 = sw.get_s();

	// save bin statistic
	saveBinStat();

	if(_histogram)
		kmerHasher.saveHistogram();

	// verbose output
	if (verbose) {
		printf("================== STAGE 2 ==================\n");
		kmerHasher.print();
		kmcWriter.print();
		printf("memory usage    : %12lu MB\n", B_TO_MB(_memoryUsage2));
		printf("---------------------------------------------\n");
		printSummary();
	}
}

/*
 * private
 */

void gerbil::Application::distributeMemory1(uint32 &fastBundlesNumber,
		uint32 &readBundlesNumber, uint32 &superBundlesNumber,
		uint64 &superWriterBufferSize) {
	// some space for general consumption
	uint64 base_memory_B = RUN1_MEMORY_GENERAL_B;

	// const memory for SequenceSplitter
	base_memory_B += (_tempFilesNumber * _sequenceSplitterThreadsNumber)
			* SUPER_BUNDLE_DATA_SIZE_B;

	_memoryUsage1 = base_memory_B;

	// FastReader
	fastBundlesNumber = MIN_FASTBUNDLEBUFFER_SIZE_B / FAST_BUNDLE_DATA_SIZE_B;
	_memoryUsage1 += fastBundlesNumber * FAST_BUNDLE_DATA_SIZE_B;

	// FastParser
	readBundlesNumber = MIN_READBUNDLEBUFFER_SIZE_B / READ_BUNDLE_SIZE_B;
	_memoryUsage1 += readBundlesNumber * READ_BUNDLE_SIZE_B;

	// SequenceSplitter
	superBundlesNumber =
	MIN_SUPERBUNDLEBUFFER_SIZE_B / SUPER_BUNDLE_DATA_SIZE_B;
	_memoryUsage1 += superBundlesNumber * SUPER_BUNDLE_DATA_SIZE_B;

	// SuperWriter
	_memoryUsage1 += MIN_SUPERWRITERBUFFER_SIZE_B;

	// check minimal memory
	if (_memoryUsage1 > MB_TO_B(_memSize)) {
		std::cerr
				<< "Not enough memory!\n\t Reduced number of temporary files/ the Number of SequenceSplitters or increasing the amount of memory."
				<< std::endl;
		exit(1);
	}

	// compute memory for buffers

	// memory for FastBundles
	uint64 optFastBundlesNumber = MAX_FASTBUNDLEBUFFER_SIZE_B
			/ FAST_BUNDLE_DATA_SIZE_B;
	uint64 memOptFastBundles = 0;
	if (optFastBundlesNumber > fastBundlesNumber) {
		optFastBundlesNumber -= fastBundlesNumber; // already assured
		memOptFastBundles = optFastBundlesNumber * FAST_BUNDLE_DATA_SIZE_B;
	} else
		optFastBundlesNumber = 0;

	// memory for ReadBundles
	uint64 optReadBundlesNumber = MAX_READBUNDLEBUFFER_SIZE_B
			/ READ_BUNDLE_SIZE_B;
	uint64 memOptReadBundles = 0;
	if (optReadBundlesNumber > readBundlesNumber) {
		optReadBundlesNumber -= readBundlesNumber; // already assured
		memOptReadBundles = optReadBundlesNumber * READ_BUNDLE_SIZE_B;
	} else
		optReadBundlesNumber = 0;

	// memory for SuperBundles
	uint64 optSuperBundlesNumber = MAX_SUPERBUNDLEBUFFER_SIZE_B
			/ SUPER_BUNDLE_DATA_SIZE_B;
	uint64 memOptSuperBundles = 0;
	if (optSuperBundlesNumber > superBundlesNumber) {
		optSuperBundlesNumber -= superBundlesNumber; // already assured
		memOptSuperBundles = optSuperBundlesNumber * SUPER_BUNDLE_DATA_SIZE_B;
	} else
		optSuperBundlesNumber = 0;

	uint64 availableMemory_B = (MB_TO_B(_memSize) - _memoryUsage1) * 0.5; // assure 50% memory for SuperWriterBuffer

	// assure memory
	uint64 sumOptMem = memOptFastBundles + memOptReadBundles
			+ optSuperBundlesNumber;
	if (sumOptMem <= availableMemory_B) {
		fastBundlesNumber += optFastBundlesNumber;
		readBundlesNumber += optReadBundlesNumber;
		superBundlesNumber += optSuperBundlesNumber;
	} else {
		fastBundlesNumber += (double) availableMemory_B
				/ FAST_BUNDLE_DATA_SIZE_B
				* ((double) memOptFastBundles / sumOptMem);
		readBundlesNumber += (double) availableMemory_B / READ_BUNDLE_SIZE_B
				* ((double) memOptReadBundles / sumOptMem);
		superBundlesNumber += (double) availableMemory_B
				/ SUPER_BUNDLE_DATA_SIZE_B
				* ((double) memOptSuperBundles / sumOptMem);
	}

	_memoryUsage1 = base_memory_B;
	_memoryUsage1 += fastBundlesNumber * FAST_BUNDLE_DATA_SIZE_B;
	_memoryUsage1 += readBundlesNumber * READ_BUNDLE_SIZE_B;
	_memoryUsage1 += superBundlesNumber * SUPER_BUNDLE_DATA_SIZE_B;

	availableMemory_B = MB_TO_B(_memSize) - _memoryUsage1;

	superWriterBufferSize = availableMemory_B
			/ (SUPER_BUNDLE_DATA_SIZE_B + sizeof(SuperBundleStackItem));

	_memoryUsage1 += superWriterBufferSize
			* (SUPER_BUNDLE_DATA_SIZE_B + sizeof(SuperBundleStackItem));
}

void gerbil::Application::distributeMemory2(
		TempFileStatistic* tempFileStatistic, uint32 &superBundlesNumber,
		uint32 &kmcBundlesNumber, uint64 &maxKmcHashtableSize,
		uint32 &kMerBundlesNumber) {
	uint64 bytesPerHashEntry = getKMerByteNumbers(_k) + sizeof(uint_cv);

	// some space for general consumption
	uint64 base_memory_B = RUN2_MEMORY_GENERAL_B;

	// const memory consumption
	base_memory_B += _numGPUs * GPU_COPY_BUFFER_SIZE;

	base_memory_B += _superSplitterThreadsNumber * _hasherThreadsNumber
			* KMER_BUNDLE_DATA_SIZE_B;
	base_memory_B += 2 * (_hasherThreadsNumber + _numGPUs) * KMER_BUNDLE_DATA_SIZE_B;
	base_memory_B += 2 * (_hasherThreadsNumber + _numGPUs)
			* (1 + FAILUREBUFFER_KMER_BUNDLES_NUMBER_PER_THREAD)
			* KMER_BUNDLE_DATA_SIZE_B;
	base_memory_B += (_hasherThreadsNumber + _numGPUs) * KMC_BUNDLE_DATA_SIZE_B;

	_memoryUsage2 = base_memory_B;
	uint64 availableMemory_B = MB_TO_B(_memSize) - _memoryUsage2;

	// compute minimum sizes
	superBundlesNumber = MIN_SUPERBUNDLEBUFFER2_SIZE_B
			/ SUPER_BUNDLE_DATA_SIZE_B;
	kMerBundlesNumber = MIN_KMERBUNDLEBUFFER_SIZE_B / KMER_BUNDLE_DATA_SIZE_B;
	kmcBundlesNumber = MIN_KMCBUNDLEBUFFER_SIZE_B / KMC_BUNDLE_DATA_SIZE_B;
	maxKmcHashtableSize = MIN_KMCHASHTABLE_SIZE_B / bytesPerHashEntry;

	// update memory usage for step 2
	_memoryUsage2 += (uint64) superBundlesNumber * SUPER_BUNDLE_DATA_SIZE_B;
	_memoryUsage2 += (uint64) kMerBundlesNumber * KMER_BUNDLE_DATA_SIZE_B;
	_memoryUsage2 += (uint64) kmcBundlesNumber * KMC_BUNDLE_DATA_SIZE_B;
	_memoryUsage2 += maxKmcHashtableSize * bytesPerHashEntry;
	availableMemory_B = MB_TO_B(_memSize) - _memoryUsage2;
	//printf("%u\t\t%u\t\t%u\t\t%lu\n", superBundlesNumber, kMerBundlesNumber, kmcBundlesNumber, maxKmcHashtableSize);

	// compute memory for hashtable
	uint64 maxUKMersNumber = std::min(tempFileStatistic->getMaxKMersNumber(),
			tempFileStatistic->getAvg2SdKMersNumber());
	if (maxUKMersNumber > maxKmcHashtableSize) {
		maxUKMersNumber -= maxKmcHashtableSize; // already assured
		uint64 extraSize;
		if (maxUKMersNumber
				* bytesPerHashEntry<= availableMemory_B * MEM_KEY_HT)
			extraSize = maxUKMersNumber;
		else
			extraSize = availableMemory_B * MEM_KEY_HT / bytesPerHashEntry;
		maxKmcHashtableSize += extraSize;
		_memoryUsage2 += extraSize * bytesPerHashEntry;
		availableMemory_B = MB_TO_B(_memSize) - _memoryUsage2;
	}

	// compute memory for buffers
	uint64 optSuperBundlesNumber =
			tempFileStatistic->getAvg2SdSize() / SUPER_BUNDLE_DATA_SIZE_B;
	uint64 memOptSuperBundles = 0;
	if (optSuperBundlesNumber > superBundlesNumber) {
		optSuperBundlesNumber -= superBundlesNumber; // already assured
		memOptSuperBundles = optSuperBundlesNumber * SUPER_BUNDLE_DATA_SIZE_B;
	} else
		optSuperBundlesNumber = 0;

	uint64 optKMerBundlesNumber = tempFileStatistic->getAvg2SdKMersNumber()
			* getKMerByteNumbers(_k) / KMER_BUNDLE_DATA_SIZE_B;
	//printf("optkmer: %lu\n", optKMerBundlesNumber * KMER_BUNDLE_DATA_SIZE_B);
	uint64 memOptKMerBundles = 0;
	if (optKMerBundlesNumber > kMerBundlesNumber) {
		optKMerBundlesNumber -= kMerBundlesNumber; // already assured
		memOptKMerBundles = optKMerBundlesNumber * KMER_BUNDLE_DATA_SIZE_B;
	} else
		optKMerBundlesNumber = 0;

	uint64 optKmcBundlesNumber = tempFileStatistic->getAvgKMersNumber()
			/ (1 + 2 * log((uint64) _thresholdMin))
			* getKMerByteNumbers(_k) / KMC_BUNDLE_DATA_SIZE_B; // should be: number of uk-Mers
			//printf("optkmc: %lu\n", optKmcBundlesNumber* KMC_BUNDLE_DATA_SIZE_B);
	uint64 memOptKmcBundles = 0;
	if (optKmcBundlesNumber > kmcBundlesNumber) {
		optKmcBundlesNumber -= kmcBundlesNumber; // already assured
		memOptKmcBundles = optKmcBundlesNumber * KMC_BUNDLE_DATA_SIZE_B;
	} else
		optKmcBundlesNumber = 0;

	// assure memory
	uint64 sumOptMem = memOptSuperBundles + memOptKMerBundles
			+ memOptKmcBundles;
	if (sumOptMem <= availableMemory_B) {
		superBundlesNumber += optSuperBundlesNumber;
		kMerBundlesNumber += optKMerBundlesNumber;
		kmcBundlesNumber += optKmcBundlesNumber;
	} else {
		superBundlesNumber += (double) availableMemory_B
				/ SUPER_BUNDLE_DATA_SIZE_B
				* ((double) memOptSuperBundles / sumOptMem);
		kMerBundlesNumber += (double) availableMemory_B
				/ KMER_BUNDLE_DATA_SIZE_B
				* ((double) memOptKMerBundles / sumOptMem);
		kmcBundlesNumber += (double) availableMemory_B / KMC_BUNDLE_DATA_SIZE_B
				* ((double) memOptKmcBundles / sumOptMem);
	}

	// update memory usage for step 2
	_memoryUsage2 = base_memory_B;
	_memoryUsage2 += superBundlesNumber * SUPER_BUNDLE_DATA_SIZE_B;
	_memoryUsage2 += kMerBundlesNumber * KMER_BUNDLE_DATA_SIZE_B;
	_memoryUsage2 += kmcBundlesNumber * KMC_BUNDLE_DATA_SIZE_B;
	_memoryUsage2 += maxKmcHashtableSize * bytesPerHashEntry;
	availableMemory_B = MB_TO_B(_memSize) - _memoryUsage2;
	//printf("%u\t\t%u\t\t%u\t\t%lu\n", superBundlesNumber, kMerBundlesNumber, kmcBundlesNumber, maxKmcHashtableSize);
	/*printf("%lu MB\t\t%lu MB\t\t%lu MB\t\t%lu MB\n",
	 B_TO_MB(superBundlesNumber * SUPER_BUNDLE_DATA_SIZE_B),
	 B_TO_MB(kMerBundlesNumber * KMER_BUNDLE_DATA_SIZE_B),
	 B_TO_MB(kmcBundlesNumber * KMC_BUNDLE_DATA_SIZE_B),
	 B_TO_MB(maxKmcHashtableSize * bytesPerHashEntry));*/

	//printf("avg Size     = %12lu\n", tempFileStatistic->getAvgKMersNumber());
	//printf("stabw        = %12lu\n", tempFileStatistic->getSdKMersNumber());
	//printf("max Size     = %12lu\n", tempFileStatistic->getMaxKMersNumber());
	//printf("avg+2Sd Size = %12lu\n", tempFileStatistic->getAvg2SdKMersNumber());
}

void gerbil::Application::checkSystem() {
	printf("check System...\n");
	printf("supports lockfree\n");
	printf("\tuint64 : ");
	if (__atomic_always_lock_free(sizeof(uint64), 0))
		printf("yes\n");
	else
		printf("no\n");
	printf("\tuint32 : ");
	if (__atomic_always_lock_free(sizeof(uint32), 0))
		printf("yes\n");
	else
		printf("no\n");
	printf("\tuint16 : ");
	if (__atomic_always_lock_free(sizeof(uint16), 0))
		printf("yes\n");
	else
		printf("no\n");
	printf("\tuint8  : ");
	if (__atomic_always_lock_free(sizeof(uint8), 0))
		printf("yes\n");
	else
		printf("no\n");
	unsigned concurentThreadsSupported = std::thread::hardware_concurrency();
	printf("supported threads: %u\n", concurentThreadsSupported);
	//int sysinfo(struct sysinfo *info);
	/*printf("total-ram: %lu\n", (size_t)sysconf( _SC_PHYS_PAGES ) *
	 (size_t)sysconf( _SC_PAGESIZE ));*/

	//struct sysinfo info;
	//sysinfo(&info);
	uint64_t totalram = getTotalSystemMemory();
	uint64_t freeram = getFreeSystemMemory();
	printf("total-ram: %2.3f GB\n",
			(double) totalram / 1024 / 1024 / 1024);
	printf("free-ram: %2.3f GB\n", (double) freeram / 1024 / 1024 / 1024);

	/*struct stat64 stat_buf;
	if (!_fastFileName.empty() && !stat64(_fastFileName.c_str(), &stat_buf)) {
		printf("file size: %f GB\n",
				(double) stat_buf.st_size / 1024 / 1024 / 1024);

	}*/
}

void gerbil::Application::autocompleteParams() {
#define SET_DEFAULT(x, d) if(!x) x = d

	// set to default values
	SET_DEFAULT(_k, DEF_KMER_SIZE);
	SET_DEFAULT(_threadsNumber,
			std::thread::hardware_concurrency() < MIN_THREADS_NUMBER ? DEF_THREADS_NUMBER : std::thread::hardware_concurrency());
	if (_threadsNumber < 4)
		_threadsNumber = 4;
	SET_DEFAULT(_sequenceSplitterThreadsNumber,
			_threadsNumber <= 4 ? 2 : _threadsNumber - 3);

#if false
	SET_DEFAULT(_superSplitterThreadsNumber, 1 + (_threadsNumber - 1) * 4 / 10);
	SET_DEFAULT(_hasherThreadsNumber, 1 + (_threadsNumber - 1) * 8 / 10);
#endif

	SET_DEFAULT(_superSplitterThreadsNumber, 1 + (_threadsNumber - 1) * 5 / 10);
	SET_DEFAULT(_hasherThreadsNumber, _numGPUs + 1 + (_threadsNumber - 1) * 6 / 10);
	
	SET_DEFAULT(_tempFilesNumber, DEF_TEMPFILES_NUMBER);
	SET_DEFAULT(_thresholdMin, DEF_THRESHOLD_MIN);

	// set size of available memory
	if (!_memSize) {
		//struct sysinfo info;
		//if (!sysinfo(&info)) {
		uint64_t totalram = getTotalSystemMemory();
			_memSize = totalram / 1024 / 1024;
			if (_memSize > 1024)				// for system and file buffers
				_memSize -= 1024;
			else
				_memSize = 0;					// no auto setup
		//} else
		//	_memSize = DEF_MEMORY_SIZE;
	}

	if (!_sequenceSplitterThreadsNumber)
		_sequenceSplitterThreadsNumber = 1;
	if (!_superSplitterThreadsNumber)
		_superSplitterThreadsNumber = 1;
	if (!_hasherThreadsNumber)
		_hasherThreadsNumber = 1;

	// set size of minimizers
	if (!_m) {
		uint_tfn x = _tempFilesNumber;
		while (x) {
			x >>= 2;
			++_m;
		}
		// for balanced distribution of file sizes
		if (_m < MAX_MINIMIZER_SIZE)
			++_m;
		if (_m < MAX_MINIMIZER_SIZE)
			++_m;

		if (_m < MIN_MINIMIZER_SIZE)
			_m = MIN_MINIMIZER_SIZE;

	}
}

void gerbil::Application::checkParams() {
#define CHECK_PARAM_IN_RANGE(x, min, max, s1, s2)																			\
		if (x < min) {																											\
			std::cerr << s1 << " (" << (uint64)x << ") " << " is too small (should be: " << s2 << " >= " << min << ")" << std::endl;		\
			exit(1);																											\
		}																														\
		else if (x > max) {																										\
			std::cerr << s1 << " (" << (uint64)x << ") " << " is too large (should be: " << s2 << " <= " << max << ")" << std::endl;		\
			exit(1);																											\
		}

	// check file paths
	if (_fastFileName.empty() && _singleStep != 2) {
		printf("input file is unknown\n");
		exit(1);
	}
	if (_tempFolderName.empty()) {
		printf("temp folder is unknown\n");
		exit(1);
	}
	if (_kmcFileName.empty() && _singleStep != 1) {
		printf("output file is unknown\n");
		exit(1);
	}

	// check parameter ranges
	CHECK_PARAM_IN_RANGE(_memSize, MIN_MEMORY_SIZE, MAX_MEMORY_SIZE,
			"size e of memory", "e");
	CHECK_PARAM_IN_RANGE(_tempFilesNumber, MIN_TEMPFILES_NUMBER,
			MAX_TEMPFILES_NUMBER, "number n of temp files", "n");
	CHECK_PARAM_IN_RANGE(_m, MIN_MINIMIZER_SIZE, MAX_MINIMIZER_SIZE,
			"size m of minimizers", "m");
	CHECK_PARAM_IN_RANGE(_k, MIN_KMER_SIZE, MAX_KMER_SIZE, "size k of k-mers",
			"k");
	CHECK_PARAM_IN_RANGE(_thresholdMin, MIN_THRESHOLD_MIN, MAX_THRESHOLD_MIN,
			"minimum counts l of k-mer", "l");

	CHECK_PARAM_IN_RANGE(_threadsNumber, MIN_THREADS_NUMBER, MAX_THREADS_NUMBER,
			"number t of threads", "t");

	// check additional conditions
	if (_m > _k) {
		std::cerr
				<< "size m of minimizers is too large, size of k-mers k is too small (should be: m <= k)\n";
		exit(1);
	}
	if ((((uint64) 4) << (2 * _m)) < _tempFilesNumber) {
		std::cerr
				<< "number n of temp files is too large, size of minimizers m is too small (should be: n <= 4^m)\n";
		exit(1);
	}
}

void gerbil::Application::printParamsInfo() {
	printf("______________________________________________\n");
	printf("Gerbil version %i.%i\n", VERSION_MAJOR, VERSION_MINOR);
	printf("================= PARAMETERS =================\n");
	printf("size of k-mers          : %5u\n", _k);
	printf("size of minimizers      : %5u\n", _m);
	printf("threshold min           : %5u\n", _thresholdMin);
	printf("normalized kmers        : ");
	_norm ? printf(" true\n") : printf("false\n");
	printf("number of temp-files    : %5lu\n", _tempFilesNumber);
	printf("total number of threads : %5u\n", _threadsNumber);
	printf("number of splitters     : %5u\n", _sequenceSplitterThreadsNumber);
	printf("number of hashers       : %5u\n", _hasherThreadsNumber);
	printf("input                   :       %s\n", _fastFileName.c_str());
	printf("temp                    :       %s\n", _tempFolderName.c_str());
	printf("output                  :       %s\n", _kmcFileName.c_str());
	printf("size of memory          : %5lu MB\n", _memSize);
	printf("number of gpu's         : %5u\n", _numGPUs);
	printf("---------------------------------------------\n");
}

void gerbil::Application::printSummary() {
	printf("===================================================\n");
	printf("================== S U M M A R Y ==================\n");
	printf("===================================================\n");
	printf("time (real) for stage1    :  % 5.3f s\n", _rtRun1);
	printf("time (real) for stage2    :  % 5.3f s\n", _rtRun2);
	printf("time (real) total (1 + 2) :  % 5.3f s\n", _rtRun1 + _rtRun2);
	printf("---------------------------------------------------\n");
}

void gerbil::Application::saveBinStat() {
	std::string binStatFileName(_tempFolderName);
	binStatFileName += "binStatFile.txt";
	FILE* binStatFile = fopen(binStatFileName.c_str(), "wb+");
	for (uint_tfn tempFileId(0); tempFileId < _tempFilesNumber; ++tempFileId)
		_tempFiles[tempFileId].fprintStat(binStatFile);
	fclose(binStatFile);
}

void gerbil::Application::loadBinStat() {
	if (_tempFiles)
		return;
	std::string binStatFileName(_tempFolderName);
	binStatFileName += "binStatFile.txt";
	FILE* binStatFile = fopen(binStatFileName.c_str(), "rb");
	_tempFiles = new TempFile[_tempFilesNumber];
	for (uint_tfn tempFileId(0); tempFileId < _tempFilesNumber; ++tempFileId) {
		_tempFiles[tempFileId].loadStats(_tempFolderName, binStatFile);
	}
	fclose(binStatFile);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 32/45: Bundle.cpp
// RELATIVE PATH: gerbil/Bundle.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * Bundle.cpp
 *
 *  Created on: 20.05.2015
 *      Author: marius
 */

#include "../../include/gerbil/Bundle.h"

uint gerbil::ReadBundle::K = 0;

gerbil::ReadBundle::ReadBundle(){
	data = new byte[READ_BUNDLE_SIZE_B];
	readsCount = (uint32*)(data + READ_BUNDLE_SIZE_B - 4);
	readOffsets = (uint32*)(data + READ_BUNDLE_SIZE_B - 8);
	*readsCount = 0;
	readOffsets[0] = 0;
}

gerbil::ReadBundle::~ReadBundle(){
	delete[] data;
}

bool gerbil::ReadBundle::isEmpty() const{
	return !*readsCount;
}

void gerbil::ReadBundle::clear() {
	*readsCount = 0;
}

bool gerbil::ReadBundle::add(const uint32 &length, char* read){
	uint32 rc= *readsCount;
	uint32 offset = *(readOffsets - rc);
	if(offset + length + 1 >= READ_BUNDLE_SIZE_B - 8 - rc * 4 - 4)
		return false;
#ifdef USE_MEM_COPY
	memcpy(read, data + offset, length);
#else
	std::copy(read, read + length, data + offset);
#endif
	data[offset + length] = 'E';
	*readsCount = ++rc;
	*(readOffsets-rc) = offset + length + 1;
	return true;
}


bool gerbil::ReadBundle::expand(const uint32 &expLength, char* expRead) {
	uint32 rc= *readsCount;
	uint32 offset = *(readOffsets-rc);
	if(offset + expLength >= READ_BUNDLE_SIZE_B - 8 - rc * 4 - 4)
		return false;
#ifdef USE_MEM_COPY
	memcpy(expRead, data + offset - 1, expLength);
#else
	std::copy(expRead, expRead + expLength, data + offset - 1);
#endif
	*(readOffsets-rc) += expLength;
	data[*(readOffsets-rc) - 1] = 'E';
	return true;
}

bool gerbil::ReadBundle::transfer(ReadBundle* readbundle) {
	uint32 rc= *readsCount;
	bool res = readbundle->add(*(readOffsets - rc) - *(readOffsets - (rc - 1)) - 1, (char*)data + *(readOffsets - (rc - 1)));
	if(!res)
		return false;
	--(*readsCount);
	return true;
}

bool gerbil::ReadBundle::transferKm1(ReadBundle *readbundle) {
	uint32 rc = *readsCount;
	if (*(readOffsets - rc) - *(readOffsets - (rc - 1)) < K) {
		return transfer(readbundle);
	}
	return readbundle->add(K - 1, (char*)data + *(readOffsets - rc) - K);
}

//IF_DEB_DEV(
	void gerbil::ReadBundle::print() {
		uint32 rc= *readsCount;
		printf("readsCount: %6d\n", rc);
		printf("filled: %6u B of %6lu B\n", *(readOffsets - (*readsCount)) + (2 + *readsCount) * 4, READ_BUNDLE_SIZE_B);
		for(uint32 i = 0; i < rc; i++) {
			uint32 l = *(readOffsets - (i + 1)) - *(readOffsets - i);
			printf("[%3d]:  length = %6d (+1)\n", i, l-1);
			char* a = new char[l + 1];
	#ifdef USE_MEM_COPY
			memcpy(data + *(readOffsets - i), a, *(readOffsets - (i + 1)));
	#else
			std::copy(data + *(readOffsets - i), data + *(readOffsets - (i + 1)), a);
	#endif
			a[l] = '\0';
			std::cout << "\t" << a << std::endl;
			delete[] a;
		}

	}
//)

gerbil::SuperBundle::SuperBundle() {
	clear();
}

gerbil::SuperBundle::~SuperBundle() {
}

void gerbil::SuperBundle::finalize() {
	*_next = 0;
	_finalized = true;
}

bool gerbil::SuperBundle::merge(const SuperBundle &sb) {
	if(_next - data + sb._next - sb.data >= SUPER_BUNDLE_DATA_SIZE_B)
		return false;
	_next = std::copy((byte*)sb.data, sb._next, _next);
	sMerNumber += sb.sMerNumber;
	kMerNumber += sb.kMerNumber;
	return true;
}

void gerbil::SuperBundle::clear() {
	_next = data;
	*data = 0;
	_finalized = false;
	tempFileId = TEMPFILEID_NONE;
	tempFileRun = 0;

	sMerNumber = 0;
	kMerNumber = 0;
}


//super-mer in bytes (4x base ==> 1 byte)
bool gerbil::SuperBundle::add(const byte* smer, const uint16 &length, const uint32_t &k) {
	//CHECK(0 < length && length < 128 * 256, "invalid length");
	if(_next - data + (length >> 2) >= SUPER_BUNDLE_DATA_SIZE_B - 4)
		return false;
	++sMerNumber;
	kMerNumber += length - k + 1;
	if(length < 128)
			*(_next++) = length;
	else {
		*(_next++) = (length >> 8) | 0x80;
		*(_next++) = length & 0xff;
	}
	const gerbil::byte* smer_p_end = smer + (length & 0xfffc);
	byte* smer_p = (byte*) smer;

	while(smer_p < smer_p_end) {
		*_next = *smer_p << 6;
		*_next |= *(++smer_p) << 4;
		*_next |= *(++smer_p) << 2;
		*(_next++) |= *((++smer_p)++);
	}
	switch(length & 0x3) {
	case 3: *(_next++) = (*smer_p << 6) | (*(++smer_p) << 4) | (*(++smer_p) << 2); break;
	case 2: *(_next++) = (*smer_p << 6) | (*(++smer_p) << 4); break;
	case 1: *(_next++) = (*smer_p << 6); break;
	}
	return true;
}


bool gerbil::SuperBundle::next(byte* &smer, uint16 &length) {
	if(!(length = *_next))
		return false;
	if(length >= 128)
		length = ((length & 0x7f) << 8) + *(++_next);
	smer = ++_next;
	_next += ((length-1) >> 2) + 1;
	return true;
}


bool gerbil::SuperBundle::isEmpty() const{
	return !*data;
}




gerbil::KmcBundle::KmcBundle() {
	_data = new byte[KMC_BUNDLE_DATA_SIZE_B];
	clear();
}

gerbil::KmcBundle::~KmcBundle() {
	delete[] _data;
}

void gerbil::KmcBundle::clear() {
	_next = _data;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 33/45: FastFile.cpp
// RELATIVE PATH: gerbil/FastFile.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * FastFile.cpp
 *
 *  Created on: 17.09.2015
 *      Author: marius
 */

#include "../../include/gerbil/FastFile.h"

gerbil::FastFile::FastFile(const bfs::path &path) :
		_path(path), _type(ft_unknown), _compr(fc_none), _size(0) {
	std::string fileExtension = _path.extension().string();
	if (fileExtension == ".bz2") {
		_compr = fc_bz2;
		fileExtension = _path.stem().extension().string();
	} else if (fileExtension == ".gz") {
		_compr = fc_gzip;
		fileExtension = _path.stem().extension().string();
	}
	if (fileExtension == ".fastq" || fileExtension == ".fq")
		_type = ft_fastq;
	else if (fileExtension == ".fasta" || fileExtension == ".fa")
		_type = ft_fasta;
	else if (fileExtension == ".ml")
		_type = ft_multiline;
	else
		_type = ft_unknown;

	FILE *p_file = NULL;
	p_file = fopen(_path.c_str(), "rb");
	fseek(p_file, 0, SEEK_END);
	_size = ftell(p_file);
	fclose(p_file);
}

gerbil::FastFile::~FastFile() {

}

const bfs::path& gerbil::FastFile::getPath() const {
	return _path;
}

const gerbil::TFileCompr& gerbil::FastFile::getCompr() const {
	return _compr;
}

const gerbil::TFileType& gerbil::FastFile::getType() const {
	return _type;
}

const uint64_t& gerbil::FastFile::getSize() const {
	return _size;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 34/45: FastParser.cpp
// RELATIVE PATH: gerbil/FastParser.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * FastParser.cpp
 *
 *  Created on: 21.05.2015
 *      Author: marius
 */

#include "../../include/gerbil/FastParser.h"

void gerbil::Decompressor::setCompressedFastBundle(FastBundle *pCompressedFastBundle) {
	if (_compressedFastBundle)
		std::cerr << "ERROR" << __FILE__ << " " << __LINE__ << std::endl;
	else {
		_compressedFastBundle = pCompressedFastBundle;
		strm.avail_in = _compressedFastBundle->size;
		strm.next_in = (byte *) _compressedFastBundle->data;
	}
}


bool gerbil::Decompressor::decompress(uint tId) {
	if (!strm.avail_in)
        return _compressedFastBundle->size != 0;
	strm.avail_out = FAST_BUNDLE_DATA_SIZE_B - fastBundle.size;
	strm.next_out = ((byte *) fastBundle.data) + fastBundle.size;
	ret = inflate(&strm, Z_NO_FLUSH);
	// ignore
	assert(ret != Z_STREAM_ERROR);  /* state not clobbered */
	switch (ret) {
        case Z_OK: break;
        case Z_STREAM_END:
            if(strm.avail_in != 0) {
                fprintf(stderr, "ERROR: unexpected end of stream (thread[%u])! Archive corrupt?!\n", tId);
                exit(66);
            }
            break;
        default:
            (void) inflateEnd(&strm);
            fprintf(stderr, "ERROR: unhandled return value ret[%u] = %i (Archive corrupt?)\n", tId, ret);
            exit(66);
	}

	fastBundle.size = FAST_BUNDLE_DATA_SIZE_B - strm.avail_out;
	return fastBundle.size < FAST_BUNDLE_DATA_SIZE_B;
}

void gerbil::FastParser::nextPart(char *&bp, char *&bp_end, const size_t &tId) {
	FastBundle *curFastBundle = _curFastBundles[tId];
	bool finish = false;
	if (curFastBundle->compressType == fc_none || curFastBundle->size == 0) {
		curFastBundle->clear();
		finish = !_fastSyncSwapQueues[tId]->swapPop(curFastBundle);
		_curFastBundles[tId] = curFastBundle;
		if (!finish && curFastBundle->compressType != fc_none) {
			_decompressors[tId]->reset();
			_decompressors[tId]->setCompressedFastBundle(curFastBundle);
		}
	}

	if (finish) {
		return;
	}

	if (curFastBundle->compressType == fc_none) {
		bp = curFastBundle->data;
		bp_end = curFastBundle->data + curFastBundle->size;
	} else {
		if (curFastBundle->compressType == fc_DECOMPRESSOR) {
			_decompressors[tId]->fastBundle.clear();
		}
		while (_decompressors[tId]->decompress(tId)) {
			// aufraeumen
			curFastBundle = _decompressors[tId]->getCompressedFastBundle();
			curFastBundle->clear();
			if (_fastSyncSwapQueues[tId]->swapPop(curFastBundle)) {
				_decompressors[tId]->setCompressedFastBundle(curFastBundle);
			} else {
				std::cerr << "ERROR " << __FILE__ << "  " << __LINE__ << std::endl;
				break;
			}
		}

		if (curFastBundle->size == 0) {
			_curFastBundles[tId] = _decompressors[tId]->getCompressedFastBundle();
			_curFastBundles[tId]->compressType = fc_none;
			_decompressors[tId]->fastBundle.finalize(fc_DECOMPRESSOR);
		} else
			_curFastBundles[tId] = &(_decompressors[tId]->fastBundle);
		bp = _decompressors[tId]->fastBundle.data;
		bp_end = bp + _decompressors[tId]->fastBundle.size;
    }
}


inline void gerbil::FastParser::skipLineBreak(char *&bp, char *&bp_end, const size_t &tId) {
	if (!*(++bp))
		nextPart(bp, bp_end, tId);
	if (*bp == '\n' && !*(++bp))
		nextPart(bp, bp_end, tId);
}

inline void gerbil::FastParser::skipLine(char *&bp, char *&bp_end, const size_t &tId) {
	while (*bp != '\n' && *bp != '\r')
		if (!*(++bp))
			nextPart(bp, bp_end, tId);
	skipLineBreak(bp, bp_end, tId);
}

inline void gerbil::FastParser::skipLine(char *&bp, char *&bp_end, const size_t &l, const size_t &tId) {
	if (bp + l < bp_end)
		bp += l; //skip +\n
	else {
		size_t skip = l - (bp_end - bp);
		nextPart(bp, bp_end, tId);
		bp += skip;
	}
	skipLineBreak(bp, bp_end, tId);
}

inline void gerbil::FastParser::storeSequence(
		char *&bp, char *&bp_end, size_t &l,
		ReadBundle *&readBundle, ReadBundle *&rbs, const size_t &tId, const char &skip
) {
	bool first = true;
	do {
		char *sl(bp);
		while (*bp != '\n' && *bp != '\r' && *bp) {
			++bp;
		}
		l = bp - sl;

		// store first part
		if (first) {
			if (!readBundle->add(l, sl)) {
				//readBundle->print();
				_syncQueue.swapPush(readBundle);
				readBundle->add(l, sl);
			}
		} else {
			if (!readBundle->expand(l, sl)) {
				readBundle->transferKm1(rbs);
				//readBundle->print();
				_syncQueue.swapPush(readBundle);
				ReadBundle *swap = rbs;
				rbs = readBundle;
				readBundle = swap;
				readBundle->expand(l, sl);
			}
		}
		if (!*bp)
			nextPart(bp, bp_end, tId);
		if(*bp && (*bp == '\n' || *bp == '\r')) {
			++bp;
			if (!*bp) {
				nextPart(bp, bp_end, tId);
			}
		}
		first = false;
	} while (*bp && skip && *bp != skip);
}


inline void gerbil::FastParser::storeLine(
		char *&bp, char *&bp_end, size_t &l,
		ReadBundle *&readBundle, ReadBundle *&rbs, const size_t &tId, const char &skip
) {

	bool first = true;

	do {

		char *sl(bp);
		while (*bp != '\n' && *bp != '\r' && *bp) {
			++bp;
		}
		l = bp - sl;

		// store first part
		if (first) {
			if (!readBundle->add(l, sl)) {
				_syncQueue.swapPush(readBundle);
				readBundle->add(l, sl);
			}
		} else {
			if (!readBundle->expand(l, sl)) {
				readBundle->transfer(rbs);
				_syncQueue.swapPush(readBundle);
				ReadBundle *swap = rbs;
				rbs = readBundle;
				readBundle = swap;
				readBundle->expand(l, sl);
			}
		}

		if (!*bp) {
			nextPart(bp, bp_end, tId);
			// store second part
			sl = bp;
			while (*bp != '\n' && *bp != '\r') ++bp;
			l += bp - sl;
			if (!readBundle->expand(bp - sl, sl)) {
				readBundle->transfer(rbs);
				_syncQueue.swapPush(readBundle);
				ReadBundle *swap = rbs;
				rbs = readBundle;
				readBundle = swap;
				readBundle->expand(bp - sl, sl);
			}
		}
		//readBundle->print();
		skipLineBreak(bp, bp_end, tId);
		first = false;
	} while (*bp && skip && *bp != skip);
}



gerbil::FastParser::FastParser(
		uint32 &readBundlesNumber, TFileType fileType,
		TSeqType seqType, SyncSwapQueueSPSC<FastBundle> **fastSyncSwapQueues,
		const uint32_t &_readerParserThreadsNumber
) : _syncQueue(readBundlesNumber), _threadsNumber(_readerParserThreadsNumber), _processThreads(NULL) {
	_fileType = fileType;
	_seqType = seqType;
	_fastSyncSwapQueues = fastSyncSwapQueues;

	_readsNumber = 0;

	_curFastBundles = new FastBundle *[_threadsNumber];
	_decompressors = new Decompressor *[_threadsNumber];
	_processThreads = new std::thread *[_threadsNumber];
	IF_MESS_FASTPARSER(
			_sw = new StopWatch[_threadsNumber];
			for (uint32_t i(0); i < _threadsNumber; ++i)
				_sw[i].setMode(CLOCK_THREAD_CPUTIME_ID);
	)
}

void gerbil::FastParser::processFastq(const size_t &tId) {
	char *bp;
	char *bp_end;
	size_t l;

	ReadBundle *readBundle = new ReadBundle();
	ReadBundle *rbs = new ReadBundle();

	while (true) {
		nextPart(bp, bp_end, tId);
		if (!_curFastBundles[tId]->size)
			break;
		while (*bp) {
			// skip description
			skipLine(bp, bp_end, tId);

			// store read
			storeSequence(bp, bp_end, l, readBundle, rbs, tId, '+');

			// skip + [description]
			skipLine(bp, bp_end, tId);

			// skip qualifiers
            skipLine(bp, bp_end, l, tId);
			while (*bp && *bp != '@')
                skipLine(bp, bp_end, tId);

			++_readsNumber;
		}
	}
	if (!readBundle->isEmpty())
		_syncQueue.swapPush(readBundle);
	delete readBundle;
	delete rbs;
}

void gerbil::FastParser::processFasta(const size_t &tId) {
	char *bp;
	char *bp_end;
	size_t l;

	ReadBundle *readBundle = new ReadBundle();
	ReadBundle *rbs = new ReadBundle();

	while (true) {
		nextPart(bp, bp_end, tId);
		while (*bp) {
			// skip description
			skipLine(bp, bp_end, tId);

			storeSequence(bp, bp_end, l, readBundle, rbs, tId, '>');

			++_readsNumber;
		}
		if (!_curFastBundles[tId]->size && !*bp)
			break;
	}
	if (!readBundle->isEmpty()) {
		_syncQueue.swapPush(readBundle);
	}
	delete readBundle;
	delete rbs;
}

void gerbil::FastParser::processMultiline(const size_t &tId) {
	char *bp;
	char *bp_end;
	size_t l;

	ReadBundle *readBundle = new ReadBundle();
	ReadBundle *rbs = new ReadBundle();

	while (true) {
		nextPart(bp, bp_end, tId);
		if (!_curFastBundles[tId]->size)
			break;
		while (*bp) {

			storeLine(bp, bp_end, l, readBundle, rbs, tId, 0);

			++_readsNumber;
		}
	}
	if (!readBundle->isEmpty())
		_syncQueue.swapPush(readBundle);
	delete readBundle;
	delete rbs;
}


void gerbil::FastParser::process() {
	if (_seqType != st_reads) {
		std::cerr << "unsupported sequence type for fastq" << std::endl;
		exit(1);
	}
	for (uint32_t i = 0; i < _threadsNumber; i++) {
		_processThreads[i] = new std::thread([this](uint64_t tId) {
			IF_MESS_FASTPARSER(_sw[tId].start();)

			_curFastBundles[tId] = new FastBundle();
			_decompressors[tId] = new Decompressor();

			switch (_fileType) {
				case ft_fastq:
					processFastq(tId);
					break;
				case ft_fasta:
					processFasta(tId);
					break;
				case ft_multiline:
					processMultiline(tId);
					break;
				default:
					std::cerr << "unknown Filetype" << std::endl;
					exit(1);
			}

			delete _curFastBundles[tId];
			delete _decompressors[tId];

			IF_MESS_FASTPARSER(
					_sw[tId].stop();
					printf("time parser[%2lu]: %.3f s\n", tId, _sw[tId].get_s());
			)
		}, i);
	}
}

void gerbil::FastParser::join() {
	for (uint32_t i = 0; i < _threadsNumber; ++i) {
		_processThreads[i]->join();
		delete _processThreads[i];
	}
	_syncQueue.finalize();
	//printf("fastParser is rdy...\n");
}

gerbil::SyncSwapQueueMPMC<gerbil::ReadBundle> *gerbil::FastParser::getSyncQueue() {
	return &_syncQueue;
}

void gerbil::FastParser::print() {
	printf("number of reads        : %12lu\n", _readsNumber);
}

gerbil::FastParser::~FastParser() {
	delete[] _curFastBundles;
	delete[] _decompressors;
	delete[] _processThreads;
	IF_MESS_FASTPARSER(delete[] _sw;)
}




////////////////////////////////////////////////////////////////////////////////
// FILE 35/45: FastReader.cpp
// RELATIVE PATH: gerbil/FastReader.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * FastReader.cpp
 *
 *  Created on: 20.05.2015
 *      Author: marius
 */

#define OLD_ZIP_DECOMPR false

#include "../../include/gerbil/FastReader.h"
#include <errno.h>

gerbil::FastReader::FastReader(const uint32_t &frBlocksNumber,
		std::string pPath, uint8 &_readerParserThreadsNumber) :
		_path(pPath), _processThreads(NULL), _fileType(ft_unknown), _totalBlocksRead(
				0), _totalReadBytes(0), _fastFilesNumber(0), _threadsNumber(
				_readerParserThreadsNumber), _fastFileNr(0) {

	// check if path exists
	if (!bfs::exists(_path)) {
		std::cerr << "ERROR: path [" << _path.string() << "] does not exists\n";
		exit(1);
	}

	std::queue<bfs::path> fastPathQueue;

	// determine file type
	if (bfs::is_directory(_path)) {
		bfs::directory_iterator dirIterEnd;
		for (bfs::directory_iterator dirIter(_path); dirIter != dirIterEnd;
				++dirIter)
			if (!bfs::is_directory(dirIter->status()))
				fastPathQueue.push(dirIter->path());
	} else {
		std::string s = _path.extension().string();
		if (_path.extension().string() == ".txt") {
			std::string line;
			std::ifstream file(_path.c_str());
			while (getline(file, line))
				fastPathQueue.push(line);
		} else
			fastPathQueue.push(_path);
	}

	_fastFilesNumber = fastPathQueue.size();

	// at least one file
	if (!_fastFilesNumber) {
		std::cerr << "ERROR: missing input files" << std::endl;
		exit(1);
	}

	bool someComprFastFiles = false;
	_fastFiles = new FastFile*[_fastFilesNumber];
	FastFile* ff[_fastFilesNumber];
	for (uint_fast32_t i(0); i < _fastFilesNumber; ++i) {
		ff[i] = new FastFile(fastPathQueue.front());
		fastPathQueue.pop();
		if (ff[i]->getCompr() != fc_none)
			someComprFastFiles = true;
	}

	// check that all files have the same (valid) type
	_fileType = ff[0]->getType();
	for (uint_fast32_t i(0); i < _fastFilesNumber; ++i) {
		if (ff[i]->getType() == ft_unknown) {
			std::cerr << "input file type with extension '"
					<< ff[i]->getPath().extension().string()
					<< "' is unsupported\n" << std::endl;
			exit(1);
		} else if (ff[i]->getType() != _fileType) {
			std::cerr << "files are of different types" << std::endl;
			exit(1);
		}
	}




	if(someComprFastFiles) {
		std::vector<uint64_t> fileSizes;

		for (uint64_t i(0); i < _fastFilesNumber; ++i) {
			//printf("%12lu\n", ff[i]->getSize());
			fileSizes.push_back(ff[i]->getSize());
		}

		sort(fileSizes.begin(), fileSizes.end(), std::greater<uint64_t>());

		const uint minNum = 2;
		const uint maxNum = 4;

		uint64 totalSize = 0;
		for (uint64_t i(0); i < _fastFilesNumber; ++i)
			totalSize += ff[i]->getSize();

		uint64 bestScore = UINT64_MAX;
		uint64 bestNum = minNum;

		for(uint num = minNum; num <= maxNum; num++) {
			uint64 optSize = totalSize / num;

			uint64 buckets[num];
			for(uint i = 0; i < num; ++i)
				buckets[i] = 0;

			for (auto it = fileSizes.begin(); it != fileSizes.end(); ++it) {
				uint64 minBucketI = 0;
				for(uint i = 1; i < num; ++i)
					if(buckets[i] < buckets[minBucketI])
						minBucketI = i;
				buckets[minBucketI] += *it;
			}

			uint64 score = 0;

			for(uint i = 0; i < num; ++i)
				score += (buckets[i] - optSize) * (buckets[i] - optSize);

			if(score < bestScore) {
				bestNum = num;
				bestScore = score;
			}
		}

		_threadsNumber = bestNum;
		//std::cout << "bestNum = " << (int) _threadsNumber << std::endl;
	}
	else
		_threadsNumber = 1;
	_readerParserThreadsNumber = _threadsNumber;

	_processThreads = new std::thread*[_threadsNumber];

	_syncSwapQueues = new SyncSwapQueueSPSC<FastBundle>*[_threadsNumber];
	for (uint i(0); i < _threadsNumber; ++i)
		_syncSwapQueues[i] = new SyncSwapQueueSPSC<FastBundle>(
				frBlocksNumber / _threadsNumber);

	std::vector<std::pair<uint64_t, uint64_t>> fastFileOrder;

	for (uint64_t i(0); i < _fastFilesNumber; ++i)
		fastFileOrder.push_back(std::make_pair(ff[i]->getSize(), i));

	sort(fastFileOrder.begin(), fastFileOrder.end(),
			std::greater<std::pair<uint32, uint32>>());

	uint64 nr(0);
	for (std::vector<std::pair<uint64, uint64>>::iterator it = fastFileOrder.begin();
			it != fastFileOrder.end(); ++it)
		_fastFiles[nr++] = ff[it->second];
}
;

// reads a single file
void gerbil::FastReader::readFile(
		const uint tId,
		const FastFile &fastFile,
		SyncSwapQueueSPSC<FastBundle> &syncSwapQueue
#ifdef DEB_MESS_FASTREADER
		, StopWatch* sw
#endif
		) {
	FastBundle* curFastBundle = new FastBundle;
	bool inGB = fastFile.getSize() > ((uint64) 1 << 30);

	if(verbose) {
		printf("Thread[%i]: read file '%s' (%4lu %sB)...\n",
		       tId,
		       fastFile.getPath().leaf().c_str(),
		       inGB ? B_TO_GB(fastFile.getSize()) : B_TO_MB(fastFile.getSize()),
		       inGB ? "G" : "M");
	}
	//if (fastFile.getSize() > ((uint64) 1 << 30))
	//	printf("read file '%s' (%4lu GB)...\n",
	//			fastFile.getPath().leaf().c_str(), B_TO_GB(fastFile.getSize()));
	//else
	//	printf("read file '%s' (%4lu MB)...\n",
	//			fastFile.getPath().leaf().c_str(), B_TO_MB(fastFile.getSize()));

	//open file
	FILE* file;
	gzFile_s* gzipFile;
	BZFILE* bzip2File;
	switch (fastFile.getCompr()) {
#if not OLD_ZIP_DECOMPR
	case fc_gzip:
#endif
	case fc_none:
		file = fopen(fastFile.getPath().c_str(), "rb");
		if (!file) {
			std::cerr << "ERROR: unable to open File ["
					<< fastFile.getPath().string() << "] for read\n";
			exit(1);
		}
		setbuf(file, NULL);
		break;
#if OLD_ZIP_DECOMPR
		case fc_gzip:
		gzipFile = gzopen(fastFile.getPath().c_str(), "rb");
		if (!gzipFile) {
			std::cerr << "ERROR: unable to open File ["
					<< fastFile.getPath().string() << "] for read\n";
			exit(1);
		}
		gzbuffer(gzipFile, 1024 * 1024);
		break;
#endif
	case fc_bz2:
		file = fopen(fastFile.getPath().c_str(), "rb");
		if (!file) {
			std::cerr << "ERROR: unable to open File ["
					<< fastFile.getPath().string() << "] for read\n";
			exit(1);
		}
		setvbuf(file, NULL, _IOFBF, 1024 * 1024);
		int bzerror;
		bzip2File = BZ2_bzReadOpen(&bzerror, file, 0, 0, NULL, 0);
		if (!bzip2File) {
			fclose(file);
			std::cerr << "ERROR: unable to open File(bz2) ["
					<< fastFile.getPath().string() << "] for read\n";
			std::cerr << "error code: " << bzerror << std::endl;
			exit(1);
		}
		break;
	}

	uint32 readSize;
	char* curData = curFastBundle->data;

	if (fastFile.getCompr() == fc_none
#if not OLD_ZIP_DECOMPR
	    || fastFile.getCompr() == fc_gzip
#endif
			) {

		// determine file size
		//fseek(file, 0, SEEK_END);
		//uint64 fileSize(ftell(file));
		//rewind(file);
		uint64 fileSize(fastFile.getSize());
		_totalReadBytes += fileSize;
		// block wise reading
		uint64 filePos(0);
		uint fastBundleCounter = 0;
		while (filePos < fileSize) {
			if (curFastBundle->isFull()) {
				curFastBundle->finalize(fastFile.getCompr());
				IF_MESS_FASTREADER(sw->hold());
				++fastBundleCounter;
				syncSwapQueue.swapPush(curFastBundle);
				IF_MESS_FASTREADER(sw->proceed());
				curData = curFastBundle->data;
			}
			readSize =
					filePos + FAST_BLOCK_SIZE_B < fileSize ?
							FAST_BLOCK_SIZE_B : fileSize - filePos;
			if (fread(curData, 1, readSize, file) != readSize) {
				std::cerr << "ERROR: read block from file\n";
				exit(5);
			}
			curFastBundle->size += readSize;

			curData += readSize;
			filePos += readSize;
			++_totalBlocksRead;
			//if(_totalBlocksRead % (1024 * 1024 * 256/ FAST_BLOCK_SIZE_B) == 0)
			//	printf("\r%4.3f GB", (double)_totalBlocksRead / 1024 * FAST_BLOCK_SIZE_B / 1024 / 1024);
		}
		bool lastIsEmpty = curFastBundle->size == 0;
		curFastBundle->finalize(fastFile.getCompr());
		IF_MESS_FASTREADER(sw->hold());
		syncSwapQueue.swapPush(curFastBundle);
		IF_MESS_FASTREADER(sw->proceed());
		if(!lastIsEmpty && fastFile.getCompr() != fc_none) {
			curFastBundle->size = 0;
			curFastBundle->finalize(fastFile.getCompr());
			syncSwapQueue.swapPush(curFastBundle);
			++fastBundleCounter;
		}
		//std::cout << "fastBundleCounter = " << fastBundleCounter << std::endl;

		//printf("\r%4.3f GB\n", (double)fileSize / 1024 / 1024 / 1024);

		// close file
		fclose(file);
	} else if (fastFile.getCompr() == fc_bz2) {
		uint64 fileSize(0);
		int bzError = BZ_OK;
		while (bzError != BZ_STREAM_END) {
			curFastBundle->size = BZ2_bzRead(&bzError, bzip2File,
					curFastBundle->data, FAST_BUNDLE_DATA_SIZE_B);
			curFastBundle->finalize(fc_none);
			fileSize += curFastBundle->size;
			IF_MESS_FASTREADER(sw->hold());
			syncSwapQueue.swapPush(curFastBundle);
			IF_MESS_FASTREADER(sw->proceed());
			++_totalBlocksRead;
			//if(_totalBlocksRead % (1024 * 1024 * 256/ FAST_BUNDLE_DATA_SIZE_B) == 0)
			//	printf("\r%4.3f GB", (double)_totalBlocksRead / 1024 * FAST_BUNDLE_DATA_SIZE_B / 1024 / 1024);
		}
		//printf("\r%4.3f GB\n", (double)fileSize / 1024 / 1024 / 1024);
		BZ2_bzReadClose(&bzError, bzip2File);
		fclose(file);
	}
#if OLD_ZIP_DECOMPR
	else if (fastFile.getCompr() == fc_gzip) {
		uint64 fileSize(0);
		//FILE* file = fopen("/home/rechner/Desktop/out.fa", "wb");
		while ((curFastBundle->size = gzread(gzipFile, curFastBundle->data,
		FAST_BUNDLE_DATA_SIZE_B))) {
			//fwrite(curFastBundle->data, 1, curFastBundle->size, file);
			curFastBundle->finalize(fc_none);
			fileSize += curFastBundle->size;
			IF_MESS_FASTREADER(sw->hold());
			syncSwapQueue.swapPush(curFastBundle);
			IF_MESS_FASTREADER(sw->proceed());
			++_totalBlocksRead;
			//if(_totalBlocksRead % (1024 * 1024 * 256/ FAST_BUNDLE_DATA_SIZE_B) == 0)
			//	printf("\r%4.3f GB", (double)_totalBlocksRead / 1024 * FAST_BUNDLE_DATA_SIZE_B / 1024 / 1024);
		}
		//printf("\r%4.3f GB\n", (double)fileSize / 1024 / 1024 / 1024);
		gzclose(gzipFile);
		//fclose(file);
	}
#endif

	delete curFastBundle;
}

void gerbil::FastReader::processThread(const size_t tId,
		SyncSwapQueueSPSC<FastBundle> &syncSwapQueue) {
	IF_MESS_FASTREADER(
			StopWatch sw;
			sw.start();
	)
	//read file(s)
	uint64 curFastFileNr;
	while ((curFastFileNr = _fastFileNr++) < _fastFilesNumber) {
		readFile(tId, *(_fastFiles[curFastFileNr]), syncSwapQueue
#ifdef DEB_MESS_FASTREADER
				, &sw
#endif
				);
		delete _fastFiles[curFastFileNr];
	}

	// no further blocks
	syncSwapQueue.finalize();

IF_MESS_FASTREADER(
		sw.stop();
		printf("time reader[%2lu]: %.3f s\n", tId, sw.get_s());
)
}

void gerbil::FastReader::process() {
for (uint i = 0; i < _threadsNumber; ++i)
	_processThreads[i] = new std::thread([this](uint8 tId) {
		processThread(tId, *(_syncSwapQueues[tId]));
	}, i);
}

void gerbil::FastReader::join() {
for (uint i = 0; i < _threadsNumber; ++i) {
	_processThreads[i]->join();
	delete _processThreads[i];
}
IF_DEB(printf("fastReaders are rdy...\n"));
}

void gerbil::FastReader::print() {
printf("total bytes read       : %12lu B\n", _totalReadBytes);
printf("total blocks read      : %12lu\n",
		_totalBlocksRead.load(std::memory_order_relaxed));
}

gerbil::SyncSwapQueueSPSC<gerbil::FastBundle>** gerbil::FastReader::getSyncSwapQueues() {
return _syncSwapQueues;
}

gerbil::TFileType gerbil::FastReader::getFileType() const {
return _fileType;
}
gerbil::FastReader::~FastReader() {
delete[] _processThreads;
delete[] _fastFiles;
for (uint i(0); i < _threadsNumber; ++i)
	delete _syncSwapQueues[i];
delete[] _syncSwapQueues;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 36/45: KmcWriter.cpp
// RELATIVE PATH: gerbil/KmcWriter.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * KmcWriter.cpp
 *
 *  Created on: 07.06.2015
 *      Author: marius
 */

#include "../../include/gerbil/KmcWriter.h"


gerbil::KmcWriter::KmcWriter(std::string fileName, SyncSwapQueueMPSC<KmcBundle>* kmcSyncSwapQueue, const uint32_t &k, const TOutputFormat pOutputFormat) {
	_processThread = NULL;
	_fileName = fileName;
	_k = k;
	_outputFormat = pOutputFormat;
	_kmcSyncSwapQueue = kmcSyncSwapQueue;
	if(_outputFormat != of_none) {
		std::remove(_fileName.c_str());
		_file = fopen(_fileName.c_str(), "wb");
		if (!_file) {
			std::cerr << "unable to create output-file" << std::endl;
			exit(21);
		}
	}
	if(_outputFormat == of_gerbil)
		setbuf(_file, NULL);
	_fileSize = 0;
}

gerbil::KmcWriter::~KmcWriter() {

}


void gerbil::KmcWriter::process() {
	if(_processThread)
		return;
	_processThread = new std::thread([this]{
		IF_MESS_KMCWRITER(
			StopWatch sw;
			sw.start();
		)
		IF_DEB(
			printf("kmcWriter start...\n");
		)
		KmcBundle* kb = new KmcBundle;

		if(_outputFormat == of_fasta) {
			uint32 counter;
			char kmerSeq[_k + 1]; kmerSeq[_k] = '\0';
			const size_t kMerSize_B = (_k + 3) / 4;
			const char c[4] = {'A', 'C', 'G', 'T'};

			IF_MESS_KMCWRITER(sw.hold();)
			while(_kmcSyncSwapQueue->swapPop(kb)) {
				IF_MESS_KMCWRITER(sw.proceed();)
				if(!kb->isEmpty()) {
					const byte* p = kb->getData();
					const byte* end = p + kb->getSize();
					while(p < end) {
						counter = (uint32)*(p++);
						if(counter >= 255) {
							// large value
							counter = *((uint32*)p);
							p += 4;
						}
						// k-mer: convert bytes to string
						for(uint i = 0; i < _k; ++i)
							kmerSeq[i] = c[(p[i >> 2] >> (2 * (3 - (i & 0x3)))) & 0x3];

						// increase pointer
						p += kMerSize_B;

						// print fasta (console/file)
						fprintf(_file, ">%u\n%s\n", counter, kmerSeq);
					}
				}
				kb->clear();
				IF_MESS_KMCWRITER(sw.hold();)
			}
			_fileSize = ftell(_file);
		}
		else if(_outputFormat == of_gerbil) {
			IF_MESS_KMCWRITER(sw.hold();)
			while(_kmcSyncSwapQueue->swapPop(kb)) {
				_fileSize += kb->getSize();
				IF_MESS_KMCWRITER(sw.proceed();)
				if(!kb->isEmpty()) {
					fwrite ((char*) kb->getData() , 1 , kb->getSize() , _file );
				}
				kb->clear();
				IF_MESS_KMCWRITER(sw.hold();)
			}
		}
		IF_MESS_KMCWRITER(sw.proceed();)

		delete kb;
		if(_file)
			fclose(_file);
		IF_MESS_KMCWRITER(
			sw.stop();
			printf("kmcWriter: %7.3f s\n", sw.get_s());
		)
	});
}

void gerbil::KmcWriter::join() {
	_processThread->join();
	delete _processThread;
}

void gerbil::KmcWriter::print() {
	printf("size of output  : %12.3f MB\n", (double)_fileSize / 1024 / 1024);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 37/45: KmerDistributor.cpp
// RELATIVE PATH: gerbil/KmerDistributor.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * KmerDistributer.cpp
 *
 *  Created on: Jan 22, 2016
 *      Author: rechner
 */

#include "../../include/gerbil/KmerDistributer.h"
#include "../../include/gerbil/config.h"
#include <stdio.h>
#include <cmath>
#include <cstring>
#include <climits>
#include <map>
#include <algorithm>
#include <sstream>

namespace gerbil {

	KmerDistributer::KmerDistributer(const uint32_t numCPUHasherThreads,
	                                 const uint32_t numGPUHasherThreads, const uint32_t maxNumFiles) :
			numThreadsCPU(numCPUHasherThreads), numThreadsGPU(numGPUHasherThreads),
			_kmerNumber(0), _ukmerNumber(0), _ukmerRatio(0.0), _totalCapacity(0) {

		const uint32_t numThreads = numCPUHasherThreads + numGPUHasherThreads;

		prefixSum = new double[numThreads + 1];
		tmp = new double[numThreads];
		capacity = new uint64_t[numThreads];

		throughput = new double[numThreads];
		memset(throughput, 0, numThreads * sizeof(double)); // fill throughput array with initial zeros

		// init all capacities with infinity
		for (int i = 0; i < numThreads; i++)
			capacity[i] = ULONG_MAX;

		// initialize file specific variables
		ratio.resize(maxNumFiles);
		buckets.resize(maxNumFiles);
		lock.resize(maxNumFiles);
		for (int i = 0; i < maxNumFiles; i++) {
			ratio[i] = new double[numThreads];
			buckets[i] = new uint32_t[BUCKETSIZE];
			lock[i] = 1;                // set lock status of each file to locked
			memset(ratio[i], 0, numThreads * sizeof(double));
		}
	}

	KmerDistributer::~KmerDistributer() {
		delete[] prefixSum;
		delete[] tmp;
		delete[] capacity;
		delete[] throughput;
		for (int i = 0; i < buckets.size(); i++) {
			delete[] buckets[i];
			delete[] ratio[i];
		}
	}

	void KmerDistributer::updateThroughput(const bool gpu, const uint32_t tId,
	                                       const double t) {

		if (gpu) {
			//printf("gpu hasher %u: update throughput to %f kmers/ms\n", tId, t);
			throughput[numThreadsCPU + tId] = t;
		} else {
			//printf("cpu hasher %u: update throughput to %f kmers/ms\n", tId, t);
			throughput[tId] = t;
		}
	}

	void KmerDistributer::updateCapacity(const bool gpu, const uint32_t tId,
	                                     const uint64_t cap) {
		if (gpu) {
			//printf("gpu hasher %u: update capacity to %u kmer\n", tId, cap);
			capacity[numThreadsCPU + tId] = cap;
		} else {
			//printf("cpu hasher %u: update capacity to %u kmer\n", tId, cap);
			//capacity[tId] = cap;
		}
		_totalCapacity += cap;
		//std::cout << "cap: " << cap  << "   " << _totalCapacity << std::endl;
		//printf("updateCapacity: cap= %lu   _totalCapacity= %lu\n", cap, _totalCapacity.load());

	}


	/*void KmerDistributer::updateUKmerRatio(const bool gpu, const uint32_t tId, const uint binkmernumber, const uint binukmernumber) {
		if(!tId && !gpu) {
			_ukmerNumber += binukmernumber;
			_kmerNumber += binkmernumber;
			_ukmerRatio = _kmerNumber ? ((double)_ukmerNumber) / _kmerNumber : 1;
		}
	}*/

	double KmerDistributer::getSplitRatio(const bool gpu, const uint32_t tId,
	                                     const uint_tfn curTempFileId) const {

		//return 1;

		// wait until updates are complete
		//while (lock[curTempFileId])
		//	usleep(10);

		return gpu ?
		       ratio[curTempFileId][numThreadsCPU + tId] :
		       ratio[curTempFileId][tId];
	}

	void KmerDistributer::updateFileInformation(const uint32_t curFileId, const uint32_t curRun, const uint32_t maxRunsPerFile,
	                                            const uint64_t kmersInFile) {
		//printf(">>>>>>>>>>>>>updateFileInformation!\n");

		// try to lock data structure
		//if (CAS(&lock[curFileId], 1, 2) != 1)
		//	return;

		const double eps = 1e-6;
		const uint32_t numThreads = numThreadsCPU + numThreadsGPU;

		// compute sum of all throughput
		double sum = 0;
		for (int i = 0; i < numThreads; i++) {
			//printf("thread %u has throughput %f\n", i, throughput[i]);
			sum += throughput[i];

			// break if any thread has not yet provieded throughput information
			if (fabs(throughput[i]) < eps) {
				sum = 0;
				break;
			}
		}

		/**
		 * Update the ratio of kmers from latest throughput and capacity
		 */

		// if some thread has not provided throughput information
		if (fabs(sum) < eps) {
			// distribute kmers equally over all threads
			for (int i = 0; i < numThreads; i++) {
				ratio[curFileId][i] = 1.0f / numThreads;
				//printf("thread %u becomes ratio of %f\n", i, ratio[curFileId][i]);
			}
		}
			// if all threads have provided throughput information
		else {

			// define the new ratio of kmers for each hasher thread
			for (int i = 0; i < numThreads; i++) {
				/* Version 1: Each Ratio is defined as average between throughput ratio and uniform distribution */
				//cpuRatio[i] = 0.5 * cpu_throughput[i] / sum + 0.5 / (numCPUHasherThreads + numGPUHasherThreads);
				/* Version 2: Each Ratio is defined as average between troughput ratio and old ratio */
				ratio[curFileId][i] = 0.5 * ratio[lastFileId][i]
				                      + 0.5 * throughput[i] / sum;

				/* Version 3: Each Ratio is defined as pure throughput ratio */
				//ratio[curFileId][i] = throughput[lastFileId][i] / sum;
				//printf("thread %u becomes ratio of %f\n", i, ratio[curFileId][i]);
			}
		}

		// Check whether any capacity constraint will be violated.
		int numPositiveCapacity = 0;
		for (int i = 0; i < numThreads; i++) {
			double maxRatio = (double) capacity[i] / (double) kmersInFile;
			tmp[i] = maxRatio - ratio[curFileId][i];
			if (tmp[i] > 0)
				numPositiveCapacity++;
			//printf("thread %u has diff of %f\n", i, tmp[i]);
		}

		for (int i = 0; i < numThreads; i++) {

			// while ratio constraint of thread i is violated and there are threads that could compensate
			int rnd = 0;
			while (rnd < 100 && tmp[i] < -eps && numPositiveCapacity > 0) {

				rnd++;

				//printf("while (tmp[i] < 0 && numPositiveCapacity > 0)\n");

				// try to redistribute an amount of kmers to other hasher threads
				/*printf(
						"capacity of thread %u is violated! redistribute a relative amount of %f kmers!\n",
						i, -tmp[i]);*/

				// try to redistribute uniformly to all threads with positive capacity
				double y = -tmp[i] / (double) numPositiveCapacity;

				for (int k = 0; tmp[i] < -eps && k < numThreads; k++) {

					// if thread k has still open capacity
					if (tmp[k] > eps) {

						double x = std::min(y, tmp[k]);
						ratio[curFileId][i] -= x;// ratio of thread i becomes smaller by x
						ratio[curFileId][k] += x;// ratio of thread k becomes larger by x
						tmp[i] += x;
						tmp[k] -= x;
						//printf("give %f to thread %u\n", x, k);
						if (tmp[k] <= eps)
							numPositiveCapacity--;
					}
				}
			}

			// if difference is still smaller than zero: exception!
			if (numPositiveCapacity <= 0 && tmp[i] < -eps)
				throw std::runtime_error(
						"gerbil::exception: system has not enough memory for this number of files. Try to increase the number of temporary files.\n");
		}

		/**
		 *  Update prefix sums
		 */
		int j = 0;
		double x = 0;
		for (int i = 0; i < numThreads; i++) {
			prefixSum[j] = x;
			x += ratio[curFileId][i];
			j++;
			//	printf("thread %u becomes final ratio of %f\n", i, ratio[curFileId][i]);
		}
		prefixSum[numThreads] = 1.0;

		/**
		 * Update Bucket table for the current file.
		 */
		uint32_t* bucket = buckets[curFileId];
		for(size_t i = 0; i < BUCKETSIZE; ++i)
			bucket[i] = NULL_BUCKET_VALUE;

		uint tempBucketSize = BUCKETSIZE / maxRunsPerFile;
		uint offset = curRun * tempBucketSize;

		if(curRun + 1 == maxRunsPerFile)
			tempBucketSize = BUCKETSIZE - offset;

		uint32_t threadId = 0;
		int i = 0;
		// for each hasher thread
		while (threadId < numThreads) {

			// for each bucket entry with corresponds to current hasher thread
			//std::cout << "tempBucketSize: " << tempBucketSize << "   " << (int)(prefixSum[bucketId + 1] * tempBucketSize) << std::endl;
			while (offset + i < BUCKETSIZE && i < prefixSum[threadId + 1] * tempBucketSize) {
				bucket[offset + i] = threadId;
				i++;
			}
			threadId++;
		}

#if false
		std::stringstream s;
		s << (int) curFileId << "  " << (int) curRun << "  [";
		for(size_t i = 0; i < BUCKETSIZE; ++i) {
			if(bucket[i] == NULL_BUCKET_VALUE)
				s << "N";
			else
				s << (int) bucket[i];
			s << ", ";
		}
		s << "]\n";
		std::cout << s.str() << std::flush;
#endif
		// unlock current file
		//lock[curFileId] = 0;

		lastFileId = curFileId;
	}

} /* namespace gerbil */



////////////////////////////////////////////////////////////////////////////////
// FILE 38/45: SequenceSplitter.cpp
// RELATIVE PATH: gerbil/SequenceSplitter.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * SequenceSplitter.cpp
 *
 *  Created on: 20.05.2015
 *      Author: marius
 */


#include "../../include/gerbil/SequenceSplitter.h"


#define SS_MMER_UNDEFINED 0x80000000
#define SS_BIN_UNDEFINED 0xffff
#define SS_MMER_VAL_UNDEFINED 0x80000000

gerbil::SequenceSplitter::SequenceSplitter(
		const uint32 &superBundlesNumber,					// number of SUperBundles
		SyncSwapQueueMPMC<ReadBundle>* readBundleSyncQueue,	// Queue with Bundles of reads
		const uint8 &splitterThreadsNumber,					// Number of SplitterThreads
		const uint32_t &k,									// size of k-mer
		const uint8 &m,										// Size of m-mer (minimizer)
		const uint_tfn &tempFilesNumber,					// Number of tempFiles
		const bool &norm
): 	_norm(norm), _k(k), _m(m), _tempFilesNumber(tempFilesNumber), _splitterThreadCount(splitterThreadsNumber),
	_readBundleSyncQueue(readBundleSyncQueue), _leftSuperBundles(NULL), _baseNumbers(0)
{
	_superBundleQueues = new SyncSwapQueueMPSC<SuperBundle>*[SB_WRITER_THREADS_NUMBER];
		for(uint i = 0; i < SB_WRITER_THREADS_NUMBER; ++i)
			_superBundleQueues[i] = new SyncSwapQueueMPSC<SuperBundle>(superBundlesNumber / SB_WRITER_THREADS_NUMBER);

	_splitterThreads = new std::thread*[_splitterThreadCount];

	uint32 mMerNumber = 1 << (2 *_m); 	// 4^m

	_mVal = new uint32[mMerNumber];
	_mToBin = new uint_tfn[mMerNumber];
}

gerbil::SequenceSplitter::~SequenceSplitter() {
	for(uint i = 0; i < SB_WRITER_THREADS_NUMBER; ++i)
		delete _superBundleQueues[i];
	delete[] _superBundleQueues;
	delete[] _splitterThreads;
	delete[] _mVal;
	delete[] _mToBin;
}


gerbil::SyncSwapQueueMPSC<gerbil::SuperBundle>** gerbil::SequenceSplitter::getSuperBundleQueues() {
	return _superBundleQueues;
}

uint32_t gerbil::SequenceSplitter::invMMer(const uint32_t &mmer){
	uint32 rev = 0;
	uint32 immer = ~mmer;
	for(uint32 i = 0 ; i < _m ; ++i)
	{
		rev <<= 2;
		rev |= immer & 0x3;
		immer >>= 2;
	}
	return rev;
}

// kmc2 strategy
bool gerbil::SequenceSplitter::isAllowed(uint32 mmer) {
	if(mmer > invMMer(mmer))
		return false;

	if(mmer == (0xaaaaaaaa >> (2 * (16 - _m + 2)))) 	// AAGGG..G
		return false;
	if(mmer== (0x55555555 >> (2 * (16 - _m + 2)))) 		// AACCC..C
		return false;

	for (uint32 j = 0; j < _m - 3; ++j)
		if ((mmer & 0xf) == 0) 							// AA inside
			return false;
		else
			mmer >>= 2;

	if ((mmer & 0xf) == 0)    							// *AA prefix
		return false;
	if (mmer == 0)           			 				// AAA prefix
		return false;
	if (mmer == 0x04)        							// ACA prefix
		return false;

	return true;
}

void gerbil::SequenceSplitter::detMMerHisto() {
	const uint32 mMersNumber = 1 << (2 * _m);

	// kmc2 strategy
	std::vector<std::pair<uint32_t,uint32_t>> kMerFrequencies;
	for(uint32 mmer = 0; mmer < mMersNumber; ++mmer)
		kMerFrequencies.push_back(std::make_pair(isAllowed(mmer) ? mmer : 0xffffffffu, mmer));

	std::sort(kMerFrequencies.begin(), kMerFrequencies.end());
	uint32 rank = 0;
	for (std::vector<std::pair<uint32_t,uint32_t>>::iterator it = kMerFrequencies.begin() ; it != kMerFrequencies.end(); ++it) {
		_mVal[it->second] = rank++;
	}

	// pyramid-shaped distribution
	uint32 bfnx2 = 2 * _tempFilesNumber;
	uint32 mMN = mMersNumber - mMersNumber % bfnx2;
	int32 p = mMN / bfnx2;
	for(uint32 i = 0; i < mMersNumber; ++i)
		if(_mVal[i] < mMN){
			int32 d = _mVal[i] / bfnx2;
			int32 m = (_mVal[i] + d * bfnx2 / p) % bfnx2;
			int32 x = m - (int32)_tempFilesNumber;
			_mToBin[i] = x < 0 ? -x - 1 : x;
		}
		else
			_mToBin[i] = _tempFilesNumber - 1 - (_mVal[i] % _tempFilesNumber);
}

void gerbil::SequenceSplitter::process() {
	// calculate statistics
	detMMerHisto();

	_leftSuperBundles = new SuperBundle**[_tempFilesNumber];
	for(uint i(0); i < _tempFilesNumber; ++i)
		_leftSuperBundles[i] = new SuperBundle*[_splitterThreadCount];

	// split reads to s-mers
	for(uint i = 0; i < _splitterThreadCount; ++i)
		_splitterThreads[i] = new std::thread([this](uint id){
			processThread(id);
		}, i);
}

void gerbil::SequenceSplitter::join() {
	for(uint i = 0; i < _splitterThreadCount; ++i) {
		_splitterThreads[i]->join();
		delete _splitterThreads[i];
	}

	SuperBundle* lastSuperBundle;

	// merge left superbundles
	for(uint_tfn tempFileId(0); tempFileId < _tempFilesNumber; ++tempFileId) {
		lastSuperBundle = _leftSuperBundles[tempFileId][0];
		// merge all superbundles for unique file
		for(size_t tId(1); tId < _splitterThreadCount; ++tId) {
			// copy low to big
			if(lastSuperBundle->getSize() < _leftSuperBundles[tempFileId][tId]->getSize())
				std::swap(lastSuperBundle, _leftSuperBundles[tempFileId][tId]);
			// merge
			if(!lastSuperBundle->merge(*_leftSuperBundles[tempFileId][tId])) {
				// store at fail
				lastSuperBundle->finalize();
				if(!lastSuperBundle->isEmpty())
					_superBundleQueues[tempFileId % SB_WRITER_THREADS_NUMBER]->swapPush(lastSuperBundle);
				std::swap(lastSuperBundle, _leftSuperBundles[tempFileId][tId]);
			}
		}
		// store last superbundle
		lastSuperBundle->finalize();
		if(!lastSuperBundle->isEmpty())
			_superBundleQueues[tempFileId % SB_WRITER_THREADS_NUMBER]->swapPush(lastSuperBundle);
	}

	// finalize all queues
	for(uint i = 0; i < SB_WRITER_THREADS_NUMBER; ++i)
		_superBundleQueues[i]->finalize();

	// free memory
	for(uint_tfn tempFileId(0); tempFileId < _tempFilesNumber; ++tempFileId) {
		for(size_t tId(1); tId < _splitterThreadCount; ++tId)
			delete _leftSuperBundles[tempFileId][tId];
		delete[] _leftSuperBundles[tempFileId];
	}
	delete[] _leftSuperBundles;
}

void gerbil::SequenceSplitter::print() {
	printf("number of bases        : %12lu\n", _baseNumbers.load());
}

//private

/*
 * adds a s-mer to the corresponding SuperBundle
 * if necessary, the SuperBundle is stored in the queue
 */
#define SS_SAVE_S_MER {																								\
	curTempFileId = bins[min_val_pos];																				\
	if(!curSuperBundles[curTempFileId]->add(rb->data + i - smer_c - _k + 1, smer_c + _k - 1, _k)) {					\
		curSuperBundles[curTempFileId]->finalize();																	\
		IF_MESS_SEQUENCESPLITTER(sw.hold();)																		\
		_superBundleQueues[curTempFileId % SB_WRITER_THREADS_NUMBER]->swapPush(curSuperBundles[curTempFileId]);		\
		IF_MESS_SEQUENCESPLITTER(sw.proceed();)																		\
		curSuperBundles[curTempFileId]->tempFileId = curTempFileId;													\
		curSuperBundles[curTempFileId]->add(rb->data + i - smer_c - _k + 1, smer_c + _k - 1, _k);					\
	}}

/*
 * 0x0 => A, a
 * 0x1 => C, c
 * 0x2 => G, g
 * 0x3 => T, t
 * 0x4 => 'N', 'n', '.'
 * 0x5 => 'E' (end of line)
 * 0xf => others (Error)
 */
const gerbil::byte baseToByteA[256] = {
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0x4, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0x0, 0xf, 0x1, 0xf, 0x5, 0xf, 0x2, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0x4, 0xf,
		0xf, 0xf, 0xf, 0xf, 0x3, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0x0, 0xf, 0x1, 0xf, 0xf, 0xf, 0x2, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0x4, 0xf,
		0xf, 0xf, 0xf, 0xf, 0x3, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf,
		0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf, 0xf
};

void gerbil::SequenceSplitter::processThread(const uint &id) {
	IF_MESS_SEQUENCESPLITTER(
		StopWatch sw(CLOCK_THREAD_CPUTIME_ID);
		sw.start();
	)
	ReadBundle* rb = new ReadBundle;
	uint32 rc;

	byte* reads_p_end;
	byte* cur_p;
	byte cur;
	uint32 mmer;
	uint32 inv_mmer;

	uint32 m_mask = 0;
	for(uint i = 0; i < _m; ++i)
		m_mask = (m_mask << 2) | 0x3;

	const byte inv[4] = {0x3, 0x2, 0x1, 0x0};

	uint32* bins = new uint32[READ_BUNDLE_SIZE_B];
	uint32* bins_p;
	uint32* mmerval = new uint32[READ_BUNDLE_SIZE_B];
	uint32* mmerval_p;
	uint32 reads_size;
	uint32 mmer_min;

	uint64 baseNumbers(0);


	byte ic;

	SuperBundle** curSuperBundles = new SuperBundle*[_tempFilesNumber];
	for(uint_tfn i = 0; i < _tempFilesNumber; ++i) {
		curSuperBundles[i] = new SuperBundle();
		curSuperBundles[i]->tempFileId = i;
	}

	while(_readBundleSyncQueue->swapPop(rb)) {
#ifdef DEB_SS_LOG_RB
		rb->print();
#endif
		rc = *(rb->readsCount);
		reads_size = *(rb->readOffsets - rc);
		reads_p_end = rb->data + reads_size;
		cur_p = rb->data;
		ic = _m;
		mmer = 0;
		inv_mmer = 0;
		mmerval_p = mmerval;
		bins_p = bins;
		// save mmer values
		for(; cur_p < reads_p_end; ++cur_p, ++mmerval_p, ++bins_p) {
			*cur_p = (cur = baseToByteA[*cur_p]);
			if(ic)
				--ic;
			if(cur < (byte)0x4) {
				mmer = ((mmer << 2) | cur) & m_mask;
				inv_mmer = (inv_mmer >> 2) | (inv[cur] << (2*(_m-1)));
				++baseNumbers;
			}
			else {
				ic = _m;
			}
			if(ic) {
				*mmerval_p = SS_MMER_VAL_UNDEFINED;
				*bins_p = SS_BIN_UNDEFINED;
			}
			else {
				mmer_min = (!_norm || mmer < inv_mmer) ? mmer : inv_mmer;
				*mmerval_p = _mVal[mmer_min];
				*bins_p = _mToBin[mmer_min];
			}

		}

		//
		uint32 min_val = SS_MMER_VAL_UNDEFINED;
		uint32 min_val_pos = 0;
		uint cur_val;
		int32 smer_c = (uint32) _m - _k;
		uint_tfn curTempFileId;

		for(uint32 i(_m - 1); i < reads_size; ++i) {
			cur_val = mmerval[i];


			if(cur_val == SS_MMER_VAL_UNDEFINED) {
				// completed s-mer --> undefined minimizer (e.g. end of read)
				// save the last smer
				if(smer_c > 0) {
					SS_SAVE_S_MER;
				}
				smer_c = _m - _k;
				if(rb->data[i] > (byte)0x3) {
					// jump
					i += _m - 1;
				}

				min_val = SS_MMER_VAL_UNDEFINED;
			}
			else if(min_val == SS_MMER_VAL_UNDEFINED) {
				// beginning of a new s-mer
				min_val = cur_val;
				min_val_pos = i;
				++smer_c;
			}
			else if(min_val == cur_val) {
				// extended s-mer --> equal minimizer
				min_val_pos = i;
				++smer_c;
			}
			else if(cur_val < min_val) {
				// extended s-mer --> better minimizer, but same bin
				// completed s-mer --> better minimizer
				if(smer_c > 0 && bins[min_val_pos] != bins[i]) {
					// save the last s-mer
					SS_SAVE_S_MER;
					smer_c = 1;
				}
				else
					++smer_c;
				min_val = cur_val;
				min_val_pos = i;
			}
			else if(i - min_val_pos > _k - _m || smer_c > 512) {
			//else if(i - min_val_pos > _k - _m) {
				// completed s-mer --> minimizer is out of range
				// save last s-mer
				if(smer_c > 0) {
					SS_SAVE_S_MER;
					smer_c = 1;
				}
				else
					++smer_c;
				min_val = cur_val;
				min_val_pos = i;
				for(uint x = _k - _m; x > 0 ; --x)
					if(mmerval[i - x] < min_val) {
						min_val = mmerval[i - x];
						min_val_pos = i - x;
					}
			}
			else {
				// extended s-mer --> current minimizer is still the best
				++smer_c;
			}
		}
		rb->clear();
	}

	_baseNumbers += baseNumbers;

	for(uint_tfn i = 0; i < _tempFilesNumber; ++i)
		_leftSuperBundles[i][id] = curSuperBundles[i];

	// free memory
	delete rb;
	delete[] bins;
	delete[] mmerval;
	delete[] curSuperBundles;


	IF_MESS_SEQUENCESPLITTER(
		sw.stop();
		printf("splitter[%2u]: %.3f s\n", id, sw.get_s());
	)

}



////////////////////////////////////////////////////////////////////////////////
// FILE 39/45: SuperReader.cpp
// RELATIVE PATH: gerbil/SuperReader.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * SuperReader.cpp
 *
 *  Created on: 07.06.2015
 *      Author: marius
 */

#include "../../include/gerbil/SuperReader.h"

gerbil::SuperReader::SuperReader(
		const uint32 &superBundlesNumber,
		TempFile *tempFiles,
		const uint_tfn &tempFilesNumber,
		KmerDistributer *distributor
) : _syncSwapQueue(superBundlesNumber), _distributor(distributor) {
	_tempFiles = tempFiles;
	_tempFilesNumber = tempFilesNumber;
	_processThread = NULL;
	_tempFilesOrder = new uint_tfn[_tempFilesNumber];
}

gerbil::SuperReader::~SuperReader() {
	delete[] _tempFiles;
	delete[] _tempFilesOrder;
}

gerbil::uint_tfn *gerbil::SuperReader::getTempFilesOrder() {
	return _tempFilesOrder;
}

void gerbil::SuperReader::processThread() {
	IF_MESS_SUPERREADER(
			StopWatch sw;
			sw.start();
	)

	SuperBundle *sb = new SuperBundle;
	std::vector<std::pair<uint32_t, uint32_t>> binFileOrder;
	for (uint_tfn tempFileId(0); tempFileId < _tempFilesNumber; ++tempFileId)
		binFileOrder.push_back(
				std::make_pair(_tempFiles[tempFileId].getKMersNumber(),
				               tempFileId));

	std::sort(binFileOrder.begin(), binFileOrder.end());

	std::sort(binFileOrder.begin(), binFileOrder.begin() + _tempFilesNumber / 4,
	          std::greater<std::pair<uint32_t, uint32_t>>());

	uint i = 0;
	for (std::vector<std::pair<uint32_t, uint32_t>>::iterator it =
			binFileOrder.begin(); it != binFileOrder.end(); ++it)
		_tempFilesOrder[i++] = it->second;

	_distributor->waitUntilRdy();

	for (std::vector<std::pair<uint32_t, uint32_t>>::iterator it =
			binFileOrder.begin(); it != binFileOrder.end(); ++it) {
		uint_tfn tempFileId = it->second;

		if (!_tempFiles[tempFileId].isEmpty()) {
			double ukmerRatio = _distributor->getUkmerRatio();
			if(ukmerRatio == 0)
				_tempFiles[tempFileId].initNumberOfRuns();
			else
				_tempFiles[tempFileId].calcNumberOfRuns(ukmerRatio, (uint64_t) (_distributor->getTotalCapacity() * FILL_MAX));
			//std::printf("runs[%3u]: %6u\n", tempFileId, _tempFiles[tempFileId].getNumberOfRuns());
			for(uint tempRun = 0; tempRun < _tempFiles[tempFileId].getNumberOfRuns(); ++tempRun) {
				_tempFiles[tempFileId].openR();
				//std::cout << "fid: " << tempFileId << "  runId: " << tempRun << std::endl;
				while (_tempFiles[tempFileId].read(sb)) {
					sb->tempFileId = tempFileId;
					sb->tempFileRun = tempRun;
					IF_MESS_SUPERREADER(sw.hold();)
					_syncSwapQueue.swapPush(sb);
					IF_MESS_SUPERREADER(sw.proceed();)
				}
				if(tempRun + 1 < _tempFiles[tempFileId].getNumberOfRuns())
					_tempFiles[tempFileId].reset();
				else
					_tempFiles[tempFileId].close();
			}
		}
		_tempFiles[tempFileId].remove();
	}
	_syncSwapQueue.finalize();

	delete sb;

	IF_MESS_SUPERREADER(
			sw.stop();
			printf("time SuperReader: %.3f s\n", sw.get_s());
	)
}

void gerbil::SuperReader::process() {
	_processThread = new std::thread([this] {
		IF_DEB(printf("SuperReader start...\n"));
		IF_DEB(DEB_startThreadClock());

		processThread();

		IF_DEB(DEB_stopThreadClock("SuperReader"));
	});
}

void gerbil::SuperReader::join() {
	_processThread->join();
	delete _processThread;
}

gerbil::SyncSwapQueueSPMC<gerbil::SuperBundle> *gerbil::SuperReader::getSuperBundleQueue() {
	return &_syncSwapQueue;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 40/45: SuperWriter.cpp
// RELATIVE PATH: gerbil/SuperWriter.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * SuperWriter.cpp
 *
 *  Created on: 20.05.2015
 *      Author: marius
 */

#include "../../include/gerbil/SuperWriter.h"

gerbil::SuperWriter::SuperWriter(std::string pTempFolder,
		SyncSwapQueueMPSC<SuperBundle>** superBundleQueues,
		const uint_tfn &tempFilesNumber, const uint64 &maxBufferSize) :
		_superBundleQueues(superBundleQueues), _tempFilesNumber(
				tempFilesNumber), _maxBufferSize(maxBufferSize), _processThreads(
		NULL), _superBundlesNumber(0), _tempFilesFilledSize(0), _sMersNumber(0), _kMersNumber(
				0) {
	// open all temp files
	std::string tempPathName;
	_tempFiles = new TempFile[_tempFilesNumber];
	for (uint_tfn tempFileId = 0; tempFileId < _tempFilesNumber; ++tempFileId) {
		tempPathName = pTempFolder + "temp" + std::to_string(tempFileId)
				+ ".bin";
		if (!_tempFiles[tempFileId].openW(tempPathName)) {
			std::cerr << "unable to create temp File '" << tempPathName << "'"
					<< std::endl;
			exit(1);
		}
	}

	_processThreads = new std::thread*[SB_WRITER_THREADS_NUMBER];
}

gerbil::SuperWriter::~SuperWriter() {
	//delete[] _tempFiles;
	// _tempFiles is been deleted in SuperReader.cpp
}

#define storeSB(sb) {												\
	_tempFilesFilledSize += sb->getSize();							\
	_kMersNumber += sb->kMerNumber;									\
	_sMersNumber += sb->sMerNumber;									\
	++_superBundlesNumber;											\
	if(!_tempFiles[sb->tempFileId].write(sb)) {						\
		std::cerr << "write super-mers to temp-file failed" << std::endl;		\
		exit(74);													\
	}																\
	sb->clear();													\
}

#define storeSB2(sb) {												\
	tempFilesFilledSize += sb->getSize();							\
	kMersNumber += sb->kMerNumber;									\
	sMersNumber += sb->sMerNumber;									\
	++superBundlesNumber;											\
	if(!_tempFiles[sb->tempFileId].write(sb)) {						\
		std::cerr << "write super-mers to temp-file failed" << std::endl;		\
		exit(74);													\
	}																\
	sb->clear();													\
}

void gerbil::SuperWriter::process() {
	for (uint i = 0; i < SB_WRITER_THREADS_NUMBER; i++)
		_processThreads[i] =
				new std::thread([this](uint64 tId) {
					IF_MESS_SUPERWRITER(
							StopWatch sw;
							sw.start();
					)

					uint64 n = 0; uint64 s = 0;

// best first
#if false
						{
							printf("------------->_maxBufferSize: %7lu\n", _maxBufferSize);
							SuperBundleConcatenator superBundleConcatenator(_tempFilesNumber, _maxBufferSize);
							SuperBundle* sb = new SuperBundle;
							while(true) {
								// fill SuperBundleConcatenator
								while(superBundleConcatenator.notFull() && _superBundleQueue->swapPop_nl(sb))
								superBundleConcatenator.swapPush(sb);
								// wait for at least one item
								if(superBundleConcatenator.isEmpty()) {
									IF_MESS_SUPERWRITER(sw.hold();)
									if(_superBundleQueue->swapPop(sb)) {
										IF_MESS_SUPERWRITER(sw.proceed();)
										superBundleConcatenator.swapPush(sb);
									}
									else {
										IF_MESS_SUPERWRITER(sw.proceed();)
										break;
									}
								}
								// store 1 stack
								while(superBundleConcatenator.notEmpty()) {
									superBundleConcatenator.swapPop(sb);
									storeSB(sb);
									++s;
								}
								++n;
#ifdef SWB_HEAP
						superBundleConcatenator.updateHeap();
#endif
					}
					delete sb;
				}
#endif

// with greedy
#if false
						SuperBundle* esb;
						SuperBundle* emptySuperBundles[_maxBufferSize];
						SuperBundle** emptySuperBundles_last = emptySuperBundles;

						for(uint64 i(0); i < _maxBufferSize; ++i)
						*(emptySuperBundles_last++) = new SuperBundle();

						esb = *(--emptySuperBundles_last);

						queue<SuperBundle*> superBundleBuffer[_tempFilesNumber];

						size_t p = 0;

						uint64 c(0);

						while(true/*!_superBundleQueue->isFinalized()*/) {
							while(emptySuperBundles_last > emptySuperBundles && _superBundleQueue->swapPop_nl(esb)) {
								superBundleBuffer[esb->tempFileId].push(esb);
								esb = *(--emptySuperBundles_last);
								++c;
								//printf("push\n");
							}
							if(!c && emptySuperBundles_last > emptySuperBundles) {
								IF_MESS_SUPERWRITER(sw.hold();)
								if(_superBundleQueue->swapPop(esb)) {
									IF_MESS_SUPERWRITER(sw.proceed();)
									//printf("wait...\n");
									superBundleBuffer[esb->tempFileId].push(esb);
									esb = *(--emptySuperBundles_last);
									++c;
									//printf("push\n");
									//printf("wait res=%lu\n", c);
								}
								else {
									IF_MESS_SUPERWRITER(sw.proceed());
									break;
								}
							}
							if(c) {
								queue<SuperBundle*>* sbbq;
								while((sbbq = superBundleBuffer + (p++ % _tempFilesNumber))->empty());
								//uint64 x = 0;
								while(!sbbq->empty()) {
									//++x;
									SuperBundle* sb = sbbq->front();
									sbbq->pop();
									storeSB(sb);
									*(emptySuperBundles_last++) = sb;
									--c;
									//printf("pop\n");
									++s;
								}
								++n;
								//if(x) printf("%4lu --> %4lu / %4lu   : %7lu", (p-1)% _tempFilesNumber, x, c, _superBundlesNumber);
								//putchar('\n');
							}
						}
						//printf("finalized!\n");
						/*for(size_t i(0); i < _tempFilesNumber; ++i) {
						 queue<SuperBundle*>* sbbq = superBundleBuffer + i;
						 while(!sbbq->empty()) {
						 SuperBundle* sb = sbbq->front();
						 sbbq->pop();
						 storeSB(sb);
						 --c;
						 ++s;
						 delete sb;
						 }
						 ++n;
						 }*/

						delete esb;
						while(emptySuperBundles_last > emptySuperBundles) {
							esb = *(--emptySuperBundles_last);
							delete esb;
						}
#endif

// default
#if false
						SuperBundle* sb = new SuperBundle;
						// swappop all superbundles from queue
						IF_MESS_SUPERWRITER(sw.hold();)
						while(_superBundleQueue->swapPop(sb)) {
							IF_MESS_SUPERWRITER(sw.proceed();)
							storeSB(sb);
							++n;
							++s;
							IF_MESS_SUPERWRITER(sw.hold();)
						}
						IF_MESS_SUPERWRITER(sw.proceed();)
						delete sb;
#endif

						// multifile
#if true

						uint64 tempFilesFilledSize = 0;
						uint64 kMersNumber = 0;
						uint64 sMersNumber = 0;
						uint64 superBundlesNumber = 0;
						SuperBundle* sb = new SuperBundle;
						// swappop all superbundles from queue
						IF_MESS_SUPERWRITER(sw.hold();)
						SyncSwapQueueMPSC<SuperBundle>& superBundleQueue = *_superBundleQueues[tId];

						// greedy buffering
#if false
						SuperBundle* esb;
						SuperBundle* emptySuperBundles[_maxBufferSize];
						SuperBundle** emptySuperBundles_last = emptySuperBundles;

						// max buffer size for a single write operation
						const uint64 maxPartBufferSize = 64 * 1024 * 1024;// 64MB
						char* buffer;
						buffer = new char[maxPartBufferSize];

						// initialize empty buffer
						for(uint64 i(0); i < _maxBufferSize; ++i)
						*(emptySuperBundles_last++) = new SuperBundle();

						esb = *(--emptySuperBundles_last);

						// buffer queues
						std::queue<SuperBundle*> superBundleBuffer[_tempFilesNumber];

						size_t p = 0;

						uint64 c(0);
						while(true) {
							// transfer superbundles from main queue to buffer queues
							while(emptySuperBundles_last > emptySuperBundles && superBundleQueue.swapPop_nl(esb)) {
								superBundleBuffer[esb->tempFileId].push(esb);
								esb = *(--emptySuperBundles_last);
								++c;
							}
							// wait for at least 1 superbundle (or break loop)
							if(!c && emptySuperBundles_last > emptySuperBundles) {
								IF_MESS_SUPERWRITER(sw.hold();)
								if(superBundleQueue.swapPop(esb)) {
									IF_MESS_SUPERWRITER(sw.proceed();)
									//printf("wait...\n");
									superBundleBuffer[esb->tempFileId].push(esb);
									esb = *(--emptySuperBundles_last);
									++c;
								}
								else {
									IF_MESS_SUPERWRITER(sw.proceed());
									break;
								}
							}
							if(c) {
								std::queue<SuperBundle*>* sbbq;
								while((sbbq = superBundleBuffer + (p++ % _tempFilesNumber))->empty());
								uint64 curBufferSize = 0;
								uint64 smers = 0;
								uint64 kmers = 0;
								uint64 fill = 0;
								uint64 tempId = sbbq->front()->tempFileId;
								while(!sbbq->empty() && curBufferSize + SUPER_BUNDLE_DATA_SIZE_B <= maxPartBufferSize) {
									//++x;
									SuperBundle* sb = sbbq->front();
									sbbq->pop();

									tempFilesFilledSize += sb->getSize();
									kmers += sb->kMerNumber;
									smers += sb->sMerNumber;
									fill += sb->getSize();
									++superBundlesNumber;
									memcpy(buffer + curBufferSize, sb->data,SUPER_BUNDLE_DATA_SIZE_B);
									curBufferSize += SUPER_BUNDLE_DATA_SIZE_B;
									sb->clear();

									*(emptySuperBundles_last++) = sb;
									--c;
									++s;
								}
								kMersNumber += kmers;
								sMersNumber += smers;
								if(!_tempFiles[tempId].write(buffer, curBufferSize, smers, kmers, fill)) {
									std::cerr << "write buffered super-mers to temp-file failed" << std::endl;
									exit(75);
								}

								++n;
							}

						}

						delete esb;
						while(emptySuperBundles_last > emptySuperBundles) {
							esb = *(--emptySuperBundles_last);
							delete esb;
						}

						delete[] buffer;

#endif

						// default
#if true
						while(superBundleQueue.swapPop(sb)) {
							IF_MESS_SUPERWRITER(sw.proceed();)
							storeSB2(sb);
							++n;
							++s;
							IF_MESS_SUPERWRITER(sw.hold();)
						}
#endif

						__sync_add_and_fetch(&_tempFilesFilledSize, tempFilesFilledSize);
						__sync_add_and_fetch(&_kMersNumber, kMersNumber);
						__sync_add_and_fetch(&_sMersNumber, sMersNumber);
						__sync_add_and_fetch(&_superBundlesNumber, superBundlesNumber);

						IF_MESS_SUPERWRITER(sw.proceed();)
						delete sb;
#endif

						//printf(">>>>>%5.2f\n", (double)s / n);

						IF_DEB(printf("close files\n"));
						// close all temp files
						for(uint_tfn tempFileId(0); tempFileId < _tempFilesNumber; ++tempFileId)
						if(tempFileId % SB_WRITER_THREADS_NUMBER == tId)
						_tempFiles[tempFileId].close();
						IF_MESS_SUPERWRITER(
								sw.stop();
								printf("time SuperWriter: %.3f s\n", sw.get_s());
						)
					}, i);
}

gerbil::TempFile* gerbil::SuperWriter::getTempFiles() {
	return _tempFiles;
}

void gerbil::SuperWriter::join() {
	for (uint i = 0; i < SB_WRITER_THREADS_NUMBER; ++i) {
		_processThreads[i]->join();
		delete _processThreads[i];
	}IF_DEB(printf("superWriter is rdy...\n"));
}

void gerbil::SuperWriter::print() {
	printf("number of superbundles : %12lu\n", _superBundlesNumber);
	printf("size of temp file      : % 12.3f MB (%5.3f MB, %3.1f%% belegt)\n",
			(double) _superBundlesNumber * (SUPER_BUNDLE_DATA_SIZE_B / 1024)
					/ 1024, (double) _tempFilesFilledSize / 1024 / 1024,
			((double) _tempFilesFilledSize)
					/ ((double) SUPER_BUNDLE_DATA_SIZE_B * _superBundlesNumber)
					* 100);
	printf("number of s-mers       : %12lu\n", _sMersNumber);
	printf("number of k-mers       : %12lu\n", _kMersNumber);
}




////////////////////////////////////////////////////////////////////////////////
// FILE 41/45: TempFile.cpp
// RELATIVE PATH: gerbil/TempFile.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * TempFile.cpp
 *
 *  Created on: 06.06.2015
 *      Author: marius
 */

#include "../../include/gerbil/TempFile.h"
#include <errno.h>

using namespace std;

gerbil::uint_tfn gerbil::TempFile::__nextId = 0;

gerbil::TempFile::TempFile()
		: _size(0),
		  _file(NULL),
		  _filled(0),
		  _kmers(0),
		  _smers(0),
		  _ukmers(0),
		  _filename(""),
		  _numberOfRuns(0) {
	_id = __nextId++;
}

gerbil::TempFile::~TempFile() {

}

// open file (write mode)
bool gerbil::TempFile::openW(const std::string filename) {
	_filename = filename;
	// remove old Files
	std::remove(_filename.c_str());
	_file = fopen(_filename.c_str(), "wb");
	if (!_file) {
		perror(_filename.c_str());
		printf("Error %d \n", errno);
		return false;
	}
	setbuf(_file, NULL);
	return true;
}

// open file (read mode)
bool gerbil::TempFile::openR() {
	_file = fopen(_filename.c_str(), "rb");
	if (!_file)
		return false;
	setbuf(_file, NULL);
	return true;
}

// remove old file
bool gerbil::TempFile::remove() {
	return std::remove(_filename.c_str()) != 0;
}

void gerbil::TempFile::reset() {
	rewind(_file);
}

bool gerbil::TempFile::write(SuperBundle *superBundle) {
	_size += SUPER_BUNDLE_DATA_SIZE_B;
	_smers += superBundle->sMerNumber;
	_kmers += superBundle->kMerNumber;
	_filled += superBundle->getSize();
	return fwrite((char *) superBundle->data, 1, SUPER_BUNDLE_DATA_SIZE_B, _file) == SUPER_BUNDLE_DATA_SIZE_B;
}

bool gerbil::TempFile::write(char *data, const uint64 &size, const uint64 &smers, const uint64 &kmers,
                             const uint64 &filled) {
	_size += size;
	_smers += smers;
	_kmers += kmers;
	_filled += filled;
	return fwrite((char *) data, 1, size, _file) == size;
}

bool gerbil::TempFile::read(SuperBundle *superBundle) {
	return fread(superBundle->data, 1, SUPER_BUNDLE_DATA_SIZE_B, _file) == SUPER_BUNDLE_DATA_SIZE_B;
}

bool gerbil::TempFile::isEmpty() {
	return !_size;
}

void gerbil::TempFile::close() {
	if (_file)
		fclose(_file);
}

void gerbil::TempFile::fprintStat(FILE *file) const {
	fprintf(file, "%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\n", _id, _smers, _kmers, _ukmers, _size, _filled, _numberOfRuns);
	//printf("%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\n", _id, _smers, _kmers, _ukmers, _size, _filled, _numberOfRuns);
}

void gerbil::TempFile::loadStats(string path, FILE *file) {
	if (!fscanf(file, "%lu\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\n", &_id, &_smers, &_kmers, &_ukmers, &_size, &_filled, &_numberOfRuns)) {
		cerr << "binStatFile in " << path << " is corrupted" << endl;
		exit(1);
	}
	_ukmers = 0;
	_filename = path + "temp" + to_string(_id) + ".bin";
}



////////////////////////////////////////////////////////////////////////////////
// FILE 42/45: debug.cpp
// RELATIVE PATH: gerbil/debug.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * debug.cpp
 *
 *  Created on: 20.05.2015
 *      Author: marius
 */

#include "../../include/gerbil/debug.h"

void gerbil::printChars(char* const a, const uint32_t &l) {
	char s[l+1];
	std::copy(a, a+l, s);
	s[l] = '\0';
	std::printf("%s", s);
}

void gerbil::printCharsN(char* const a, const uint32_t &l) {
	char s[l+1];
	std::copy(a, a+l, s);
	s[l] = '\0';
	std::printf("%s\n", s);
}

void gerbil::printByteCodedSeq(const unsigned char* a, const unsigned int &l) {
	char c[4] = {'A', 'C', 'G', 'T'};
	char s[l+1];
	s[l] = '\0';
	for(uint i = 0; i < l; i++)
		s[i] = c[a[i >> 2] & 0x3];
	std::printf("%s", s);
}

void gerbil::printByteCodedSeqN(unsigned char* a, const unsigned int &l) {
	char c[4] = {'A', 'C', 'G', 'T'};
	char s[l+1];
	s[l] = '\0';
	for(uint i = 0; i < l; i++)
		s[i] = c[(a[i >> 2] >> (2 * (3 - (i & 0x3)))) & 0x3];
	std::printf("%s\n", s);
}

char* gerbil::getByteCodedSeq(const unsigned char* a, const unsigned int &l) {
	char c[4] = {'A', 'C', 'G', 'T'};
	char* s = new char[l+1];
	s[l] = '\0';
	for(uint i = 0; i < l; i++)
		s[i] = c[(a[i >> 2] >> (2 * (3 - (i & 0x3)))) & 0x3];
	return s;
}

char* gerbil::getInt32CodedSeq(const unsigned int &a, const unsigned int &l) {
	char c[4] = {'A', 'C', 'G', 'T'};
	char* s = new char[l+1];
	s[l] = '\0';
	for(uint i(0); i <l; i++)
		s[i] = c[(a >> (2 * (l - i - 1))) & 0x3];
	return s;
}

void gerbil::printInt32CodedSeq(const unsigned int &a, const unsigned int &l) {
	char c[4] = {'A', 'C', 'G', 'T'};
	char s[l+1];
	s[l] = '\0';
	for(uint i(0); i <l; i++)
		s[i] = c[(a >> (2 * (l - i - 1))) & 0x3];
	std::printf("%s", s);
}


void gerbil::printByteCodedSeqNT(unsigned char* a, const unsigned int &l, const unsigned int &t) {
	char c[4] = {'A', 'C', 'G', 'T'};
	char s[l+1+t];
	s[l+t] = '\0';
	for(uint i = 0; i < t; i++)
		s[i] = ' ';
	for(uint i = 0; i < l; i++)
		s[i+t] = c[(a[i >> 2] >> (2 * (3 - (i & 0x3)))) & 0x3];
	std::printf("%s\n", s);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 43/45: gerbil.cpp
// RELATIVE PATH: gerbil/gerbil.cpp
////////////////////////////////////////////////////////////////////////////////


#include "../../include/gerbil/Application.h"

using namespace gerbil;

int main(int argc, char** argv) {

	//Application
	Application application;
	application.process(argc, argv);

	return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 44/45: global.cpp
// RELATIVE PATH: gerbil/global.cpp
////////////////////////////////////////////////////////////////////////////////

//
// Created by rechner on 7/18/17.
//

#include "../../include/gerbil/global.h"
#include "../../include/gerbil/config.h"

namespace gerbil {

	bool verbose = DEF_VERBOSE;

}


////////////////////////////////////////////////////////////////////////////////
// FILE 45/45: toFasta.cpp
// RELATIVE PATH: gerbil/toFasta.cpp
////////////////////////////////////////////////////////////////////////////////

//
// Created by rechner on 5/9/17.
//

#include <iostream>
#include <fstream>
#include <string>
#include <cstring>

using namespace std;

// type definitions
typedef unsigned char byte;
typedef unsigned int uint32;

// prints some info
void printHelp() {
	cout << "\ttoFasta <input> <k> [<output>]" << endl;
}

int main(int argc, char** argv) {
	// check the number or parameters
	if(argc < 3 || argc > 4) {
		printHelp();
		return 1;
	}

	// get the parameters
	const string inFilePath(argv[1]);
	const uint32 k = stoi(argv[2]);
	const string outFilePath(argc == 4 ? argv[3] : "");

	// number of bytes per kmer
	const size_t kMerSize_B = (k + 3) / 4;

	// convert two bits to a single base
	const char c[4] = {'A', 'C', 'G', 'T'};

	// the k-mer string
	char kmerSeq[k + 1]; kmerSeq[k] = '\0';

	// files
	FILE* inFile  = NULL;
	FILE* outFile = NULL;

	// open input file
	inFile = fopen ( inFilePath.c_str(), "rb" );

	// check the successful opening of the file
	if(!inFile){
		cerr << "ERROR: Opening the input file '" << inFilePath << "' failed" << endl;
		return 2;
	}

	// get size of input file
	fseek(inFile, 0, SEEK_END);
	const size_t fileSize = ftell(inFile);
	fseek(inFile, 0, SEEK_SET);

	// remaining bytes, which have not been read
	size_t remainingBytes = fileSize;

	if(argc == 4) {
		// open output file
		outFile = fopen ( outFilePath.c_str(), "w+" );

		// check the successful creation of the file
		if(!outFile){
			cerr << "Error: The creation of the output file '" << outFilePath << "' has failed" << endl;
			return 23;
		}
	}

	// print a summary
	printf("input file  : '%s' (%lu B)\n", inFilePath.c_str(), fileSize);
	if(outFile)
		printf("output file : '%s'\n", outFilePath.c_str());
	printf("k           : %u\n", k);
	printf("start converting to FASTA...\n");

	// minimum number of remaining bytes of the buffer (additionally for overlaps)
	size_t minRemBufferBytes = kMerSize_B + 4;

	const size_t bufferSize = 32 * 1024;          // size of the buffer
	size_t bufferOffset     = 0;                  // buffer offset (remaining unused bytes from last turn)
	byte buffer[bufferSize + minRemBufferBytes];  // buffer
	size_t curSize;                               // number of currently read bytes
	size_t i                = 0;                  // progress purpose

	// disable console buffering
	setbuf(stdout, NULL);

	// main loop
	while(remainingBytes) {
		// progress
		if(outFile && !(i++ % 1024))
			printf("\r%lu B left", remainingBytes);

		// determine number of readable bytes
		if(remainingBytes > bufferSize) {
			curSize = bufferSize;
			remainingBytes -= bufferSize;
		}
		else {
			curSize = remainingBytes;
			remainingBytes = 0;
		}
		// read bytes from file into the buffer
		if(fread(buffer + bufferOffset, 1, curSize, inFile) != curSize) {
			cerr << "ERROR: An error has occurred while reading bytes from the input file!" << endl;
			return 3;
		}

		// initialize iterator and final pointer
		const byte* p   = buffer;
		const byte* end = buffer + curSize + bufferOffset;

		// k-mer counter
		uint32 counter;

		// loop over buffer
		while(remainingBytes ? p + minRemBufferBytes <= end : p < end) {
			// get counter value (small)
			counter = (uint32)*(p++);
			if(counter >= 255) {
				// large value
				counter = *((uint32*)p);
				p += 4;
			}
			// k-mer: convert bytes to string
			for(uint i = 0; i < k; ++i)
				kmerSeq[i] = c[(p[i >> 2] >> (2 * (3 - (i & 0x3)))) & 0x3];

			// increase pointer
			p += kMerSize_B;

			// print fasta (console/file)
			if(outFile)
				fprintf(outFile, ">%u\n%s\n", counter, kmerSeq);
			else
				printf(">%u\n%s\n", counter, kmerSeq);
		}

		// carryover (remaining bytes: possibly incomplete k-mers with their counters)
		if(p < end) {
			bufferOffset = end - p;
			// copy bytes to the beginning
			std::memcpy(buffer, p, bufferOffset);
		}
		else
			bufferOffset = 0;
	}

	// print read/written bytes
	printf("\rbytes read    : %lu B          \n", fileSize);
	printf("\rbytes written : %lu B          \n", ftell(outFile));

	// close files
	fclose(inFile);
	if(outFile) fclose(outFile);

	// exit without errors
	return 0;
}

