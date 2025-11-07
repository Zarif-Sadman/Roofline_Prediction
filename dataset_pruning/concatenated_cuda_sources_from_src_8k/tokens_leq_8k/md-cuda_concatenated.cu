================================================================================
PROGRAM: md-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: MD.h
// RELATIVE PATH: md-cuda/MD.h
////////////////////////////////////////////////////////////////////////////////

#ifndef MD_H__
#define MD_H__

#ifdef SINGLE_PRECISION

#define FPTYPE float
#define POSVECTYPE float4
#define FORCEVECTYPE float4
#define zero make_float4(0.f,0.f,0.f,0.f)

#else

#define FPTYPE double
#define POSVECTYPE double4
#define FORCEVECTYPE double4
#define zero make_double4(0.0,0.0,0.0,0.0)

#endif

// Problem Constants
static const FPTYPE cutsq     = 13.5; // Square of cutoff distance
static const int maxNeighbors = 128;  // Max number of nearest neighbors
static const int domainEdge   = 20; // Edge length of the cubic domain
static const FPTYPE lj1       = 1.5;  // LJ constants
static const FPTYPE lj2       = 2.0;

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main.cu
// RELATIVE PATH: md-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <cassert>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <list>
#include <iostream>
#include <cuda.h>
#include "MD.h"
#include "reference.h"
#include "utils.h"

__global__ void md (
  const POSVECTYPE* __restrict__ position,
        FORCEVECTYPE* __restrict__ force,
  const int* __restrict__ neighborList, 
  const int nAtom,
  const int maxNeighbors, 
  const FPTYPE lj1_t,
  const FPTYPE lj2_t,
  const FPTYPE cutsq_t )
{
  const uint idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= nAtom) return;

  POSVECTYPE ipos = position[idx];
  FORCEVECTYPE f = zero;

  int j = 0;
  while (j < maxNeighbors)
  {
    int jidx = neighborList[j*nAtom + idx];

    // Uncoalesced read
    POSVECTYPE jpos = position[jidx];

    // Calculate distance
    FPTYPE delx = ipos.x - jpos.x;
    FPTYPE dely = ipos.y - jpos.y;
    FPTYPE delz = ipos.z - jpos.z;
    FPTYPE r2inv = delx*delx + dely*dely + delz*delz;

    // If distance is less than cutoff, calculate force
    if (r2inv > 0 && r2inv < cutsq_t)
    {
      r2inv = (FPTYPE)1.0 / r2inv;
      FPTYPE r6inv = r2inv * r2inv * r2inv;
      FPTYPE forceC = r2inv * r6inv * (lj1_t * r6inv - lj2_t);

      f.x += delx * forceC;
      f.y += dely * forceC;
      f.z += delz * forceC;
    }
    j++;
  }
  force[idx] = f;
}

int main(int argc, char** argv)
{
  if (argc != 3) {
    std::cout << "Usage: ./" << argv[0] << " <class size> <iteration>\n";
    return 1;
  }

  // Problem Parameters
  int sizeClass = atoi(argv[1]);
  int iteration = atoi(argv[2]);
  const int probSizes[] = { 12288, 24576, 36864, 73728 };
  assert(sizeClass >= 0 && sizeClass < 4);
  assert(iteration >= 0);

  int nAtom = probSizes[sizeClass];

  // Allocate problem data on host
  POSVECTYPE* position = (POSVECTYPE*) malloc(nAtom * sizeof(POSVECTYPE));
  FORCEVECTYPE* h_force = (FORCEVECTYPE*) malloc(nAtom * sizeof(FORCEVECTYPE));
  int *neighborList = (int*) malloc(maxNeighbors * nAtom * sizeof(int));

  std::cout << "Initializing test problem (this can take several minutes for large problems).\n";

  // Seed random number generator
  srand(123);

  // Notes on positions 
  // When the potential energy becomes exceedingly large as the distance 
  // between two atoms is very close, the host and device results may differ significantly
  for (int i = 0; i < nAtom; i++)
  {
    position[i].x = rand() % domainEdge;
    position[i].y = rand() % domainEdge;
    position[i].z = rand() % domainEdge;
  }

  std::cout << "Finished.\n";
  int totalPairs = buildNeighborList<FPTYPE, POSVECTYPE>(nAtom, position, neighborList);
  std::cout << totalPairs << " of " << nAtom*maxNeighbors << " pairs within cutoff distance = " 
       << 100.0 * ((double)totalPairs / (nAtom*maxNeighbors)) << " %\n";

  POSVECTYPE*   d_position;
  FORCEVECTYPE* d_force;
  int* d_neighborList;
  cudaMalloc((void**)&d_force, nAtom * sizeof(FORCEVECTYPE));
  cudaMalloc((void**)&d_position, nAtom * sizeof(POSVECTYPE));
  cudaMalloc((void**)&d_neighborList, nAtom * maxNeighbors * sizeof(int));

  cudaMemcpy(d_position, position, nAtom * sizeof(POSVECTYPE), cudaMemcpyHostToDevice);
  cudaMemcpy(d_neighborList, neighborList, nAtom * maxNeighbors * sizeof(int), cudaMemcpyHostToDevice);

  dim3 grids ((nAtom+255) / 256);
  dim3 block (256);

  // warmup and result verification
  md <<< grids, block >>> (d_position, d_force, d_neighborList,
      nAtom, maxNeighbors, lj1, lj2, cutsq);

  cudaMemcpy(h_force, d_force, nAtom * sizeof(FORCEVECTYPE), cudaMemcpyDeviceToHost);

  std::cout << "Performing Correctness Check (may take several minutes)\n";

  checkResults<FPTYPE, FORCEVECTYPE, POSVECTYPE>(h_force, position, neighborList, nAtom);

  auto start = std::chrono::steady_clock::now();

  for (int j = 0; j < iteration; j++)
  {
    md <<< grids, block >>> (d_position, d_force, d_neighborList,
      nAtom, maxNeighbors, lj1, lj2, cutsq);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-9f) / iteration << " (s)\n";

  cudaFree(d_position);
  cudaFree(d_force);
  cudaFree(d_neighborList);

  free(position);
  free(h_force);
  free(neighborList);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: reference.h
// RELATIVE PATH: md-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

// ****************************************************************************
// Function: checkResults
//
// Purpose:
//   Check device results against cpu results -- this is the CPU equivalent of
//
// Arguments:
//      d_force:   forces calculated on the device
//      position:  positions of atoms
//      neighList: atom neighbor list
//      nAtom:     number of atoms
// Returns:  true if results match, false otherwise
//
// Programmer: Kyle Spafford
// Creation: July 26, 2010
//
// Modifications:
//
// ****************************************************************************
template <class T, class forceVecType, class posVecType>
bool checkResults(forceVecType* d_force, posVecType *position,
    int *neighList, int nAtom)
{
  T max_error = 0;
  for (int i = 0; i < nAtom; i++)
  {
    posVecType ipos = position[i];
    forceVecType f = zero;
    int j = 0;
    while (j < maxNeighbors)
    {
      int jidx = neighList[j*nAtom + i];

      // Calculate distance
      posVecType jpos = position[jidx];
      // Calculate distance
      T delx = ipos.x - jpos.x;
      T dely = ipos.y - jpos.y;
      T delz = ipos.z - jpos.z;
      T r2inv = delx*delx + dely*dely + delz*delz;

      // If distance is less than cutoff, calculate force
      if (r2inv > 0 && r2inv < cutsq) {

        r2inv = (T)1.0/r2inv;
        T r6inv = r2inv * r2inv * r2inv;
        T force = r2inv*r6inv*(lj1*r6inv - lj2);

        f.x += delx * force;
        f.y += dely * force;
        f.z += delz * force;
      }
      j++;
    }
    // Check the maximum error when the floating-pont results don't exactly match
    assert(std::isnan(d_force[i].x) == false);
    assert(std::isnan(d_force[i].y) == false);
    assert(std::isnan(d_force[i].z) == false);
    T fxe = std::fabs(f.x - d_force[i].x);
    T fye = std::fabs(f.y - d_force[i].y);
    T fze = std::fabs(f.z - d_force[i].z);
    if (fxe > max_error) max_error = fxe;
    if (fye > max_error) max_error = fye;
    if (fze > max_error) max_error = fze;
  }
  std::cout << "Max error between host and device: " << max_error <<"\n";
  return true;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: utils.h
// RELATIVE PATH: md-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

template <class T, class posVecType>
inline T distance(const posVecType* position, const int i, const int j);

template <class T>
inline void insertInOrder(std::list<T>& currDist, std::list<int>& currList,
    const int j, const T distIJ, const int maxNeighbors);

template <class T, class posVecType>
inline int buildNeighborList(const int nAtom, const posVecType* position,
    int* neighborList);

template <class T>
inline int populateNeighborList(std::list<T>& currDist,
    std::list<int>& currList, const int j, const int nAtom,
    int* neighborList);

// ********************************************************
// Function: distance
//
// Purpose:
//   Calculates distance squared between two atoms
//
// Arguments:
//   position: atom position information
//   i, j: indexes of the two atoms
//
// Returns:  the computed distance
//
// Programmer: Kyle Spafford
// Creation: July 26, 2010
//
// Modifications:
//
// ********************************************************
template <class T, class posVecType>
inline T distance(const posVecType* position, const int i, const int j)
{
  posVecType ipos = position[i];
  posVecType jpos = position[j];
  T delx = ipos.x - jpos.x;
  T dely = ipos.y - jpos.y;
  T delz = ipos.z - jpos.z;
  T r2inv = delx * delx + dely * dely + delz * delz;
  return r2inv;
}

// ********************************************************
// Function: insertInOrder
//
// Purpose:
//   Adds atom j to current neighbor list and distance list
//   if it's distance is low enough.
//
// Arguments:
//   currDist: distance between current atom and each of its neighbors in the
//             current list, sorted in ascending order
//   currList: neighbor list for current atom, sorted by distance in asc. order
//   j:        atom to insert into neighbor list
//   distIJ:   distance between current atom and atom J
//   maxNeighbors: max length of neighbor list
//
// Returns:  nothing
//
// Programmer: Kyle Spafford
// Creation: July 26, 2010
//
// Modifications:
//
// ********************************************************
template <class T>
inline void insertInOrder(
  std::list<T>& currDist,
  std::list<int>& currList,
  const int j, 
  const T distIJ,
  const int maxNeighbors)
{

  typename std::list<T>::iterator   it;
  typename std::list<int>::iterator it2;

  it2 = currList.begin();

  T currMax = currDist.back();

  if (distIJ > currMax) return;

  for (it=currDist.begin(); it!=currDist.end(); it++)
  {
    if (distIJ < (*it))
    {
      // Insert into appropriate place in list
      currDist.insert(it,distIJ);
      currList.insert(it2, j);

      // Trim end of list
      currList.resize(maxNeighbors);
      currDist.resize(maxNeighbors);
      return;
    }
    it2++;
  }
}
// ********************************************************
// Function: buildNeighborList
//
// Purpose:
//   Builds the neighbor list structure for all atoms for GPU coalesced reads
//   and counts the number of pairs within the cutoff distance, so
//   the benchmark gets an accurate FLOPS count
//
// Arguments:
//   nAtom:    total number of atoms
//   position: pointer to the atom's position information
//   neighborList: pointer to neighbor list data structure
//
// Returns:  number of pairs of atoms within cutoff distance
//
// Programmer: Kyle Spafford
// Creation: July 26, 2010
//
// Modifications:
//
// ********************************************************
template <class T, class posVecType>
inline int buildNeighborList(const int nAtom, const posVecType* position,
    int* neighborList)
{
  int totalPairs = 0;
  // Build Neighbor List
  // Find the nearest N atoms to each other atom, where N = maxNeighbors
  for (int i = 0; i < nAtom; i++)
  {
    // Current neighbor list for atom i, initialized to -1
    std::list<int>   currList(maxNeighbors, -1);
    // Distance to those neighbors.  We're populating this with the
    // closest neighbors, so initialize to FLT_MAX
    std::list<T> currDist(maxNeighbors, FLT_MAX);

    for (int j = 0; j < nAtom; j++)
    {
      if (i == j) continue; // An atom cannot be its own neighbor

      // Calculate distance and insert in order into the current lists
      T distIJ = distance<T, posVecType>(position, i, j);
      insertInOrder<T>(currDist, currList, j, distIJ, maxNeighbors);
    }
    // We should now have the closest maxNeighbors neighbors and their
    // distances to atom i. Populate the neighbor list data structure
    // for GPU coalesced reads.
    // The populate method returns how many of the maxNeighbors closest
    // neighbors are within the cutoff distance.  This will be used to
    // calculate GFLOPS later.
    totalPairs += populateNeighborList<T>(currDist, currList, i, nAtom,
        neighborList);
  }
  return totalPairs;
}


// ********************************************************
// Function: populateNeighborList
//
// Purpose:
//   Populates the neighbor list structure for a *single* atom for
//   GPU coalesced reads and counts the number of pairs within the cutoff
//   distance, (for current atom) so the benchmark gets an accurate FLOPS count
//
// Arguments:
//   currDist: distance between current atom and each of its maxNeighbors
//             neighbors
//   currList: current list of neighbors
//   i:        current atom
//   nAtom:    total number of atoms
//   neighborList: pointer to neighbor list data structure
//
// Returns:  number of pairs of atoms within cutoff distance
//
// Programmer: Kyle Spafford
// Creation: July 26, 2010
//
// Modifications:
//
// ********************************************************
template <class T>
inline int populateNeighborList(
    std::list<T>& currDist,
    std::list<int>& currList,
    const int i,
    const int nAtom,
    int* neighborList)
{
  int idx = 0;
  int validPairs = 0; // Pairs of atoms closer together than the cutoff

  // Iterate across distance and neighbor list
  typename std::list<T>::iterator distanceIter = currDist.begin();
  for (std::list<int>::iterator neighborIter = currList.begin();
      neighborIter != currList.end(); neighborIter++)
  {
    // Populate packed neighbor list
    neighborList[(idx * nAtom) + i] = *neighborIter;

    // If the distance is less than cutoff, increment valid counter
    if (*distanceIter < cutsq)
      validPairs++;

    // Increment idx and distance iterator
    idx++;
    distanceIter++;
  }
  return validPairs;
}


