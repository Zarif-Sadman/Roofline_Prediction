================================================================================
PROGRAM: cm-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: io.cpp
// RELATIVE PATH: cm-cuda/io.cpp
////////////////////////////////////////////////////////////////////////////////

#include "utils.h"

//-----------------------------------------------------------------------------------
// USER INPUT FUNCTIONS
//-----------------------------------------------------------------------------------

/*
 * Prompt the user to input the required number of random gene signatures used to assess significance
 */
int requestNRandomGenerations() {
  std::cout << "Please enter the number of random generations required over " << minRandomGenerations << " and under " << maxRandomGenerations << " (default " << defaultRandomGenerations << "): ";
  int nRandomGenerations = defaultRandomGenerations;
  std::string inputRG = "";
  getline(std::cin, inputRG);
  std::stringstream StreamRG(inputRG);
  if (StreamRG >> nRandomGenerations && !(StreamRG >> inputRG)) {
    if(nRandomGenerations > maxRandomGenerations || nRandomGenerations < minRandomGenerations) {
      nRandomGenerations = defaultRandomGenerations;
      std::cout << "Random generations choice out of range - will default to " << nRandomGenerations << std::endl;
    }
    std::cin.clear();
  }
  else
    nRandomGenerations = defaultRandomGenerations;
  return nRandomGenerations;
}


/*
 * Prompt the user to get the required expected number of false positives
 */
int requestENFP() {
  std::string inputENFP = "";
  std::cout << "Please enter the number expected number of false positives (ENFP) required, limited to "<< maxENFP << " (default " << defaultENFP << ") :";
  int ENFPvalue = defaultENFP;
  getline(std::cin, inputENFP);
  std::stringstream StreamE(inputENFP);
  if (StreamE >> ENFPvalue  && !(StreamE >> inputENFP)) {
    if (ENFPvalue > maxENFP || ENFPvalue < 1) {
      ENFPvalue = defaultENFP;
      std::cout << "ENFP choice out of range - will default to " << ENFPvalue << std::endl;
    }
    std::cin.clear();
  }
  else
    ENFPvalue = defaultENFP;
  return ENFPvalue;
}


/*
 * Prompt the user to select whether to select compounds by name with/without dose and cell line etc.
 */
int requestCompoundChoice() {
  std::cout << "Compound choice 1: Compound" << std::endl;
  std::cout << "Compound choice 2: Compound and dose" << std::endl;
  std::cout << "Compound choice 3: Compound, dose and cell line" << std::endl;
  std::cout << "Compound choice 4: Each profile is individually analysed" << std::endl;
  std::cout << "Please enter the number the compound choice (1-4) (default 1) :";
  std::string inputCC;
  int compoundChoice = defaultCompoundChoice;
  getline(std::cin, inputCC);
  std::stringstream StreamCC(inputCC);
  if (StreamCC >> compoundChoice && !(StreamCC >> compoundChoice)) {
    if(compoundChoice > 4 || compoundChoice < 1) {
      compoundChoice = defaultCompoundChoice;
      std::cout << "Compound choice out of range - will default to " << compoundChoice << std::endl;
    }
    std::cin.clear();
  }
  else
    compoundChoice = defaultCompoundChoice;
  return compoundChoice;
}


//-----------------------------------------------------------------------------------
// GENERAL FILE & DIRECTORY FUNCTIONS
//-----------------------------------------------------------------------------------

/*
 * Change the current working directory
 */
int changeToDirectory(const std::string &newPath) {
  return chdir(newPath.c_str());
}
/*
 * Or Else take the default
 */
int getCurrentPath(char* buffer) {
  getcwd(buffer, FILENAME_MAX);
  return 0;
}

/*
 * Change the current working directory to some specified sub-directory off the base
 */
int changeToSubDirectory(const std::string &basePath, const std::string &subDir) {
  int success = changeToDirectory(basePath);
  if (success == 0)
    return changeToDirectory(subDir);
  else
    return success;
}

/*
 * Populate a vector containing the names of all the files in a directory that have extensions likely to be useful
 */
int getFilesInDirectory(const std::string &dir, std::vector<std::string> &files, const std::string &extRequired){
  DIR *inputDir;
  struct dirent *currentFile;
  // Try to open the directory
  if((inputDir = opendir(dir.c_str())) == NULL) {
    std::cout << "Error(" << errno << ") opening " << dir << std::endl;
    return errno;
  }
  // Loop through the files in the directory
  while ((currentFile = readdir(inputDir)) != NULL) {
    // Get the file name
    std::string fName(currentFile->d_name);
    // We want to ignore current/previous directories, and hidden files starting with '.'
    if (fName.size() < extRequired.size() || fName[0] == '.')
      continue;
    // Extract the final 4 characters
    std::string ext = fName.substr(fName.size() - extRequired.size());
    // If we have a valid extension, add the file name to the vector
    if (ext.compare(extRequired) == 0)
      files.push_back(fName);
  }
  closedir(inputDir);
  // Sort the file names
  std::sort(files.begin(), files.end());
  return 0;
}


//-----------------------------------------------------------------------------------
// FILE READING / PARSING FUNCTIONS
//-----------------------------------------------------------------------------------

/*
 * Read and decipher a query file, populating the geneNameList and regulationValue vectors (which should have the same length)
 */
void parseQueryFile(const std::string &queries, std::vector<std::string> &geneNameList, std::vector<int> &regulationValue) {
  std::string line;
  std::ifstream inp;
  inp.open(queries.c_str(), std::ifstream::in);
  while (getline(inp, line)) {
    if (line.find("#") == 0  || line.find("AffyProbeSetID") == 0 ||  line.find("uniqueID") == 0)
      continue;
    std::stringstream ss(line);
    std::string str;
    int regulationNum = 0;
    while(ss >> str >> regulationNum) {
      regulationValue.push_back(regulationNum);
      geneNameList.push_back(str);
    }
  }
  inp.close();
}

/*
 * Parse a nice string for a drug from a file name
 */
std::string parseDrugInfoFromFilename(const std::string &fName, const int &compoundChoice) {
  std::stringstream liness(fName);
  std::string drug, dose, cellLine, cellNo;
  getline(liness, drug, separator);
  getline(liness, dose, separator);
  getline(liness, cellLine,separator);
  getline(liness, cellNo, '.');
  switch (compoundChoice) {
    case 2:
      return drug + "_" + dose;
    case 3:
      return drug + "_" + dose + '_' + cellLine;
    case 4:
      return drug + "_" + dose + '_' + cellLine + '_' + cellNo;
    default:
      return drug;
  }
}

/*
 * Extract the names for all genes within a single .tab file
 */
void populateRefGeneNameList(const std::string &fName, std::vector<std::string> &refGeneNameList) {
  std::ifstream inFile(fName.c_str());
  // Skip the first line
  std::string tmp;
  std::getline(inFile, tmp);
  // Ensure the vector is cleared
  refGeneNameList.clear();
  // Read and parse the file contents
  for (int j = 0; j < U133AArrayLength; j++) {
    // Read the next line into a temporary buffer
    std::getline(inFile, tmp);
    // Find the location of the first tab character
    int tab = tmp.find_first_of("\t");
    // Extract the first column as everything in the line up to the first tab
    refGeneNameList.push_back(tmp.substr(0, tab));
  }
  inFile.close();
}


/*
 * Extract the regulation values for all genes within a single .tab file -
 * optionally adding them to the existing values, otherwise just replacing anything that was there
 */
void populateRefRegulationValues(const std::string &fName, int *refRegNum, const bool addToCurrent = false) {
  std::ifstream inFile(fName.c_str());
  // Skip the first line
  std::string tmp;
  std::getline(inFile, tmp);
  // Read and parse the file contents
  for (int j = 0; j < U133AArrayLength; j++) {
    // Read the next line into a temporary buffer
    std::getline(inFile, tmp);
    // Find the location of the first tab character
    int tab = tmp.find_first_of("\t");
    // Extract an integer from everything after the first tab character, putting the result into the output array
    // (either adding to what's there or not)
    if (addToCurrent)
      refRegNum[j] += std::atoi(tmp.substr(tab).c_str());
    else
      refRegNum[j] = std::atoi(tmp.substr(tab).c_str());
  }
  inFile.close();
}


//-----------------------------------------------------------------------------------
// OUTPUT FUNCTION
//-----------------------------------------------------------------------------------

/*
 * Write the header of the output file, giving some info about the results
 */
void writeOutputFileHeader(std::ofstream &outdata, const std::string &sigFilename, const int &randomGenerations, const std::vector<std::string> &geneNameList, const std::vector<int> &regNum) {
  // Provide some meaningful output
  outdata << "This is the output file for signature: \t " << sigFilename << std::endl;
  outdata << "The number of random generations to generate the P-value: \t " << randomGenerations << std::endl;
  outdata << "The array size is for U133A :\t "<< U133AArrayLength << std::endl;
  outdata << std::endl;
  outdata << "The signature input was: "<< sigFilename << std::endl;
  outdata << "The signature length was: "<< geneNameList.size() << std::endl;

  // Record information about the query
  for (size_t printSig = 0; printSig < geneNameList.size(); printSig++)
    outdata << geneNameList[printSig] << "\t "<< regNum[printSig] << std::endl;
  outdata << std::endl;
}





////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: kernels.h
// RELATIVE PATH: cm-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Do most of a dot product computation using two input vectors, 
 * output an array that simply needs to be summed at the end.
 */
__global__ void computeDotProductHelper(
        int *__restrict__ result,
  const int *__restrict__ v1,
  const int *__restrict__ v2,
  const int vLength) 
{

  extern  __shared__ int cache[];

  int cacheIndex = threadIdx.x;
  int tid = threadIdx.x + blockIdx.x * blockDim.x;

  int temp = 0;

  while (tid < vLength) {
    temp += v1[tid] * v2[tid];
    tid += blockDim.x * gridDim.x;
  }

  cache[cacheIndex] = temp;
  __syncthreads();
  int i = blockDim.x/2;
  while(i != 0) {
    if (cacheIndex < i)
      cache[cacheIndex] += cache[cacheIndex + i];
    __syncthreads();
    i /= 2;
  }

  if (cacheIndex == 0)
    result[blockIdx.x] = cache[0];
}


/*
 * Count how many elements in a vector exceed some threshold, outputting an array that simply needs to be summed at the end to get the final result.
 */
__global__ void countAboveThresholdHelper(
  const float *__restrict__ array, 
  const float threshold,
  int *__restrict__ counter,
  const int arrayLength)
{
  extern __shared__ int binomial[];

  int cacheIndex=threadIdx.x;
  int tid = threadIdx.x + blockIdx.x * blockDim.x;

  int ptemp = 0;

  while (tid < arrayLength) {
    if (array[tid] > threshold) {
      ptemp++;
    }
    tid += blockDim.x * gridDim.x;
  }

  binomial[cacheIndex] = ptemp;
  __syncthreads();
  int i = blockDim.x/2;
  while(i != 0) {
    if (cacheIndex < i)
      binomial[cacheIndex] += binomial[cacheIndex + i];
    __syncthreads();
    i /= 2;
  }

  if (cacheIndex == 0)
    counter[blockIdx.x] = binomial[0];
}


/*
 * Compute connection scores for randomized signatures, normalized to a given UCmax.
 * random should be a pointer to a (device) array containing uniformly distributed random values between 0-1 (including 0, but not including 1; these can be generated by CURAND).
 * A value > 0.5 indicates the randomly-selected gene that should be up-regulated, otherwise the gene should be down-regulated.
 * The same random number is then also used to select the gene, by rescaling its absolute value after subtracting 0.5 into an array index (effectively).
 */
__global__ void computeRandomConnectionScores(
  const float *__restrict__ random,
  const int *__restrict__ reffile,
        float *__restrict__ output,
  const int M, const float UCmax, const int setSize,
  const int nRandomGenerations)
{
  float temp = 0.0;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < nRandomGenerations) {
    for(int col = idx; col < M; col += nRandomGenerations) {
      // For converting to in-range indices, it helps to have the random numbers from 0 (inclusive) to 1 (non-inclusive) - so just flip them
      float n = 1.0f - random[col];
      // We'll ultimately want to normalize our results by the setSize - do it now, when round-off errors will hopefully cost less
      float regulateFactor = 1.0f / setSize;
      // If our random number now is >= 0.5, we'll downregulate - and subtract 0.5 so that 0 <= random < 0.5
      if (n >= 0.5f) {
        regulateFactor = -regulateFactor;
        n -= 0.5f;
      }
      // Scale up random to become an integer index < arraySizeEnd
      int rangeInArray = __float2int_rd(n * U133AArrayLength * 2);
      // Add or subtract the randomly selected value from the array to the cumulative total
      temp += reffile[rangeInArray] * regulateFactor;
    }
    // Update the output, further normalizing by UCmax
    output[idx] = temp / UCmax;
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: main.cpp
// RELATIVE PATH: cm-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include "utils.h"

int main (int argc, char *argv[]) {

  std::string basePath;
  // An input directory is required for us to be able to do anything
  if (argc < 2) {
    std::cout << "Changing to current directory " << std::endl;
    char homePath[FILENAME_MAX];
    getCurrentPath(homePath);
    std::string basePath2(homePath);
    basePath+=basePath2;
  }

  // Read the input argument, and see if it's a directory we can move into
  else{
    std::string basePath2(argv[1]);
    basePath+=basePath2;
    if (changeToDirectory(basePath) != 0) {
      std::cout << "Could not open the directory " << basePath << std::endl;
      exit(-1);
    }
  }

  // State what is the base directory containing the files (in sub-directories) to be processed
  std::cout << "The base directory is : " << basePath << std::endl;

  // Initialize the parameters (from user input, or predefined defaults)
  int nRandomGenerations = defaultRandomGenerations;
  int ENFPvalue = defaultENFP;
  int compoundChoice = defaultCompoundChoice;
  if (promptForInput) {
    nRandomGenerations = requestNRandomGenerations();
    ENFPvalue = requestENFP();
    compoundChoice = requestCompoundChoice();
  }

  // Start to measure the processing time
  clock_t startTime = clock();

  // Change to the queries sub-directory and get a list of the query files
  if (changeToSubDirectory(basePath, subDirQueries) != 0) {
    std::cout << "Could not find a sub-directory with the name " << subDirQueries << " within " << basePath << std::endl;
    return -1;
  }
  std::vector<std::string> filesQueries = std::vector<std::string>();
  getFilesInDirectory(".", filesQueries, ".sig");
  if (filesQueries.size() == 0) {
    std::cout << "No query files (extension .sig) found!" << std::endl;
    exit(0);
  }

  // Flag to indicate that something, at some stage, succeeded
  bool success = false;

  // Loop through the query files, processing them individually
  for (size_t queryFileNo = 0; queryFileNo < filesQueries.size(); queryFileNo++) {

    // Extract the name of the query file to be processed now
    std::string fNameQuery = filesQueries[queryFileNo];

    // Go inside the queries sub-directory
    if (changeToSubDirectory(basePath, subDirQueries) != 0) {
      std::cout << "Could not find a sub-directory with the name " << subDirQueries << " within " << basePath << std::endl;
      return -1;
    }

    // Read the signature gene names and regulation values (-1 or 1) from a query file
    std::cout << "Query filename : "<< fNameQuery << std::endl;
    std::vector<std::string> sigGeneNameList;
    std::vector<int> sigRegValue;
    parseQueryFile(fNameQuery, sigGeneNameList, sigRegValue);

    // Open a suitable output file stream for writing in the results directory
    if (changeToSubDirectory(basePath, subDirResults) != 0) {
      std::cout << "Could not find a sub-directory with the name " << subDirResults << " within " << basePath << std::endl;
      return -1;
    }
    std::string fileHeader = "sscMap_Result_[" + fNameQuery + "].tab";
    std::ofstream outputStream(fileHeader.c_str());
    if(!outputStream) {
      std::cerr << "Error: " << fileHeader << " could not be opened." << std::endl;
      exit(-1);
    }

    // Write some general information about the analysis to the output file
    outputStream << "Number of random generations: " << nRandomGenerations << std::endl;
    outputStream << "Expected number of false positives: " << ENFPvalue << std::endl;
    outputStream << "Compound choice: " << compoundChoice << std::endl;

    // Write some general information about the analysis to the output file
    writeOutputFileHeader(outputStream, fNameQuery, nRandomGenerations, sigGeneNameList, sigRegValue);

    // Populate a vector giving the file names for compounds
    if (changeToSubDirectory(basePath, subDirFiles) != 0) {
      std::cout << "Could not find a sub-directory with the name " << subDirFiles << " within " << basePath << std::endl;
      outputStream.close();
      return -1;
    }
    std::vector<std::string> refFiles = std::vector<std::string>();
    getFilesInDirectory(".", refFiles, ".tab");
    if (filesQueries.size() == 0) {
      std::cout << "No suitable files (extension .tab) found!" << std::endl;
      outputStream.close();
      exit(0);
    }

    // Process the query itself
    int querySuccess = processQuery(refFiles, sigGeneNameList, sigRegValue, nRandomGenerations, compoundChoice, ENFPvalue, outputStream);
    if (querySuccess != 0) {
      std::cout << "*** Query processing failed with error code " << querySuccess << " ***" << std::endl;
      std::cout << "Lack of memory is a probable cause - you could try again with a lower number of random values." << std::endl;
      std::cout << "Also, try closing some applications (e.g. web browsers) before trying again." << std::endl;
    } else
      success = true;

    // Done with the output stream for this query - just close it
    outputStream.close();

    // Some clean-up
    refFiles.clear();
    sigRegValue.clear();
    sigGeneNameList.clear();
  }

  // Output the total processing time
  clock_t totalTime = clock() - startTime;
  std::cout << "Time in taken in seconds :"<< (double)totalTime / ((double)CLOCKS_PER_SEC)<< std::endl;

  // Output a friendly message, unless everything failed
  if (success)
    std::cout << "Program is finished, output files will be found in the results folder"<< std::endl;

  return 0;
}





////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: process.cu
// RELATIVE PATH: cm-cuda/process.cu
////////////////////////////////////////////////////////////////////////////////

#include <cuda.h>
#include "utils.h"
#include "kernels.h"

//-----------------------------------------------------------------------------------
// MAIN PROCESSING FUNCTION
//-----------------------------------------------------------------------------------

/*
 * Process a given query
 */
int processQuery(const std::vector<std::string> &refFiles, 
                 const std::vector<std::string> &sigGeneNameList,
                 const std::vector<int> &sigRegValue,
                 const int nRandomGenerations,
                 const int compoundChoice,
                 const int ENFPvalue, std::ofstream &outputStream) 
{
  // The total number of genes is fixed in this implementation (although the code may be modified)
  const int nGenesTotal = U133AArrayLength;

  // Unordered Cmax calculation score
  int sigNGenes = sigGeneNameList.size();
  double UCmax = computeUCMax(sigNGenes, nGenesTotal);

  // Create a vector in which to store the reference gene name list
  std::vector<std::string> refGeneNameList;
  populateRefGeneNameList(refFiles.front(), refGeneNameList);
  // Create an array on the host side, initialized with zero elements
  int qIndex[nGenesTotal] = {0}; // The array size is known (and generally not too big), so can be static...
  // Otherwise would need to use 'int *qIndex = new int[refLines];' and later 'delete [] qIndex;'
  int errorFlag = queryToIndex(qIndex, sigGeneNameList, sigRegValue, refGeneNameList);
  // Check for an error - break out of the loop if one is found (don't just return - we need to ensure device memory is freed)
  if (errorFlag != 0) {
    std::cout << "Error finding all required genes" << std::endl;
    return -1;
  }

  // Preallocate arrays for random numbers & signature additions on the GPU
  int signatureByRNGs = nRandomGenerations * sigNGenes;
  float *device_randomValues, *device_arraysAdded;

  // Create and seed a random number generator to use later
  // Create an array of uniformly distributed random numbers between 0 and 1, to be used to help obtain p-values
  std::default_random_engine generator (123);
  std::uniform_real_distribution<float> distribution(0.f, 1.f);
  float *randomValues = (float*) malloc(sizeof(float) * signatureByRNGs);

  CUDA_CHECK_RETURN(cudaMalloc((void **) &device_randomValues, sizeof(float) * signatureByRNGs));
  CUDA_CHECK_RETURN(cudaMalloc((void **) &device_arraysAdded, sizeof(float) * nRandomGenerations));

  // Preallocate a host array to read in the up/down regulation values (-1/1) for the file currently being read
  int refRegValues[nGenesTotal];

  // Preallocate device arrays
  int *device_refRegValues;          // Main device array corresponding to refRegValues
  CUDA_CHECK_RETURN(cudaMalloc((void **) &device_refRegValues, sizeof(int) * nGenesTotal));

  int *device_queryRefRegValues = 0;  // Device array to contain up/down regulation values for genes in the query, and zeros where the gene was not in the query
  CUDA_CHECK_RETURN(cudaMalloc((void**) &device_queryRefRegValues, sizeof(int) * nGenesTotal));
  CUDA_CHECK_RETURN(cudaMemcpy(device_queryRefRegValues, qIndex, nGenesTotal * sizeof(int), cudaMemcpyHostToDevice));

  // Initialize the set size to zero
  int setSize = 0;

  // We're going to start processing the query... add a line to the output by way of introduction
  outputStream << "The results against the reference profiles are listed below" << std::endl;
  outputStream << "Compound" << "\t" << "setSize" << "\t" << "averageSetScore" << "\t"
               << "P-value result"<<"\t " << "ENFP"<< "\t" << "Significant"<< std::endl;

  // Loop through all the ref files in turn
  for (size_t refFileLoop = 0; refFileLoop < refFiles.size(); refFileLoop++) {

    // Display percentage completed
    if(refFileLoop % 1500 == 0) {
      std::cout << "Completed : " << (int)(((float)refFileLoop / refFiles.size()) * 100) << "%" << std::endl;
    }

    // Read the next input file & increment the set size
    populateRefRegulationValues(refFiles[refFileLoop], refRegValues, setSize > 0);
    setSize++;

    // Get a string for this drug
    std::string drug = parseDrugInfoFromFilename(refFiles[refFileLoop], compoundChoice);

    // If we aren't processing the last file, check whether the next file name produces the same drug string -
    // if so, we'll have a set size > 1.
    // We need to combine the information from multiply files before we can do any further processing
    if ((refFileLoop < refFiles.size() - 1) &&
        (drug == parseDrugInfoFromFilename(refFiles[refFileLoop+1], compoundChoice)))
      continue;

    // We only get here when we're done accumulating info for a particular drug

    // Compute the set score for the signature, and normalize it to UCmax
    int blocksPerGrid = (int)ceil((float)nGenesTotal / (float)threadsPerBlock);
    CUDA_CHECK_RETURN(cudaMemcpy(device_refRegValues, refRegValues, nGenesTotal * sizeof(int), cudaMemcpyHostToDevice));
    double cumulativeSetScore = computeDotProduct(device_refRegValues, device_queryRefRegValues, 
                                nGenesTotal, blocksPerGrid, threadsPerBlock) / UCmax;

    // If we have multiple sets involved, divide by the set size
    double averageSetScore = cumulativeSetScore / setSize;

    // generate random values
    for (int i = 0; i < signatureByRNGs; ++i) randomValues[i] = distribution(generator);
    CUDA_CHECK_RETURN(cudaMemcpy(device_randomValues, randomValues, 
                      signatureByRNGs * sizeof(float), cudaMemcpyHostToDevice));

    // Compute a p-value using the random numbers to create random gene signatures, and compare these to the reference profile
    double pValue = computePValue(nRandomGenerations, threadsPerBlock, averageSetScore, setSize, signatureByRNGs, UCmax,
        device_randomValues, device_refRegValues, device_arraysAdded);

    // The total number of drugs will depend upon the compound choice selection -
    // determine this and assess significance
    int nDrugs = getNDrugs(compoundChoice);
    double ENFP = pValue * nDrugs;
    int significant = ENFP < ENFPvalue;

    // Write the results to the output stream
    outputStream << drug << "\t" << setSize << "\t" << averageSetScore << "\t"
                 << pValue << "\t" << ENFP << "\t" << significant << std::endl;

    // Reset the set size before the next loop iteration
    setSize = 0;
  }

  // Free all the arrays made on the GPU
  CUDA_CHECK_RETURN(cudaFree(device_refRegValues));
  CUDA_CHECK_RETURN(cudaFree(device_randomValues));
  CUDA_CHECK_RETURN(cudaFree(device_arraysAdded));
  CUDA_CHECK_RETURN(cudaFree(device_queryRefRegValues));
  free(randomValues);

  return 0;
}


//-----------------------------------------------------------------------------------
// HELPER PROCESSING FUNCTIONS
//-----------------------------------------------------------------------------------

/*
 * Populate an array (qIndex), the same length as the total number of genes involved,
 * which contains zeros if the gene is not part of the signature, 1 of it is upregulated, -1 if it is downregulated
 */
int queryToIndex(int *qIndex, const std::vector<std::string> &sigGeneNameList,
                 const std::vector<int> &sigRegValue, const std::vector<std::string> &refGeneNameList) {
  int nMatches = 0;
  int nSigNames = sigGeneNameList.size();
  for (size_t r = 0; r < refGeneNameList.size(); r++) {
    // Loop through the gene name list
    // Extract the gene name to look for
    const std::string &refGeneName = refGeneNameList[r];
    // Find out if the gene name is anywhere within the reference gene name list
    for (size_t g = 0; g < sigGeneNameList.size(); g++) {
      // If we find a match, store within qIndex the up/down regulation value for the gene
      // at the location or the match within the gene name list
      if (refGeneName.compare(sigGeneNameList[g]) == 0) {
        qIndex[r] = sigRegValue[g];
        // Increment the match counter
        nMatches++;
        // If we've now found all the genes we need to, we can return
        if (nMatches == nSigNames)
          return 0;
        break;
      }
    }
  }
  // If we reach here, it implies we didn't find all the genes we want - this is bad
  std::cout << "nSigNames: " << nSigNames << ", nMatches: " << nMatches << std::endl;
  return -1;
}


/*
 * Get the total number of drugs - which here is dependent upon the value of compoundChoice
 */
inline int getNDrugs(const int compoundChoice) {
  switch (compoundChoice) {
    case 1:
      return 1309;
    case 2:
      return 1409;
    case 3:
      return 3738;
    case 4:
      return 6100;
  }
  return -1; // Unknown
}


/*
 * Compute the p-value using connection scores from random gene lists
 */
double computePValue(
  const int nRandomGenerations, const int threadsPerBlock, 
  const double averageSetScore, const int setSize, const int signatureByRNGs, const double UCmax,
  const float *device_randomIndexArray, const int *device_refRegNum, float *device_arraysAdded) {

  // Figure out how many blocks are needed, given the threads per block
  int blocksPerGrid = (int)ceil((float)nRandomGenerations / (float)threadsPerBlock);

  // Compute scores of random gene signatures
  computeRandomConnectionScores <<< blocksPerGrid, threadsPerBlock >>> (
    device_randomIndexArray, device_refRegNum, device_arraysAdded, signatureByRNGs, UCmax, setSize, nRandomGenerations);

  // Start working out the P-value on the GPU by calculating the sum of the instances in which the random gene signature score was >= the query signature score
  int *device_aboveThresholdAccumulator;
  CUDA_CHECK_RETURN(cudaMalloc((void**)&device_aboveThresholdAccumulator, blocksPerGrid * sizeof(int)));

  countAboveThresholdHelper <<< blocksPerGrid, threadsPerBlock, sizeof(int) * threadsPerBlock >>> (
    device_arraysAdded, averageSetScore, device_aboveThresholdAccumulator, nRandomGenerations);

  // Copy the array output from the GPU to the host, sum it and free the memory
  int *aboveThresholdAccumulator= new int[blocksPerGrid];
  CUDA_CHECK_RETURN(cudaMemcpy(aboveThresholdAccumulator, device_aboveThresholdAccumulator,
                    blocksPerGrid * sizeof(int), cudaMemcpyDeviceToHost));
  cudaFree(device_aboveThresholdAccumulator);

  int aboveThresholdSum = 0;
  for (int ii = 0; ii < blocksPerGrid; ii++)
    aboveThresholdSum += aboveThresholdAccumulator[ii];

  // Finally calculate the P-value based on the GPU results and how many random numbers were generated
  delete [] aboveThresholdAccumulator;
  return computePValueHelper(aboveThresholdSum, nRandomGenerations);
}


/*
 * Convert the number of above-threshold connection scores into a p-value
 */
double computePValueHelper(const double nAboveThreshold, const int nRandomGenerations) {

  double pValueR = 0.0;
  double pValueL = 0.0;
  double pValue = 0.0;

  if (nAboveThreshold < 1) {
    pValueL = (0.5 / nRandomGenerations);
    pValueR = ((nRandomGenerations - 0.5) / nRandomGenerations);
  }
  else if (nAboveThreshold > nRandomGenerations-1) {
    pValueR = (0.5 / nRandomGenerations);
    pValueL = (nRandomGenerations - 0.5) / nRandomGenerations;
  }
  else {
    pValueL = nAboveThreshold / nRandomGenerations;
    pValueR = (nRandomGenerations - nAboveThreshold) / nRandomGenerations;
  }

  if (pValueR < pValueL)
    pValue = pValueR * 2;

  if (pValueR > pValueL)
    pValue = pValueL * 2;

  return pValue;
}

/*
 * Compute cMax for an unordered list of genes
 */
inline double computeUCMax(const int sigNGenes, const int nGenesTotal) {
  return ((sigNGenes * nGenesTotal) - (sigNGenes * (sigNGenes + 1))/2 + sigNGenes);
}

/*
 * Compute the dot product of two vectors, using the GPU
 */
double computeDotProduct(const int *device_v1, const int *device_v2,
                         const int vLength, const int blockSize, const int nThreads) {
  // Compute dot product of device_qIndex and device_refRegNum using the GPU
  int *device_temp;
  CUDA_CHECK_RETURN(cudaMalloc((void**)&device_temp, blockSize * sizeof(int)));

  computeDotProductHelper <<< blockSize, nThreads, sizeof(int) * nThreads >>> (
    device_temp, device_v1, device_v2, vLength);

  // Copy the initial results back to the CPU for final summation
  int *result= new int[blockSize * sizeof(int)];
  CUDA_CHECK_RETURN(cudaMemcpy(result, device_temp, blockSize * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK_RETURN(cudaFree(device_temp));

  double dot = 0.0;
  for (int z = 0; z < blockSize; z++) {
    dot += result[z];
  }
  delete [] result;
  return dot;
}






////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: utils.h
// RELATIVE PATH: cm-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#ifndef UTILS_H
#define UTILS_H

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <iterator>
#include <vector>
#include <algorithm>
#include <random>
#include <ctime>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
//----------------
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#define __global__
#define __device__
#define __shared__
#define __host__
#endif
//----------------
#ifdef __unix__
#include <dirent.h>
#include <unistd.h>
#define GetCurrentDir getcwd
#elif defined _WIN32
#include <windows.h>
#include <dirent.h>
#include <conio.h>
#include <direct.h>
#define GetCurrentDir _getcwd
#endif


// Some useful text replacements related to the analysis
// The total number of genes involved for this particular kind of dataset // TODO: Revise the wording
#define U133AArrayLength (22283) 

// Queries should be contained within this sub-directory
#define subDirQueries ("query/")

// Results should be output within this sub-directory
#define subDirResults ("Results/")

// Reference files should be contained within this sub-directory
#define subDirFiles ("reffiles-tab/")

#define separator ('_') // A separator used within file names

//-----------------------------------------------------------------------------------

#if defined(__CUDACC__)
/**
 * This macro checks return value of the CUDA runtime call and exits
 * the application if the call failed.
 */
#define CUDA_CHECK_RETURN(value) {                           \
  cudaError_t _m_cudaStat = value;                           \
  if (_m_cudaStat != cudaSuccess) {                          \
    fprintf(stderr, "Error %s at line %d in file %s\n",      \
        cudaGetErrorString(_m_cudaStat), __LINE__, __FILE__);\
    exit(1);                                                 \
  }}

#endif

#if defined(__HIPCC__)
/**
 * This macro checks return value of the HIP runtime call and exits
 * the application if the call failed.
 */
#define HIP_CHECK_RETURN(value) {                           \
  hipError_t _m_hipStat = value;                            \
  if (_m_hipStat != hipSuccess) {                           \
    fprintf(stderr, "Error %s at line %d in file %s\n",     \
        hipGetErrorString(_m_hipStat), __LINE__, __FILE__); \
    exit(1);                                                \
  }}

#endif


//-----------------------------------------------------------------------------------

// General global variables
const int threadsPerBlock = 128;
const bool promptForInput = true; // If false, just use the default input parameters & don't prompt

// Variables related to user input
const int minRandomGenerations = 100;
const int maxRandomGenerations = 1000000;
const int defaultRandomGenerations = 100000;
const int maxENFP = 5;
const int defaultENFP = 1;
const int defaultCompoundChoice = 1;

//-----------------------------------------------------------------------------------

// Prototypes of functions used

// User input functions
int requestNRandomGenerations();
int requestENFP();
int requestCompoundChoice();

// General file & directory functions
int changeToDirectory(const std::string &);
int getCurrentPath(char* buffer);
int changeToSubDirectory(const std::string &, const std::string &);
int getFilesInDirectory (const std::string &, std::vector<std::string> &, const std::string &);

// File reading / parsing functions
void parseQueryFile (const std::string &, std::vector<std::string> &, std::vector<int> & );
std::string parseDrugInfoFromFilename(const std::string &, const int &);
void populateRefGeneNameList(const std::string &, std::vector<std::string> &);
void populateRefRegulationValues(const std::string &, int*, const bool);

// Output function
void writeOutputFileHeader(std::ofstream &outdata, const std::string &sigFilename,
    const int &randomGenerations, const std::vector<std::string> &geneNameList,
    const std::vector<int> &regNum);

// Main processing function
int processQuery(
    const std::vector<std::string> &refFiles, 
    const std::vector<std::string> &sigGeneNameList,
    const std::vector<int> &sigRegValue,
    const int nRandomGenerations,
    const int compoundChoice,
    const int ENFPvalue,
    std::ofstream &outputStream);

// Helper processing functions
int queryToIndex(
    int *qIndex, 
    const std::vector<std::string> &sigGeneNameList,
    const std::vector<int> &sigRegValue,
    const std::vector<std::string> &refGeneNameList);

inline int getNDrugs(const int compoundChoice);

double computePValue(
    const int nRandomGenerations,
    const int threadsPerBlock,
    const double averageSetScore,
    const int setSize,
    const int signatureByRNGs,
    const double UCmax,
    const float *device_randomIndexArray,
    const int *device_refRegNum,
    float *device_arraysAdded);

double computePValueHelper(const double nAboveThreshold, const int nRandomGenerations);

inline double computeUCMax(const int sigNGenes, const int nGenesTotal);

double computeDotProduct(
    const int *device_v1,
    const int *device_v2,
    const int vLength,
    const int blockSize,
    const int nThreads);

#endif


