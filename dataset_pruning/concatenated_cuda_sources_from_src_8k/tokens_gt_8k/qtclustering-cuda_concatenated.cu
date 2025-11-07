================================================================================
PROGRAM: qtclustering-cuda
SOURCE FILES: 17
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/17: Option.cpp
// RELATIVE PATH: qtclustering-cuda/Option.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include "Option.h"
using namespace std;

void Option::print() {

   cout << "Long Name: " << longName << endl;
   cout << "Short Name: " << shortLetter << endl;
   cout << "Default Value: " << defaultValue << endl;
   cout << "Actual Value: " << value << endl;
   cout << "Type: " << type << endl;
   cout << "helpText: " << helpText << endl;

}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/17: Option.h
// RELATIVE PATH: qtclustering-cuda/Option.h
////////////////////////////////////////////////////////////////////////////////

#ifndef OPTION_H
#define OPTION_H

#include <string>

using namespace std;

enum OptionType {OPT_FLOAT, OPT_INT, OPT_STRING, OPT_BOOL,
                 OPT_VECFLOAT, OPT_VECINT, OPT_VECSTRING};

// ****************************************************************************
// Class:  Option
//
// Purpose:
//   Encapsulation of a single option, to be used by an option parser.
//
// Programmer:  Kyle Spafford
// Creation:    August 4, 2009
//
// ****************************************************************************
class Option {

  public:

   string longName;
   char   shortLetter;
   string defaultValue;
   string value;
   OptionType type;
   string helpText;

   void print();
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/17: OptionParser.cpp
// RELATIVE PATH: qtclustering-cuda/OptionParser.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <vector>
#include <map>
#include "OptionParser.h"
#include "Utility.h"
#include <sstream>
#include <fstream>
#include <iomanip>

using namespace std;

OptionParser::OptionParser()
  : helpRequested( false )
{
    addOption("configFile", OPT_STRING, "",
              "specify configuration file", 'c');
    addOption("help", OPT_BOOL, "", "print this usage", 'h');
}

void OptionParser::addOption(const string &longName,
                             OptionType type,
                             const string &defaultValue,
                             const string &helpText,
                             char shortLetter)
{
  Option opt;
  opt.longName = longName;
  opt.type = type;
  opt.defaultValue = defaultValue;
  opt.value = defaultValue;
  opt.helpText = helpText;
  opt.shortLetter = shortLetter;
  if (optionMap.count(longName)>0)
      cout << "Internal error: used option long name '"<<longName<<"' twice.\n";
  optionMap[longName] = opt;
  if (shortLetter != '\0')
  {
      if (shortLetterMap.count(shortLetter)>0)
          cout << "Internal error: used option short letter '"
               << shortLetter<<"' twice (for '"
               << shortLetterMap[opt.shortLetter]
               << "' and '"
               << longName <<"')\n";
      shortLetterMap[opt.shortLetter] = opt.longName;
  }
}

bool OptionParser::parse(int argc, const char *const argv[])
{
    vector<string> args;
    for (int i=1; i<argc; i++)
        args.push_back(argv[i]);
    return parse(args);
}

//
// Modifications:
//   Jeremy Meredith, Thu Nov  4 14:42:18 EDT 2010
//   Don't print out usage here; count on the caller to do that.
//   The main reason is we parse the options in parallel and
//   don't want every task to print an error or help text.
//
bool OptionParser::parse(const vector<string> &args) {

   for (int i=0; i<args.size(); i++) {

      //parse arguments
      string temp = args[i];
      if (temp[0] != '-')
      {
         cout << "failure, no leading - in option: " << temp << "\n";
         cout << "Ignoring remaining options" << endl;
         return false;
      }
      else if (temp[0] == '-' && temp[1] == '-') //Long Name argument
      {
         string longName = temp.substr(2);
         if (longName=="configFile" && ! (i+1>=args.size())) {
             if (!parseFile(args[i+1]))
             {
                 return false;
             }
             i++;
             continue;
         }
         if (optionMap.find(longName) == optionMap.end()) {
            cout << "Option not recognized: " << temp << endl;
            cout << "Ignoring remaining options" << endl;
            return false;
         }
         if (optionMap[longName].type == OPT_BOOL) {
            //Option is bool and is flagged true
            optionMap[longName].value = "true";
         } else {
            if (i+1 >= args.size()) {
               cout << "failure, option: " << temp << " with no value\n";
               cout << "Ignoring remaining options" << endl;
               return false;
            } else {
               optionMap[longName].value = args[i+1];
               i++;
            }
         }
      }
      else  //Short name argument
      {
          int nopts = temp.length()-1;
          for (int p=0; p<nopts; p++)
          {
              char shortLetter = temp[p+1];
              if (shortLetterMap.find(shortLetter) == shortLetterMap.end()) {
                  cout << "Option: " << temp << " not recognized.\n";
                  cout << "Ignoring remaining options" << endl;
                  return false;
              }
              string longName = shortLetterMap[shortLetter];
              if (longName=="configFile" && ! (i+1>=args.size())) {
                  if (!parseFile(args[i+1]))
                  {
                      return false;
                  }
                  i++;
                  continue;
              }

              if (optionMap[longName].type == OPT_BOOL) {
                  //Option is bool and is flagged true
                  optionMap[longName].value = "true";
              } else {
                  if (i+1 >= args.size() || p < nopts-1)
                  {
                      //usage();
                      cout << "failure, option: -" << shortLetter << " with no value\n";
                      cout << "Ignoring remaining options" << endl;
                      return false;
                  }
                  else
                  {
                      optionMap[longName].value = args[i+1];
                      i++;
                  }
              }
          }
      }
   }

   if (getOptionBool("help"))
   {
       helpRequested = true;
       return false;
   }

   return true;
}

void OptionParser::print() const {

   vector<string> printed;

    OptionMap::const_iterator i = optionMap.begin();
   cout << "Printing Options" << endl;
   while(i != optionMap.end()) {
      Option o = i->second;
      bool skip = false;
      for (int j=0; j<printed.size(); j++) {
         if (printed[j] == o.longName) skip = true;
      }
      if (!skip) {
        printed.push_back(o.longName);
        o.print();
        i++;
        cout << "---------------------" << endl;
      } else { i++; }
   }

}

long long OptionParser::getOptionInt(const string &name) const {

   long long retVal;

    OptionMap::const_iterator iter = optionMap.find( name );
   if (iter == optionMap.end()) {
     cout << "getOptionInt: option name \"" << name << "\" not recognized.\n";
     return -9999;
   }

   stringstream ss(iter->second.value);
   ss >> retVal;

   return retVal;

}

float OptionParser::getOptionFloat(const string &name) const {

   float retVal;

    OptionMap::const_iterator iter = optionMap.find( name );
   if (iter == optionMap.end()) {
     cout << "getOptionFloat: option name \"" << name << "\" not recognized.\n";
     return -9999;
   }

   stringstream ss(iter->second.value);
   ss >> retVal;

   return retVal;
}

bool OptionParser::getOptionBool(const string &name) const {

   int retVal;

    OptionMap::const_iterator iter = optionMap.find( name );
   if (iter == optionMap.end()) {
     cout << "getOptionBool: option name \"" << name << "\" not recognized.\n";
     return false;
   }

   return (iter->second.value == "true");
}
string OptionParser::getOptionString(const string &name) const {
    OptionMap::const_iterator iter = optionMap.find( name );
   if (iter == optionMap.end()) {
     cout << "getOptionString: option name \"" << name << "\" not recognized.\n";
     return "ERROR - Option not recognized";
   }
   return iter->second.value;
}

vector<long long> OptionParser::getOptionVecInt(const string &name) const {


   vector<long long> retval = vector<long long>(0);
    OptionMap::const_iterator iter = optionMap.find( name );
   if (iter == optionMap.end()) {
     cout << "getOptionVecInt: option name \"" << name << "\" not recognized.\n";
     return retval;
   }

   vector<string> tokens = SplitValues(iter->second.value, ',');
   for (int i=0; i<tokens.size(); i++) {
       stringstream ss(tokens[i]);
       long long j;
       ss >> j;
       retval.push_back(j);
   }
   return retval;
}
vector<float> OptionParser::getOptionVecFloat(const string &name) const {

   vector<float> retval = vector<float>(0);
    OptionMap::const_iterator iter = optionMap.find( name );
   if (iter == optionMap.end()) {
     cout << "getOptionVecFloat: option name \"" << name << "\" not recognized.\n";
     return retval;
   }
   vector<string> tokens = SplitValues(iter->second.value, ',');
   for (int i=0; i<tokens.size(); i++) {
       stringstream ss(tokens[i]);
       float f;
       ss >> f;
       cout << "F: " << f << endl;
       retval.push_back(f);
   }
   return retval;
}

vector<string> OptionParser::getOptionVecString(const string &name) const {

   vector<string> retval = vector<string>(0);
    OptionMap::const_iterator iter = optionMap.find( name );
   if (iter == optionMap.end()) {
     cout << "getOptionVecString: option name \"" << name << "\" not recognized.\n";
     return retval;
   }
   vector<string> tokens = SplitValues(iter->second.value, ',');
   for (int i=0; i<tokens.size(); i++) {
       stringstream ss(tokens[i]);
       string s;
       ss >> s;
       retval.push_back(s);
   }
   return retval;
}


void OptionParser::printHelp(const string &optionName) const {

    OptionMap::const_iterator iter = optionMap.find( optionName );
   if (iter == optionMap.end()) {
     cout << "printHelp: option name \"" << optionName << "\" not recognized.\n";
   } else {
      cout << iter->second.helpText;
   }
}

bool OptionParser::parseFile(const string &fileName) {

   ifstream inf(fileName.c_str());
   string line;
   vector<string> optionsFromFile;

   if (!inf.good()) {
      cout << "Bad config file" << endl;
      return false;
   }

   while (!getline(inf, line).eof())
   {
      if (line[0] == '#')
         continue;
      else {
         vector<string> tokens = SplitValues(line, ' ');
         for (int i=0; i<tokens.size(); i++) {
            if (i==0) {
                optionsFromFile.push_back("--"+tokens[i]);
             } else {
                optionsFromFile.push_back(tokens[i]);
             }
         }
      }
   }

   inf.close();
   return parse(optionsFromFile);
}


void OptionParser::usage() const {


   string type;
   cout << "Usage: benchmark ";
    OptionMap::const_iterator j = optionMap.begin();

   Option jo = j->second;
   cout << "[--" << jo.longName << " ";

   if (jo.type == OPT_INT || jo.type == OPT_FLOAT)
      type = "number";
   else if (jo.type == OPT_BOOL)
      type = "";
   else if (jo.type == OPT_STRING)
      type = "value";
   else if (jo.type == OPT_VECFLOAT || jo.type == OPT_VECINT)
      type = "n1,n2,...";
   else if (jo.type == OPT_VECSTRING)
      type = "value1,value2,...";
   cout << type << "]" << endl;

   while (++j !=optionMap.end()) {
      jo = j->second;
      cout << "                 [--" << jo.longName << " ";

      if (jo.type == OPT_INT || jo.type == OPT_FLOAT)
          type = "number";
      else if (jo.type == OPT_BOOL)
          type = "";
      else if (jo.type == OPT_STRING)
         type = "value";
      else if (jo.type == OPT_VECFLOAT || jo.type == OPT_VECINT)
          type = "n1,n2,...";
      else if (jo.type == OPT_VECSTRING)
          type = "value1,value2,...";

      cout << type << "]" << endl;
   }

   cout << endl;
   cout << "Available Options: " << endl;
    OptionMap::const_iterator i = optionMap.begin();
   while(i != optionMap.end()) {
      Option o = i->second;
      cout << "    ";
      if (o.shortLetter)
          cout << "-" << o.shortLetter << ", ";
      else
          cout << "    ";
      cout << setiosflags(ios::left) << setw(25)
           << "--" + o.longName + "    " << o.helpText << endl;

      i++;
   }

}




////////////////////////////////////////////////////////////////////////////////
// FILE 4/17: OptionParser.h
// RELATIVE PATH: qtclustering-cuda/OptionParser.h
////////////////////////////////////////////////////////////////////////////////

#ifndef OPTION_PARSER_H
#define OPTION_PARSER_H

#include <iostream>
#include <string>
#include <vector>
#include <map>

#include "Option.h"

using namespace std;

// ****************************************************************************
// Class:  OptionParser
//
// Purpose:
//   Class used to specify and parse command-line options to programs.
//
// Programmer:  Kyle Spafford
// Creation:    August 4, 2009
//
// ****************************************************************************
class OptionParser
{
  private:
    typedef std::map<std::string, Option> OptionMap;

    OptionMap optionMap;
    map<char, string>   shortLetterMap;

    bool helpRequested;

  public:

    OptionParser();
    void addOption(const string &longName,
                   OptionType type,
                   const string &defaultValue,
                   const string &helpText = "No help specified",
                   char shortLetter = '\0');

    void print() const;

    //Returns false on failure, true on success
    bool parse(int argc, const char *const argv[]);
    bool parse(const vector<string> &args);
    bool parseFile(const string &fileName);

    //Accessors for options
    long long   getOptionInt(const string &name) const;
    float       getOptionFloat(const string &name) const;
    bool        getOptionBool(const string &name) const;
    string      getOptionString(const string &name) const;

    vector<long long>     getOptionVecInt(const string &name) const;
    vector<float>         getOptionVecFloat(const string &name) const;
    vector<string>        getOptionVecString(const string &name) const;

    void printHelp(const string &optionName) const;
    void usage() const;

    bool HelpRequested( void ) const    { return helpRequested; }
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/17: QTC.cu
// RELATIVE PATH: qtclustering-cuda/QTC.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <chrono>
#include <sstream>
#include <iostream>
#include <fstream>
#include "tuningParameters.h"
#include "qtclib.h"
#include "OptionParser.h"
#include "libdata.h"

#include "cudacommon.h"
#define _USE_MATH_DEFINES
#include <float.h>
#include "comm.h"


using namespace std;

#include "kernels_common.h"
#include "kernels_compact_storage.h"

// ****************************************************************************
// Function: addBenchmarkSpecOptions
//
// Purpose:
//   Add benchmark specific options parsing.  The user is allowed to specify
//   the size of the input data in megabytes if they are not using a
//   predefined size (i.e. the -s option).
//
// Arguments:
//   op: the options parser / parameter database
//
// Programmer: Anthony Danalis
// Creation: February 04, 2011
// Returns:  nothing
//
// ****************************************************************************
void addBenchmarkSpecOptions(OptionParser &op){
  op.addOption("PointCount", OPT_INT, "4096", "point count (default: 4096)");
  op.addOption("Threshold", OPT_FLOAT, "1", "cluster diameter threshold (default: 1)");
  op.addOption("SaveOutput", OPT_BOOL, "", "Save output results in files (default: false)");
  op.addOption("Verbose", OPT_BOOL, "", "Print cluster cardinalities (default: false)");
}

// ****************************************************************************
// Function: RunBenchmark
//
// Purpose:
//   Calls single precision and, if viable, double precision QT-Clustering
//   benchmark.
//
// Arguments:
//  resultDB: the benchmark stores its results in this ResultDatabase
//  op: the options parser / parameter database
//
// Returns:  nothing
//
// Programmer: Anthony Danalis
// Creation: February 04, 2011
//
// ****************************************************************************
void runTest(const string& name, OptionParser& op);

void RunBenchmark(OptionParser &op){
  runTest("QTC", op);
}

// ****************************************************************************
// Function: calculate_participants
//
// Purpose:
//   This function decides how many GPUs (up to the maximum requested by the user)
//   and threadblocks per GPU will be used. It also returns the total number of
//   thread-blocks across all GPUs and the number of thread-blocks that are in nodes
//   before the current one.
//   In the future, the behavior of this function should be decided based on
//   auto-tuning instead of arbitrary decisions.
//
// Arguments:
//   The number of nodes requested by the user and the four
//   variables that the function computes (passed by reference)
//
//
// Returns:  nothing
//
// Programmer: Anthony Danalis
// Creation: May 25, 2011
//
// ****************************************************************************
void calculate_participants(int point_count, int node_count, int cwrank,
                            int *thread_block_count,
                            int *total_thread_block_count,
                            int *active_node_count){

  int ac_nd_cnt, thr_blc_cnt, total_thr_blc_cnt;

  ac_nd_cnt = node_count;
  if( point_count <= (node_count-1) * SM_COUNT * GPU_MIN_SATURATION_FACTOR ){
    int K = SM_COUNT * GPU_MIN_SATURATION_FACTOR;
    ac_nd_cnt = (point_count+K-1) / K;
  }

  if( point_count >= ac_nd_cnt * SM_COUNT * OVR_SBSCR_FACTOR ){
    thr_blc_cnt = SM_COUNT * OVR_SBSCR_FACTOR;
    total_thr_blc_cnt = thr_blc_cnt * ac_nd_cnt;
  }else{
    thr_blc_cnt = point_count/ac_nd_cnt;
    if( cwrank < point_count%ac_nd_cnt ){
      thr_blc_cnt++;
    }
    total_thr_blc_cnt = point_count;
  }

  *active_node_count  = ac_nd_cnt;
  *thread_block_count = thr_blc_cnt;
  *total_thread_block_count = total_thr_blc_cnt;

  return;
}

// ****************************************************************************
// Function: runTest
//
// Purpose:
//   This benchmark measures the performance of applying QT-clustering on
//   single precision data.
//
// Arguments:
//  resultDB: the benchmark stores its results in this ResultDatabase
//  op: the options parser / parameter database
//
// Returns:  nothing
//
// Programmer: Anthony Danalis
// Creation: February 04, 2011
//
// ****************************************************************************

void runTest(const string& name, OptionParser& op)
{
  int matrix_type = 0x0;
  if( 0 == comm_get_rank() ){
    matrix_type |= GLOBAL_MEMORY;

    // find out what type of distance matrix we will be using.
    matrix_type |= COMPACT_STORAGE_MATRIX;
  }
  comm_broadcast ( &matrix_type, 1, COMM_TYPE_INT, 0);

  QTC(name, op, matrix_type);

}

void QTC(const string& name, OptionParser& op, int matrix_type){
  ofstream debug_out, seeds_out;
  void *Ai_mask, *cardnl, *ungrpd_pnts_indr, *clustered_pnts_mask, *result, *dist_to_clust;
  void *indr_mtrx, *degrees;
  int *indr_mtrx_host, *ungrpd_pnts_indr_host, *cardinalities, *output;
  bool save_clusters = false;
  bool be_verbose = false;
  void *distance_matrix_gmem, *distance_matrix;
  float *dist_source, *pnts = NULL;
  float threshold = 1.0f;
  unsigned long int i;
  int max_degree, thread_block_count, total_thread_block_count, active_node_count;
  int cwrank=0, node_count=1, tpb, max_card, iter=0;
  unsigned long int dst_matrix_elems, point_count, max_point_count;

  point_count = op.getOptionInt("PointCount");
  threshold = op.getOptionFloat("Threshold");
  save_clusters = op.getOptionBool("SaveOutput");
  be_verbose = op.getOptionBool("Verbose");


  // TODO - only deal with this size-switch once
  int def_size = op.getOptionInt("size");
  switch( def_size ) {
    case 1:
      // size == 1 should match default values of PointCount,
      // Threshold, TextureMem, and CompactStorage parameters.
      // (i.e., -s 1 is the default)
      point_count    = 4*1024;
      break;
    case 2:
      point_count    = 8*1024;
      break;
    case 3:
      point_count    = 16*1024;
      break;
    case 4:
      point_count    = 16*1024;
      break;
    case 5:
      point_count    = 26*1024;
      break;
    default:
      fprintf( stderr, "unsupported size %d given; terminating\n", def_size );
      return;
  }

  cwrank = comm_get_rank();
  node_count = comm_get_size();

  if( cwrank == 0 ){
    pnts = generate_synthetic_data(&dist_source, &indr_mtrx_host, &max_degree, threshold, point_count, matrix_type);
  }

  comm_broadcast ( &point_count, 1, COMM_TYPE_INT, 0);
  comm_broadcast ( &max_degree, 1, COMM_TYPE_INT, 0);

  dst_matrix_elems = point_count*max_degree;

  if( cwrank != 0 ){ // For all nodes except zero, in a distributed run.
    dist_source = (float*) malloc (sizeof(float)*dst_matrix_elems);
    indr_mtrx_host = (int*) malloc (sizeof(int)*point_count*max_degree);
  }
  // If we need to print the actual clusters later on, we'll need to have all points in all nodes.
  if( save_clusters ){
    if( cwrank != 0 ){
      pnts = (float *)malloc( 2*point_count*sizeof(float) );
    }
    comm_broadcast ( pnts, 2*point_count, COMM_TYPE_FLOAT, 0);
  }

  comm_broadcast ( dist_source, dst_matrix_elems, COMM_TYPE_FLOAT, 0);
  comm_broadcast ( indr_mtrx_host, point_count*max_degree, COMM_TYPE_INT, 0);

  assert( max_degree > 0 );

  calculate_participants(point_count, node_count, cwrank, &thread_block_count, &total_thread_block_count, &active_node_count);

  ungrpd_pnts_indr_host = (int*) malloc (sizeof(int)*point_count);
  for(i=0; i<point_count; i++){
    ungrpd_pnts_indr_host[i] = i;
  }

  cardinalities = (int*) malloc (sizeof(int)*2);
  output = (int*) malloc (sizeof(int)*max_degree);

  allocDeviceBuffer(&distance_matrix_gmem, dst_matrix_elems*sizeof(float));
  CHECK_CUDA_ERROR();

  // This is the N*Delta indirection matrix
  allocDeviceBuffer(&indr_mtrx, point_count*max_degree*sizeof(int));

  allocDeviceBuffer(&degrees,             point_count*sizeof(int));
  allocDeviceBuffer(&ungrpd_pnts_indr,    point_count*sizeof(int));
  allocDeviceBuffer(&Ai_mask,             thread_block_count*point_count*sizeof(char));
  allocDeviceBuffer(&dist_to_clust,       thread_block_count*max_degree*sizeof(float));
  allocDeviceBuffer(&clustered_pnts_mask, point_count*sizeof(char));
  allocDeviceBuffer(&cardnl,              thread_block_count*2*sizeof(int));
  allocDeviceBuffer(&result,              point_count*sizeof(int));
#ifdef DEBUG
    int* cardinalities_debug = (int*) malloc (sizeof(int)*thread_block_count*2);
#endif

  // Copy to device, and record transfer time
  copyToDevice(distance_matrix_gmem, dist_source, dst_matrix_elems*sizeof(float));
  copyToDevice(indr_mtrx, indr_mtrx_host, point_count*max_degree*sizeof(int));
  copyToDevice(ungrpd_pnts_indr, ungrpd_pnts_indr_host, point_count*sizeof(int));
  cudaMemset(clustered_pnts_mask, 0, point_count*sizeof(char));
  cudaMemset(dist_to_clust, 0, max_degree*thread_block_count*sizeof(float));

  tpb = ( point_count > THREADSPERBLOCK )? THREADSPERBLOCK : point_count;
  compute_degrees<<<thread_block_count, tpb>>>((int *)indr_mtrx, (int *)degrees, point_count, max_degree);
  cudaDeviceSynchronize();
  CHECK_CUDA_ERROR();

  // The names of the saved outputs, if enabled, are "p", "p_seeds", and "p."
  if( 0 == cwrank ){
    if( save_clusters ){
      debug_out.open("p");
      for(i=0; i<point_count; i++){
        debug_out << pnts[2*i] << " " << pnts[2*i+1] << endl;
      }
      debug_out.close();
      seeds_out.open("p_seeds");
    }

    cout << "\nInitial ThreadBlockCount: " << thread_block_count;
    cout << " PointCount: " << point_count;
    cout << " Max degree: " << max_degree << "\n" << endl;
    cout.flush();
  }

  max_point_count = point_count;

  tpb = THREADSPERBLOCK;

  distance_matrix = distance_matrix_gmem;

  // Kernel execution
  double qtc_time = 0.0, trim_time = 0.0, update_time = 0.0;

  do{
    stringstream ss;
    int winner_node=-1;
    int winner_index=-1;
    bool this_node_participates = true;

    ++iter;

    calculate_participants(point_count, node_count, cwrank, &thread_block_count, &total_thread_block_count, &active_node_count);

    // If there are only a few elements left to cluster, reduce the number of participating nodes (GPUs).
    if( cwrank >= active_node_count ){
      this_node_participates = false;
    }
    comm_update_communicator(cwrank, active_node_count);
    if( !this_node_participates )
      break;
    cwrank = comm_get_rank();

    auto start = std::chrono::steady_clock::now();

    // Main kernel
    QTC_device<<<thread_block_count, tpb>>>((float*)distance_matrix, (char *)Ai_mask, (char *)clustered_pnts_mask,
        (int *)indr_mtrx, (int *)cardnl, (int *)ungrpd_pnts_indr,
        (float *)dist_to_clust, (int *)degrees, point_count, max_point_count,
        max_degree, threshold, cwrank, active_node_count,
        total_thread_block_count);

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    qtc_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    CHECK_CUDA_ERROR();

#ifdef DEBUG
    printf("cardinalities\n");
    copyFromDevice( cardinalities_debug, cardnl, 2*576*sizeof(int) );
    for (int i = 0; i < 576*2; i++)
     printf("%d %d\n", i, cardinalities_debug[i]);
#endif

    if( thread_block_count > 1 ){
      // We are reducing 128 numbers or less, so one thread should be sufficient.
      reduce_card_device<<<1, 1>>>((int *)cardnl, thread_block_count);
      cudaDeviceSynchronize();
      CHECK_CUDA_ERROR();
    }

    copyFromDevice( cardinalities, cardnl, 2*sizeof(int) );
    max_card     = cardinalities[0];
    winner_index = cardinalities[1];

    comm_barrier();

    comm_find_winner(&max_card, &winner_node, &winner_index, cwrank, max_point_count+1);

    if( be_verbose && cwrank == winner_node){ // for non-parallel cases, both "cwrank" and "winner_node" should be zero.
      cout << "[" << cwrank << "] Cluster Cardinality: " << max_card << " (Node: " << cwrank << ", index: " << winner_index << ")" << endl;
    }

    start = std::chrono::steady_clock::now();

    trim_ungrouped_pnts_indr_array<<<1, tpb>>>(winner_index, (int*)ungrpd_pnts_indr, (float*)distance_matrix,
        (int *)result, (char *)Ai_mask, (char *)clustered_pnts_mask,
        (int *)indr_mtrx, (int *)cardnl, (float *)dist_to_clust, (int *)degrees,
        point_count, max_point_count, max_degree, threshold);
    cudaDeviceSynchronize();
    CHECK_CUDA_ERROR();

    end = std::chrono::steady_clock::now();
    trim_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    if( cwrank == winner_node){ // for non-parallel cases, these should both be zero.
      if( save_clusters ){
        ss << "p." << iter;
        debug_out.open(ss.str().c_str());
      }

      copyFromDevice(output, (void *)result, max_card*sizeof(int) );

      if( save_clusters ){
        for(int i=0; i<max_card; i++){
          debug_out << pnts[2*output[i]] << " " << pnts[2*output[i]+1] << endl;
        }
        seeds_out << pnts[2*winner_index] << " " << pnts[2*winner_index+1] << endl;
        debug_out.close();
      }
    }

    start = std::chrono::steady_clock::now();

    update_clustered_pnts_mask<<<1, tpb>>>((char *)clustered_pnts_mask, (char *)Ai_mask, max_point_count);
    cudaDeviceSynchronize();
    CHECK_CUDA_ERROR();

    end = std::chrono::steady_clock::now();
    update_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    point_count -= max_card;

  }while( max_card > 1 && point_count );


  if( save_clusters ){
    seeds_out.close();
  }

  if( cwrank == 0){
    cout << "QTC is complete. Clustering iteration count: " << iter << endl;
    cout << "\nKernel execution time\n";
    cout << "qtc: " << qtc_time * 1e-9f << " (s)\n";
    cout << "trim: " << trim_time * 1e-9f << " (s)\n";
    cout << "update: " << update_time * 1e-9f << " (s)\n";
    cout << "total: " << (qtc_time + trim_time + update_time) * 1e-9f << " (s)\n";
    cout.flush();
  }

  free(dist_source);
  free(indr_mtrx_host);
  free(output);
  free(cardinalities);
#ifdef DEBUG
  free(cardinalities_debug);
#endif

  freeDeviceBuffer(distance_matrix_gmem);
  freeDeviceBuffer(indr_mtrx);
  freeDeviceBuffer(degrees);
  freeDeviceBuffer(ungrpd_pnts_indr);
  freeDeviceBuffer(Ai_mask);
  freeDeviceBuffer(dist_to_clust);
  freeDeviceBuffer(clustered_pnts_mask);
  freeDeviceBuffer(cardnl);
  freeDeviceBuffer(result);

  return;
}

////////////////////////////////////////////////////////////////////////////////

void allocDeviceBuffer(void** bufferp, unsigned long bytes)
{
  cudaMalloc(bufferp, bytes);
  CHECK_CUDA_ERROR();
}

void freeDeviceBuffer(void* buffer)
{
  cudaFree(buffer);
}

void copyToDevice(void* to_device, void* from_host, unsigned long bytes)
{
  cudaMemcpy(to_device, from_host, bytes, cudaMemcpyHostToDevice);
  CHECK_CUDA_ERROR();
}

void copyFromDevice(void* to_host, void* from_device, unsigned long bytes)
{
  cudaMemcpy(to_host, from_device, bytes, cudaMemcpyDeviceToHost);
  CHECK_CUDA_ERROR();
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/17: Utility.h
// RELATIVE PATH: qtclustering-cuda/Utility.h
////////////////////////////////////////////////////////////////////////////////

#ifndef UTILITY_H
#define UTILITY_H

#include <sstream>
#include <math.h>

// ****************************************************************************
// File:  Utility.h
//
// Purpose:
//   Various generic utility routines having to do with string and number
//   manipulation.
//
// Programmer:  Jeremy Meredith
// Creation:    September 18, 2009
// Modified:    Jan 2010, rothpc
//    Jeremy Meredith, Tue Oct  9 17:25:25 EDT 2012
//    Round is c99, not Windows-friendly.  Assuming we are using
//    positive values, replaced it with an equivalent of int(x+.5).
//
// ****************************************************************************

inline std::string HumanReadable(long long value, long long *rounding=0)
{
    std::ostringstream vstr;
    long long pVal;
    if (value>10ll*1024*1024*1024)
    {
        pVal = (long long)(0.5 + value/(1024.0*1024*1024));
        if (rounding)
            *rounding = pVal*1024*1024*1024 - value;
        vstr << pVal << 'G';
    }
    else if (value>10ll*1024*1024)
    {
        pVal = (long long)(0.5 + value/(1024.0*1024));
        if (rounding)
            *rounding = pVal*1024*1024 - value;
        vstr << pVal << 'M';
    }
    else if (value>10ll*1024)
    {
        pVal = (long long)(0.5 + value/(1024.0));
        if (rounding)
            *rounding = pVal*1024 - value;
        vstr << pVal << 'k';
    }
    else
    {
        if (rounding)
            *rounding = 0;
        vstr << value;
    }
    return vstr.str();
}

inline vector<string> SplitValues(const std::string &buff, char delim)
{
    vector<std::string> output;
    std::string tmp="";
    for (size_t i=0; i<buff.length(); i++)
    {
       if (buff[i] == delim)
       {
          if (!tmp.empty())
             output.push_back(tmp);
          tmp = "";
       }
       else
       {
          tmp += buff[i];
       }
    }
    if (!tmp.empty())
       output.push_back(tmp);

    return output;
}

#ifdef _WIN32

// On Windows, srand48 and drand48 don't exist.
// Create convenience routines that use srand/rand
// and let developers continue to use the -48 versions.

inline void srand48(unsigned int seed)
{
    srand(seed);
}

inline double drand48()
{
    return double(rand()) / RAND_MAX;
}

#endif // _WIN32

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/17: comm.cpp
// RELATIVE PATH: qtclustering-cuda/comm.cpp
////////////////////////////////////////////////////////////////////////////////

#include "comm.h"
#include <iostream>

using namespace std;

#if defined(PARALLEL)
MPI_Comm _qtc_mpi_communicator = MPI_COMM_WORLD;
#endif

int comm_get_rank(void){
    int rank=0;
#if defined(PARALLEL)
    MPI_Comm_rank( _qtc_mpi_communicator, &rank );
#endif
    return rank;
}

int comm_get_size(void){
    int node_count=1;
#if defined(PARALLEL)
    MPI_Comm_size( _qtc_mpi_communicator, &node_count );
#endif // defined(PARALLEL)
    return node_count;
}


void comm_broadcast( void *ptr, int cnt, int type, int source){
#if defined(PARALLEL)
    switch(type){
        case COMM_TYPE_INT:
            MPI_Bcast ( ptr, cnt, MPI_INT, source, _qtc_mpi_communicator );
            break;
        case COMM_TYPE_FLOAT:
            MPI_Bcast ( ptr, cnt, MPI_FLOAT, source, _qtc_mpi_communicator );
            break;
        default:
            break;
    }
#endif // defined(PARALLEL)
    return;
}


void comm_barrier(){
#if defined(PARALLEL)
    MPI_Barrier (_qtc_mpi_communicator);
#endif
    return;
}

void comm_find_winner(int *max_card, int *winner_node, int *winner_index, int cwrank, int max_index){
#if defined(PARALLEL)
    int glb_max_card = 0, index = *winner_index;
    // Reduce the cardinalities to see what the highest value is.
    MPI_Allreduce (max_card, &glb_max_card, 1, MPI_INT, MPI_MAX, _qtc_mpi_communicator);

    // If I'm not one of the winners, set my index to max
    if(*max_card != glb_max_card)
        index = max_index;

    MPI_Allreduce (&index, winner_index, 1, MPI_INT, MPI_MIN, _qtc_mpi_communicator);

    *max_card = glb_max_card;

    if( index == *winner_index ){
        *winner_node = cwrank;
    }else{
        *winner_node = -1;
    }

#else
    *winner_node = 0;
#endif // defined(PARALLEL)
    return;
}


void comm_update_communicator(int cwrank, int active_node_count){
#if defined(PARALLEL)
    static int previous_active_node_count = -1;
    int this_node_participates = 1;

    if( -1 == previous_active_node_count ){
        previous_active_node_count = active_node_count;
        return;
    }

    if(active_node_count < previous_active_node_count ){
        if( cwrank >= active_node_count ){
            this_node_participates = 0;
            std::cout << "[" << cwrank << "] Shrinking the communicator and staying out of it." << std::endl;
        }
        MPI_Comm_split(_qtc_mpi_communicator, this_node_participates, cwrank, &_qtc_mpi_communicator);
    }
    previous_active_node_count = active_node_count;
#endif
    return;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/17: comm.h
// RELATIVE PATH: qtclustering-cuda/comm.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _COMM_H_
#define _COMM_H_

#if defined(PARALLEL)
#  include "mpi.h"
#endif

#define COMM_TYPE_INT   0
#define COMM_TYPE_FLOAT 1

void comm_update_communicator(int cwrank, int active_node_count);
void comm_find_winner(int *max_card, int *winner_node, int *winner_index, int cwrank, int max_index);
void comm_broadcast( void *ptr, int cnt, int type, int source);
void comm_barrier(void);
int comm_get_size(void);
int comm_get_rank(void);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 9/17: cudacommon.h
// RELATIVE PATH: qtclustering-cuda/cudacommon.h
////////////////////////////////////////////////////////////////////////////////

#ifndef CUDACOMMON_H
#define CUDACOMMON_H

// workaround for OS X Snow Leopard w/ gcc 4.2.1 and CUDA 2.3a
// (undefined __sync_fetch_and_add)
#if defined(__APPLE__)
# if _GLIBCXX_ATOMIC_BUILTINS == 1
#undef _GLIBCXX_ATOMIC_BUILTINS
#endif // _GLIBC_ATOMIC_BUILTINS
#endif // __APPLE__

#include <stdio.h>
#include <cuda.h>

// On Windows, if we call exit, our console may disappear,
// taking the error message with it, so prompt before exiting.
#if defined(_WIN32)
#define safe_exit(val)                          \
{                                               \
    cout << "Press return to exit\n";           \
    cin.get();                                  \
    exit(val);                                  \
}
#else
#define safe_exit(val) exit(val)
#endif

#define CHECK_CUDA_ERROR()                                                    \
{                                                                             \
    cudaError_t err = cudaGetLastError();                                     \
    if (err != cudaSuccess)                                                   \
    {                                                                         \
        printf("error=%d name=%s at "                                         \
               "ln: %d\n  ",err,cudaGetErrorString(err),__LINE__);            \
        safe_exit(-1);                                                        \
    }                                                                         \
}

// Alternative macro to catch CUDA errors
#define CUDA_SAFE_CALL( call) do {                                            \
   cudaError_t err = call;                                                      \
   if (cudaSuccess != err) {                                                  \
       fprintf(stderr, "Cuda error in file '%s' in line %i : %s.\n",          \
           __FILE__, __LINE__, cudaGetErrorString( err) );                    \
       safe_exit(EXIT_FAILURE);                                               \
   }                                                                          \
} while (0)

// Alleviate aliasing issues
#define RESTRICT __restrict__

#endif // CUDACOMMON_H



////////////////////////////////////////////////////////////////////////////////
// FILE 10/17: kernels_common.h
// RELATIVE PATH: qtclustering-cuda/kernels_common.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _KERNELS_COMMON_H_
#define _KERNELS_COMMON_H_

#pragma once
#pragma warning(disable:4996)

#define _USE_MATH_DEFINES
#include <math.h>
#include "tuningParameters.h"
#include "qtc_common.h"

// Forward declarations
__global__ void QTC_device( float *dist_matrix, char *Ai_mask, char *clustered_pnts_mask, int *indr_mtrx, int *cluster_cardinalities, int *ungrpd_pnts_indr, float *dist_to_clust, int *degrees, int point_count, int N0, int max_degree, float threshold, int cwrank, int node_rank, int node_count, int total_thread_block_count);

__device__ int generate_candidate_cluster_compact_storage(int seed_point, int degree, char *Ai_mask, float *compact_storage_dist_matrix, char *clustered_pnts_mask, int *indr_mtrx, float *dist_to_clust, int point_count, int N0, int max_degree, int *candidate_cluster, float threshold);

__device__ int find_closest_point_to_cluster(int seed_point, int latest_point, char *Ai_mask, char *clustered_pnts_mask, float *work, int *indr_mtrx, float *dist_to_clust, int pointCount, int N0, int max_degree, float threshold);

void QTC(const string& name, OptionParser& op, int matrix_type);


inline __device__
int closest_point_reduction(float min_dist, float threshold, int closest_point){
    __shared__ float dist_array[THREADSPERBLOCK];
    __shared__ int point_index_array[THREADSPERBLOCK];

    int tid = threadIdx.x;
    int curThreadCount = blockDim.x*blockDim.y*blockDim.z;

    dist_array[tid] = min_dist;
    point_index_array[tid] = closest_point;

    __syncthreads();

    if(tid == 0 ){
        for(int j=1; j<curThreadCount; j++){
            float dist = dist_array[j];
            // look for a point that is closer, or equally far, but with a smaller index.
            if( (dist < min_dist) || (dist == min_dist && point_index_array[j] < point_index_array[0]) ){
                min_dist = dist;
                point_index_array[0] = point_index_array[j];
            }
        }
        if( min_dist > threshold )
            point_index_array[0] = -1;
    }

    __syncthreads();

    return point_index_array[0];
}


__global__
void reduce_card_device(int *cardinalities, int TB_count){
    int i, max_card = -1, winner_index;

    for(i=0; i<TB_count*2; i+=2){
        if( cardinalities[i] > max_card ){
            max_card = cardinalities[i];
            winner_index = cardinalities[i+1];
        }
    }

    cardinalities[0] = max_card;
    cardinalities[1] = winner_index;

}



__global__ void
compute_degrees(int *indr_mtrx, int *degrees, int N0, int max_degree){
    int tid, tblock_id, TB_count, offset;
    int local_point_count, curThreadCount;
    int starting_point;

    curThreadCount = blockDim.x;
    tid = threadIdx.x;
    tblock_id = blockIdx.x;
    TB_count = gridDim.x;
    local_point_count = (N0+TB_count-1)/TB_count;
    starting_point = tblock_id * local_point_count;
    offset =  starting_point*max_degree;
    indr_mtrx = &indr_mtrx[offset];
    degrees = &degrees[starting_point];

    // The last threadblock might end up with less points.
    if( (tblock_id+1)*local_point_count > N0 )
        local_point_count = MAX(0,N0-starting_point);

    for(int i=0; i+tid < local_point_count; i+=curThreadCount){
        int cnt = 0;
        for(int j=0; j < max_degree; j++){
            if( indr_mtrx[(i+tid)*max_degree+j] >= 0 ){
                ++cnt;
            }
        }
        degrees[i+tid] = cnt;
    }
}

/*
__global__ void
compute_degrees(int *indr_mtrx, int *degrees, int N0, int max_degree){
    int tid, tblock_id, TB_count, offset;
    int local_point_count, curThreadCount;
    int starting_point;

    curThreadCount = blockDim.x*blockDim.y*blockDim.z;
    tid = threadIdx.x;
    tblock_id = (blockIdx.y * gridDim.x + blockIdx.x);
    TB_count = gridDim.y * gridDim.x;
    local_point_count = (N0+TB_count-1)/TB_count;
    starting_point = tblock_id * local_point_count;
    offset =  starting_point*max_degree;
    indr_mtrx = &indr_mtrx[offset];
    degrees = &degrees[starting_point];

    // The last threadblock might end up with less points.
    if( (tblock_id+1)*local_point_count > N0 )
        local_point_count = MAX(0,N0-starting_point);

    for(int i=0; i+tid < local_point_count; i+=curThreadCount){
        int cnt = 0;
        for(int j=0; j < max_degree; j++){
            if( indr_mtrx[(i+tid)*max_degree+j] >= 0 ){
                ++cnt;
            }
        }
        degrees[i+tid] = cnt;
    }
}
*/

__global__ void
update_clustered_pnts_mask(char *clustered_pnts_mask, char *Ai_mask, int N0 ) {
    int tid = threadIdx.x;
    int curThreadCount = blockDim.x*blockDim.y*blockDim.z;

    // If a point is part of the latest winner cluster, then it should be marked as
    // clustered for the future iterations. Otherwise it should be left as it is.
    for(int i = 0; i+tid < N0; i+=curThreadCount){
        clustered_pnts_mask[i+tid] |= Ai_mask[i+tid];
    }
    __syncthreads();
}


__global__ void
trim_ungrouped_pnts_indr_array(int seed_index, int *ungrpd_pnts_indr, float *dist_matrix, int *result_cluster, char *Ai_mask, char *clustered_pnts_mask, int *indr_mtrx, int *cluster_cardinalities, float *dist_to_clust, int *degrees, int point_count, int N0, int max_degree, float threshold) {
    int cnt;
    int tid = threadIdx.x;
    int curThreadCount = blockDim.x*blockDim.y*blockDim.z;
    __shared__ int tmp_pnts[THREADSPERBLOCK];

    int degree = degrees[seed_index];
        (void)generate_candidate_cluster_compact_storage(seed_index, degree, Ai_mask, dist_matrix, clustered_pnts_mask, indr_mtrx,
                                               dist_to_clust, point_count, N0, max_degree, result_cluster, threshold);

    __shared__ int cnt_sh;
    __shared__ bool flag_sh;

    if( 0 == tid ){
        cnt_sh = 0;
        flag_sh = false;
    }
    __syncthreads();

    for(int i = 0; i+tid < point_count; i+=curThreadCount){
        // Have all threads make a coalesced read of contiguous global memory and copy the points assuming they are all good.
        tmp_pnts[tid] = ungrpd_pnts_indr[i+tid];
        int pnt = tmp_pnts[tid];
        // If a point is bad (which should not happen very often), raise a global flag so that thread zero fixes the problem.
        if( 1 == Ai_mask[pnt] ){
            flag_sh = true;
            tmp_pnts[tid] = INVALID_POINT_MARKER;
        }else{
            ungrpd_pnts_indr[cnt_sh+tid] = pnt;
        }

        __syncthreads();

        if( 0 == tid ){
            if( flag_sh ){
                cnt = cnt_sh;
                for(int j = 0; (j < curThreadCount) && (i+j < point_count); j++ ){
                    if( INVALID_POINT_MARKER != tmp_pnts[j] ){
                        ungrpd_pnts_indr[cnt] = tmp_pnts[j];
                        cnt++;
                    }
                }
                cnt_sh = cnt;
            }else{
                cnt_sh += curThreadCount;
            }
            flag_sh  = false;
        }

        __syncthreads();

    }
}


__global__
void QTC_device( float *dist_matrix, char *Ai_mask, char *clustered_pnts_mask, int *indr_mtrx, int *cluster_cardinalities, int *ungrpd_pnts_indr, float *dist_to_clust, int *degrees, int point_count, int N0, int max_degree, float threshold, int node_rank, int node_count, int total_thread_block_count) {
    int max_cardinality = -1;
    int max_cardinality_index;
    int i, tblock_id, tid, base_offset;

    tid = threadIdx.x;
    //tblock_id = (blockIdx.y * gridDim.x + blockIdx.x);
    tblock_id = blockIdx.x;
    Ai_mask = &Ai_mask[tblock_id * N0];
    dist_to_clust = &dist_to_clust[tblock_id * max_degree];
    //base_offset = node_offset+tblock_id;
    base_offset = tblock_id*node_count + node_rank;

    // for i loop of the algorithm.
    // Each thread iterates over all points that the whole thread-block owns
    for(i = base_offset; i < point_count; i+= total_thread_block_count ){
        int cnt;
        int seed_index = ungrpd_pnts_indr[i];
        int degree = degrees[seed_index];
        if( degree <= max_cardinality ) continue;
            cnt = generate_candidate_cluster_compact_storage( seed_index, degree, Ai_mask, dist_matrix,
                                                    clustered_pnts_mask, indr_mtrx, dist_to_clust,
                                                    point_count, N0, max_degree, NULL, threshold);
        if( cnt > max_cardinality ){
            max_cardinality = cnt;
            max_cardinality_index = seed_index;
        }
    } // for (i

    // since only three elements per block go to the global memory, the offset is:
    //int card_offset = (blockIdx.y * gridDim.x + blockIdx.x)*2;
    int card_offset = blockIdx.x*2;
    // only one thread needs to write into the global memory since they all have the same information.
    if( 0 == tid ){
        cluster_cardinalities[card_offset] = max_cardinality;
        cluster_cardinalities[card_offset+1] = max_cardinality_index;
    }
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 11/17: kernels_compact_storage.h
// RELATIVE PATH: qtclustering-cuda/kernels_compact_storage.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _KERNELS_COMPACT_STORAGE_H_
#define _KERNELS_COMPACT_STORAGE_H_

#define COMPUTE_DIAMETER_WITH_POINT( _CAND_PNT_, _CURR_DIST_TO_CLUST_, _I_ ) \
    if( (_CAND_PNT_) < 0 ){\
        break;\
    }\
do{\
    int tmp_index = (_I_)*curThreadCount+tid;\
    if( (_CAND_PNT_) == seed_point ){\
        break;\
    }\
    _CURR_DIST_TO_CLUST_ = dist_to_clust[ tmp_index ];\
    /* if "_CAND_PNT_" is too far away, or already in Ai_mask, or in clustered_points, ignore it. */\
    if( (_CURR_DIST_TO_CLUST_ > threshold) || (0 != Ai_mask[(_CAND_PNT_)]) || (0 != clustered_pnts_mask[(_CAND_PNT_)]) ){ \
        _CAND_PNT_ = seed_point; /* This is so we don't do the lookup again. */\
        break;\
    }\
    dist_to_new_point = threshold+1;\
    /* Find _CAND_PNT_ in the neighborhood of the latest_point.*/\
    for(int j=last_index_checked; j<max_degree; j++){\
        int tmp_pnt = indr_mtrx[ latest_p_off + j ];\
        if( (tmp_pnt > (_CAND_PNT_)) || (tmp_pnt < 0) ){\
            last_index_checked = j;\
            break;\
        }\
        if( tmp_pnt == (_CAND_PNT_) ){\
                dist_to_new_point = compact_storage_dist_matrix[ latest_p_off + j ];\
            break;\
        }\
    }\
\
    /* See if the distance of "_CAND_PNT_" to the "latest_point" is larger */\
    /* than the previous, cached distance of "_CAND_PNT_" to the cluster.  */\
    if(dist_to_new_point > _CURR_DIST_TO_CLUST_){\
        diameter = dist_to_new_point;\
        dist_to_clust[ tmp_index ] = diameter;\
    }else{\
        diameter = _CURR_DIST_TO_CLUST_;\
    }\
\
    /* The point that leads to the cluster with the smallest diameter is the closest point */\
    if( diameter < min_dist ){\
        min_dist = diameter;\
        point_index = (_CAND_PNT_);\
    }\
}while(0)



#define FETCH_POINT( _CAND_PNT_ , _I_ )\
{\
    int tmp_index = (_I_)*curThreadCount+tid;\
    if( tmp_index >= max_degree ){\
        break;\
    }\
    _CAND_PNT_ = indr_mtrx[ seed_p_off + tmp_index ];\
    if( (_CAND_PNT_) < 0 ){\
        break;\
    }\
}

inline __device__
int generate_candidate_cluster_compact_storage(int seed_point, int degree, char *Ai_mask, float *compact_storage_dist_matrix, char *clustered_pnts_mask, int *indr_mtrx, float *dist_to_clust, int point_count, int N0, int max_degree, int *candidate_cluster, float threshold)
{

    bool flag;
    int cnt, latest_point;

    int curThreadCount = blockDim.x*blockDim.y*blockDim.z;
    int tid = threadIdx.x;
    int seed_p_off;

    float curr_dist_to_clust_i;
    float curr_dist_to_clust_0, curr_dist_to_clust_1, curr_dist_to_clust_2, curr_dist_to_clust_3;
    float curr_dist_to_clust_4, curr_dist_to_clust_5, curr_dist_to_clust_6, curr_dist_to_clust_7;
    float curr_dist_to_clust_8, curr_dist_to_clust_9, curr_dist_to_clust_10, curr_dist_to_clust_11;
    int cand_pnt_i=-1;
    int cand_pnt_0=-1, cand_pnt_1=-1, cand_pnt_2=-1, cand_pnt_3=-1;
    int cand_pnt_4=-1, cand_pnt_5=-1, cand_pnt_6=-1, cand_pnt_7=-1;
    int cand_pnt_8=-1, cand_pnt_9=-1, cand_pnt_10=-1, cand_pnt_11=-1;

    // Cleanup the candidate-cluster-mask, Ai_mask
    for(int i=0; i+tid < N0; i+=curThreadCount){
        Ai_mask[i+tid] = 0;
    }

    // Cleanup the "distance cache"
    for(int i=0; i+tid < max_degree; i+=curThreadCount){
        dist_to_clust[i+tid] = 0;
    }

    // Put the seed point in the candidate cluster and mark it as taken in the candidate cluster mask Ai_mask.
    flag = true;
    cnt = 1;
    if( 0 == tid ){
        if( NULL != candidate_cluster )
            candidate_cluster[0] = seed_point;
        Ai_mask[seed_point] = 1;
    }
    __syncthreads();
    seed_p_off = seed_point*max_degree;
    latest_point = seed_point;

    // Prefetch 12 points per thread, into registers, to reduce the memory pressure (and delay) of
    // constantly going to memory to fetch these points inside the while() loop that follows.
    do{
        FETCH_POINT(  cand_pnt_0,  0 );
        FETCH_POINT(  cand_pnt_1,  1 );
        FETCH_POINT(  cand_pnt_2,  2 );
        FETCH_POINT(  cand_pnt_3,  3 );
        FETCH_POINT(  cand_pnt_4,  4 );
        FETCH_POINT(  cand_pnt_5,  5 );
        FETCH_POINT(  cand_pnt_6,  6 );
        FETCH_POINT(  cand_pnt_7,  7 );
        FETCH_POINT(  cand_pnt_8,  8 );
        FETCH_POINT(  cand_pnt_9,  9 );
        FETCH_POINT( cand_pnt_10, 10 );
        FETCH_POINT( cand_pnt_11, 11 );
    }while(0);

    // different threads might exit this loop at different times, so let them catch up.
    __syncthreads();

    while( (cnt < point_count) && flag ){
        int min_G_index;
        int point_index = -1;
        float min_dist=3*threshold;
        int last_index_checked = 0;
        float diameter;
        float dist_to_new_point;

        int latest_p_off = latest_point*max_degree;

        do{
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_0,  curr_dist_to_clust_0,  0 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_1,  curr_dist_to_clust_1,  1 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_2,  curr_dist_to_clust_2,  2 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_3,  curr_dist_to_clust_3,  3 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_4,  curr_dist_to_clust_4,  4 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_5,  curr_dist_to_clust_5,  5 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_6,  curr_dist_to_clust_6,  6 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_7,  curr_dist_to_clust_7,  7 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_8,  curr_dist_to_clust_8,  8 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_9,  curr_dist_to_clust_9,  9 );
            COMPUTE_DIAMETER_WITH_POINT( cand_pnt_10, curr_dist_to_clust_10, 10 );
            COMPUTE_DIAMETER_WITH_POINT( cand_pnt_11, curr_dist_to_clust_11, 11 );
        }while(0);

        // different threads might exit this loop at different times, so let them catch up.
        __syncthreads();

        // The following loop implements the "find point pj s.t. diameter(Ai && pj) is minimum"
        for(int i=12; i*curThreadCount+tid < max_degree; i++){
            FETCH_POINT( cand_pnt_i, i );
            COMPUTE_DIAMETER_WITH_POINT( cand_pnt_i, curr_dist_to_clust_i, i );
        }
        __syncthreads();

        min_G_index = closest_point_reduction(min_dist, threshold, point_index);

        if(min_G_index >= 0 ){
            if( 0 == tid ){
                Ai_mask[min_G_index] = 1;
                if( NULL != candidate_cluster ){
                    candidate_cluster[cnt] = min_G_index;
                }
            }
            latest_point = min_G_index;
            cnt++;
        }else{
            flag = false;
        }

        __syncthreads();
    }
    __syncthreads();

    return cnt;
}


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 12/17: libdata.cpp
// RELATIVE PATH: qtclustering-cuda/libdata.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <sstream>
#include <fstream>
#include <set>
#include <map>

#include <string.h>
#include <stdlib.h>
#include <float.h>
#include <assert.h>
#include "libdata.h"

#define MAX_WIDTH  20.0
#define MAX_HEIGHT 20.0

using namespace std;


static inline float frand(void){
#ifdef _WIN32
    return (float)rand()/RAND_MAX;
#else
    return (float)random()/RAND_MAX;
#endif
}

// This function generates elements as points on a 2D Euclidean plane confined
// in a MAX_WIDTHxMAX_HEIGHT square (20x20 by default).  The elements are not
// uniformly distributed on the plane, but rather appear in clusters of random
// radius and cardinality. The maximum cardinality of a cluster is N/30 where
// N is the total number of data generated.
float *generate_synthetic_data(float **rslt_mtrx, int **indr_mtrx, int *max_degree, float threshold, int N, int matrix_type_mask){
    int count, bound, D=0;
    float *dist_mtrx, *points;
    int *index_mtrx;
    float threshold_sq, min_dim;

    // Create N points in a MAX_WIDTH x MAX_HEIGHT (20x20) space.
    points = (float *)malloc(2*N*sizeof(float));

    min_dim = MAX_WIDTH < MAX_HEIGHT ? MAX_WIDTH : MAX_HEIGHT;

    count = 0;
    while( count < N ){
        int group_cnt;
        float R, cntr_x, cntr_y;

        // Create "group_cnt" points within a circle of radious "R"
        // around center point "(cntr_x, cntr_y)"

        cntr_x = frand()*MAX_WIDTH;
        cntr_y = frand()*MAX_HEIGHT;
        R = frand()*min_dim/2;
#ifdef _WIN32
        group_cnt = rand()%(N/30);
#else
        group_cnt = random()%(N/30);
#endif
        // make sure we don't make more points than we need
        if( group_cnt > (N-count) ){
            group_cnt = N-count;
        }

        while( group_cnt > 0 ){
            float sign, r, x, y, dx, dy;
            sign = (frand()<0.5)?-1.0:1.0;
            r = frand()*R;         // 0 <= r <= R
            dx = (2.0*frand()-1.0)*r;  // -r < dx < r
            dy = sqrtf(r*r-dx*dx)*sign; // y = (r^2-dx^2)^0.5
            x = cntr_x+dx;
            if( x<0 || x>MAX_WIDTH)
                continue;
            y = cntr_y+dy;
            if( y<0 || y>MAX_HEIGHT)
                continue;

            points[2*count]   = x;
            points[2*count+1] = y;

            count++;
            group_cnt--;
        }
    }

    threshold_sq = threshold*threshold;

    // Allocate the proper size matrix
    for(int i=0; i<N; i++){
        int delta = 0;

        float p1_x = points[2*i];
        float p1_y = points[2*i+1];
        for(int j=0; j<N; j++){
            if( j == i ){
                continue;
            }
            float p2_x = points[2*j];
            float p2_y = points[2*j+1];
            float dist_sq = (p1_x-p2_x)*(p1_x-p2_x) + (p1_y-p2_y)*(p1_y-p2_y);
            if( dist_sq < threshold_sq ){
                delta++;
            }
        }
        if( delta > D )
            D = delta;
    }

        bound = D;
    dist_mtrx = (float*) malloc (sizeof(float)*N*D);
    index_mtrx = (int*) malloc (sizeof(int)*N*D);

    // Initialize the distances
    for(int i=0; i<N; i++){
        for(int j=0; j<D; j++){
            index_mtrx[i*D+j] = -1;
        }
        for(int j=0; j<bound; j++){
            dist_mtrx[i*bound+j] = FLT_MAX;
        }
    }

    for(int i=0; i<N; i++){
        int delta = 0;
        float p1_x, p1_y;

        p1_x = points[2*i];
        p1_y = points[2*i+1];
        for(int j=0; j<N; j++){ // This is supposed to be "N", not "Delta"
            float p2_x, p2_y, dist_sq;
            if( j == i ){
                continue;
            }
            p2_x = points[2*j];
            p2_y = points[2*j+1];
            dist_sq = (p1_x-p2_x)*(p1_x-p2_x) + (p1_y-p2_y)*(p1_y-p2_y);
            if( dist_sq < threshold_sq ){
                float dist = (float)sqrt((double)dist_sq);
                index_mtrx[i*D+delta] = j;
                    dist_mtrx[i*D+delta] = dist;
                delta++;
            }
        }
    }

    *max_degree = D;
    *rslt_mtrx = dist_mtrx;
    *indr_mtrx = index_mtrx;
    return points;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 13/17: libdata.h
// RELATIVE PATH: qtclustering-cuda/libdata.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _LIBDATA_H_
#define _LIBDATA_H_
#include <math.h>

float *generate_synthetic_data(float **rslt_mtrx, int **indr_mtrx, int *max_degree, float threshold, int N, int type);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 14/17: main.cpp
// RELATIVE PATH: qtclustering-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <cstdlib>
#include <cuda.h>
#include "OptionParser.h"
#include "Utility.h"

using namespace std;

// Forward Declarations
void addBenchmarkSpecOptions(OptionParser &op);
void RunBenchmark(OptionParser &op);

// ****************************************************************************
// Function: main
//
// Purpose:
//   The main function takes care of initialization (device and MPI),  then
//   performs the benchmark and prints results.
//
// Arguments:
//
//
// Programmer: Jeremy Meredith
// Creation:
//
// Modifications:
//   Jeremy Meredith, Wed Nov 10 14:20:47 EST 2010
//   Split timing reports into detailed and summary.  For serial code, we
//   report all trial values, and for parallel, skip the per-process vals.
//   Also detect and print outliers from parallel runs.
//
// ****************************************************************************
int main(int argc, char *argv[])
{
    int ret = 0;

    try
    {

        // Get args
        OptionParser op;

        //Add shared options to the parser
        op.addOption("device", OPT_VECINT, "0",
                "specify device(s) to run on", 'd');
        op.addOption("verbose", OPT_BOOL, "", "enable verbose output", 'v');
        op.addOption("passes", OPT_INT, "10", "specify number of passes", 'n');
        op.addOption("size", OPT_INT, "1", "specify problem size", 's');
        op.addOption("quiet", OPT_BOOL, "", "write minimum necessary to standard output", 'q');

        addBenchmarkSpecOptions(op);

        if (!op.parse(argc, argv))
        {
            op.usage();
            return (op.HelpRequested() ? 0 : 1);
        }

        // Run the benchmark
        RunBenchmark(op);
    }
    catch( std::exception& e )
    {
        std::cerr << e.what() << std::endl;
        ret = 1;
    }
    catch( ... )
    {
        ret = 1;
    }

    return ret;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 15/17: qtc_common.h
// RELATIVE PATH: qtclustering-cuda/qtc_common.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _QTC_COMMON_H_
#define _QTC_COMMON_H_

#define GLOBAL_MEMORY 0x0
#define TEXTUR_MEMORY 0x1
#define COMPACT_STORAGE_MATRIX 0x00
#define FULL_STORAGE_MATRIX    0x10

#ifdef MIN
# undef MIN
#endif
#define MIN(_X, _Y) ( ((_X) < (_Y)) ? (_X) : (_Y) )

#ifdef MAX
# undef MAX
#endif
#define MAX(_X, _Y) ( ((_X) > (_Y)) ? (_X) : (_Y) )

#define INVALID_POINT_MARKER -42

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 16/17: qtclib.h
// RELATIVE PATH: qtclustering-cuda/qtclib.h
////////////////////////////////////////////////////////////////////////////////

#ifndef QTLIB_H
#define QTLIB_H

#include "OptionParser.h"

void reduce_card(void *card, int pointCount);
void allocDeviceBuffer(void** bufferp, unsigned long bytes);
void freeDeviceBuffer(void* buffer);
void copyToDevice(void* to_device, void* from_host, unsigned long bytes);
void copyFromDevice(void* to_host, void* from_device, unsigned long bytes);

#endif // QTLIB_H



////////////////////////////////////////////////////////////////////////////////
// FILE 17/17: tuningParameters.h
// RELATIVE PATH: qtclustering-cuda/tuningParameters.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _TUNINGPARAMETERS_H_
#define _TUNINGPARAMETERS_H_

#define THREADSPERBLOCK     64

#define SM_COUNT 24
#define OVR_SBSCR_FACTOR 24

#define GPU_MIN_SATURATION_FACTOR 32

#endif


