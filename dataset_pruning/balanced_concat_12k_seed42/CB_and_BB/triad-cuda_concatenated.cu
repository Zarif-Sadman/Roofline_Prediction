================================================================================
PROGRAM: triad-cuda
SOURCE FILES: 10
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/10: Option.cpp
// RELATIVE PATH: triad-cuda/Option.cpp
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
// FILE 2/10: Option.h
// RELATIVE PATH: triad-cuda/Option.h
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
// FILE 3/10: OptionParser.cpp
// RELATIVE PATH: triad-cuda/OptionParser.cpp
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
// FILE 4/10: OptionParser.h
// RELATIVE PATH: triad-cuda/OptionParser.h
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
// FILE 5/10: Timer.cpp
// RELATIVE PATH: triad-cuda/Timer.cpp
////////////////////////////////////////////////////////////////////////////////

#include "Timer.h"
#include <stdio.h>
#include <algorithm>

using std::cerr;
using std::endl;
using std::max;

// ----------------------------------------------------------------------------

Timer *Timer::instance = NULL;

// ----------------------------------------------------------------------------
static double
DiffTime(const struct TIMEINFO &startTime, const struct TIMEINFO &endTime)
{
#if defined(_WIN32)
    //
    // Figure out how many milliseconds between start and end times
    //
    int ms = (int) difftime(endTime.time, startTime.time);
    if (ms == 0)
    {
        ms = endTime.millitm - startTime.millitm;
    }
    else
    {
        ms =  ((ms - 1) * 1000);
        ms += (1000 - startTime.millitm) + endTime.millitm;
    }

    double seconds = (ms/1000.);
#elif defined(HAVE_CLOCK_GETTIME) && defined(HAVE_CLOCK_PROCESS_CPUTIME_ID)
    double seconds = double(endTime.tv_sec - startTime.tv_sec) +
                    double(endTime.tv_nsec - startTime.tv_nsec) / 1.0e9;

#elif defined(HAVE_GETTIMEOFDAY)

    double seconds = double(endTime.tv_sec - startTime.tv_sec) +
                     double(endTime.tv_usec - startTime.tv_usec) / 1000000.;

#else
#   error No supported timer available.
#endif
    return seconds;
}

static void
GetCurrentTimeInfo(struct TIMEINFO &timeInfo)
{
#if defined(_WIN32)
    _ftime(&timeInfo);
#elif defined(HAVE_CLOCK_GETTIME) && defined(HAVE_CLOCK_PROCESS_CPUTIME_ID)
    clock_gettime( CLOCK_REALTIME, &timeInfo );
#elif defined(HAVE_GETTIMEOFDAY)
    gettimeofday(&timeInfo, 0);
#else
#   error No supported timer available.
#endif
}



// ****************************************************************************
//  Constructor:  Timer::Timer
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
Timer::Timer()
{
    // Initialize some timer methods and reserve some space.
    startTimes.reserve(1000);
    timeLengths.reserve(1000);
    descriptions.reserve(1000);
    currentActiveTimers = 0;
}

// ****************************************************************************
//  Destructor:
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
Timer::~Timer()
{
    // nothing to do
}

// ****************************************************************************
//  Method:  Timer::Instance
//
//  Purpose:
//    Return the timer singleton.
//
//  Arguments:
//
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
Timer *Timer::Instance()
{
    if (!instance)
    {
        instance = new Timer;
    }
    return instance;
}

// ****************************************************************************
//  Method:  Timer::Start
//
//  Purpose:
//    Start a timer, and return a handle.
//
//  Arguments:
//    none
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
int Timer::Start()
{
    return Instance()->real_Start();
}

// ****************************************************************************
//  Method:  Timer::Stop
//
//  Purpose:
//    Stop a timer and add its length to our list.
//
//  Arguments:
//    handle       a timer handle returned by Timer::Start
//    desription   a description for the event timed
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
double Timer::Stop(int handle, const std::string &description)
{
    return Instance()->real_Stop(handle, description);
}

// ****************************************************************************
//  Method:  Timer::Insert
//
//  Purpose:
//    Add a user-generated (e.g. calculated) timing to the list
//
//  Arguments:
//    desription   a description for the event timed
//    value        the runtime to insert
//
//  Programmer:  Jeremy Meredith
//  Creation:    October 22, 2007
//
// ****************************************************************************
void Timer::Insert(const std::string &description, double value)
{
    Instance()->real_Insert(description, value);
}

// ****************************************************************************
//  Method:  Timer::Dump
//
//  Purpose:
//    Add timings to on ostream.
//
//  Arguments:
//    out        the stream to print to.
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
void Timer::Dump(std::ostream &out)
{
    return Instance()->real_Dump(out);
}

// ****************************************************************************
//  Method:  Timer::real_Start
//
//  Purpose:
//    the true start routine
//
//  Arguments:
//    none
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
int Timer::real_Start()
{
    int handle = startTimes.size();
    currentActiveTimers++;

    struct TIMEINFO t;
    GetCurrentTimeInfo(t);
    startTimes.push_back(t);

    return handle;
}

// ****************************************************************************
//  Method:  Timer::real_Stop
//
//  Purpose:
//    the true stop routine
//
//  Arguments:
//    handle       a timer handle returned by Timer::Start
//    desription   a description for the event timed
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
double Timer::real_Stop(int handle, const std::string &description)
{
    if ((unsigned int)handle > startTimes.size())
    {
        cerr << "Invalid timer handle '"<<handle<<"'\n";
        exit(1);
    }

    struct TIMEINFO t;
    GetCurrentTimeInfo(t);
    double length = DiffTime(startTimes[handle], t);
    timeLengths.push_back(length);

    char str[2048];
    sprintf(str, "%*s%s", currentActiveTimers*3, " ", description.c_str());
    descriptions.push_back(str);

    currentActiveTimers--;
    return length;
}

// ****************************************************************************
//  Method:  Timer::real_Insert
//
//  Purpose:
//    the true insert routine
//
//  Arguments:
//    desription   a description for the event timed
//    value        the run time to insert
//
//  Programmer:  Jeremy Meredith
//  Creation:    October 22, 2007
//
// ****************************************************************************
void Timer::real_Insert(const std::string &description, double value)
{
#if 0 // can disable inserting just to make sure it isn't broken
    cerr << description << " " << value << endl;
#else
    timeLengths.push_back(value);

    char str[2048];
    sprintf(str, "%*s[%s]",
            (currentActiveTimers+1)*3, " ", description.c_str());
    descriptions.push_back(str);
#endif
}

// ****************************************************************************
//  Method:  Timer::real_Dump
//
//  Purpose:
//    the true dump routine
//
//  Arguments:
//    out        the stream to print to.
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  9, 2004
//
// ****************************************************************************
void Timer::real_Dump(std::ostream &out)
{
    size_t maxlen = 0;
    for (unsigned int i=0; i<descriptions.size(); i++)
        maxlen = max(maxlen, descriptions[i].length());

    out << "\nTimings\n-------\n";
    for (unsigned int i=0; i<descriptions.size(); i++)
    {
        char desc[10000];
        sprintf(desc, "%-*s", (int)maxlen, descriptions[i].c_str());
        out << desc << " took " << timeLengths[i] << endl;
    }
}





////////////////////////////////////////////////////////////////////////////////
// FILE 6/10: Timer.h
// RELATIVE PATH: triad-cuda/Timer.h
////////////////////////////////////////////////////////////////////////////////

#ifndef TIMER_H
#define TIMER_H

#include <vector>
#include <string>
#include <iostream>

#include <time.h>
#include <sys/timeb.h>
#ifndef _WIN32
#include <sys/time.h>
#include "config.h"
#endif


// decide which timer type we are supposed to use
#if defined(_WIN32)
#    define TIMEINFO _timeb
#elif defined(HAVE_CLOCK_GETTIME) && defined(HAVE_CLOCK_PROCESS_CPUTIME_ID)
#    define TIMEINFO timespec
#elif defined(HAVE_GETTIMEOFDAY)
#    define TIMEINFO timeval
#else
#    error No supported timer available.
#endif


// ****************************************************************************
//  Class:  Timer
//
//  Purpose:
//    Encapsulated a set of hierarchical timers.  Starting a timer
//    returns a handle to a timer.  Pass this handle, and a description,
//    into the timer Stop routine.  Timers can nest and output will
//    be displayed in a tree format.
//
//    Externally, Timer represents time in units of seconds.
//
//  Programmer:  Jeremy Meredith
//  Creation:    August  6, 2004
//
// ****************************************************************************
class Timer
{
  public:
    static Timer *Instance();

    static int    Start();

    // Returns time since start of corresponding timer (determined by handle),
    // in seconds.
    static double Stop(int handle, const std::string &descr);
    static void   Insert(const std::string &descr, double value);

    static void   Dump(std::ostream&);

  private:

    int    real_Start();
    double real_Stop(int, const std::string &);
    void   real_Insert(const std::string &descr, double value);
    void   real_Dump(std::ostream&);

    Timer();
    ~Timer();

    static Timer *instance;

    std::vector<TIMEINFO>    startTimes;
    std::vector<double>      timeLengths;
    std::vector<std::string> descriptions;
    int                      currentActiveTimers;
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/10: Utility.h
// RELATIVE PATH: triad-cuda/Utility.h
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
// FILE 8/10: config.h
// RELATIVE PATH: triad-cuda/config.h
////////////////////////////////////////////////////////////////////////////////

/* config/config.h.  Generated from config.h.in by configure.  */
/* config/config.h.in.  Generated from configure.ac by autoheader.  */

/* Define to one of `_getb67', `GETB67', `getb67' for Cray-2 and Cray-YMP
   systems. This function is required for `alloca.c' support on those systems.
   */
/* #undef CRAY_STACKSEG_END */

/* Define to 1 if using `alloca.c'. */
/* #undef C_ALLOCA */

/* Define to 1 if you have `alloca', as a function or macro. */
#define HAVE_ALLOCA 1

/* Define to 1 if you have <alloca.h> and it should be used (not on Ultrix).
   */
#define HAVE_ALLOCA_H 1

/* Define to 1 if you have the `clock_gettime' function. */
#define HAVE_CLOCK_GETTIME 1

/* Define to 1 if you have the CLOCK_PROCESS_CPUTIME_ID timer for the
   'clock_gettime' function */
#define HAVE_CLOCK_PROCESS_CPUTIME_ID 1

/* Define to 1 if you have the <cuda.h> header file. */
/* #undef HAVE_CUDA_H */

/* Define to 1 if you have the <cuda_runtime.h> header file. */
/* #undef HAVE_CUDA_RUNTIME_H */

/* Define to 1 if you have the <float.h> header file. */
#define HAVE_FLOAT_H 1

/* Define to 1 if you have the `floor' function. */
#define HAVE_FLOOR 1

/* Define to 1 if you have the `gethostname' function. */
#define HAVE_GETHOSTNAME 1

/* Define to 1 if you have the `gettimeofday' function. */
#define HAVE_GETTIMEOFDAY 1

/* Define to 1 if you have the <inttypes.h> header file. */
#define HAVE_INTTYPES_H 1

/* Define to 1 if you have the `cublas' library (-lcublas). */
/* #undef HAVE_LIBCUBLAS */

/* Define to 1 if you have the `cufft' library (-lcufft). */
/* #undef HAVE_LIBCUFFT */

/* Define to 1 if you have the `localtime_r' function. */
#define HAVE_LOCALTIME_R 1

/* Define to 1 if you have the <memory.h> header file. */
#define HAVE_MEMORY_H 1

/* Define to 1 if you have the `memset' function. */
#define HAVE_MEMSET 1

/* Define to 1 if you have the `pow' function. */
#define HAVE_POW 1

/* Define to 1 if you have the `sqrt' function. */
#define HAVE_SQRT 1

/* Define to 1 if stdbool.h conforms to C99. */
#define HAVE_STDBOOL_H 1

/* Define to 1 if you have the <stdint.h> header file. */
#define HAVE_STDINT_H 1

/* Define to 1 if you have the <stdlib.h> header file. */
#define HAVE_STDLIB_H 1

/* Define to 1 if you have the `strdup' function. */
#define HAVE_STRDUP 1

/* Define to 1 if you have the <strings.h> header file. */
#define HAVE_STRINGS_H 1

/* Define to 1 if you have the <string.h> header file. */
#define HAVE_STRING_H 1

/* Define to 1 if you have the <sys/stat.h> header file. */
#define HAVE_SYS_STAT_H 1

/* Define to 1 if you have the <sys/timeb.h> header file. */
#define HAVE_SYS_TIMEB_H 1

/* Define to 1 if you have the <sys/time.h> header file. */
#define HAVE_SYS_TIME_H 1

/* Define to 1 if you have the <sys/types.h> header file. */
#define HAVE_SYS_TYPES_H 1

/* Define to 1 if you have the <time.h> header file. */
#define HAVE_TIME_H 1

/* Define to 1 if you have the <unistd.h> header file. */
#define HAVE_UNISTD_H 1

/* Define to 1 if the system has the type `_Bool'. */
/* #undef HAVE__BOOL */

/* Name of package */
#define PACKAGE "shoc"

/* Define to the address where bug reports for this package should be sent. */
#define PACKAGE_BUGREPORT "shoc-help@elist.ornl.gov"

/* Define to the full name of this package. */
#define PACKAGE_NAME "SHOC"

/* Define to the full name and version of this package. */
#define PACKAGE_STRING "SHOC 1.1.5"

/* Define to the one symbol short name of this package. */
#define PACKAGE_TARNAME "shoc"

/* Define to the home page for this package. */
#define PACKAGE_URL ""

/* Define to the version of this package. */
#define PACKAGE_VERSION "1.1.5"

/* If using the C implementation of alloca, define if you know the
   direction of stack growth for your system; otherwise it will be
   automatically deduced at runtime.
	STACK_DIRECTION > 0 => grows toward higher addresses
	STACK_DIRECTION < 0 => grows toward lower addresses
	STACK_DIRECTION = 0 => direction of growth unknown */
/* #undef STACK_DIRECTION */

/* Define to 1 if you have the ANSI C header files. */
#define STDC_HEADERS 1

/* Version number of package */
#define VERSION "1.1.5"

/* Define to `__inline__' or `__inline' if that's what the C compiler
   calls it, or to nothing if 'inline' is not supported under any name.  */
#ifndef __cplusplus
/* #undef inline */
#endif

/* Define to the equivalent of the C99 'restrict' keyword, or to
   nothing if this is not supported.  Do not define if restrict is
   supported directly.  */
#define restrict __restrict
/* Work around a bug in Sun C++: it does not support _Restrict or
   __restrict__, even though the corresponding Sun C compiler ends up with
   "#define restrict _Restrict" or "#define restrict __restrict__" in the
   previous line.  Perhaps some future version of Sun C++ will work with
   restrict; if so, hopefully it defines __RESTRICT like Sun C does.  */
#if defined __SUNPRO_CC && !defined __RESTRICT
# define _Restrict
# define __restrict__
#endif

/* Define to `unsigned int' if <sys/types.h> does not define. */
/* #undef size_t */



////////////////////////////////////////////////////////////////////////////////
// FILE 9/10: main.cpp
// RELATIVE PATH: triad-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <cstdlib>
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
        op.addOption("verbose", OPT_BOOL, "", "enable verbose output", 'v');
        op.addOption("passes", OPT_INT, "10", "specify number of passes", 'n');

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
// FILE 10/10: triad.cu
// RELATIVE PATH: triad-cuda/triad.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <string.h>
#include <cuda.h>

#include "OptionParser.h"
#include "Timer.h"
#include "Utility.h"

// ****************************************************************************
// Function: addBenchmarkSpecOptions
//
// Purpose:
//   Add benchmark specific options parsing
//
// Arguments:
//   op: the options parser / parameter database
//
// Returns:  nothing
//
// Programmer: Kyle Spafford
// Creation: December 15, 2009
//
// Modifications:
//
// ****************************************************************************
void addBenchmarkSpecOptions(OptionParser &op)
{
  ;
}

// ****************************************************************************
// Function: triad
//
// Purpose:
//   A simple vector addition kernel
//   C = A + s*B
//
// Arguments:
//   A,B - input vectors
//   C - output vectors
//   s - scalar
//
// Returns:  nothing
//
// Programmer: Kyle Spafford
// Creation: December 15, 2009
//
// Modifications:
//
// ****************************************************************************
__global__ void triad(const float*__restrict__ A,
                      const float*__restrict__ B,
                            float*__restrict__ C,
                            float s)
{
  int gid = threadIdx.x + (blockIdx.x * blockDim.x);
  C[gid] = A[gid] + s*B[gid];
}

// ****************************************************************************
// Function: RunBenchmark
//
// Purpose:
//   Implements the Stream Triad benchmark in CUDA.  This benchmark
//   is designed to test CUDA's overall data transfer speed. It executes
//   a vector addition operation with no temporal reuse. Data is read
//   directly from the global memory. This implementation tiles the input
//   array and pipelines the vector addition computation with
//   the data download for the next tile. However, since data transfer from
//   host to device is much more expensive than the simple vector computation,
//   data transfer operations should completely dominate the execution time.
//
// Arguments:
//   resultDB: results from the benchmark are stored in this db
//   op: the options parser (contains input parameters)
//
// Returns:  nothing
//
// Programmer: Kyle Spafford
// Creation: December 15, 2009
//
// Modifications:
//
// ****************************************************************************
void RunBenchmark(OptionParser &op)
{
  const bool verbose = op.getOptionBool("verbose");
  const int n_passes = op.getOptionInt("passes");

  // 256k through 8M bytes
  const int nSizes = 9;
  const int blockSizes[] = { 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 };
  const int memSize = 16384;
  const int numMaxFloats = 1024 * memSize / sizeof(float);
  const int halfNumFloats = numMaxFloats / 2;

  // Create some host memory pattern
  srand48(8650341L);
  float *h_mem;
  cudaMallocHost((void**)&h_mem, sizeof(float) * numMaxFloats);

  // Allocate some device memory
  float* d_memA0, *d_memB0, *d_memC0;
  cudaMalloc((void**) &d_memA0, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memB0, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memC0, blockSizes[nSizes - 1] * 1024);

  float* d_memA1, *d_memB1, *d_memC1;
  cudaMalloc((void**) &d_memA1, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memB1, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memC1, blockSizes[nSizes - 1] * 1024);

  float scalar = 1.75f;

  const int blockSize = 128;

  // Step through sizes forward
  for (int i = 0; i < nSizes; ++i)
  {
    int elemsInBlock = blockSizes[i] * 1024 / sizeof(float);
    for (int j = 0; j < halfNumFloats; ++j)
      h_mem[j] = h_mem[halfNumFloats + j] = (float) (drand48() * 10.0);

    // Copy input memory to the device
    if (verbose) {
      cout << ">> Executing Triad with vectors of length "
        << numMaxFloats << " and block size of "
        << elemsInBlock << " elements." << "\n";
      cout << "Block: " << blockSizes[i] << "KB" << "\n";
    }

    // start submitting blocks of data of size elemsInBlock
    // overlap the computation of one block with the data
    // download for the next block and the results upload for
    // the previous block
    int crtIdx = 0;
    int gridSize = elemsInBlock / blockSize;

    cudaStream_t streams[2];
    cudaStreamCreate(&streams[0]);
    cudaStreamCreate(&streams[1]);

    int TH = Timer::Start();

    // Number of passes. Use a large number for stress testing.
    // A small value is sufficient for computing sustained performance.
    for (int pass = 0; pass < n_passes; ++pass)
    {
      cudaMemcpyAsync(d_memA0, h_mem, blockSizes[i] * 1024,
          cudaMemcpyHostToDevice, streams[0]);
      cudaMemcpyAsync(d_memB0, h_mem, blockSizes[i] * 1024,
          cudaMemcpyHostToDevice, streams[0]);

      triad<<<gridSize, blockSize, 0, streams[0]>>>
        (d_memA0, d_memB0, d_memC0, scalar);

      if (elemsInBlock < numMaxFloats)
      {
        // start downloading data for next block
        cudaMemcpyAsync(d_memA1, h_mem + elemsInBlock, blockSizes[i]
            * 1024, cudaMemcpyHostToDevice, streams[1]);
        cudaMemcpyAsync(d_memB1, h_mem + elemsInBlock, blockSizes[i]
            * 1024, cudaMemcpyHostToDevice, streams[1]);
      }

      int blockIdx = 1;
      unsigned int currStream = 1;
      while (crtIdx < numMaxFloats)
      {
        currStream = blockIdx & 1;
        // Start copying back the answer from the last kernel
        if (currStream)
        {
          cudaMemcpyAsync(h_mem + crtIdx, d_memC0, elemsInBlock
              * sizeof(float), cudaMemcpyDeviceToHost, streams[0]);
        }
        else
        {
          cudaMemcpyAsync(h_mem + crtIdx, d_memC1, elemsInBlock
              * sizeof(float), cudaMemcpyDeviceToHost, streams[1]);
        }

        crtIdx += elemsInBlock;

        if (crtIdx < numMaxFloats)
        {
          // Execute the kernel
          if (currStream)
          {
            triad<<<gridSize, blockSize, 0, streams[1]>>>
              (d_memA1, d_memB1, d_memC1, scalar);
          }
          else
          {
            triad<<<gridSize, blockSize, 0, streams[0]>>>
              (d_memA0, d_memB0, d_memC0, scalar);
          }
        }

        if (crtIdx+elemsInBlock < numMaxFloats)
        {
          // Download data for next block
          if (currStream)
          {
            cudaMemcpyAsync(d_memA0, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[0]);
            cudaMemcpyAsync(d_memB0, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[0]);
          }
          else
          {
            cudaMemcpyAsync(d_memA1, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[1]);
            cudaMemcpyAsync(d_memB1, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[1]);
          }
        }
        blockIdx += 1;
        currStream = !currStream;
      }
      cudaDeviceSynchronize();

    } // for (int pass = 0; pass < n_passes; ++pass)

    double time = Timer::Stop(TH, "thread synchronize");

    double triad = ((double)numMaxFloats*2.0*n_passes) / (time*1e9);
    if (verbose) std::cout << "Average TriadFlops " << triad << " GFLOPS/s\n";

    double bdwth = ((double)numMaxFloats*sizeof(float)*3.0*n_passes)
                   / (time*1000.*1000.*1000.);
    if (verbose) std::cout << "Average TriadBdwth " << bdwth << " GB/s\n";

    // Checking memory for correctness. The two halves of the array
    // should have the same results.
    bool ok = true;
    for (int j=0; j<halfNumFloats; ++j)
    {
      if (h_mem[j] != h_mem[j+halfNumFloats])
      {
        cout << "Error; hostMem[" << j << "]=" << h_mem[j]
          << " is different from its twin element hostMem["
          << (j+halfNumFloats) << "]: "
          << h_mem[j+halfNumFloats] << "stopping check\n";
        ok = false;
        break;
      }
    }

    if (ok)
      cout << "PASS\n";
    else
      cout << "FAIL\n";

    // Zero out the test host memory
    for (int j=0; j<numMaxFloats; ++j) h_mem[j] = 0.0f;

    cudaStreamDestroy(streams[0]);
    cudaStreamDestroy(streams[1]);
  }

  // Cleanup
  cudaFree(d_memA0);
  cudaFree(d_memB0);
  cudaFree(d_memC0);
  cudaFree(d_memA1);
  cudaFree(d_memB1);
  cudaFree(d_memC1);
  cudaFreeHost(h_mem);
}


