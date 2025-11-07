================================================================================
PROGRAM: bonds-cuda
SOURCE FILES: 6
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/6: bondsEngine.cu
// RELATIVE PATH: bonds-cuda/bondsEngine.cu
////////////////////////////////////////////////////////////////////////////////

//bondsEngine.cu
//Scott Grauer-Gray sgrauerg@gmail.com
//Contains main function for running bonds application on a GPU

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h> 
#include "bondsStructs.h"
#include "bondsKernelsGpu.cu"
#include "bondsKernelsCpu.cu"

#define MIN(a, b)  (((a) < (b)) ? (a) : (b))
#define MAX(a, b)  (((a) > (b)) ? (a) : (b))


int monthLengthCpu(int month, bool leapYear) 
{
  int MonthLength[] = {
    31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31
  };

  int MonthLeapLength[] = {
    31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31
  };

  return (leapYear? MonthLeapLength[month-1] : MonthLength[month-1]);
}


int monthOffsetCpu(int m, bool leapYear) 
{
  int MonthOffset[] = {
    0,  31,  59,  90, 120, 151,   // Jan - Jun
    181, 212, 243, 273, 304, 334,   // Jun - Dec
    365     // used in dayOfMonth to bracket day
  };

  int MonthLeapOffset[] = {
    0,  31,  60,  91, 121, 152,   // Jan - Jun
    182, 213, 244, 274, 305, 335,   // Jun - Dec
    366     // used in dayOfMonth to bracket day
  };

  return (leapYear? MonthLeapOffset[m-1] : MonthOffset[m-1]);
}


int yearOffsetCpu(int y)
{
  // the list of all December 31st in the preceding year
  // e.g. for 1901 yearOffset[1] is 366, that is, December 31 1900
  int YearOffset[] = {
    // 1900-1909
    0,  366,  731, 1096, 1461, 1827, 2192, 2557, 2922, 3288,
    // 1910-1919
    3653, 4018, 4383, 4749, 5114, 5479, 5844, 6210, 6575, 6940,
    // 1920-1929
    7305, 7671, 8036, 8401, 8766, 9132, 9497, 9862,10227,10593,
    // 1930-1939
    10958,11323,11688,12054,12419,12784,13149,13515,13880,14245,
    // 1940-1949
    14610,14976,15341,15706,16071,16437,16802,17167,17532,17898,
    // 1950-1959
    18263,18628,18993,19359,19724,20089,20454,20820,21185,21550,
    // 1960-1969
    21915,22281,22646,23011,23376,23742,24107,24472,24837,25203,
    // 1970-1979
    25568,25933,26298,26664,27029,27394,27759,28125,28490,28855,
    // 1980-1989
    29220,29586,29951,30316,30681,31047,31412,31777,32142,32508,
    // 1990-1999
    32873,33238,33603,33969,34334,34699,35064,35430,35795,36160,
    // 2000-2009
    36525,36891,37256,37621,37986,38352,38717,39082,39447,39813,
    // 2010-2019
    40178,40543,40908,41274,41639,42004,42369,42735,43100,43465,
    // 2020-2029
    43830,44196,44561,44926,45291,45657,46022,46387,46752,47118,
    // 2030-2039
    47483,47848,48213,48579,48944,49309,49674,50040,50405,50770,
    // 2040-2049
    51135,51501,51866,52231,52596,52962,53327,53692,54057,54423,
    // 2050-2059
    54788,55153,55518,55884,56249,56614,56979,57345,57710,58075,
    // 2060-2069
    58440,58806,59171,59536,59901,60267,60632,60997,61362,61728,
    // 2070-2079
    62093,62458,62823,63189,63554,63919,64284,64650,65015,65380,
    // 2080-2089
    65745,66111,66476,66841,67206,67572,67937,68302,68667,69033,
    // 2090-2099
    69398,69763,70128,70494,70859,71224,71589,71955,72320,72685,
    // 2100-2109
    73050,73415,73780,74145,74510,74876,75241,75606,75971,76337,
    // 2110-2119
    76702,77067,77432,77798,78163,78528,78893,79259,79624,79989,
    // 2120-2129
    80354,80720,81085,81450,81815,82181,82546,82911,83276,83642,
    // 2130-2139
    84007,84372,84737,85103,85468,85833,86198,86564,86929,87294,
    // 2140-2149
    87659,88025,88390,88755,89120,89486,89851,90216,90581,90947,
    // 2150-2159
    91312,91677,92042,92408,92773,93138,93503,93869,94234,94599,
    // 2160-2169
    94964,95330,95695,96060,96425,96791,97156,97521,97886,98252,
    // 2170-2179
    98617,98982,99347,99713,100078,100443,100808,101174,101539,101904,
    // 2180-2189
    102269,102635,103000,103365,103730,104096,104461,104826,105191,105557,
    // 2190-2199
    105922,106287,106652,107018,107383,107748,108113,108479,108844,109209,
    // 2200
    109574
  };

  return YearOffset[y-1900];
}


bool isLeapCpu(int y) 
{
  bool YearIsLeap[] = {
    // 1900 is leap in agreement with Excel's bug
    // 1900 is out of valid date range anyway
    // 1900-1909
    true,false,false,false, true,false,false,false, true,false,
    // 1910-1919
    false,false, true,false,false,false, true,false,false,false,
    // 1920-1929
    true,false,false,false, true,false,false,false, true,false,
    // 1930-1939
    false,false, true,false,false,false, true,false,false,false,
    // 1940-1949
    true,false,false,false, true,false,false,false, true,false,
    // 1950-1959
    false,false, true,false,false,false, true,false,false,false,
    // 1960-1969
    true,false,false,false, true,false,false,false, true,false,
    // 1970-1979
    false,false, true,false,false,false, true,false,false,false,
    // 1980-1989
    true,false,false,false, true,false,false,false, true,false,
    // 1990-1999
    false,false, true,false,false,false, true,false,false,false,
    // 2000-2009
    true,false,false,false, true,false,false,false, true,false,
    // 2010-2019
    false,false, true,false,false,false, true,false,false,false,
    // 2020-2029
    true,false,false,false, true,false,false,false, true,false,
    // 2030-2039
    false,false, true,false,false,false, true,false,false,false,
    // 2040-2049
    true,false,false,false, true,false,false,false, true,false,
    // 2050-2059
    false,false, true,false,false,false, true,false,false,false,
    // 2060-2069
    true,false,false,false, true,false,false,false, true,false,
    // 2070-2079
    false,false, true,false,false,false, true,false,false,false,
    // 2080-2089
    true,false,false,false, true,false,false,false, true,false,
    // 2090-2099
    false,false, true,false,false,false, true,false,false,false,
    // 2100-2109
    false,false,false,false, true,false,false,false, true,false,
    // 2110-2119
    false,false, true,false,false,false, true,false,false,false,
    // 2120-2129
    true,false,false,false, true,false,false,false, true,false,
    // 2130-2139
    false,false, true,false,false,false, true,false,false,false,
    // 2140-2149
    true,false,false,false, true,false,false,false, true,false,
    // 2150-2159
    false,false, true,false,false,false, true,false,false,false,
    // 2160-2169
    true,false,false,false, true,false,false,false, true,false,
    // 2170-2179
    false,false, true,false,false,false, true,false,false,false,
    // 2180-2189
    true,false,false,false, true,false,false,false, true,false,
    // 2190-2199
    false,false, true,false,false,false, true,false,false,false,
    // 2200
    false
  };

  return YearIsLeap[y-1900];
}


bondsDateStruct intializeDateCpu(int d, int m, int y) 
{
  bondsDateStruct currDate;

  currDate.day = d;
  currDate.month = m;
  currDate.year = y;

  bool leap = isLeapCpu(y);
  int offset = monthOffsetCpu(m,leap);

  currDate.dateSerialNum = d + offset + yearOffsetCpu(y);

  return currDate;
}

void runBoundsEngine(const int repeat)
{
  //can run multiple times with different number of bonds by uncommenting these lines
  int nBondsArray[] = {1000000};

  for (int numTime=0; numTime < 1; numTime++)
  {
    int numBonds = nBondsArray[numTime];  
    printf("\nNumber of Bonds: %d\n\n", numBonds);

    inArgsStruct inArgsHost;
    inArgsHost.discountCurve = (bondsYieldTermStruct*)malloc(numBonds*sizeof(bondsYieldTermStruct));
    inArgsHost.repoCurve = (bondsYieldTermStruct*)malloc(numBonds*sizeof(bondsYieldTermStruct));
    inArgsHost.currDate = (bondsDateStruct*)malloc(numBonds*sizeof(bondsDateStruct));
    inArgsHost.maturityDate = (bondsDateStruct*)malloc(numBonds*sizeof(bondsDateStruct));
    inArgsHost.bondCleanPrice = (dataType*)malloc(numBonds*sizeof(dataType));
    inArgsHost.bond = (bondStruct*)malloc(numBonds*sizeof(bondStruct));
    inArgsHost.dummyStrike = (dataType*)malloc(numBonds*sizeof(dataType));

    srand (123);

    int numBond;
    for (numBond = 0; numBond < numBonds; numBond++)
    {
      dataType repoRate = 0.07;

      //int repoSettlementDays = 0;
      int repoCompounding = SIMPLE_INTEREST;
      dataType repoCompoundFreq = 1;

      // assume a ten year bond- this is irrelevant
      bondsDateStruct bondIssueDate =  intializeDateCpu(rand() % 28 + 1, rand() % 12 + 1, 1999 - (rand() % 2));
      bondsDateStruct bondMaturityDate = intializeDateCpu(rand() % 28 + 1, rand() % 12 + 1, 2000 + (rand() % 2));

      bondsDateStruct todaysDate = intializeDateCpu(bondMaturityDate.day-1,bondMaturityDate.month,bondMaturityDate.year);

      bondStruct bond;
      bond.startDate = bondIssueDate;
      bond.maturityDate = bondMaturityDate;
      bond.rate = 0.08 + ((float)rand()/(float)RAND_MAX - 0.5)*0.1;

      dataType bondCouponFrequency = 2;

      dataType bondCleanPrice = 89.97693786;

      bondsYieldTermStruct bondCurve;

      bondCurve.refDate = todaysDate;
      bondCurve.calDate = todaysDate;
      bondCurve.forward = -0.1f;  // dummy rate
      bondCurve.compounding = COMPOUNDED_INTEREST;
      bondCurve.frequency = bondCouponFrequency;
      bondCurve.dayCounter = USE_EXACT_DAY;

      bondCurve.refDate = todaysDate;
      bondCurve.calDate = todaysDate;
      bondCurve.compounding = COMPOUNDED_INTEREST;
      bondCurve.frequency = bondCouponFrequency;

      dataType dummyStrike = 91.5745;

      bondsYieldTermStruct repoCurve;
      repoCurve.refDate = todaysDate;
      repoCurve.calDate = todaysDate;
      repoCurve.forward = repoRate;
      repoCurve.compounding = repoCompounding;
      repoCurve.frequency = repoCompoundFreq;
      repoCurve.dayCounter = USE_SERIAL_NUMS;

      inArgsHost.discountCurve[numBond] = bondCurve;
      inArgsHost.repoCurve[numBond] = repoCurve;
      inArgsHost.currDate[numBond] = todaysDate;
      inArgsHost.maturityDate[numBond] = bondMaturityDate;
      inArgsHost.bondCleanPrice[numBond] = bondCleanPrice;
      inArgsHost.bond[numBond] = bond;
      inArgsHost.dummyStrike[numBond] = dummyStrike;
    }
    printf("Inputs for bond with index %d\n", numBonds/2);
    printf("Bond Issue Date: %d-%d-%d\n", inArgsHost.bond[numBonds/2].startDate.month, 
                                          inArgsHost.bond[numBonds/2].startDate.day, 
                                          inArgsHost.bond[numBonds/2].startDate.year);
    printf("Bond Maturity Date: %d-%d-%d\n", inArgsHost.bond[numBonds/2].maturityDate.month, 
                                          inArgsHost.bond[numBonds/2].maturityDate.day, 
                                          inArgsHost.bond[numBonds/2].maturityDate.year);
    printf("Bond rate: %f\n\n", inArgsHost.bond[numBonds/2].rate);

    resultsStruct resultsHost;
    resultsStruct resultsFromGpu;

    resultsHost.dirtyPrice = (dataType*)malloc(numBonds*sizeof(dataType));
    resultsHost.accruedAmountCurrDate = (dataType*)malloc(numBonds*sizeof(dataType));;
    resultsHost.cleanPrice = (dataType*)malloc(numBonds*sizeof(dataType));;
    resultsHost.bondForwardVal = (dataType*)malloc(numBonds*sizeof(dataType));;

    resultsFromGpu.dirtyPrice = (dataType*)malloc(numBonds*sizeof(dataType));
    resultsFromGpu.accruedAmountCurrDate = (dataType*)malloc(numBonds*sizeof(dataType));;
    resultsFromGpu.cleanPrice = (dataType*)malloc(numBonds*sizeof(dataType));;
    resultsFromGpu.bondForwardVal = (dataType*)malloc(numBonds*sizeof(dataType));;

    long ktimeGpu = 0;
    double timeCpu;
    double timeGpu;

    struct timeval start;
    struct timeval end;

    gettimeofday(&start, NULL);

    for (int i = 0; i < repeat; i++)
      ktimeGpu += getBondsResultsGpu(inArgsHost, resultsFromGpu, numBonds);

    gettimeofday(&end, NULL);
    timeGpu = (end.tv_sec - start.tv_sec) * 1e6 + end.tv_usec - start.tv_usec;

    printf("Run on GPU\n");
    printf("Average kernel execution time on GPU: %lf (ms)  \n\n", ktimeGpu * 1e-3 / repeat);
    printf("Average processing time on GPU: %f (ms)  \n\n", timeGpu * 1e-3 / repeat);

    double totPrice = 0.0;
    int numBond1;
    for (numBond1= 0; numBond1< numBonds; numBond1++)
    {
      totPrice += resultsFromGpu.dirtyPrice[numBond1];
    }

    printf("Sum of output dirty prices on GPU: %f\n", totPrice);
    printf("Outputs on GPU for bond with index %d: \n", numBonds/2);
    printf("Dirty Price: %f\n", resultsFromGpu.dirtyPrice[numBonds/2]);
    printf("Accrued Amount: %f\n", resultsFromGpu.accruedAmountCurrDate[numBonds/2]);
    printf("Clean Price: %f\n", resultsFromGpu.cleanPrice[numBonds/2]);
    printf("Bond Forward Val: %f\n\n", resultsFromGpu.bondForwardVal[numBonds/2]);

    gettimeofday(&start, NULL);

    for (int i = 0; i < 2; i++)
      getBondsResultsCpu(inArgsHost, resultsHost, numBonds);

    gettimeofday(&end, NULL);
    timeCpu = (end.tv_sec - start.tv_sec) * 1e6 + end.tv_usec - start.tv_usec;

    printf("Run on CPU\n");
    printf("Average processing time on CPU: %lf (ms)  \n\n", timeCpu * 1e-3 / 2);

    totPrice = 0.0;
    for (numBond1= 0; numBond1< numBonds; numBond1++)
    {
      totPrice += resultsHost.dirtyPrice[numBond1];
    }
    printf("Sum of output dirty prices on CPU: %f\n", totPrice);
    printf("Outputs on CPU for bond with index %d: \n", numBonds/2);
    printf("Dirty Price: %f\n", resultsHost.dirtyPrice[numBonds/2]);
    printf("Accrued Amount: %f\n", resultsHost.accruedAmountCurrDate[numBonds/2]);
    printf("Clean Price: %f\n", resultsHost.cleanPrice[numBonds/2]);
    printf("Bond Forward Val: %f\n\n", resultsHost.bondForwardVal[numBonds/2]);

    printf("Speedup using GPU: %f\n", (timeCpu / 2) / (timeGpu / repeat) );

    free(resultsHost.dirtyPrice);
    free(resultsHost.accruedAmountCurrDate);;
    free(resultsHost.cleanPrice);;
    free(resultsHost.bondForwardVal);;

    free(resultsFromGpu.dirtyPrice);
    free(resultsFromGpu.accruedAmountCurrDate);;
    free(resultsFromGpu.cleanPrice);;
    free(resultsFromGpu.bondForwardVal);

    free(inArgsHost.discountCurve);
    free(inArgsHost.repoCurve);
    free(inArgsHost.currDate);
    free(inArgsHost.maturityDate);
    free(inArgsHost.bondCleanPrice);
    free(inArgsHost.bond);
    free(inArgsHost.dummyStrike);
  }
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);
  runBoundsEngine(repeat);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/6: bondsKernelsCpu.cu
// RELATIVE PATH: bonds-cuda/bondsKernelsCpu.cu
////////////////////////////////////////////////////////////////////////////////

//bondsKernelsCpu.cu
//Scott Grauer-Gray
//Bonds kernels to run on the CPU

#include "bondsKernelsCpu.h"


int monthLengthKernelCpu(int month, bool leapYear) 
{
  int MonthLength[] = {
    31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31
  };

  int MonthLeapLength[] = {
    31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31
  };

  return (leapYear? MonthLeapLength[month-1] : MonthLength[month-1]);
}


int monthOffsetKernelCpu(int m, bool leapYear) 
{
  int MonthOffset[] = {
    0,  31,  59,  90, 120, 151,   // Jan - Jun
    181, 212, 243, 273, 304, 334,   // Jun - Dec
    365     // used in dayOfMonth to bracket day
  };

  int MonthLeapOffset[] = {
    0,  31,  60,  91, 121, 152,   // Jan - Jun
    182, 213, 244, 274, 305, 335,   // Jun - Dec
    366     // used in dayOfMonth to bracket day
  };

  return (leapYear? MonthLeapOffset[m-1] : MonthOffset[m-1]);
}


int yearOffsetKernelCpu(int y)
{
  // the list of all December 31st in the preceding year
  // e.g. for 1901 yearOffset[1] is 366, that is, December 31 1900
  int YearOffset[] = {
    // 1900-1909
    0,  366,  731, 1096, 1461, 1827, 2192, 2557, 2922, 3288,
    // 1910-1919
    3653, 4018, 4383, 4749, 5114, 5479, 5844, 6210, 6575, 6940,
    // 1920-1929
    7305, 7671, 8036, 8401, 8766, 9132, 9497, 9862,10227,10593,
    // 1930-1939
    10958,11323,11688,12054,12419,12784,13149,13515,13880,14245,
    // 1940-1949
    14610,14976,15341,15706,16071,16437,16802,17167,17532,17898,
    // 1950-1959
    18263,18628,18993,19359,19724,20089,20454,20820,21185,21550,
    // 1960-1969
    21915,22281,22646,23011,23376,23742,24107,24472,24837,25203,
    // 1970-1979
    25568,25933,26298,26664,27029,27394,27759,28125,28490,28855,
    // 1980-1989
    29220,29586,29951,30316,30681,31047,31412,31777,32142,32508,
    // 1990-1999
    32873,33238,33603,33969,34334,34699,35064,35430,35795,36160,
    // 2000-2009
    36525,36891,37256,37621,37986,38352,38717,39082,39447,39813,
    // 2010-2019
    40178,40543,40908,41274,41639,42004,42369,42735,43100,43465,
    // 2020-2029
    43830,44196,44561,44926,45291,45657,46022,46387,46752,47118,
    // 2030-2039
    47483,47848,48213,48579,48944,49309,49674,50040,50405,50770,
    // 2040-2049
    51135,51501,51866,52231,52596,52962,53327,53692,54057,54423,
    // 2050-2059
    54788,55153,55518,55884,56249,56614,56979,57345,57710,58075,
    // 2060-2069
    58440,58806,59171,59536,59901,60267,60632,60997,61362,61728,
    // 2070-2079
    62093,62458,62823,63189,63554,63919,64284,64650,65015,65380,
    // 2080-2089
    65745,66111,66476,66841,67206,67572,67937,68302,68667,69033,
    // 2090-2099
    69398,69763,70128,70494,70859,71224,71589,71955,72320,72685,
    // 2100-2109
    73050,73415,73780,74145,74510,74876,75241,75606,75971,76337,
    // 2110-2119
    76702,77067,77432,77798,78163,78528,78893,79259,79624,79989,
    // 2120-2129
    80354,80720,81085,81450,81815,82181,82546,82911,83276,83642,
    // 2130-2139
    84007,84372,84737,85103,85468,85833,86198,86564,86929,87294,
    // 2140-2149
    87659,88025,88390,88755,89120,89486,89851,90216,90581,90947,
    // 2150-2159
    91312,91677,92042,92408,92773,93138,93503,93869,94234,94599,
    // 2160-2169
    94964,95330,95695,96060,96425,96791,97156,97521,97886,98252,
    // 2170-2179
    98617,98982,99347,99713,100078,100443,100808,101174,101539,101904,
    // 2180-2189
    102269,102635,103000,103365,103730,104096,104461,104826,105191,105557,
    // 2190-2199
    105922,106287,106652,107018,107383,107748,108113,108479,108844,109209,
    // 2200
    109574
  };

  return YearOffset[y-1900];
}


bool isLeapKernelCpu(int y) 
{
  bool YearIsLeap[] = {
    // 1900 is leap in agreement with Excel's bug
    // 1900 is out of valid date range anyway
    // 1900-1909
    true,false,false,false, true,false,false,false, true,false,
    // 1910-1919
    false,false, true,false,false,false, true,false,false,false,
    // 1920-1929
    true,false,false,false, true,false,false,false, true,false,
    // 1930-1939
    false,false, true,false,false,false, true,false,false,false,
    // 1940-1949
    true,false,false,false, true,false,false,false, true,false,
    // 1950-1959
    false,false, true,false,false,false, true,false,false,false,
    // 1960-1969
    true,false,false,false, true,false,false,false, true,false,
    // 1970-1979
    false,false, true,false,false,false, true,false,false,false,
    // 1980-1989
    true,false,false,false, true,false,false,false, true,false,
    // 1990-1999
    false,false, true,false,false,false, true,false,false,false,
    // 2000-2009
    true,false,false,false, true,false,false,false, true,false,
    // 2010-2019
    false,false, true,false,false,false, true,false,false,false,
    // 2020-2029
    true,false,false,false, true,false,false,false, true,false,
    // 2030-2039
    false,false, true,false,false,false, true,false,false,false,
    // 2040-2049
    true,false,false,false, true,false,false,false, true,false,
    // 2050-2059
    false,false, true,false,false,false, true,false,false,false,
    // 2060-2069
    true,false,false,false, true,false,false,false, true,false,
    // 2070-2079
    false,false, true,false,false,false, true,false,false,false,
    // 2080-2089
    true,false,false,false, true,false,false,false, true,false,
    // 2090-2099
    false,false, true,false,false,false, true,false,false,false,
    // 2100-2109
    false,false,false,false, true,false,false,false, true,false,
    // 2110-2119
    false,false, true,false,false,false, true,false,false,false,
    // 2120-2129
    true,false,false,false, true,false,false,false, true,false,
    // 2130-2139
    false,false, true,false,false,false, true,false,false,false,
    // 2140-2149
    true,false,false,false, true,false,false,false, true,false,
    // 2150-2159
    false,false, true,false,false,false, true,false,false,false,
    // 2160-2169
    true,false,false,false, true,false,false,false, true,false,
    // 2170-2179
    false,false, true,false,false,false, true,false,false,false,
    // 2180-2189
    true,false,false,false, true,false,false,false, true,false,
    // 2190-2199
    false,false, true,false,false,false, true,false,false,false,
    // 2200
    false
  };

  return YearIsLeap[y-1900];
}


bondsDateStruct intializeDateKernelCpu(int d, int m, int y) 
{
  bondsDateStruct currDate;

  currDate.day = d;
  currDate.month = m;
  currDate.year = y;

  bool leap = isLeapKernelCpu(y);
  int offset = monthOffsetKernelCpu(m,leap);

  currDate.dateSerialNum = d + offset + yearOffsetKernelCpu(y);

  return currDate;
}


dataType yearFractionCpu(bondsDateStruct d1,
    bondsDateStruct d2, int dayCounter)
{
  return dayCountCpu(d1, d2, dayCounter) / 360.0; 
}


int dayCountCpu(bondsDateStruct d1, bondsDateStruct d2, int dayCounter) 
{
  if (dayCounter == USE_EXACT_DAY)
  {
    int dd1 = d1.day, dd2 = d2.day;
    int mm1 = d1.month, mm2 = d2.month;
    int yy1 = d1.year, yy2 = d2.year;

    if (dd2 == 31 && dd1 < 30) 
    { 
      dd2 = 1; mm2++; 
    }

    return 360*(yy2-yy1) + 30*(mm2-mm1-1) + MAX(0, 30-dd1) + MIN(30, dd2);
  }

  else
  {
    return (d2.dateSerialNum - d1.dateSerialNum);
  }
}


dataType couponNotionalCpu()
{
  return 100.0;
}

dataType bondNotionalCpu()
{
  return 100.0;
}


dataType fixedRateCouponNominalCpu()
{
  return 100.0;
}

bool eventHasOccurredCpu(bondsDateStruct currDate, bondsDateStruct eventDate)
{
  return eventDate.dateSerialNum > currDate.dateSerialNum;
}


bool cashFlowHasOccurredCpu(bondsDateStruct refDate, bondsDateStruct eventDate)
{
  return eventHasOccurredCpu(refDate, eventDate);
}


bondsDateStruct advanceDateCpu(bondsDateStruct date, int numMonthsAdvance) 
{
  int d = date.day;
  int m = date.month+numMonthsAdvance;
  int y = date.year;

  while (m > 12) 
  {
    m -= 12;
    y += 1;
  }

  while (m < 1) 
  {
    m += 12;
    y -= 1;
  }

  int length = monthLengthKernelCpu(m, isLeapKernelCpu(y));
  if (d > length)
    d = length;

  bondsDateStruct newDate = intializeDateKernelCpu(d, m, y);

  return newDate;
}

int getNumCashFlowsCpu(inArgsStruct inArgs, int bondNum)
{
  int numCashFlows = 0;

  //bondsDateStruct endDate = inArgs.bond[bondNum].maturityDate;
  bondsDateStruct currCashflowDate = inArgs.bond[bondNum].maturityDate;

  while (currCashflowDate.dateSerialNum > inArgs.bond[bondNum].startDate.dateSerialNum)
  {
    numCashFlows++;
    currCashflowDate = advanceDateCpu(currCashflowDate, -6); 
  }

  return numCashFlows+1;
}


void getBondsResultsCpu(inArgsStruct inArgs, resultsStruct results, int totNumRuns)
{
  for (int bondNum=0; bondNum < totNumRuns; bondNum++)
  {
    int numLegs  = getNumCashFlowsCpu(inArgs, bondNum);
    cashFlowsStruct cashFlows;  
    cashFlows.legs = (couponStruct*)malloc(numLegs*sizeof(couponStruct));

    cashFlows.intRate.dayCounter = USE_EXACT_DAY;
    cashFlows.intRate.rate = inArgs.bond[bondNum].rate;
    cashFlows.intRate.freq = ANNUAL_FREQ;
    cashFlows.intRate.comp = SIMPLE_INTEREST;
    cashFlows.dayCounter = USE_EXACT_DAY;
    cashFlows.nominal = 100.0;

    //bondsDateStruct currPaymentDate;
    bondsDateStruct currStartDate = advanceDateCpu(inArgs.bond[bondNum].maturityDate, (numLegs - 1)*-6);;
    bondsDateStruct currEndDate = advanceDateCpu(currStartDate, 6); 

    for (int cashFlowNum = 0; cashFlowNum < numLegs-1; cashFlowNum++)
    {
      cashFlows.legs[cashFlowNum].paymentDate = currEndDate;


      cashFlows.legs[cashFlowNum].accrualStartDate = currStartDate;
      cashFlows.legs[cashFlowNum].accrualEndDate = currEndDate;

      cashFlows.legs[cashFlowNum].amount = COMPUTE_AMOUNT;

      currStartDate = currEndDate;
      currEndDate = advanceDateCpu(currEndDate, 6); 
    }

    cashFlows.legs[numLegs-1].paymentDate = inArgs.bond[bondNum].maturityDate;
    cashFlows.legs[numLegs-1].accrualStartDate = inArgs.currDate[bondNum];
    cashFlows.legs[numLegs-1].accrualEndDate = inArgs.currDate[bondNum];
    cashFlows.legs[numLegs-1].amount = 100.0;


    results.bondForwardVal[bondNum] = getBondYieldCpu(inArgs.bondCleanPrice[bondNum],
        USE_EXACT_DAY,
        COMPOUNDED_INTEREST,
        2.0,
        inArgs.currDate[bondNum],
        ACCURACY,
        100,
        inArgs, bondNum, cashFlows, numLegs);
    inArgs.discountCurve[bondNum].forward = results.bondForwardVal[bondNum];
    results.dirtyPrice[bondNum] = getDirtyPriceCpu(inArgs, bondNum, cashFlows, numLegs);
    results.accruedAmountCurrDate[bondNum] = getAccruedAmountCpu(inArgs, inArgs.currDate[bondNum], bondNum, cashFlows, numLegs);
    results.cleanPrice[bondNum] = results.dirtyPrice[bondNum] - results.accruedAmountCurrDate[bondNum];


    free(cashFlows.legs);
  }
}


dataType getDirtyPriceCpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType currentNotional = bondNotionalCpu();
  return discountingBondEngineCalculateSettlementValueCpu(inArgs, bondNum, cashFlows, numLegs) * 100.0 / currentNotional;
}


dataType getAccruedAmountCpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  return bondAccruedAmountCpu(inArgs, date, bondNum, cashFlows, numLegs);
}


dataType discountingBondEngineCalculateSettlementValueCpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)  
{ 
  bondsDateStruct currDate = inArgs.currDate[bondNum];

  if (currDate.dateSerialNum < inArgs.bond[bondNum].startDate.dateSerialNum)
  {
    currDate = inArgs.bond[bondNum].startDate;
  }

  // a bond's cashflow on settlement date is never taken into account
  return cashFlowsNpvCpu(cashFlows,
      inArgs.discountCurve[bondNum],
      false,
      currDate,
      currDate, 
      numLegs);
}


dataType bondAccruedAmountCpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType currentNotional = bondNotionalCpu();
  if (currentNotional == 0.0)
    return 0.0;

  return bondFunctionsAccruedAmountCpu(inArgs, date, bondNum, cashFlows, numLegs);
}


dataType bondFunctionsAccruedAmountCpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  return cashFlowsAccruedAmountCpu(cashFlows,
      false, date, numLegs, inArgs, bondNum) *
    100.0 / bondNotionalCpu();
}




dataType cashFlowsAccruedAmountCpu(cashFlowsStruct cashFlows,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    int numLegs, inArgsStruct inArgs, int bondNum) 
{
  int legComputeNum = cashFlowsNextCashFlowNumCpu(cashFlows,
      currDate, 
      numLegs); 

  dataType result = 0.0;

  for (int i = legComputeNum; i < (numLegs); ++i)
  {
    result += fixedRateCouponAccruedAmountCpu(cashFlows, i, currDate, inArgs, bondNum);
  }

  return result;
}


dataType fixedRateCouponAccruedAmountCpu(cashFlowsStruct cashFlows, int numLeg, bondsDateStruct d, inArgsStruct inArgs, int bondNum) 
{
  if (d.dateSerialNum <= cashFlows.legs[numLeg].accrualStartDate.dateSerialNum || d.dateSerialNum > inArgs.maturityDate[bondNum].dateSerialNum) 
  {
    return 0.0;
  }
  else
  {
    bondsDateStruct endDate = cashFlows.legs[numLeg].accrualEndDate;
    if (d.dateSerialNum < cashFlows.legs[numLeg].accrualEndDate.dateSerialNum)
    {
      endDate = d;
    }

    return fixedRateCouponNominalCpu()*(interestRateCompoundFactorCpu(cashFlows.intRate, cashFlows.legs[numLeg].accrualStartDate, endDate, cashFlows.dayCounter) - 1.0);
  }
}





dataType cashFlowsNpvCpu(cashFlowsStruct cashFlows,
    bondsYieldTermStruct discountCurve,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs) 
{
  npvDate = currDate;

  dataType totalNPV = 0.0;

  for (int i=0; i<numLegs; ++i) {



    if (!(cashFlowHasOccurredCpu(cashFlows.legs[i].paymentDate, currDate)))
      totalNPV += fixedRateCouponAmountCpu(cashFlows, i) *
        bondsYieldTermStructureDiscountCpu(discountCurve, cashFlows.legs[i].paymentDate);
  }

  return totalNPV/bondsYieldTermStructureDiscountCpu(discountCurve, npvDate);
}




dataType bondsYieldTermStructureDiscountCpu(bondsYieldTermStruct ytStruct, bondsDateStruct t)
{
  ytStruct.intRate.rate = ytStruct.forward;
  ytStruct.intRate.freq = ytStruct.frequency;
  ytStruct.intRate.comp = ytStruct.compounding;
  return flatForwardDiscountImplCpu(ytStruct.intRate, yearFractionCpu(ytStruct.refDate, t, ytStruct.dayCounter));
}


dataType flatForwardDiscountImplCpu(intRateStruct intRate, dataType t) 
{
  return interestRateDiscountFactorCpu(intRate, t);
}


dataType interestRateDiscountFactorCpu(intRateStruct intRate, dataType t) 
{
  return 1.0/interestRateCompoundFactorCpu(intRate, t);
}


dataType interestRateCompoundFactorCpu(intRateStruct intRate, dataType t) 
{
  switch (intRate.comp) 
  {
    case SIMPLE_INTEREST:
      return 1.0 + intRate.rate*t;
    case COMPOUNDED_INTEREST:
      return pow(1.0f+intRate.rate/intRate.freq, intRate.freq*t);
    case CONTINUOUS_INTEREST:
      return exp(intRate.rate*t);
      //case SimpleThenCompounded:
      //  if (t<=1.0/Real(freq_))
      //      return 1.0 + intRate.rate*t;
      //  else
      //      return pow(1.0+r_/freq_, freq_*t);
  }

  return 0.0f;
}


dataType fixedRateCouponAmountCpu(cashFlowsStruct cashFlows, int numLeg) 
{
  if (cashFlows.legs[numLeg].amount == COMPUTE_AMOUNT)
  {
    return fixedRateCouponNominalCpu()*(interestRateCompoundFactorCpu(cashFlows.intRate, cashFlows.legs[numLeg].accrualStartDate,
          cashFlows.legs[numLeg].accrualEndDate, cashFlows.dayCounter) - 1.0);
  }
  else
  {
    return cashFlows.legs[numLeg].amount;
  }
}

dataType interestRateCompoundFactorCpu(intRateStruct intRate, bondsDateStruct d1,
    bondsDateStruct d2, int dayCounter)
{
  dataType t = yearFractionCpu(d1, d2, dayCounter);
  return interestRateCompoundFactorCpu(intRate, t);
}



dataType interestRateImpliedRateCpu(dataType compound,                                        
    int comp,
    dataType freq,
    dataType t) 
{
  dataType r = 0.0f;
  if (compound==1.0) 
  {    
    r = 0.0;
  } 
  else 
  {    
    switch (comp) 
    {
      case SIMPLE_INTEREST:
        r = (compound - 1.0)/t;
        break;
      case COMPOUNDED_INTEREST:
        r = (pow((dataType)compound, 1.0f/((freq)*t))-1.0f)*(freq);
        break;
    }
  }

  return r;
}


dataType getMarketRepoRateCpu(bondsDateStruct d,
    int comp,
    dataType freq,
    bondsDateStruct referenceDate,
    inArgsStruct inArgs, int bondNum)
{
  dataType compound = 1.0/bondsYieldTermStructureDiscountCpu(inArgs.repoCurve[bondNum], d);
  return interestRateImpliedRateCpu(compound,
      comp, freq,
      yearFractionCpu(referenceDate, d, inArgs.repoCurve[bondNum].dayCounter));
}


couponStruct cashFlowsNextCashFlowCpu(cashFlowsStruct cashFlows,
    bondsDateStruct currDate,
    int numLegs) 
{
  for (int i = 0; i < numLegs; ++i) 
  {


    if ( ! (cashFlowHasOccurredCpu(cashFlows.legs[i].paymentDate, currDate) ))
      return cashFlows.legs[i];
  }
  return cashFlows.legs[numLegs-1];
}


int cashFlowsNextCashFlowNumCpu(cashFlowsStruct cashFlows,
    bondsDateStruct currDate,
    int numLegs) 
{
  for (int i = 0; i < numLegs; ++i) 
  {

    if ( ! (cashFlowHasOccurredCpu(cashFlows.legs[i].paymentDate, currDate) ))
      return i;
  }

  return (numLegs-1);
}


dataType getBondYieldCpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType currentNotional = bondNotionalCpu();

  if (currentNotional == 0.0)
    return 0.0;

  if (currInArgs.bond[bondNum].startDate.dateSerialNum > settlement.dateSerialNum)
  {
    settlement = currInArgs.bond[bondNum].startDate;
  }

  return getBondFunctionsYieldCpu(cleanPrice, dc, comp, freq,
      settlement, accuracy, maxEvaluations,
      currInArgs, bondNum, cashFlows, numLegs);
}


dataType getBondFunctionsYieldCpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType dirtyPrice = cleanPrice + bondFunctionsAccruedAmountCpu(currInArgs, settlement, bondNum, cashFlows, numLegs); 
  dirtyPrice /= 100.0 / bondNotionalCpu();

  return getCashFlowsYieldCpu(cashFlows, dirtyPrice,
      dc, comp, freq,
      false, settlement, settlement, numLegs,
      accuracy, maxEvaluations);
}


dataType getCashFlowsYieldCpu(cashFlowsStruct leg,
    dataType npv,
    int dayCounter,
    int compounding,
    dataType frequency,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs,
    dataType accuracy,
    int maxIterations,
    dataType guess)
{
  //Brent solver;
  solverStruct solver;
  solver.maxEvaluations_ = maxIterations;
  irrFinderStruct objFunction;

  objFunction.npv = npv;
  objFunction.dayCounter = dayCounter;
  objFunction.comp = compounding;
  objFunction.freq = frequency;
  objFunction.includecurrDateFlows = includecurrDateFlows;
  objFunction.currDate = currDate;
  objFunction.npvDate = npvDate;

  return solverSolveCpu(solver, objFunction, accuracy, guess, guess/10.0, leg, numLegs);
}


dataType solverSolveCpu(solverStruct solver,
    irrFinderStruct f,
    dataType accuracy,
    dataType guess,
    dataType step,
    cashFlowsStruct cashFlows,
    int numLegs)
{
  // check whether we really want to use epsilon
  accuracy = MAX(accuracy, QL_EPSILON_GPU);

  dataType growthFactor = 1.6;
  int flipflop = -1;

  solver.root_ = guess;
  solver.fxMax_ = fOpCpu(f, solver.root_, cashFlows, numLegs);

  // monotonically crescent bias, as in optionValue(volatility)
  if (closeCpu(solver.fxMax_,0.0))
  {
    return solver.root_;
  }
  else if (closeCpu(solver.fxMax_, 0.0)) 
  {
    solver.xMin_ = /*enforceBounds*/(solver.root_ - step);
    solver.fxMin_ = fOpCpu(f, solver.xMin_, cashFlows, numLegs);
    solver.xMax_ = solver.root_;
  } 
  else 
  {
    solver.xMin_ = solver.root_;
    solver.fxMin_ = solver.fxMax_;
    solver.xMax_ = /*enforceBounds*/(solver.root_+step);
    solver.fxMax_ = fOpCpu(f, solver.xMax_, cashFlows, numLegs);
  }

  solver.evaluationNumber_ = 2;
  while (solver.evaluationNumber_ <= solver.maxEvaluations_) 
  {
    if (solver.fxMin_*solver.fxMax_ <= 0.0) 
    {
      if (closeCpu(solver.fxMin_, 0.0))
        return solver.xMin_;
      if (closeCpu(solver.fxMax_, 0.0))
        return solver.xMax_;
      solver.root_ = (solver.xMax_+solver.xMin_)/2.0;
      return solveImplCpu(solver, f, accuracy, cashFlows, numLegs);
    }
    if (fabs(solver.fxMin_) < fabs(solver.fxMax_)) 
    {
      solver.xMin_ = /*enforceBounds*/(solver.xMin_+growthFactor*(solver.xMin_ - solver.xMax_));
      solver.fxMin_= fOpCpu(f, solver.xMin_, cashFlows, numLegs);
    } 
    else if (fabs(solver.fxMin_) > fabs(solver.fxMax_)) 
    {
      solver.xMax_ = /*enforceBounds*/(solver.xMax_+growthFactor*(solver.xMax_ - solver.xMin_));
      solver.fxMax_= fOpCpu(f, solver.xMax_, cashFlows, numLegs);
    } 
    else if (flipflop == -1) 
    {
      solver.xMin_ = /*enforceBounds*/(solver.xMin_+growthFactor*(solver.xMin_ - solver.xMax_));
      solver.fxMin_= fOpCpu(f, solver.xMin_, cashFlows, numLegs);
      solver.evaluationNumber_++;
      flipflop = 1;
    } 
    else if (flipflop == 1) 
    {
      solver.xMax_ = /*enforceBounds*/(solver.xMax_+growthFactor*(solver.xMax_ - solver.xMin_));
      solver.fxMax_= fOpCpu(f, solver.xMax_, cashFlows, numLegs);
      flipflop = -1;
    }
    solver.evaluationNumber_++;
  }

  return 0.0f;
}


dataType cashFlowsNpvYieldCpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs) 
{

  dataType npv = 0.0;
  dataType discount = 1.0;
  bondsDateStruct lastDate;
  bool first = true;

  for (int i=0; i<numLegs; ++i) 
  {


    if (cashFlowHasOccurredCpu(cashFlows.legs[i].paymentDate, currDate))
      continue;

    bondsDateStruct couponDate = cashFlows.legs[i].paymentDate;
    dataType amount = fixedRateCouponAmountCpu(cashFlows, i);  
    if (first)
    {
      first = false;

      if (i > 0) 
      {
        lastDate = advanceDateCpu(cashFlows.legs[i].paymentDate, -1*6);
      } 
      else 
      {
        lastDate = cashFlows.legs[i].accrualStartDate;
      }
      discount *= interestRateDiscountFactorCpu(y, yearFractionCpu(npvDate, couponDate, y.dayCounter));

    } 
    else  
    {
      discount *= interestRateDiscountFactorCpu(y, yearFractionCpu(lastDate, couponDate, y.dayCounter));
    }

    lastDate = couponDate;

    npv += amount * discount;
  }

  return npv;
}

dataType fOpCpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs)
{
  intRateStruct yield;

  yield.rate = y;
  yield.comp = f.comp;
  yield.freq = f.freq;
  yield.dayCounter = f.dayCounter;

  dataType NPV = cashFlowsNpvYieldCpu(cashFlows,
      yield,
      false,
      f.currDate,
      f.npvDate, numLegs);

  return (f.npv - NPV);
}



dataType fDerivativeCpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs)
{
  intRateStruct yield;
  yield.rate = y;
  yield.dayCounter = f.dayCounter;
  yield.comp = f.comp;
  yield.freq = f.freq;

  return modifiedDurationCpu(cashFlows, yield,
      f.includecurrDateFlows,
      f.currDate, f.npvDate, numLegs);
}


bool closeCpu(dataType x, dataType y)
{
  return closeCpu(x,y,42);
}


bool closeCpu(dataType x, dataType y, int n)
{
  dataType diff = fabs(x-y);
  dataType tolerance = n*QL_EPSILON_GPU;

  return diff <= tolerance*fabs(x) &&
    diff <= tolerance*fabs(y);
}


dataType enforceBoundsCpu(dataType x)
{
  /*if Cpu(lowerBoundEnforced_ && x < lowerBound_)
    return lowerBound_;
    if (upperBoundEnforced_ && x > upperBound_)
    return upperBound_;*/
  return x;
}


dataType solveImplCpu(solverStruct solver, irrFinderStruct f,
    dataType xAccuracy, cashFlowsStruct cashFlows, int numLegs)
{
  dataType froot, dfroot, dx, dxold;
  dataType xh, xl;

  // Orient the search so that f(xl) < 0
  if (solver.fxMin_ < 0.0) 
  {
    xl = solver.xMin_;
    xh = solver.xMax_;
  } 
  else 
  {
    xh = solver.xMin_;
    xl = solver.xMax_;
  }

  // the "stepsize before last"
  dxold = solver.xMax_ - solver.xMin_;
  // it was dxold=std::fabs(xMax_-xMin_); in Numerical Recipes
  // here (xMax_-xMin_ > 0) is verified in the constructor

  // and the last step
  dx = dxold;

  froot = fOpCpu(f, solver.root_, cashFlows, numLegs);
  dfroot = fDerivativeCpu(f, solver.root_, cashFlows, numLegs);

  ++solver.evaluationNumber_;

  while (solver.evaluationNumber_<=solver.maxEvaluations_) 
  {
    // Bisect if (out of range || not decreasing fast enough)
    if ((((solver.root_-xh)*dfroot-froot)*
          ((solver.root_-xl)*dfroot-froot) > 0.0)
        || (fabs(2.0*froot) > fabs(dxold*dfroot))) 
    {
      dxold = dx;
      dx = (xh-xl)/2.0;
      solver.root_=xl+dx;
    } 
    else 
    {
      dxold = dx;
      dx = froot/dfroot;
      solver.root_ -= dx;
    }

    // Convergence criterion
    if (fabs(dx) < xAccuracy)
      return solver.root_;
    froot = fOpCpu(f, solver.root_, cashFlows, numLegs);
    dfroot = fDerivativeCpu(f, solver.root_, cashFlows, numLegs);
    ++solver.evaluationNumber_;
    if (froot < 0.0)
      xl=solver.root_;
    else
      xh=solver.root_;
  }

  return solver.root_;
}




dataType modifiedDurationCpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs)
{
  dataType P = 0.0;
  dataType dPdy = 0.0;
  dataType r = y.rate;
  dataType N = y.freq;
  int dc = y.dayCounter;


  for (int i=0; i<numLegs; ++i) 
  {


    if (!cashFlowHasOccurredCpu(cashFlows.legs[i].paymentDate, currDate)) 
    {
      dataType t = yearFractionCpu(npvDate, cashFlows.legs[i].paymentDate, dc);
      dataType c = fixedRateCouponAmountCpu(cashFlows, i);  
      dataType B = interestRateDiscountFactorCpu(y, t); 

      P += c * B;
      switch (y.comp) 
      {
        case SIMPLE_INTEREST:
          dPdy -= c * B*B * t;
          break;
        case COMPOUNDED_INTEREST:
          dPdy -= c * t * B/(1+r/N);
          break;
        case CONTINUOUS_INTEREST:
          dPdy -= c * B * t;
          break;
        case SIMPLE_THEN_COMPOUNDED_INTEREST:
          if (t<=1.0/N)
            dPdy -= c * B*B * t;
          else
            dPdy -= c * t * B/(1+r/N);
          break;
      }
    }
  }

  if (P == 0.0) // no cashflows
  {
    return 0.0;
  }
  return (-1*dPdy)/P; // reverse derivative sign
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/6: bondsKernelsCpu.h
// RELATIVE PATH: bonds-cuda/bondsKernelsCpu.h
////////////////////////////////////////////////////////////////////////////////

//bondsKernelsCpu.cuh
//Scott Grauer-Gray
//July 6, 2012
//Header for repo kernels to run on the CPU

#ifndef BONDS_KERNELS_CPU
#define BONDS_KERNELS_CPU

#include "bondsStructs.h"

int monthLengthKernelCpu(int month, bool leapYear);


int monthOffsetKernelCpu(int m, bool leapYear);


int yearOffsetKernelCpu(int y);


bool isLeapKernelCpu(int y);


bondsDateStruct intializeDateKernelCpu(int d, int m, int y);


dataType yearFractionCpu(bondsDateStruct d1, bondsDateStruct d2, int dayCounter);


int dayCountCpu(bondsDateStruct d1, bondsDateStruct d2, int dayCounter);


dataType couponNotionalCpu();


dataType bondNotionalCpu();


dataType fixedRateCouponNominalCpu();


bool eventHasOccurredCpu(bondsDateStruct currDate, bondsDateStruct eventDate);


bool cashFlowHasOccurredCpu(bondsDateStruct refDate, bondsDateStruct eventDate);


bondsDateStruct advanceDateCpu(bondsDateStruct date, int numMonthsAdvance);

int getNumCashFlowsCpu(inArgsStruct inArgs, int bondNum);

void setCashFlowsCpu(inArgsStruct inArgs, int bondNum);


void getBondsResultsCpu(inArgsStruct inArgs, resultsStruct* results, int totNumRuns);


dataType getDirtyPriceCpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType getAccruedAmountCpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType discountingBondEngineCalculateSettlementValueCpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType bondAccruedAmountCpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType bondFunctionsAccruedAmountCpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType cashFlowsAccruedAmountCpu(cashFlowsStruct cashFlows,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    int numLegs, inArgsStruct inArgs, int bondNum);


dataType fixedRateCouponAccruedAmountCpu(cashFlowsStruct cashFlows, int numLeg, bondsDateStruct d, inArgsStruct inArgs, int bondNum);


dataType cashFlowsNpvCpu(cashFlowsStruct cashFlows,
    bondsYieldTermStruct discountCurve,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs);


dataType bondsYieldTermStructureDiscountCpu(bondsYieldTermStruct ytStruct, bondsDateStruct t);


dataType flatForwardDiscountImplCpu(intRateStruct intRate, dataType t);


dataType interestRateDiscountFactorCpu(intRateStruct intRate, dataType t);


dataType interestRateCompoundFactorCpu(intRateStruct intRate, dataType t);


dataType fixedRateCouponAmountCpu(cashFlowsStruct cashFlows, int numLeg);


dataType interestRateCompoundFactorCpu(intRateStruct intRate, bondsDateStruct d1,
    bondsDateStruct d2, int dayCounter);


dataType fixedRateBondForwardSpotIncomeCpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType getImpliedYieldCpu(inArgsStruct inArgs, dataType forwardValue, dataType underlyingSpotValue, 
     dataType spotIncomeIncDiscCurve, int bondNum);


dataType interestRateImpliedRateCpu(dataType compound,                                        
    int comp,
    dataType freq,
    dataType t);


dataType getMarketRepoRateCpu(bondsDateStruct d,
    int comp,
    dataType freq,
    bondsDateStruct referenceDate,
    inArgsStruct inArgs, int bondNum);


couponStruct cashFlowsNextCashFlowCpu(cashFlowsStruct cashFlows,
    bondsDateStruct settlementDate,
    int numLegs);

int cashFlowsNextCashFlowNumCpu(cashFlowsStruct cashFlows,
    bondsDateStruct settlementDate,
    int numLegs);


dataType getBondYieldCpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType getBondFunctionsYieldCpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);


dataType solverSolveCpu(solverStruct solver,
    irrFinderStruct f,
    dataType accuracy,
    dataType guess,
    dataType step,
    cashFlowsStruct cashFlows,
    int numLegs);


dataType cashFlowsNpvYieldCpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs);

dataType fOpCpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs);


dataType fDerivativeCpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs);


bool closeCpu(dataType x, dataType y);


bool closeCpu(dataType x, dataType y, int n);


dataType enforceBoundsCpu(dataType x);


dataType solveImplCpu(solverStruct solver, irrFinderStruct f,
    dataType xAccuracy, cashFlowsStruct cashFlows, int numLegs);


dataType modifiedDurationCpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs);


dataType getCashFlowsYieldCpu(cashFlowsStruct cashFlows,
    dataType npv,
    int dayCounter,
    int compounding,
    dataType frequency,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs,
    dataType accuracy = 1.0e-10,
    int maxIterations = 100,
    dataType guess = 0.05);


#endif //BONDS_KERNELS_CPU




////////////////////////////////////////////////////////////////////////////////
// FILE 4/6: bondsKernelsGpu.cu
// RELATIVE PATH: bonds-cuda/bondsKernelsGpu.cu
////////////////////////////////////////////////////////////////////////////////

//bondsKernelsGpu.cu
//Scott Grauer-Gray
//Bonds kernels to run on the GPU

#include <cuda.h>
#include "bondsKernelsGpu.h"


__device__ int monthLengthKernelGpu(int month, bool leapYear) 
{
  int MonthLength[12];
  MonthLength[0]=31;
  MonthLength[1]=28;
  MonthLength[2]=31;
  MonthLength[3]=30;
  MonthLength[4]=31;
  MonthLength[5]=30;
  MonthLength[6]=31;
  MonthLength[7]=31;
  MonthLength[8]=30;
  MonthLength[9]=31;
  MonthLength[10]=30;
  MonthLength[11]=31;

  int MonthLeapLength[12];
  MonthLeapLength[0]=31;
  MonthLeapLength[1]=29;
  MonthLeapLength[2]=31;
  MonthLeapLength[3]=30;
  MonthLeapLength[4]=31;
  MonthLeapLength[5]=30;
  MonthLeapLength[6]=31;
  MonthLeapLength[7]=31;
  MonthLeapLength[8]=30;
  MonthLeapLength[9]=31;
  MonthLeapLength[10]=30;
  MonthLeapLength[11]=31;

  return (leapYear? MonthLeapLength[month-1] : MonthLength[month-1]);
}


__device__ int monthOffsetKernelGpu(int m, bool leapYear) 
{
  int MonthOffset[13];
  MonthOffset[0]=0;
  MonthOffset[1]=31;
  MonthOffset[2]=59;
  MonthOffset[3]=90;
  MonthOffset[4]=120;
  MonthOffset[5]=151;
  MonthOffset[6]=181;
  MonthOffset[7]=212;
  MonthOffset[8]=243;
  MonthOffset[9]=273;
  MonthOffset[10]=304;
  MonthOffset[11]=334;
  MonthOffset[12]=365;

  int MonthLeapOffset[13];
  MonthLeapOffset[0]=0;
  MonthLeapOffset[1]=31;
  MonthLeapOffset[2]=60;
  MonthLeapOffset[3]=91;
  MonthLeapOffset[4]=121;
  MonthLeapOffset[5]=152;
  MonthLeapOffset[6]=182;
  MonthLeapOffset[7]=213;
  MonthLeapOffset[8]=244;
  MonthLeapOffset[9]=274;
  MonthLeapOffset[10]=305;
  MonthLeapOffset[11]=335;
  MonthLeapOffset[12]=366;

  return (leapYear? MonthLeapOffset[m-1] : MonthOffset[m-1]);
}


__device__ int yearOffsetKernelGpu(int y)
{

  int YearOffset[121];
  YearOffset[0] = 0;;
  YearOffset[1] = 366;;
  YearOffset[2] = 731;
  YearOffset[3] = 1096;
  YearOffset[4] = 1461;
  YearOffset[5] = 1827;
  YearOffset[6] = 2192;
  YearOffset[7] = 2557;
  YearOffset[8] = 2922;
  YearOffset[9] = 3288;
  YearOffset[10] = 3653;
  YearOffset[11] = 4018;
  YearOffset[12] = 4383;
  YearOffset[13] = 4749;
  YearOffset[14] = 5114;
  YearOffset[15] = 5479;
  YearOffset[16] = 5844;
  YearOffset[17] = 6210;
  YearOffset[18] = 6575;
  YearOffset[19] = 6940;
  YearOffset[20] = 7305;
  YearOffset[21] = 7671;
  YearOffset[22] = 8036;
  YearOffset[23] = 8401;
  YearOffset[24] = 8766;
  YearOffset[25] = 9132;
  YearOffset[26] = 9497;
  YearOffset[27] = 9862;
  YearOffset[28] = 10227;
  YearOffset[29] = 10593;
  YearOffset[30] = 10958;
  YearOffset[31] = 11323;
  YearOffset[32] = 11688;
  YearOffset[33] = 12054;
  YearOffset[34] = 12419;
  YearOffset[35] = 12784;
  YearOffset[36] = 13149;
  YearOffset[37] = 13515;
  YearOffset[38] = 13880;
  YearOffset[39] = 14245;
  YearOffset[40] = 14610;
  YearOffset[41] = 14976;
  YearOffset[42] = 15341;
  YearOffset[43] = 15706;
  YearOffset[44] = 16071;
  YearOffset[45] = 16437;
  YearOffset[46] = 16802;
  YearOffset[47] = 17167;
  YearOffset[48] = 17532;
  YearOffset[49] = 17898;
  YearOffset[50] = 18263;
  YearOffset[51] = 18628;
  YearOffset[52] = 18993;
  YearOffset[53] = 19359;
  YearOffset[54] = 19724;
  YearOffset[55] = 20089;
  YearOffset[56] = 20454;
  YearOffset[57] = 20820;
  YearOffset[58] = 21185;
  YearOffset[59] = 21550;
  YearOffset[60] = 21915;
  YearOffset[61] = 22281;
  YearOffset[62] = 22646;
  YearOffset[63] = 23011;
  YearOffset[64] = 23376;
  YearOffset[65] = 23742;
  YearOffset[66] = 24107;
  YearOffset[67] = 24472;
  YearOffset[68] = 24837;
  YearOffset[69] = 25203;
  YearOffset[70] = 25568;
  YearOffset[71] = 25933;
  YearOffset[72] = 26298;
  YearOffset[73] = 26664;
  YearOffset[74] = 27029;
  YearOffset[75] = 27394;
  YearOffset[76] = 27759;
  YearOffset[77] = 28125;
  YearOffset[78] = 28490;
  YearOffset[79] = 28855;
  YearOffset[80] = 29220;
  YearOffset[81] = 29586;
  YearOffset[82] = 29951;
  YearOffset[83] = 30316;
  YearOffset[84] = 30681;
  YearOffset[85] = 31047;
  YearOffset[86] = 31412;
  YearOffset[87] = 31777;
  YearOffset[88] = 32142;
  YearOffset[89] = 32508;
  YearOffset[90] = 32873;
  YearOffset[91] = 33238;
  YearOffset[92] = 33603;
  YearOffset[93] = 33969;
  YearOffset[94] = 34334;
  YearOffset[95] = 34699;
  YearOffset[96] = 35064;
  YearOffset[97] = 35430;
  YearOffset[98] = 35795;
  YearOffset[99] = 36160;
  YearOffset[100] = 36525;
  YearOffset[101] = 36891;
  YearOffset[102] = 37256;
  YearOffset[103] = 37621;
  YearOffset[104] = 37986;
  YearOffset[105] = 38352;
  YearOffset[106] = 38717;
  YearOffset[107] = 39082;
  YearOffset[108] = 39447;
  YearOffset[109] = 39813;
  YearOffset[110] = 40178;
  YearOffset[111] = 40543;
  YearOffset[112] = 40908;
  YearOffset[113] = 41274;
  YearOffset[114] = 41639;
  YearOffset[115] = 42004;
  YearOffset[116] = 42369;
  YearOffset[117] = 42735;
  YearOffset[118] = 43100;
  YearOffset[119] = 42735;
  YearOffset[120] = 43830;

  return YearOffset[y-1900];
}


__device__ bool isLeapKernelGpu(int y) 
{
  bool YearIsLeap[121];

  YearIsLeap[0] = 1;;
  YearIsLeap[1] = 0;;
  YearIsLeap[2] = 0;
  YearIsLeap[3] = 0;//1096;
  YearIsLeap[4] = 1;//1461;
  YearIsLeap[5] = 0;//1827;
  YearIsLeap[6] = 0;//2192;
  YearIsLeap[7] = 0;//2557;
  YearIsLeap[8] = 1;//2922;
  YearIsLeap[9] = 0;//3288;
  YearIsLeap[10] = 0;//3653;
  YearIsLeap[11] = 0;//4018;
  YearIsLeap[12] = 1;//4383;
  YearIsLeap[13] = 0;//4749;
  YearIsLeap[14] = 0;//5114;
  YearIsLeap[15] = 0;//5479;
  YearIsLeap[16] = 1;//5844;
  YearIsLeap[17] = 0;//6210;
  YearIsLeap[18] = 0;//6575;
  YearIsLeap[19] = 0;//6940;
  YearIsLeap[20] = 1;//7305;
  YearIsLeap[21] = 0;//7671;
  YearIsLeap[22] = 0;//8036;
  YearIsLeap[23] = 0;//8401;
  YearIsLeap[24] = 1;//8766;
  YearIsLeap[25] = 0;//9132;
  YearIsLeap[26] = 0;//9497;
  YearIsLeap[27] = 0;//9862;
  YearIsLeap[28] = 1;//10227;
  YearIsLeap[29] = 0;//10593;
  YearIsLeap[30] = 0;//10958;
  YearIsLeap[31] = 0;//11323;
  YearIsLeap[32] = 1;//11688;
  YearIsLeap[33] = 0;//12054;
  YearIsLeap[34] = 0;//12419;
  YearIsLeap[35] = 0;//12784;
  YearIsLeap[36] = 1;//13149;
  YearIsLeap[37] = 0;//13515;
  YearIsLeap[38] = 0;//13880;
  YearIsLeap[39] = 0;//14245;
  YearIsLeap[40] = 1;//14610;
  YearIsLeap[41] = 0;//14976;
  YearIsLeap[42] = 0;//15341;
  YearIsLeap[43] = 0;//15706;
  YearIsLeap[44] = 1;//16071;
  YearIsLeap[45] = 0;//16437;
  YearIsLeap[46] = 0;//16802;
  YearIsLeap[47] = 0;//17167;
  YearIsLeap[48] = 1;//17532;
  YearIsLeap[49] = 0;//17898;
  YearIsLeap[50] = 0;//18263;
  YearIsLeap[51] = 0;//18628;
  YearIsLeap[52] = 1;//18993;
  YearIsLeap[53] = 0;//19359;
  YearIsLeap[54] = 0;//19724;
  YearIsLeap[55] = 0;//20089;
  YearIsLeap[56] = 1;//20454;
  YearIsLeap[57] = 0;//20820;
  YearIsLeap[58] = 0;//21185;
  YearIsLeap[59] = 0;//21550;
  YearIsLeap[60] = 1;//21915;
  YearIsLeap[61] = 0;//22281;
  YearIsLeap[62] = 0;//22646;
  YearIsLeap[63] = 0;//23011;
  YearIsLeap[64] = 1;//23376;
  YearIsLeap[65] = 0;//23742;
  YearIsLeap[66] = 0;//24107;
  YearIsLeap[67] = 0;//24472;
  YearIsLeap[68] = 1;//24837;
  YearIsLeap[69] = 0;//25203;
  YearIsLeap[70] = 0;//25568;
  YearIsLeap[71] = 0;//25933;
  YearIsLeap[72] = 1;//26298;
  YearIsLeap[73] = 0;//26664;
  YearIsLeap[74] = 0;//27029;
  YearIsLeap[75] = 0;//27394;
  YearIsLeap[76] = 1;//27759;
  YearIsLeap[77] = 0;//28125;
  YearIsLeap[78] = 0;//28490;
  YearIsLeap[79] = 0;//28855;
  YearIsLeap[80] = 1;//29220;
  YearIsLeap[81] = 0;//29586;
  YearIsLeap[82] = 0;//29951;
  YearIsLeap[83] = 0;//30316;
  YearIsLeap[84] = 1;//30681;
  YearIsLeap[85] = 0;//31047;
  YearIsLeap[86] = 0;//31412;
  YearIsLeap[87] = 0;//31777;
  YearIsLeap[88] = 1;//32142;
  YearIsLeap[89] = 0;//32508;
  YearIsLeap[90] = 0;//32873;
  YearIsLeap[91] = 0;//33238;
  YearIsLeap[92] = 1;//33603;
  YearIsLeap[93] = 0;//33969;
  YearIsLeap[94] = 0;//34334;
  YearIsLeap[95] = 0;//34699;
  YearIsLeap[96] = 1;//35064;
  YearIsLeap[97] = 0;//35430;
  YearIsLeap[98] = 0;//35795;
  YearIsLeap[99] = 0;//36160;
  YearIsLeap[100] = 1;// 36525;
  YearIsLeap[101] = 0;// 36891;
  YearIsLeap[102] = 0;// 37256;
  YearIsLeap[103] = 0;// 37621;
  YearIsLeap[104] = 1;// 37986;
  YearIsLeap[105] = 0;// 38352;
  YearIsLeap[106] = 0;//38717;
  YearIsLeap[107] = 0;//39082;
  YearIsLeap[108] = 1;//39447;
  YearIsLeap[109] = 0;//39813;
  YearIsLeap[110] = 0;//40178;
  YearIsLeap[111] = 0;//40543;
  YearIsLeap[112] = 1;//40908;
  YearIsLeap[113] = 0;//41274;
  YearIsLeap[114] = 0;//41639;
  YearIsLeap[115] = 0;//42004;
  YearIsLeap[116] = 1;//42369;
  YearIsLeap[117] = 0;//42735;
  YearIsLeap[118] = 0;//43100;
  YearIsLeap[119] = 0;//42735;
  YearIsLeap[120] = 1;//43830;

  return YearIsLeap[y-1900];
}


__device__ bondsDateStruct intializeDateKernelGpu(int d, int m, int y) 
{
  bondsDateStruct currDate;

  currDate.day = d;
  currDate.month = m;
  currDate.year = y;

  bool leap = isLeapKernelGpu(y);
  int offset = monthOffsetKernelGpu(m,leap);

  currDate.dateSerialNum = d + offset + yearOffsetKernelGpu(y);

  return currDate;
}


__device__ dataType yearFractionGpu(bondsDateStruct d1,
    bondsDateStruct d2, int dayCounter)
{
  return dayCountGpu(d1, d2, dayCounter) / (dataType)360.0; 
}


__device__ int dayCountGpu(bondsDateStruct d1, bondsDateStruct d2, int dayCounter) 
{
  if (dayCounter == USE_EXACT_DAY)
  {
    int dd1 = d1.day, dd2 = d2.day;
    int mm1 = d1.month, mm2 = d2.month;
    int yy1 = d1.year, yy2 = d2.year;

    if (dd2 == 31 && dd1 < 30) 
    { 
      dd2 = 1; mm2++; 
    }

    return 360*(yy2-yy1) + 30*(mm2-mm1-1) + MAX(0, 30-dd1) + MIN(30, dd2);
  }
  else
  {
    return (d2.dateSerialNum - d1.dateSerialNum);
  }
}


__device__ dataType couponNotionalGpu()
{
  return (dataType)100.0;
}

__device__ dataType bondNotionalGpu()
{
  return (dataType)100.0;
}


__device__ dataType fixedRateCouponNominalGpu()
{
  return (dataType)100.0;
}

__device__ bool eventHasOccurredGpu(bondsDateStruct currDate, bondsDateStruct eventDate)
{
  return eventDate.dateSerialNum > currDate.dateSerialNum;
}


__device__ bool cashFlowHasOccurredGpu(bondsDateStruct refDate, bondsDateStruct eventDate)
{
  return eventHasOccurredGpu(refDate, eventDate);
}


__device__ bondsDateStruct advanceDateGpu(bondsDateStruct date, int numMonthsAdvance) 
{
  int d = date.day;
  int m = date.month+numMonthsAdvance;
  int y = date.year;

  while (m > 12) 
  {
    m -= 12;
    y += 1;
  }

  while (m < 1) 
  {
    m += 12;
    y -= 1;
  }

  int length = monthLengthKernelGpu(m, isLeapKernelGpu(y));
  if (d > length)
    d = length;

  bondsDateStruct newDate = intializeDateKernelGpu(d, m, y);

  return newDate;
}

__device__ int getNumCashFlowsGpu(inArgsStruct inArgs, int bondNum)
{
  int numCashFlows = 0;

  //bondsDateStruct endDate = inArgs.bond[bondNum].maturityDate;
  bondsDateStruct currCashflowDate = inArgs.bond[bondNum].maturityDate;

  while (currCashflowDate.dateSerialNum > inArgs.bond[bondNum].startDate.dateSerialNum)
  {
    numCashFlows++;
    currCashflowDate = advanceDateGpu(currCashflowDate, -6); 
  }

  return numCashFlows+1;
}


__device__ dataType getDirtyPriceGpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType currentNotional = bondNotionalGpu();
  return discountingBondEngineCalculateSettlementValueGpu(inArgs, bondNum, cashFlows, numLegs) * (dataType)100.0 / currentNotional;
}


__device__ dataType getAccruedAmountGpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  return bondAccruedAmountGpu(inArgs, date, bondNum, cashFlows, numLegs);
}


__device__ dataType discountingBondEngineCalculateSettlementValueGpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)  
{

  bondsDateStruct currDate = inArgs.currDate[bondNum];

  if (currDate.dateSerialNum < inArgs.bond[bondNum].startDate.dateSerialNum)
  {
    currDate = inArgs.bond[bondNum].startDate;
  }

  return cashFlowsNpvGpu(cashFlows,
      inArgs.discountCurve[bondNum],
      false,
      currDate,
      currDate, 
      numLegs);
}


__device__ dataType bondAccruedAmountGpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType currentNotional = bondNotionalGpu();
  if (currentNotional == (dataType)0.0)
    return (dataType)0.0;

  return bondFunctionsAccruedAmountGpu(inArgs, date, bondNum, cashFlows, numLegs);
}


__device__ dataType bondFunctionsAccruedAmountGpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs) 
{
  return cashFlowsAccruedAmountGpu(cashFlows,
      false, date, numLegs, inArgs, bondNum) * (dataType)100.0 / bondNotionalGpu();
}


__device__ dataType cashFlowsAccruedAmountGpu(cashFlowsStruct cashFlows,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    int numLegs, inArgsStruct inArgs, int bondNum) 
{
  int legComputeNum = cashFlowsNextCashFlowNumGpu(cashFlows,
      currDate, numLegs); 

  dataType result = 0.0;

  int i;

  for (i = legComputeNum; i < (numLegs); ++i)
  {
    result += fixedRateCouponAccruedAmountGpu(cashFlows, i, currDate, inArgs, bondNum);
  }

  return result;
}


__device__ dataType fixedRateCouponAccruedAmountGpu(cashFlowsStruct cashFlows, int numLeg, bondsDateStruct d, inArgsStruct inArgs, int bondNum) 
{
  if (d.dateSerialNum <= cashFlows.legs[numLeg].accrualStartDate.dateSerialNum || d.dateSerialNum > inArgs.maturityDate[bondNum].dateSerialNum) 
  {
    return (dataType)0.0;
  }
  else
  {
    bondsDateStruct endDate = cashFlows.legs[numLeg].accrualEndDate;
    if (d.dateSerialNum < cashFlows.legs[numLeg].accrualEndDate.dateSerialNum)
    {
      endDate = d;
    }

    return fixedRateCouponNominalGpu()*(interestRateCompoundFactorGpu(cashFlows.intRate, 
           cashFlows.legs[numLeg].accrualStartDate, endDate, cashFlows.dayCounter) - (dataType)1.0);
  }
}


__device__ dataType cashFlowsNpvGpu(cashFlowsStruct cashFlows,
    bondsYieldTermStruct discountCurve,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs) 
{
  npvDate = currDate;

  dataType totalNPV = 0.0;

  int i;

  for (i=0; i<numLegs; ++i) {
    if (!(cashFlowHasOccurredGpu(cashFlows.legs[i].paymentDate, currDate)))
      totalNPV += fixedRateCouponAmountGpu(cashFlows, i) *
        bondsYieldTermStructureDiscountGpu(discountCurve, cashFlows.legs[i].paymentDate);
  }

  return totalNPV/bondsYieldTermStructureDiscountGpu(discountCurve, npvDate);
}


__device__ dataType bondsYieldTermStructureDiscountGpu(bondsYieldTermStruct ytStruct, bondsDateStruct t)
{
  ytStruct.intRate.rate = ytStruct.forward;
  ytStruct.intRate.freq = ytStruct.frequency;
  ytStruct.intRate.comp = ytStruct.compounding;
  return flatForwardDiscountImplGpu(ytStruct.intRate, yearFractionGpu(ytStruct.refDate, t, ytStruct.dayCounter));
}


__device__ dataType flatForwardDiscountImplGpu(intRateStruct intRate, dataType t) 
{
  return interestRateDiscountFactorGpu(intRate, t);
}


__device__ dataType interestRateDiscountFactorGpu(intRateStruct intRate, dataType t) 
{
  return (dataType)1.0/interestRateCompoundFactorGpuTwoArgs(intRate, t);
}


__device__ dataType interestRateCompoundFactorGpuTwoArgs(intRateStruct intRate, dataType t) 
{
  if (intRate.comp == SIMPLE_INTEREST)
    return (dataType)1.0 + intRate.rate*t;
  else if (intRate.comp == COMPOUNDED_INTEREST)
    return pow((dataType)1.0+intRate.rate/intRate.freq, intRate.freq*t);
  else if (intRate.comp == CONTINUOUS_INTEREST)
    return exp(intRate.rate*t);
  return (dataType)0.0;
}


__device__ dataType fixedRateCouponAmountGpu(cashFlowsStruct cashFlows, int numLeg) 
{
  if (cashFlows.legs[numLeg].amount == COMPUTE_AMOUNT)
  {
    return fixedRateCouponNominalGpu()*(interestRateCompoundFactorGpu(cashFlows.intRate, cashFlows.legs[numLeg].accrualStartDate,
          cashFlows.legs[numLeg].accrualEndDate, cashFlows.dayCounter) - (dataType)1.0);
  }
  else
  {
    return cashFlows.legs[numLeg].amount;
  }
}

__device__ dataType interestRateCompoundFactorGpu(intRateStruct intRate, bondsDateStruct d1,
    bondsDateStruct d2, int dayCounter)
{
  dataType t = yearFractionGpu(d1, d2, dayCounter);
  return interestRateCompoundFactorGpuTwoArgs(intRate, t);
}


__device__ dataType interestRateImpliedRateGpu(dataType compound,                                        
    int comp,
    dataType freq,
    dataType t) 
{
  dataType r = 0.0f;
  if (compound==(dataType)1.0) 
  {
    r = 0.0;
  } 
  else 
  {
    switch (comp) 
    {
      case SIMPLE_INTEREST:
        r = (compound - (dataType)1.0)/t;
        break;
      case COMPOUNDED_INTEREST:
        r = (pow((dataType)compound, (dataType)1.0/((freq)*t))-(dataType)1.0)*(freq);
        break;
    }
  }

  return r;
}


__device__ couponStruct cashFlowsNextCashFlowGpu(cashFlowsStruct cashFlows,
    bondsDateStruct currDate,
    int numLegs) 
{
  int i;
  for (i = 0; i < numLegs; ++i) 
  {
    if ( ! (cashFlowHasOccurredGpu(cashFlows.legs[i].paymentDate, currDate) ))
      return cashFlows.legs[i];
  }
  return cashFlows.legs[numLegs-1];
}


__device__ int cashFlowsNextCashFlowNumGpu(cashFlowsStruct cashFlows,
    bondsDateStruct currDate,
    int numLegs) 
{
  int i;
  for (i = 0; i < numLegs; ++i) 
  {
    if ( ! (cashFlowHasOccurredGpu(cashFlows.legs[i].paymentDate, currDate) ))
      return i;
  }

  return (numLegs-1);
}


__device__ dataType getBondYieldGpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType currentNotional = bondNotionalGpu();

  if (currentNotional == (dataType)0.0)
    return (dataType)0.0;

  if (currInArgs.bond[bondNum].startDate.dateSerialNum > settlement.dateSerialNum)
  {
    settlement = currInArgs.bond[bondNum].startDate;
  }

  return getBondFunctionsYieldGpu(cleanPrice, dc, comp, freq,
      settlement, accuracy, maxEvaluations,
      currInArgs, bondNum, cashFlows, numLegs);
}


__device__ dataType getBondFunctionsYieldGpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs)
{
  dataType dirtyPrice = cleanPrice + bondFunctionsAccruedAmountGpu(currInArgs, settlement, bondNum, cashFlows, numLegs); 
  dirtyPrice /= (dataType)100.0 / bondNotionalGpu();

  return getCashFlowsYieldGpu(cashFlows, dirtyPrice,
      dc, comp, freq,
      false, settlement, settlement, numLegs,
      accuracy, maxEvaluations, (dataType)0.05);
}


__device__ dataType getCashFlowsYieldGpu(cashFlowsStruct leg,
    dataType npv,
    int dayCounter,
    int compounding,
    dataType frequency,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs,
    dataType accuracy,
    int maxIterations,
    dataType guess)
{
  //Brent solver;
  solverStruct solver;
  solver.maxEvaluations_ = maxIterations;
  irrFinderStruct objFunction;

  objFunction.npv = npv;
  objFunction.dayCounter = dayCounter;
  objFunction.comp = compounding;
  objFunction.freq = frequency;
  objFunction.includecurrDateFlows = includecurrDateFlows;
  objFunction.currDate = currDate;
  objFunction.npvDate = npvDate;

  return solverSolveGpu(solver, objFunction, accuracy, guess, guess/(dataType)10.0, leg, numLegs);
}


__device__ dataType solverSolveGpu(solverStruct solver,
    irrFinderStruct f,
    dataType accuracy,
    dataType guess,
    dataType step,
    cashFlowsStruct cashFlows,
    int numLegs)
{
  // check whether we really want to use epsilon
  accuracy = MAX(accuracy, QL_EPSILON_GPU);

  dataType growthFactor = (dataType)1.6;
  int flipflop = -1;

  solver.root_ = guess;
  solver.fxMax_ = fOpGpu(f, solver.root_, cashFlows, numLegs);

  // monotonically crescent bias, as in optionValue(volatility)
  if (closeGpu(solver.fxMax_,(dataType)0.0))
  {
    return solver.root_;
  }
  else if (closeGpu(solver.fxMax_, (dataType)0.0)) 
  {
    solver.xMin_ = /*enforceBounds*/(solver.root_ - step);
    solver.fxMin_ = fOpGpu(f, solver.xMin_, cashFlows, numLegs);
    solver.xMax_ = solver.root_;
  } 
  else 
  {
    solver.xMin_ = solver.root_;
    solver.fxMin_ = solver.fxMax_;
    solver.xMax_ = /*enforceBounds*/(solver.root_+step);
    solver.fxMax_ = fOpGpu(f, solver.xMax_, cashFlows, numLegs);
  }

  solver.evaluationNumber_ = 2;
  while (solver.evaluationNumber_ <= solver.maxEvaluations_) 
  {
    if (solver.fxMin_*solver.fxMax_ <= (dataType)0.0) 
    {
      if (closeGpu(solver.fxMin_, (dataType)0.0))
        return solver.xMin_;
      if (closeGpu(solver.fxMax_, (dataType)0.0))
        return solver.xMax_;
      solver.root_ = (solver.xMax_+solver.xMin_)/(dataType)2.0;
      return solveImplGpu(solver, f, accuracy, cashFlows, numLegs);
    }
    if (fabs(solver.fxMin_) < fabs(solver.fxMax_)) 
    {
      solver.xMin_ = /*enforceBounds*/(solver.xMin_+growthFactor*(solver.xMin_ - solver.xMax_));
      solver.fxMin_= fOpGpu(f, solver.xMin_, cashFlows, numLegs);
    } 
    else if (fabs(solver.fxMin_) > fabs(solver.fxMax_)) 
    {
      solver.xMax_ = /*enforceBounds*/(solver.xMax_+growthFactor*(solver.xMax_ - solver.xMin_));
      solver.fxMax_= fOpGpu(f, solver.xMax_, cashFlows, numLegs);
    } 
    else if (flipflop == -1) 
    {
      solver.xMin_ = /*enforceBounds*/(solver.xMin_+growthFactor*(solver.xMin_ - solver.xMax_));
      solver.fxMin_= fOpGpu(f, solver.xMin_, cashFlows, numLegs);
      solver.evaluationNumber_++;
      flipflop = 1;
    } 
    else if (flipflop == 1) 
    {
      solver.xMax_ = /*enforceBounds*/(solver.xMax_+growthFactor*(solver.xMax_ - solver.xMin_));
      solver.fxMax_= fOpGpu(f, solver.xMax_, cashFlows, numLegs);
      flipflop = -1;
    }
    solver.evaluationNumber_++;
  }

  return (dataType)0.0;
}


__device__ dataType cashFlowsNpvYieldGpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs) 
{
  dataType npv = 0.0;
  dataType discount = 1.0;
  bondsDateStruct lastDate;
  bool first = true;

  int i;
  for (i=0; i<numLegs; ++i) 
  {
    if (cashFlowHasOccurredGpu(cashFlows.legs[i].paymentDate, currDate))
      continue;

    bondsDateStruct couponDate = cashFlows.legs[i].paymentDate;
    dataType amount = fixedRateCouponAmountGpu(cashFlows, i);
    if (first) 
    {
      first = false;
      if (i > 0) {
        lastDate = advanceDateGpu(cashFlows.legs[i].paymentDate, -1*6); 
      } else {
        lastDate = cashFlows.legs[i].accrualStartDate;
      }
      discount *= interestRateDiscountFactorGpu(y, yearFractionGpu(npvDate, couponDate, y.dayCounter));
    } 
    else  
    {
      discount *= interestRateDiscountFactorGpu(y, yearFractionGpu(lastDate, couponDate, y.dayCounter));
    }

    lastDate = couponDate;

    npv += amount * discount;
  }

  return npv;
}

__device__ dataType fOpGpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs)
{
  intRateStruct yield;

  yield.rate = y;
  yield.comp = f.comp;
  yield.freq = f.freq;
  yield.dayCounter = f.dayCounter;

  dataType NPV = cashFlowsNpvYieldGpu(cashFlows,
      yield,
      false,
      f.currDate,
      f.npvDate, numLegs);

  return (f.npv - NPV);
}



__device__ dataType fDerivativeGpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs)
{
  intRateStruct yield;
  yield.rate = y;
  yield.dayCounter = f.dayCounter;
  yield.comp = f.comp;
  yield.freq = f.freq;

  return modifiedDurationGpu(cashFlows, yield,
      f.includecurrDateFlows,
      f.currDate, f.npvDate, numLegs);
}


__device__ bool closeGpu(dataType x, dataType y)
{
  return closeGpuThreeArgs(x,y,42);
}


__device__ bool closeGpuThreeArgs(dataType x, dataType y, int n)
{
  dataType diff = fabs(x-y);
  dataType tolerance = n*QL_EPSILON_GPU;

  return diff <= tolerance*fabs(x) &&
    diff <= tolerance*fabs(y);
}


__device__ dataType enforceBoundsGpu(dataType x)
{
  return x;
}


__device__ dataType solveImplGpu(solverStruct solver, irrFinderStruct f,
    dataType xAccuracy, cashFlowsStruct cashFlows, int numLegs)
{
  dataType froot, dfroot, dx, dxold;
  dataType xh, xl;

  // Orient the search so that f(xl) < 0
  if (solver.fxMin_ < (dataType)0.0) 
  {
    xl = solver.xMin_;
    xh = solver.xMax_;
  } 
  else 
  {
    xh = solver.xMin_;
    xl = solver.xMax_;
  }

  // the "stepsize before last"
  dxold = solver.xMax_ - solver.xMin_;
  // it was dxold=std::fabs(xMax_-xMin_); in Numerical Recipes
  // here (xMax_-xMin_ > 0) is verified in the constructor

  // and the last step
  dx = dxold;

  froot = fOpGpu(f, solver.root_, cashFlows, numLegs);
  dfroot = fDerivativeGpu(f, solver.root_, cashFlows, numLegs);

  ++solver.evaluationNumber_;

  while (solver.evaluationNumber_<=solver.maxEvaluations_) 
  {
    // Bisect if (out of range || not decreasing fast enough)
    if ((((solver.root_-xh)*dfroot-froot)*
          ((solver.root_-xl)*dfroot-froot) > (dataType)0.0)
        || (fabs((dataType)2.0*froot) > fabs(dxold*dfroot))) 
    {
      dxold = dx;
      dx = (xh-xl)/(dataType)2.0;
      solver.root_=xl+dx;
    } 
    else 
    {
      dxold = dx;
      dx = froot/dfroot;
      solver.root_ -= dx;
    }

    // Convergence criterion
    if (fabs(dx) < xAccuracy)
      return solver.root_;
    froot = fOpGpu(f, solver.root_, cashFlows, numLegs);
    dfroot = fDerivativeGpu(f, solver.root_, cashFlows, numLegs);
    ++solver.evaluationNumber_;
    if (froot < (dataType)0.0)
      xl=solver.root_;
    else
      xh=solver.root_;
  }

  return solver.root_;
}


__device__ dataType modifiedDurationGpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includecurrDateFlows,
    bondsDateStruct currDate,
    bondsDateStruct npvDate,
    int numLegs)
{
  dataType P = 0.0;
  dataType dPdy = 0.0;
  dataType r = y.rate;
  dataType N = y.freq;
  int dc = y.dayCounter;

  int i;
  for (i=0; i<numLegs; ++i) 
  {
    if (!cashFlowHasOccurredGpu(cashFlows.legs[i].paymentDate, currDate)) 
    {
      dataType t = yearFractionGpu(npvDate,
          cashFlows.legs[i].paymentDate, dc);
      dataType c = fixedRateCouponAmountGpu(cashFlows, i);  
      dataType B = interestRateDiscountFactorGpu(y, t); 

      P += c * B;
      if (y.comp == SIMPLE_INTEREST)
        dPdy -= c * B*B * t;
      if (y.comp == COMPOUNDED_INTEREST)
        dPdy -= c * t * B/(1+r/N);
      if (y.comp == CONTINUOUS_INTEREST)
        dPdy -= c * B * t;
      if (y.comp == SIMPLE_THEN_COMPOUNDED_INTEREST)
      {
        if (t<=(dataType)1.0/N)
          dPdy -= c * B*B * t;
        else
          dPdy -= c * t * B/((dataType)1+r/N);
      }
    }
  }

  if (P == (dataType)0.0) // no cashflows
  {
    return (dataType)0.0;
  }
  return (-1*dPdy)/P; // reverse derivative sign
}


__global__ void bonds(inArgsStruct inArgs, resultsStruct results, int n)
{
  int bondNum = blockIdx.x*blockDim.x + threadIdx.x;
  if (bondNum < n)
  {
    int numLegs;

    int numCashFlows = 0;

    //bondsDateStruct endDate = inArgs.bond[bondNum].maturityDate;
    bondsDateStruct currCashflowDate = inArgs.bond[bondNum].maturityDate;

    while (currCashflowDate.dateSerialNum > inArgs.bond[bondNum].startDate.dateSerialNum)
    {
      numCashFlows++;
      currCashflowDate = advanceDateGpu(currCashflowDate, -6); 
    }

    numLegs = numCashFlows+1;

    cashFlowsStruct cashFlows; 
    couponStruct cashLegs[9];
    cashFlows.legs = cashLegs;

    cashFlows.intRate.dayCounter = USE_EXACT_DAY;
    cashFlows.intRate.rate  = inArgs.bond[bondNum].rate;
    cashFlows.intRate.freq  = ANNUAL_FREQ;
    cashFlows.intRate.comp  = SIMPLE_INTEREST;
    cashFlows.dayCounter  = USE_EXACT_DAY;
    cashFlows.nominal  = (dataType)100.0;

    //bondsDateStruct currPaymentDate;
    bondsDateStruct currStartDate = advanceDateGpu(inArgs.bond[bondNum].maturityDate, (numLegs - 1)*-6);
    bondsDateStruct currEndDate = advanceDateGpu(currStartDate, 6); 

    int cashFlowNum;
    for (cashFlowNum = 0; cashFlowNum < numLegs-1; cashFlowNum++)
    {
      cashFlows.legs[cashFlowNum].paymentDate = currEndDate;


      cashFlows.legs[cashFlowNum].accrualStartDate  = currStartDate;
      cashFlows.legs[cashFlowNum].accrualEndDate  = currEndDate;

      cashFlows.legs[cashFlowNum].amount = COMPUTE_AMOUNT;

      currStartDate = currEndDate;
      currEndDate = advanceDateGpu(currEndDate, 6); 
    }

    cashFlows.legs[numLegs-1].paymentDate  = inArgs.bond[bondNum].maturityDate;
    cashFlows.legs[numLegs-1].accrualStartDate = inArgs.currDate[bondNum];
    cashFlows.legs[numLegs-1].accrualEndDate  = inArgs.currDate[bondNum];
    cashFlows.legs[numLegs-1].amount = (dataType)100.0;

    results.bondForwardVal[bondNum] = getBondYieldGpu(inArgs.bondCleanPrice[bondNum],
        USE_EXACT_DAY,
        COMPOUNDED_INTEREST,
        (dataType)2.0,
        inArgs.currDate[bondNum],
        ACCURACY,
        100,
        inArgs, bondNum, cashFlows, numLegs);
    inArgs.discountCurve[bondNum].forward = results.bondForwardVal[bondNum];
    results.dirtyPrice[bondNum] = getDirtyPriceGpu(inArgs, bondNum, cashFlows, numLegs);
    results.accruedAmountCurrDate[bondNum] = getAccruedAmountGpu(inArgs, inArgs.currDate[bondNum], bondNum, cashFlows, numLegs);
    results.cleanPrice[bondNum] = results.dirtyPrice[bondNum] - results.accruedAmountCurrDate[bondNum];
  }
}

long getBondsResultsGpu(inArgsStruct inArgsHost, resultsStruct resultsFromGpu, int numBonds)
{
  bondsYieldTermStruct* discountCurveGpu;
  bondsYieldTermStruct* repoCurveGpu;
  bondsDateStruct* currDateGpu;
  bondsDateStruct* maturityDateGpu;
  dataType* bondCleanPriceGpu;
  bondStruct* bondGpu;
  dataType* dummyStrikeGpu;

  dataType* dirtyPriceGpu;
  dataType* accruedAmountCurrDateGpu;
  dataType* cleanPriceGpu;
  dataType* bondForwardValGpu;

  cudaMalloc((void**)&discountCurveGpu, numBonds*sizeof(bondsYieldTermStruct));
  cudaMalloc((void**)&repoCurveGpu, numBonds*sizeof(bondsYieldTermStruct));
  cudaMalloc((void**)&currDateGpu, numBonds*sizeof(bondsDateStruct));
  cudaMalloc((void**)&maturityDateGpu, numBonds*sizeof(bondsDateStruct));
  cudaMalloc((void**)&bondCleanPriceGpu, numBonds*sizeof(dataType));
  cudaMalloc((void**)&bondGpu, numBonds*sizeof(bondStruct));
  cudaMalloc((void**)&dummyStrikeGpu, numBonds*sizeof(dataType));

  cudaMalloc((void**)&dirtyPriceGpu, numBonds*sizeof(dataType));
  cudaMalloc((void**)&accruedAmountCurrDateGpu, numBonds*sizeof(dataType));
  cudaMalloc((void**)&cleanPriceGpu, numBonds*sizeof(dataType));
  cudaMalloc((void**)&bondForwardValGpu, numBonds*sizeof(dataType));

  cudaMemcpy(discountCurveGpu, inArgsHost.discountCurve, numBonds*sizeof(bondsYieldTermStruct), cudaMemcpyHostToDevice);
  cudaMemcpy(repoCurveGpu, inArgsHost.repoCurve, numBonds*sizeof(bondsYieldTermStruct), cudaMemcpyHostToDevice);
  cudaMemcpy(currDateGpu, inArgsHost.currDate, numBonds*sizeof(bondsDateStruct), cudaMemcpyHostToDevice);
  cudaMemcpy(maturityDateGpu, inArgsHost.maturityDate, numBonds*sizeof(bondsDateStruct), cudaMemcpyHostToDevice);
  cudaMemcpy(bondCleanPriceGpu, inArgsHost.bondCleanPrice, numBonds*sizeof(dataType), cudaMemcpyHostToDevice);
  cudaMemcpy(bondGpu, inArgsHost.bond, numBonds*sizeof(bondStruct), cudaMemcpyHostToDevice);
  cudaMemcpy(dummyStrikeGpu, inArgsHost.dummyStrike, numBonds*sizeof(dataType), cudaMemcpyHostToDevice);

  inArgsStruct inArgs;
  inArgs.discountCurve    = discountCurveGpu;
  inArgs.repoCurve        = repoCurveGpu;
  inArgs.currDate   = currDateGpu;
  inArgs.maturityDate     = maturityDateGpu;
  inArgs.bondCleanPrice   = bondCleanPriceGpu;
  inArgs.bond             = bondGpu;
  inArgs.dummyStrike      = dummyStrikeGpu;

  resultsStruct results;
  results.dirtyPrice                = dirtyPriceGpu;
  results.accruedAmountCurrDate  = accruedAmountCurrDateGpu;
  results.cleanPrice                = cleanPriceGpu;
  results.bondForwardVal         = bondForwardValGpu;

  dim3  grid((ceil(((float)numBonds)/((float)256.0f))), 1, 1);
  dim3  threads(256, 1, 1);

  struct timeval start;
  struct timeval end;
  gettimeofday(&start, NULL);

  bonds <<< dim3(grid), dim3(threads ) >>> (inArgs, results, numBonds);

  cudaDeviceSynchronize();
  gettimeofday(&end, NULL);
  long ktime = (end.tv_sec - start.tv_sec) * 1e6 + end.tv_usec - start.tv_usec;

  cudaMemcpy(resultsFromGpu.dirtyPrice, dirtyPriceGpu, numBonds*sizeof(dataType), cudaMemcpyDeviceToHost);
  cudaMemcpy(resultsFromGpu.accruedAmountCurrDate, accruedAmountCurrDateGpu, numBonds*sizeof(dataType), cudaMemcpyDeviceToHost);
  cudaMemcpy(resultsFromGpu.cleanPrice, cleanPriceGpu, numBonds*sizeof(dataType), cudaMemcpyDeviceToHost);
  cudaMemcpy(resultsFromGpu.bondForwardVal, bondForwardValGpu, numBonds*sizeof(dataType), cudaMemcpyDeviceToHost);

  cudaFree(discountCurveGpu);
  cudaFree(repoCurveGpu);
  cudaFree(currDateGpu);
  cudaFree(maturityDateGpu);
  cudaFree(bondCleanPriceGpu);
  cudaFree(bondGpu);
  cudaFree(dummyStrikeGpu);

  cudaFree(dirtyPriceGpu);
  cudaFree(accruedAmountCurrDateGpu);
  cudaFree(cleanPriceGpu);
  cudaFree(bondForwardValGpu);
  return ktime;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/6: bondsKernelsGpu.h
// RELATIVE PATH: bonds-cuda/bondsKernelsGpu.h
////////////////////////////////////////////////////////////////////////////////

//bondsKernelsGpu.cuh
//Scott Grauer-Gray
//Header for bonds kernels to run on the GPU

#ifndef BONDS_KERNELS_GPU
#define BONDS_KERNELS_GPU

#include <stdbool.h>
#include "bondsStructs.h"

__device__ int monthLengthKernelGpu(int month, bool leapYear);

__device__ int monthOffsetKernelGpu(int m, bool leapYear);

__device__ int yearOffsetKernelGpu(int y);

__device__ bool isLeapKernelGpu(int y);

__device__ bondsDateStruct intializeDateKernelGpu(int d, int m, int y);

__device__ dataType yearFractionGpu(bondsDateStruct d1, bondsDateStruct d2, int dayCounter);

__device__ int dayCountGpu(bondsDateStruct d1, bondsDateStruct d2, int dayCounter);

__device__ dataType couponNotionalGpu();

__device__ dataType bondNotionalGpu();

__device__ dataType fixedRateCouponNominalGpu();

__device__ bool eventHasOccurredGpu(bondsDateStruct currDate, bondsDateStruct eventDate);

__device__ bool cashFlowHasOccurredGpu(bondsDateStruct refDate, bondsDateStruct eventDate);

__device__ bondsDateStruct advanceDateGpu(bondsDateStruct date, int numMonthsAdvance);

__device__ int getNumCashFlowsGpu(inArgsStruct inArgs, int bondNum);

__device__ void setCashFlowsGpu(inArgsStruct inArgs, int bondNum);

__device__ dataType getDirtyPriceGpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);

__device__ dataType getAccruedAmountGpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs);

__device__ dataType discountingBondEngineCalculateSettlementValueGpu(inArgsStruct inArgs, int bondNum, 
    cashFlowsStruct cashFlows, int numLegs);

__device__ dataType bondAccruedAmountGpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, cashFlowsStruct cashFlows, int numLegs);

__device__ dataType bondFunctionsAccruedAmountGpu(inArgsStruct inArgs, bondsDateStruct date, int bondNum, 
    cashFlowsStruct cashFlows, int numLegs);

__device__ dataType cashFlowsAccruedAmountGpu(cashFlowsStruct cashFlows,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    int numLegs, inArgsStruct inArgs, int bondNum);

__device__ dataType fixedRateCouponAccruedAmountGpu(cashFlowsStruct cashFlows, int numLeg, bondsDateStruct d,
    inArgsStruct inArgs, int bondNum);

__device__ dataType cashFlowsNpvGpu(cashFlowsStruct cashFlows,
    bondsYieldTermStruct discountCurve,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs);

__device__ dataType bondsYieldTermStructureDiscountGpu(bondsYieldTermStruct ytStruct, bondsDateStruct t);

__device__ dataType flatForwardDiscountImplGpu(intRateStruct intRate, dataType t);

__device__ dataType interestRateDiscountFactorGpu(intRateStruct intRate, dataType t);

__device__ dataType interestRateCompoundFactorGpuTwoArgs(intRateStruct intRate, dataType t);

__device__ dataType fixedRateCouponAmountGpu(cashFlowsStruct cashFlows, int numLeg);

__device__ dataType interestRateCompoundFactorGpu(intRateStruct intRate, bondsDateStruct d1,
    bondsDateStruct d2, int dayCounter);

__device__ dataType fixedRateBondForwardSpotIncomeGpu(inArgsStruct inArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);

__device__ dataType getImpliedYieldGpu(inArgsStruct inArgs, dataType forwardValue, 
    dataType underlyingSpotValue, dataType spotIncomeIncDiscCurve, int bondNum);

__device__ dataType interestRateImpliedRateGpu(dataType compound,                                        
    int comp,
    dataType freq,
    dataType t);

__device__ dataType getMarketRepoRateGpu(bondsDateStruct d,
    int comp,
    dataType freq,
    bondsDateStruct referenceDate,
    inArgsStruct inArgs, int bondNum);

__device__ couponStruct cashFlowsNextCashFlowGpu(cashFlowsStruct cashFlows,
    bondsDateStruct settlementDate,
    int numLegs);

__device__ int cashFlowsNextCashFlowNumGpu(cashFlowsStruct cashFlows,
    bondsDateStruct settlementDate,
    int numLegs);

__device__ dataType getBondYieldGpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);


__device__ dataType getBondFunctionsYieldGpu(dataType cleanPrice,
    int dc,
    int comp,
    dataType freq,
    bondsDateStruct settlement,
    dataType accuracy,
    int maxEvaluations,
    inArgsStruct currInArgs, int bondNum, cashFlowsStruct cashFlows, int numLegs);

__device__ dataType solverSolveGpu(solverStruct solver,
    irrFinderStruct f,
    dataType accuracy,
    dataType guess,
    dataType step,
    cashFlowsStruct cashFlows,
    int numLegs);

__device__ dataType cashFlowsNpvYieldGpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs);

__device__ dataType fOpGpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs);

__device__ dataType fDerivativeGpu(irrFinderStruct f, dataType y, cashFlowsStruct cashFlows, int numLegs);

__device__ bool closeGpu(dataType x, dataType y);

__device__ bool closeGpuThreeArgs(dataType x, dataType y, int n);

__device__ dataType enforceBoundsGpu(dataType x);

__device__ dataType solveImplGpu(solverStruct solver, irrFinderStruct f,
    dataType xAccuracy, cashFlowsStruct cashFlows, int numLegs);

__device__ dataType modifiedDurationGpu(cashFlowsStruct cashFlows,
    intRateStruct y,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs);

__device__ dataType getCashFlowsYieldGpu(cashFlowsStruct cashFlows,
    dataType npv,
    int dayCounter,
    int compounding,
    dataType frequency,
    bool includeSettlementDateFlows,
    bondsDateStruct settlementDate,
    bondsDateStruct npvDate,
    int numLegs,
    dataType accuracy/* = 1.0e-10*/,
    int maxIterations/* = 100*/,
    dataType guess/* = 0.05f*/);

#endif //BONDS_KERNELS_GPU




////////////////////////////////////////////////////////////////////////////////
// FILE 6/6: bondsStructs.h
// RELATIVE PATH: bonds-cuda/bondsStructs.h
////////////////////////////////////////////////////////////////////////////////

//bondsStructs.cuh
//Scott Grauer-Gray
//Structs for running the bonds application

#ifndef BONDS_STRUCTS_CUH
#define BONDS_STRUCTS_CUH

typedef float dataType;

#include <stdlib.h>
#include <math.h>

#define SIMPLE_INTEREST 0
#define COMPOUNDED_INTEREST 1
#define CONTINUOUS_INTEREST 2
#define SIMPLE_THEN_COMPOUNDED_INTEREST 3

#define ANNUAL_FREQ 1
#define SEMIANNUAL_FREQ 2

#define USE_EXACT_DAY 0
#define USE_SERIAL_NUMS 1

#define QL_EPSILON_GPU 0.000000000000000001f 

#define COMPUTE_AMOUNT -1


#define MIN(a, b)  (((a) < (b)) ? (a) : (b))
#define MAX(a, b)  (((a) > (b)) ? (a) : (b))

#define ACCURACY 1.0e-8


typedef struct
{
  int month;
  int day;
  int year;
  int dateSerialNum;
} bondsDateStruct;


typedef struct
{
  bondsDateStruct startDate;
  bondsDateStruct maturityDate;
  float rate;
} bondStruct;



typedef struct
{
  dataType rate;
  dataType freq;
  int comp;
  int dayCounter;
} intRateStruct;


typedef struct
{
  dataType forward;
  dataType compounding;
  dataType frequency;
  intRateStruct intRate;
  bondsDateStruct refDate;
  bondsDateStruct calDate;
  int dayCounter;
} bondsYieldTermStruct;


typedef struct
{
  bondsDateStruct paymentDate;
  bondsDateStruct accrualStartDate;
  bondsDateStruct accrualEndDate;
  dataType amount;  
} couponStruct;


typedef struct
{
  couponStruct* legs;
  intRateStruct intRate;
  int nominal;
  int dayCounter;
} cashFlowsStruct;


typedef struct
{
  dataType* dirtyPrice;
  dataType* accruedAmountCurrDate;
  dataType* cleanPrice;
  dataType* bondForwardVal;
} resultsStruct;


typedef struct
{
  bondsYieldTermStruct* discountCurve;
  bondsYieldTermStruct* repoCurve;
  bondsDateStruct* currDate;
  bondsDateStruct* maturityDate;
  dataType* bondCleanPrice;
  bondStruct* bond;
  dataType* dummyStrike;
} inArgsStruct;


typedef struct
{
  dataType npv;
  int dayCounter;
  int comp;
  dataType freq;
  bool includecurrDateFlows;
  bondsDateStruct currDate;
  bondsDateStruct npvDate;

} irrFinderStruct;


typedef struct
{
  dataType root_;
  dataType xMin_;
  dataType xMax_;
  dataType fxMin_;
  dataType fxMax_;
  int maxEvaluations_;
  int evaluationNumber_;
  dataType lowerBound_;
  dataType upperBound_;
  bool lowerBoundEnforced_;
  bool upperBoundEnforced_;
} solverStruct;



#endif //BONDS_STRUCTS_CUH


