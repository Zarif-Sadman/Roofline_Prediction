================================================================================
PROGRAM: grep-cuda
SOURCE FILES: 9
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/9: cycleTimer.h
// RELATIVE PATH: grep-cuda/cycleTimer.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _SYRAH_CYCLE_TIMER_H_
#define _SYRAH_CYCLE_TIMER_H_

#if defined(__APPLE__)
  #if defined(__x86_64__)
    #include <sys/sysctl.h>
  #else
    #include <mach/mach.h>
    #include <mach/mach_time.h>
  #endif // __x86_64__ or not

  #include <stdio.h>  // fprintf
  #include <stdlib.h> // exit

#elif _WIN32
#  include <windows.h>
#  include <time.h>
#else
#  include <stdio.h>
#  include <stdlib.h>
#  include <string.h>
#  include <time.h>
#endif


  // This uses the cycle counter of the processor.  Different
  // processors in the system will have different values for this.  If
  // you process moves across processors, then the delta time you
  // measure will likely be incorrect.  This is mostly for fine
  // grained measurements where the process is likely to be on the
  // same processor.  For more global things you should use the
  // Time interface.

  // Also note that if you processors' speeds change (i.e. processors
  // scaling) or if you are in a heterogenous environment, you will
  // likely get spurious results.
  class CycleTimer {
  public:
    typedef unsigned long long SysClock;

    //////////
    // Return the current CPU time, in terms of clock ticks.
    // Time zero is at some arbitrary point in the past.
    static SysClock currentTicks() {
#if defined(__APPLE__) && !defined(__x86_64__)
      return mach_absolute_time();
#elif defined(_WIN32)
      LARGE_INTEGER qwTime;
      QueryPerformanceCounter(&qwTime);
      return qwTime.QuadPart;
#elif defined(__x86_64__)
      unsigned int a, d;
      asm volatile("rdtsc" : "=a" (a), "=d" (d));
      return static_cast<unsigned long long>(a) |
        (static_cast<unsigned long long>(d) << 32);
#elif defined(__ARM_NEON__) && 0 // mrc requires superuser.
      unsigned int val;
      asm volatile("mrc p15, 0, %0, c9, c13, 0" : "=r"(val));
      return val;
#else
      timespec spec;
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &spec);
      return CycleTimer::SysClock(static_cast<float>(spec.tv_sec) * 1e9 + static_cast<float>(spec.tv_nsec));
#endif
    }

    //////////
    // Return the current CPU time, in terms of seconds.
    // This is slower than currentTicks().  Time zero is at
    // some arbitrary point in the past.
    static double currentSeconds() {
      return currentTicks() * secondsPerTick();
    }

    //////////
    // Return the conversion from seconds to ticks.
    static double ticksPerSecond() {
      return 1.0/secondsPerTick();
    }

    static const char* tickUnits() {
#if defined(__APPLE__) && !defined(__x86_64__)
      return "ns";
#elif defined(__WIN32__) || defined(__x86_64__)
      return "cycles";
#else
      return "ns"; // clock_gettime
#endif
    }

    //////////
    // Return the conversion from ticks to seconds.
    static double secondsPerTick() {
      static bool initialized = false;
      static double secondsPerTick_val;
      if (initialized) return secondsPerTick_val;
#if defined(__APPLE__)
  #ifdef __x86_64__
      int args[] = {CTL_HW, HW_CPU_FREQ};
      unsigned int Hz;
      size_t len = sizeof(Hz);
      if (sysctl(args, 2, &Hz, &len, NULL, 0) != 0) {
         fprintf(stderr, "Failed to initialize secondsPerTick_val!\n");
         exit(-1);
      }
      secondsPerTick_val = 1.0 / (double) Hz;
  #else
      mach_timebase_info_data_t time_info;
      mach_timebase_info(&time_info);

      // Scales to nanoseconds without 1e-9f
      secondsPerTick_val = (1e-9*static_cast<double>(time_info.numer))/
        static_cast<double>(time_info.denom);
  #endif // x86_64 or not
#elif defined(_WIN32)
      LARGE_INTEGER qwTicksPerSec;
      QueryPerformanceFrequency(&qwTicksPerSec);
      secondsPerTick_val = 1.0/static_cast<double>(qwTicksPerSec.QuadPart);
#else
      FILE *fp = fopen("/proc/cpuinfo","r");
      char input[1024];
      if (!fp) {
         fprintf(stderr, "CycleTimer::resetScale failed: couldn't find /proc/cpuinfo.");
         exit(-1);
      }
      // In case we don't find it, e.g. on the N900
      secondsPerTick_val = 1e-9;
      while (!feof(fp) && fgets(input, 1024, fp)) {
        // NOTE(boulos): Because reading cpuinfo depends on dynamic
        // frequency scaling it's better to read the @ sign first
        float GHz, MHz;
        if (strstr(input, "model name")) {
          char* at_sign = strstr(input, "@");
          if (at_sign) {
            char* after_at = at_sign + 1;
            char* GHz_str = strstr(after_at, "GHz");
            char* MHz_str = strstr(after_at, "MHz");
            if (GHz_str) {
              *GHz_str = '\0';
              if (1 == sscanf(after_at, "%f", &GHz)) {
                //printf("GHz = %f\n", GHz);
                secondsPerTick_val = 1e-9f / GHz;
                break;
              }
            } else if (MHz_str) {
              *MHz_str = '\0';
              if (1 == sscanf(after_at, "%f", &MHz)) {
                //printf("MHz = %f\n", MHz);
                secondsPerTick_val = 1e-6f / GHz;
                break;
              }
            }
          }
        } else if (1 == sscanf(input, "cpu MHz : %f", &MHz)) {
          //printf("MHz = %f\n", MHz);
          secondsPerTick_val = 1e-6f / MHz;
          break;
        }
      }
      fclose(fp);
#endif

      initialized = true;
      return secondsPerTick_val;
    }

    //////////
    // Return the conversion from ticks to milliseconds.
    static double msPerTick() {
      return secondsPerTick() * 1000.0;
    }

  private:
    CycleTimer();
  };

#endif // #ifndef _SYRAH_CYCLE_TIMER_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 2/9: main.cu
// RELATIVE PATH: grep-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Regular expression implementation.
 * Supports only ( | ) * + ?.  No escapes.
 * Compiles to NFA and then simulates NFA
 * using Thompson's algorithm.
 *
 * See also http://swtch.com/~rsc/regexp/ and
 * Thompson, Ken.  Regular Expression Search Algorithm,
 * Communications of the ACM 11(6) (June 1968), pp. 419-422.
 * 
 * Copyright (c) 2007 Russ Cox.
 * 
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated
 * documentation files (the "Software"), to deal in the
 * Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute,
 * sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall
 * be included in all copies or substantial portions of the
 * Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
 * KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
 * PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS
 * OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include <cuda.h>
#include "pnfa.h"
#include "cycleTimer.h"
#include "pnfa.cu"


int checkCmdLine(int argc, char **argv, char **fileName, char **regexFile, int *time) {
  int visualize, simplified, postfix;
  SimpleReBuilder builder;
  State *start;

  parseCmdLine(argc, argv, &visualize, &postfix, time, &simplified, fileName, regexFile);

  // argv index at which regex is present
  int regexIndex = 1 + visualize + postfix + *time + simplified;
  if (fileName != NULL)
    regexIndex += 2;

  if (argc <= regexIndex) {
    usage (argv[0]);
    exit(EXIT_SUCCESS);
  }

  char * regexBuffer = (char*)malloc(strlen(argv[regexIndex])+1);
  strcpy(regexBuffer, argv[regexIndex]);
  simplifyRe(&regexBuffer, &builder);
  free(regexBuffer);

  char *post = re2post(builder.re);
  if(post == NULL){
    fprintf(stderr, "bad regexp %s\n", argv[regexIndex]);
    return 1;
  }

  if (simplified == 1) {
    char * clean_simplified = stringifyRegex(builder.re);
    printf("\nSimplified Regex: %s\n", clean_simplified);
    free(clean_simplified);
    exit(0);
  }

  /* destruct the simpleRe */
  _simpleReBuilder(&builder);

  if (postfix == 1) {
    char * clean_post = stringifyRegex(post);
    printf("\nPostfix buffer: %s\n", clean_post);
    free(clean_post);
    exit(0);
  }

  if (visualize == 1) { 
    start = post2nfa(post);
    visualize_nfa(start);
    exit(0);
  }

  return regexIndex;

}


int main(int argc, char **argv)
{
  int timerOn;
  char *fileName = NULL, *regexFile = NULL, **lines = NULL;
  int num_lines;

  SimpleReBuilder builder;
  double startTime, endReadFile, 
         endSetup, endKernel, endTime;

  int regexIndex = checkCmdLine(argc, argv, &fileName, &regexFile, &timerOn);

  // parallel matching
  if (fileName == NULL) {
    printf("Enter a file \n");
    exit(EXIT_SUCCESS);
  }

  //===============================================================================
  // match just a single regex  on a device
  //===============================================================================
  startTime = CycleTimer::currentSeconds();  
  readFile(fileName, &lines, &num_lines);    
  endReadFile = CycleTimer::currentSeconds();

  char * regexBuffer = (char*)malloc(strlen(argv[regexIndex])+1);
  strcpy(regexBuffer, argv[regexIndex]);
  simplifyRe(&regexBuffer, &builder);
  free(regexBuffer);

  int postsize = (strlen(builder.re) + 1) * sizeof (char);

  char *device_regex;
  cudaMalloc((void **) &device_regex, postsize); 
  cudaMemcpy(device_regex, builder.re, postsize, cudaMemcpyHostToDevice);  

  char * device_line;
  u32 * device_line_table;
  u32 * table = (u32 *) malloc(sizeof(u32) * strlen(*lines));
  table[0] = 0;
  num_lines = 0;

  int len = strlen(lines[0]);
  for (int i = 0; i < len; i++) {
    if ((lines[0])[i] == '\n') {
      table[++num_lines] = i+1;
      lines[0][i] = 0;    

    }
  }

  if((lines[0])[len-1] == '\n')/*if at the end file not '\n', then we not forgot last offset */
    --num_lines;

  cudaMalloc((void**)&device_line_table, sizeof (u32) * (len));    
  cudaMalloc((void**)&device_line, sizeof (char) * (len + 1));    

  cudaMemcpy(device_line_table, table, sizeof(u32) * (len), cudaMemcpyHostToDevice);
  cudaMemcpy(device_line, *lines, sizeof(char) * (len + 1), cudaMemcpyHostToDevice);

  u32 host_regex_table[1]; /*offsets to regexes on host*/
  u32 *device_regex_table; /*this array will contain host_regex_table*/
  host_regex_table[0]=0;   /*in case of one regex offset must be 0*/
  cudaMalloc((void**)&device_regex_table, sizeof (u32) );
  cudaMemcpy(device_regex_table, host_regex_table, sizeof(u32), cudaMemcpyHostToDevice);

  unsigned char *device_result;
  cudaMalloc(&device_result, num_lines * sizeof(unsigned char) );

  State pmatchstate = { Match };  /* matching state */
  State *device_match_state;
  cudaMalloc((void**)&device_match_state, sizeof(State) );
  cudaMemcpy(device_match_state, &pmatchstate, sizeof(State), cudaMemcpyHostToDevice);

  endSetup = CycleTimer::currentSeconds();

  // measure kernel execution time
  parallelMatch<<<512, 160>>>(device_line, device_line_table, 
      num_lines, device_regex, device_regex_table, device_result, device_match_state);

  cudaDeviceSynchronize();

  endKernel = CycleTimer::currentSeconds();

  unsigned char *host_result = (unsigned char *) malloc (num_lines * sizeof(unsigned char));
  cudaMemcpy(host_result, device_result, num_lines * sizeof(unsigned char), cudaMemcpyDeviceToHost);

  // print the "grep" results for verification
  if (!timerOn) {  
    for (int i = 0; i < num_lines; i++) {
      if(host_result[i] == 1) 
        PRINT(timerOn, "%s\n", lines[0] + table[i]);
    }
  }

  cudaFree(device_result);
  cudaFree(device_match_state);
  cudaFree(device_line);
  cudaFree(device_line_table);
  cudaFree(device_regex);
  cudaFree(device_regex_table);

  free(table);
  free(host_result);
  free(*lines);
  free(lines);

  endTime = CycleTimer::currentSeconds();

  if (timerOn) {
    printf("\nReadFile time %.4f \n", (endReadFile - startTime));
    printf("\nDevice setup time %.4f \n", (endSetup - endReadFile));
    printf("\nKernel execution Time %.4f \n", (endKernel - endSetup));
    printf("\nTotal time %.4f \n\n", (endTime - startTime));
  }

  return EXIT_SUCCESS;
}





////////////////////////////////////////////////////////////////////////////////
// FILE 3/9: nfautil.cu
// RELATIVE PATH: grep-cuda/nfautil.cu
////////////////////////////////////////////////////////////////////////////////

#include "nfautil.h"
#include <cuda.h>

/*
 * Visualize the NFA in stdout
 */
int visited[5000];
int count[5000];
int visited_index = 0;

int nstate;
State matchstate = { Match };  /* matching state */

List l1, l2;
static int listid;

void addstate(List*, State*);
void step(List*, int, List*);

/* Compute initial state list */
  List*
startlist(State *start, List *l)
{
  l->n = 0;
  listid++;
  addstate(l, start);
  return l;
}

/* Check whether state list contains a match. */
  int
ismatch(List *l)
{
  int i;

  for(i=0; i<l->n; i++)
    if(l->s[i]->c == Match)
      return 1;
  return 0;
}

/* Add s to l, following unlabeled arrows. */
  void
addstate(List *l, State *s)
{
  // lastlist check is present to ensure that if
  // multiple states point to this state, then only
  // one instance of the state is added to the list
  if(s == NULL || s->lastlist == listid)
    return;
  s->lastlist = listid;
  if(s->c == Split){
    /* follow unlabeled arrows */
    addstate(l, s->out);
    addstate(l, s->out1);
    return;
  }
  l->s[l->n++] = s;
}

/*
 * Step the NFA from the states in clist
 * past the character c,
 * to create next NFA state set nlist.
 */
  void
step(List *clist, int c, List *nlist)
{
  int i;
  State *s;

  listid++;
  nlist->n = 0;
  for(i=0; i<clist->n; i++){
    s = clist->s[i];
    if(s->c == c || s->c == Any)
      addstate(nlist, s->out);
  }
}

/* Run NFA to determine whether it matches s. */
  int
match(State *start, char *s)
{
  int c;
  List *clist, *nlist, *t;

  clist = startlist(start, &l1);
  nlist = &l2;
  for(; *s; s++){
    c = *s & 0xFF;
    step(clist, c, nlist);
    t = clist; clist = nlist; nlist = t;  // swap clist, nlist 

    // check for a match in the middle of the string
    if (ismatch(clist))
      return 1;

  }
  return ismatch(clist);
}

/* Check for a string match at all possible start positions */
int 
anyMatch(State *start, char *s) { 
  int isMatch = match(start, s);
  int index = 0;
  int len = strlen(s);
  while (!isMatch && index <= len) {
    isMatch = match(start, s + index);
    index ++;
  }
  return isMatch;
}


/* Allocate and initialize State */
  State*
state(int c, State *out, State *out1)
{
  State *s;

  s = (State *) malloc(sizeof *s);
  s->id = ++nstate;
  s->lastlist = 0;
  s->c = c;
  s->out = out;
  s->out1 = out1;

  // device pointer of itself
  // serves no real purpose other than to help transfer the NFA over
  s->dev = NULL;

  s->free = STATE_INIT;
  return s;
}


/* Initialize Frag struct. */
  Frag
frag(State *start, Ptrlist *out)
{
  Frag n = { start, out };
  return n;
}


/* Create singleton list containing just outp. */
  Ptrlist*
list1(State **outp)
{
  Ptrlist *l;

  l = (Ptrlist*)outp;
  l->next = NULL;
  return l;
}

/* Patch the list of states at out to point to start. */
  void
patch(Ptrlist *l, State *s)
{
  Ptrlist *next;

  for(; l; l=next){
    next = l->next;
    l->s = s;
  }
}

/* Join the two lists l1 and l2, returning the combination. */
  Ptrlist*
append(Ptrlist *l1, Ptrlist *l2)
{
  Ptrlist *oldl1;

  oldl1 = l1;
  while(l1->next)
    l1 = l1->next;
  l1->next = l2;
  return oldl1;
}

/*
 * Convert postfix regular expression to NFA.
 * Return start state.
 */
  State*
post2nfa(char *postfix)
{
  char *p;
  Frag stack[1000], *stackp, e1, e2, e;
  State *s;

  // fprintf(stderr, "postfix: %s\n", postfix);

  if(postfix == NULL)
    return NULL;

#define push(s) *stackp++ = s
#define pop() *--stackp

  stackp = stack;
  for(p=postfix; *p; p++){
    switch(*p){
      case ANY: /* any (.) */
        s = state(Any, NULL, NULL);
        push(frag(s, list1(&s->out)));
        break;
      default:
        s = state(*p, NULL, NULL);
        push(frag(s, list1(&s->out)));
        break;
      case CONCATENATE:  /* catenate */
        e2 = pop();
        e1 = pop();
        patch(e1.out, e2.start);
        push(frag(e1.start, e2.out));
        break;
      case ALTERNATE:  /* alternate (|)*/
        e2 = pop();
        e1 = pop();
        s = state(Split, e1.start, e2.start);
        push(frag(s, append(e1.out, e2.out)));
        break;
      case QUESTION:  /* zero or one (?)*/
        e = pop();
        s = state(Split, e.start, NULL);
        push(frag(s, append(e.out, list1(&s->out1))));
        break;
      case STAR:  /* zero or more (*)*/
        e = pop();
        s = state(Split, e.start, NULL);
        patch(e.out, s);
        push(frag(s, list1(&s->out1)));
        break;
      case PLUS:  /* one or more (+)*/
        e = pop();
        s = state(Split, e.start, NULL);
        patch(e.out, s);
        push(frag(e.start, list1(&s->out1)));
        break;
    }
  }

  e = pop();
  if(stackp != stack)
    return NULL;

  patch(e.out, &matchstate);

  return e.start;
#undef pop
#undef push
}



/*
 * Convert infix regexp re to postfix notation.
 * Insert ESC (or 0x1b) as explicit concatenation operator.
 * Cheesy parser, return static buffer.
 */
  char*
re2post(char *re)
{
  int nalt, natom;
  static char buf[8000];
  char *dst;
  struct {
    int nalt;
    int natom;
  } paren[100], *p;

  p = paren;
  dst = buf;
  nalt = 0;
  natom = 0;
  if(strlen(re) >= sizeof buf/2)
    return NULL;
  for(; *re; re++){
    switch(*re){
      case PAREN_OPEN: // (
        if(natom > 1){
          --natom;
          *dst++ = CONCATENATE;
        }
        if(p >= paren+100)
          return NULL;
        p->nalt = nalt;
        p->natom = natom;
        p++;
        nalt = 0;
        natom = 0;
        break;
      case ALTERNATE: // |
        if(natom == 0)
          return NULL;
        while(--natom > 0)
          *dst++ = CONCATENATE;
        nalt++;
        break;
      case PAREN_CLOSE: // )
        if(p == paren)
          return NULL;
        if(natom == 0)
          return NULL;
        while(--natom > 0)
          *dst++ = CONCATENATE;
        for(; nalt > 0; nalt--)
          *dst++ = ALTERNATE;
        --p;
        nalt = p->nalt;
        natom = p->natom;
        natom++;
        break;
      case STAR: // *
      case PLUS: // +
      case QUESTION: // ?
        if(natom == 0)
          return NULL;
        *dst++ = *re;
        break;
      default:
        if(natom > 1){
          --natom;
          *dst++ = CONCATENATE;
        }
        *dst++ = *re;
        natom++;
        break;
    }
  }
  if(p != paren)
    return NULL;
  while(--natom > 0)
    *dst++ = CONCATENATE;
  for(; nalt > 0; nalt--)
    *dst++ = ALTERNATE;
  *dst = 0;

  return buf;
}

void readFile (char *fileName, char ***lines, int *lineIndex) {

  FILE *fp = fopen(fileName, "r");
  char *source = NULL;
  if (fp != NULL) {
    /* Go to the end of the file. */
    if (fseek(fp, 0L, SEEK_END) == 0) {
      /* Get the size of the file. */
      long bufsize = ftell(fp);
      if (bufsize == -1) { /* Error */ }

      /* Allocate our buffer to that size. */
      source = (char *) malloc(sizeof(char) * (bufsize + 1));

      /* Go back to the start of the file. */
      if (fseek(fp, 0L, SEEK_SET) == 0) { /* Error */ }

      /* Read the entire file into memory. */
      size_t newLen = fread(source, sizeof(char), bufsize, fp);
      if (newLen == 0) {
        fputs("Error reading file", stderr);
      } else {
        source[newLen] = '\0'; /* Just to be safe. */
      }
    }
    fclose(fp);
  }

  *lines = (char **)  malloc (sizeof(char *) * 1); 
  **lines = source;
  *lineIndex = 1;
}

void usage(const char* progname) {
  printf("Usage: %s [options] [pattern] \n", progname);
  printf("Program Options:\n");
  printf("  -v  Visualize the NFA then exit\n");
  printf("  -p  View postfix expression then exit\n"); 
  printf("  -s  View simplified expression then exit\n");
  printf("  -t  Print timing data\n");
  printf("  -f <FILE> --file Input file to be matched\n");  
  printf("  -r <FILE> --regex Input file with regexs\n");  
  printf("  -? This message\n");
  printf("[pattern] required only if -r or --regex is not used\n");
}


void parseCmdLine(int argc, char **argv, int *visualize, int *postfix, int *time, int *simplified, char **fileName, char **regexFile) {
  if (argc < 3) {
    usage(argv[0]);
    exit(EXIT_SUCCESS);
  }

  int opt;
  static struct option long_options[] = {
    {"help",     no_argument, 0,  '?'},
    {"postfix",     no_argument, 0,  'p'}, 
    {"simplified",     no_argument, 0,  's'}, 
    {"visualize",    no_argument, 0,  'v'},
    {"file",     required_argument, 0,  'f'},
    {"regex",     required_argument, 0,  'r'},
    {"time",     no_argument, 0,  't'},
    {0 ,0, 0, 0}
  };

  *visualize = 0;
  *postfix = 0;
  *time = 0;
  *simplified = 0;
  while ((opt = getopt_long_only(argc, argv, "tvpsf:r:?", long_options, NULL)) != EOF) {

    switch (opt) {
      case 'v':
        *visualize = 1;
        break;

      case 'p':
        *postfix = 1;  
        break;

      case 'f':
        *fileName = optarg; 
        break;

      case 'r':
        *regexFile = optarg; 
        break;

      case 't':
        *time = 1;
        break;

      case 's':
        *simplified = 1;
        break;

      default: 
        usage(argv[0]);
        exit(EXIT_SUCCESS);
    } 
  }  

}


int hasSeen(State * start, int * index) {
  int i;
  for (i = 0; i < 5000; i++) {
    if (visited[i] == start->id) {
      *index = i;
      return 0;
    }
  }
  return 1;
}


void visualize_nfa_help(State * start) {
  int index;
  if (start == NULL) {
    return;
  }

  if (hasSeen(start, &index) == 0) {
    if (count[index] > 0) {
      return;
    }
  }

  count[start->id]++;
  visited[start->id] = start->id;

  char data[10];
  if (start->c == Match) {
    strcpy(data, "Match");
  }
  else if (start->c == Split) {
    strcpy(data, "Split");
  }
  else if (start->c == Any) {
    strcpy(data, "Any");
  }
  else {
    sprintf(data, "Char %c", start->c);
  }

  int outId, outId1;
  outId = (start->out == NULL) ? -1 : start->out->id;
  outId1 = (start->out1 == NULL) ? -1 : start->out1->id;

  printf("{ \"id\": \"%d\", \"data\":\"%s\", \"out\":\"%d\", \"out1\":\"%d\" \n},", start->id, data, outId, outId1);

  visualize_nfa_help(start->out);
  visualize_nfa_help(start->out1);
}

void visualize_nfa(State * start) {
  memset(visited, 0, 5000*(sizeof(int)));
  memset(count, 0, 5000*(sizeof(int)));
  printf("[");
  visualize_nfa_help(start);
  printf("]\n");
}

double gettime()
{
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 4/9: nfautil.h
// RELATIVE PATH: grep-cuda/nfautil.h
////////////////////////////////////////////////////////////////////////////////

#ifndef NFAUTIL_H
#define NFAUTIL_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <getopt.h>
#include <sys/time.h>

#define LINE_SIZE 200

#define ANY 0x15
#define CONCATENATE 0x1b
#define ALTERNATE 0x04
#define QUESTION 0x02
#define STAR 0x03
#define PLUS 0x01
#define PAREN_OPEN 0x05
#define PAREN_CLOSE 0x06

typedef struct State State;
struct State
{
  int c;
  int id;
  State *out;
  State *out1;

  State *dev;

  int lastlist;
  unsigned char free;
};


/*
 * Since the out pointers in the list are always 
 * uninitialized, we use the pointers themselves
 * as storage for the Ptrlists.
 */
typedef union Ptrlist Ptrlist;
union Ptrlist
{
  Ptrlist *next;
  State *s;
};


/*
 * A partially built NFA without the matching state filled in.
 * Frag.start points at the start state.
 * Frag.out is a list of places that need to be set to the
 * next state for this fragment.
 */
typedef struct Frag Frag;
struct Frag
{
  State *start;
  Ptrlist *out;
};

typedef struct List List;
struct List
{
  // only handle fixed number of states
  State *s[100];
  int n;
};

/*
 * Represents an NFA state plus zero or one or two arrows exiting.
 * if c == Match, no arrows out; matching state.
 * If c == Split, unlabeled arrows to out and out1 (if != NULL).
 * If c == Any, unlabeled arrows to out (if != NULL).
 * If c < 256, labeled arrow with character c to out.
 */
enum
{
  Match = 256,
  Split = 257,
  Any   = 258
};


void readFile(char *fileName, char ***lines, int *lineIndex);
char* re2post(char *re);
void usage(const char* progname);
void parseCmdLine(int argc, char **argv, int *visualize, int *postfix, int *time, int *simplified, char **fileName, char **regexFile); 
void visualize_nfa_help(State * start);
void visualize_nfa(State * start);
double gettime();


#define STATE_FREED 
#define STATE_INIT 0

#define DEBUG
#ifdef DEBUG
#define LOG(...) printf(__VA_ARGS__)
#endif

#ifndef DEBUG
#define LOG(...) //comment
#endif


typedef unsigned int u32;


State* state(int c, State *out, State *out1);
Frag frag(State *start, Ptrlist *out);
Ptrlist* list1(State **outp);
void patch(Ptrlist *l, State *s);
Ptrlist* append(Ptrlist *l1, Ptrlist *l2);
State* post2nfa(char *postfix);


List* startlist(State *start, List *l);
int ismatch(List *l);
void addstate(List *l, State *s);
void step(List *clist, int c, List *nlist);
int match(State *start, char *s);
int  anyMatch(State *start, char *s);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/9: pnfa.cu
// RELATIVE PATH: grep-cuda/pnfa.cu
////////////////////////////////////////////////////////////////////////////////

#include "putil.cu" 

__device__ inline void paddstate(List*, State*, List*);
__device__ inline void pstep(List*, int, List *);



__device__ inline int pstrlen(char *str) {
  int len = 0; 
  while(*str != 0) {
    len ++;
    str += 1;
  }
  return len;
}

/*
 * Convert infix regexp re to postfix notation.
 * Insert ESC (or 0x1b) as explicit concatenation operator.
 * Cheesy parser, return static buffer.
 */
__device__ inline char * pre2post(char *re, char *dst)
{
  int nalt, natom;
  struct {
    int nalt;
    int natom;
  } paren[100], *p;

  p = paren;
  nalt = 0;
  natom = 0;

  int len = pstrlen(re);
  if(len >= BUFFER_SIZE/2)
    return NULL;
  for(; *re; re++){
    switch(*re){
      case PAREN_OPEN: // (
        if(natom > 1){
          --natom;
          *dst++ = CONCATENATE;
        }
        if(p >= paren+100)
          return NULL;
        p->nalt = nalt;
        p->natom = natom;
        p++;
        nalt = 0;
        natom = 0;
        break;
      case ALTERNATE: // |
        if(natom == 0)
          return NULL;
        while(--natom > 0)
          *dst++ = CONCATENATE;
        nalt++;
        break;
      case PAREN_CLOSE: // )
        if(p == paren)
          return NULL;
        if(natom == 0)
          return NULL;
        while(--natom > 0)
          *dst++ = CONCATENATE;
        for(; nalt > 0; nalt--)
          *dst++ = ALTERNATE;
        --p;
        nalt = p->nalt;
        natom = p->natom;
        natom++;
        break;
      case STAR: // *
      case PLUS: // +
      case QUESTION: // ?
        if(natom == 0)
          return NULL;
        *dst++ = *re;
        break;
      default:
        if(natom > 1){
          --natom;
          *dst++ = CONCATENATE;
        }  
        *dst++ = *re;
        natom++;
        break;
    }
  }
  if(p != paren)
    return NULL;
  while(--natom > 0)
    *dst++ = CONCATENATE;
  for(; nalt > 0; nalt--)
    *dst++ = ALTERNATE;
  *dst = 0;

  return dst;
}



/* Compute initial state list */
  __device__ inline List*
pstartlist(State *start, List *l)
{
  l->n = 0;

  List addStartState;
  paddstate(l, start, &addStartState);
  return l;
}

/* Check whether state list contains a match. */
  __device__ inline int
ispmatch(List *l)
{
  int i;

  for(i=0; i<l->n; i++) {
    if(l->s[i]->c == Match)
      return 1;
  }
  return 0;
}

/* Add s to l, following unlabeled arrows. */
  __device__ inline void
paddstate(List *l, State *s, List *addStateList)
{  
  addStateList->n = 0;
  PUSH(addStateList, s);
  /* follow unlabeled arrows */
  while(!IS_EMPTY(addStateList)) {  

    s = POP(addStateList);

    // lastlist check is present to ensure that if
    // multiple states point to this state, then only
    //one instance of the state is added to the list
    if(s == NULL);
    else if (s->c == Split) {
      PUSH(addStateList, s->out);
      PUSH(addStateList, s->out1);  
    }
    else {
      l->s[l->n++] = s;
    }
  }
}

/*
 * pstep the NFA from the states in clist
 * past the character c,
 * to create next NFA state set nlist.
 */
  __device__ inline void
pstep(List *clist, int c, List *nlist)
{
  int i;
  State *s;
  nlist->n = 0;
  for(i=0; i<clist->n; i++){
    s = clist->s[i];

    if(s->c == c || s->c == Any){
      List addStartState;
      paddstate(nlist, s->out, &addStartState);
    }
  }
}

/* Run NFA to determine whether it matches s. */
  __device__ inline int
pmatch(State *start, char *s, List *dl1, List *dl2)
{
  int c;
  List *clist, *nlist, *t;

  clist = pstartlist(start, dl1);
  nlist = dl2;
  for(; *s; s++){
    c = *s & 0xFF;
    pstep(clist, c, nlist);
    t = clist; clist = nlist; nlist = t;  // swap clist, nlist 
  }
  return ispmatch(clist);
}

/* Check for a string match at all possible start positions */
__device__ inline int panypmatch(State *start, char *s, List *dl1, List *dl2) { 
  int c;
  List *clist, *nlist, *t;

  clist = pstartlist(start, dl1);
  nlist = dl2;
  for(; *s; s++){
    c = *s & 0xFF;
    pstep(clist, c, nlist);
    t = clist; clist = nlist; nlist = t;  // swap clist, nlist 
  }
  return ispmatch(clist);
}



__global__ void parallelMatch(
  char *bigLine,
  const u32 *tableOfLineStarts, 
  int numLines,
  char *regexLines,
  const u32 *regexTable, 
  unsigned char *devResult,
  State *pmatchstate) 
{

  __shared__ char buf[BUFFER_SIZE];
  __shared__  int pnstate;
  __shared__ State s[100];
  __shared__ State *st;

  if (threadIdx.x == 0) {
    pre2post(regexLines + regexTable[0], buf);

    pnstate = 0;
    st = ppost2nfa(buf, s, &pnstate, pmatchstate);
  }

  __syncthreads();

  List d1;
  List d2;  

  int i;
  for (i = blockIdx.x * blockDim.x + threadIdx.x; i < numLines; i += gridDim.x * blockDim.x) { 

    char * lineSegment = bigLine + tableOfLineStarts[i];
    if (panypmatch(st, lineSegment, &d1, &d2)) 
      devResult[i] = 1;
    else
      devResult[i] = 0;

  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/9: pnfa.h
// RELATIVE PATH: grep-cuda/pnfa.h
////////////////////////////////////////////////////////////////////////////////

#ifndef PNFA_H
#define PNFA_H

#include "nfautil.h"
#include "regex.h"

#define PRINT(time,...) if(!time) printf(__VA_ARGS__)
#define IS_EMPTY(l) (l->n == 0)
#define PUSH(l, state) l->s[l->n++] = state
#define POP(l) l->s[--(l->n)]; 

// host function which calls parallelNFAKernel
void parallelNFA(char *postfix);
// host function which calls parallelMatchingKernel
void pMatch(char * bigLine, u32 * tableOfLineStarts, int numLines, int numRegexs, int time, char *regexLines, u32 *regexTable, char **lines, u32 *hostLineStarts);
 
#define BUFFER_SIZE 8000

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/9: putil.cu
// RELATIVE PATH: grep-cuda/putil.cu
////////////////////////////////////////////////////////////////////////////////

#include "pnfa.h"

__device__ inline State* pstate(int , State *, State *, State *, int *);
__device__ inline Frag pfrag(State *, Ptrlist *);
__device__ inline Ptrlist* plist1(State **);
__device__ inline void ppatch(Ptrlist *, State *);
__device__ inline Ptrlist* pappend(Ptrlist *, Ptrlist *);
__device__ inline State* ppost2nfa(char *, State *, int *, State *);


/* Allocate and initialize State */
__device__ inline State* pstate(int c, State *out, State *out1, 
    State *lstate, int *pnstate)
{
  State *s = lstate + *pnstate; // assign a state

  s->id = *pnstate;
  (*pnstate)++;
  s->lastlist = 0;
  s->c = c;
  s->out = out;
  s->out1 = out1;

  // device pointer of itself
  // serves no real purpose other than to help transfer the NFA over
  s->dev = NULL;

  s->free = 0;
  return s;
}


/* Initialize frag struct. */
  __device__ inline Frag
pfrag(State *start, Ptrlist *out)
{
  Frag n = { start, out };
  return n;
}

/* Create singleton list containing just outp. */
  __device__ inline Ptrlist*
plist1(State **outp)
{
  Ptrlist *l;

  l = (Ptrlist*)outp;
  l->next = NULL;
  return l;
}

/* Patch the list of states at out to point to start. */
  __device__ inline void
ppatch(Ptrlist *l, State *s)
{
  Ptrlist *next;

  for(; l; l=next){
    next = l->next;
    l->s = s;
  }
}

/* Join the two lists l1 and l2, returning the combination. */
  __device__ inline Ptrlist*
pappend(Ptrlist *l1, Ptrlist *l2)
{
  Ptrlist *oldl1;

  oldl1 = l1;
  while(l1->next)
    l1 = l1->next;
  l1->next = l2;
  return oldl1;
}


/*
 * Convert postfix regular expression to NFA.
 * Return start state.
 */

  __device__ inline State*
ppost2nfa(char *postfix, State *lstate, int *pnstate, State *pmatchstate)
{
  char *p;
  Frag stack[1000], *stackp, e1, e2, e;
  State *s;

  // fprintf(stderr, "postfix: %s\n", postfix);

  if(postfix == NULL)
    return NULL;

#define push(s) *stackp++ = s
#define pop() *--stackp

  stackp = stack;
  for(p=postfix; *p; p++){
    switch(*p){
      case ANY: /* any (.) */
        s = pstate(Any, NULL, NULL, lstate, pnstate);
        push(pfrag(s, plist1(&s->out)));
        break;
      default:
        s = pstate(*p, NULL, NULL, lstate, pnstate);
        push(pfrag(s, plist1(&s->out)));
        break;
      case CONCATENATE:  /* catenate */
        e2 = pop();
        e1 = pop();
        ppatch(e1.out, e2.start);
        push(pfrag(e1.start, e2.out));
        break;
      case ALTERNATE:  /* alternate (|)*/
        e2 = pop();
        e1 = pop();
        s = pstate(Split, e1.start, e2.start, lstate, pnstate);
        push(pfrag(s, pappend(e1.out, e2.out)));
        break;
      case QUESTION:  /* zero or one (?)*/
        e = pop();
        s = pstate(Split, e.start, NULL, lstate, pnstate);
        push(pfrag(s, pappend(e.out, plist1(&s->out1))));
        break;
      case STAR:  /* zero or more (*)*/
        e = pop();
        s = pstate(Split, e.start, NULL, lstate, pnstate);
        ppatch(e.out, s);
        push(pfrag(s, plist1(&s->out1)));
        break;
      case PLUS:  /* one or more (+)*/
        e = pop();
        s = pstate(Split, e.start, NULL, lstate, pnstate);
        ppatch(e.out, s);
        push(pfrag(e.start, plist1(&s->out1)));
        break;
    }
  }

  e = pop();
  if(stackp != stack)
    return NULL;

  //ppatch(e.out, &pmatchstate);
  ppatch(e.out, pmatchstate);

  return e.start;
#undef pop
#undef push
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/9: regex.cu
// RELATIVE PATH: grep-cuda/regex.cu
////////////////////////////////////////////////////////////////////////////////

#include "nfautil.h"
#include "regex.h"

#define DEREF(arr,i) ((*(arr))[(i)])

/* constructor for SimpleReBuilder */
void simpleReBuilder(SimpleReBuilder ** builder, int len) {
  (*builder)->re = (char *)malloc(len+3);
  (*builder)->size = len+3;
}

void _simpleReBuilder(SimpleReBuilder * builder) {
  free(builder->re);
  /* the rest is on the stack */
}

void regex_error(int i) {
  fprintf(stderr, "Improper regex at character %d", i);
  exit(1);
}

char * stringify(char * nonull, int j) {
  char * proper = (char*)malloc(j+2);   
  memcpy(proper, nonull, j);
  proper[j+1] = '\0';
  return proper;
}

void insertIntoComplexRe(char ** complexRe, int where, int * len, const char * toInsert) {
  char * buf;
  int insertLen = strlen(toInsert);
  int i = where;

  /* enough space for complexRe+the new range */
  *len = *len+(insertLen+1);
  *complexRe = (char*)realloc(*complexRe, *len);

  /* buffer the rest */
  buf = (char*)malloc(*len);
  int k;
  for (k = i+2; k < *len-(insertLen+1); k++) {
    buf[k-(i+2)] = DEREF(complexRe,k);
  }

  /* insert the string */

  for (k = 0; k < insertLen; k++) {
    DEREF(complexRe, i++) = toInsert[k];
  }

  /* put the buffer back in */

  for (k = i; k < *len; k++) {
    DEREF(complexRe,k) = buf[k-i];
  }

  free(buf);
}

void handle_escape(SimpleReBuilder * builder, char ** complexRe, int * len, int * bi, int * ci) {

  int i = *ci;
  int j = *bi;

  if (i+1 > *len)
    regex_error(i);

  i++; //go to escaped character and ignore '/'
  switch(DEREF(complexRe,i)) {

    case 't':
      insertIntoComplexRe(complexRe, --i, len, "\t");
      break;

    case 'n':
      insertIntoComplexRe(complexRe, --i, len, "\n");
      break;

    case 'd':
      insertIntoComplexRe(complexRe, --i, len, "[0-9]");
      break;

    case 'w':
      insertIntoComplexRe(complexRe, --i, len, "([a-z]|[A-Z]|_)");
      break;

    case 's':
      insertIntoComplexRe(complexRe, --i, len, "( |\t|\n)");
      break;

      /* ... see www.cs.tut.fi/~jkorpela/perl/regexp.html */

      // default is just ignoring the backslash and taking the 
      // LITERAL character after no matter what
    default:
      builder->re[j++] = DEREF(complexRe, i++);
      break;
  }

  *ci = i-1; //-1 because we incremented at the end
  *bi = j-1; //-1 because we incremented at the end
}

void putRange(SimpleReBuilder * builder, char start, char end, int * bi) {

  int i = *bi;
  int amount = ((end - start + 1)*2)+1;
  builder->size += amount;
  builder->re = (char *)realloc(builder->re, builder->size);

  builder->re[i++] = PAREN_OPEN;
  builder->re[i++] = start;
  char k;
  for (k = start+1; k <= end; k++) {
    builder->re[i++] = ALTERNATE;
    builder->re[i++] = k;
  }
  builder->re[i] = PAREN_CLOSE;

  *bi = i;
}

void handle_range(SimpleReBuilder * builder, char * complexRe, int len, int * bi, int * ci) {

  int i = *ci;
  if (complexRe[i+4] != ']' || complexRe[i+2] != '-' || complexRe[i+1] > complexRe[i+3] || complexRe[i+1] <= 0x20) {
    fprintf(stderr, "Invalid range at character %d\n", i);
    exit(1);
  }

  putRange(builder, complexRe[i+1], complexRe[i+3], bi);
  *ci = i+4;
}

SimpleReBuilder * simplifyRe(char ** complexRe, SimpleReBuilder * builder) {

  int len = strlen(*complexRe);
  simpleReBuilder(&builder, len);

  int i,j;
  for (i = 0, j = 0; i < len; i++, j++) {
    switch(DEREF(complexRe, i)) {

      case '\\':
        handle_escape(builder, complexRe, &len, &j, &i);
        break;

      case '.':
        builder->re[j] = ANY; //nak is ANY
        break;

      case '+':
        builder->re[j] = PLUS; //0x01 is +
        break;

      case '?':
        builder->re[j] = QUESTION; //0x02 is ?
        break;

      case '*':
        builder->re[j] = STAR; //0x03 is *
        break;

      case '|':
        builder->re[j] = ALTERNATE; //0x04 is |
        break;

      case '(':
        builder->re[j] = PAREN_OPEN; //0x05 is (
        break;

      case ')':
        builder->re[j] = PAREN_CLOSE; //0x06 is )
        break;

      case '[':
        handle_range(builder, *complexRe, len, &j, &i);
        break;

      default:
        builder->re[j] = DEREF(complexRe,i);
        break;
    }

  }
  builder->re[j] = '\0';

  return builder;

}

char * stringifyRegex(const char * oldRegex) {
  int len = strlen(oldRegex);
  char * newRegex = (char*)malloc(len+1);
  int i;
  for (i = 0; i < len; i++) {
    switch(oldRegex[i]) {
      case ANY:
        newRegex[i] = '.';
        break;
      case CONCATENATE:
        newRegex[i] = '`';
        break;
      case ALTERNATE:
        newRegex[i] = '|';
        break;
      case QUESTION:
        newRegex[i] = '?';
        break;
      case STAR:
        newRegex[i] = '*';
        break;
      case PLUS:
        newRegex[i] = '+';
        break;
      case PAREN_OPEN:
        newRegex[i] = '(';
        break;
      case PAREN_CLOSE:
        newRegex[i] = ')';
        break;
      default:
        newRegex[i] = oldRegex[i];
        break;
    }
  }
  newRegex[i] = '\0';
  return newRegex;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/9: regex.h
// RELATIVE PATH: grep-cuda/regex.h
////////////////////////////////////////////////////////////////////////////////

#ifndef REGEX_H
#define REGEX_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nfautil.h"

typedef struct {
  int i;
  int size;
  char * re;
} SimpleReBuilder;

/* Constructor */
void simpleReBuilder(SimpleReBuilder ** builder, int len);

/* Destructor */
void _simpleReBuilder(SimpleReBuilder * builder);


void regex_error(int i);
char * stringify(char * nonull, int j);
void handle_escape(SimpleReBuilder * builder, char ** complexRe, int *len, int * bi, int * ci);
void putRange(SimpleReBuilder * builder, char start, char end, int * bi);
void handle_range(SimpleReBuilder * builder, char * complexRe, int len, int * bi, int * ci);
SimpleReBuilder * simplifyRe(char ** complexRe, SimpleReBuilder * builder);
void freeNFAStates(State *s);
char * stringifyRegex(const char * oldRegex);

#endif


