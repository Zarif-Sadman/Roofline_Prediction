================================================================================
PROGRAM: prna-cuda
SOURCE FILES: 11
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/11: base.c
// RELATIVE PATH: prna-cuda/base.c
////////////////////////////////////////////////////////////////////////////////

#include <string.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdio.h>
#include "base.h"
#include "util.h"

base_t base_from_char(const char c)
{
  switch (c) {
  case 'X':
    return X;
  case 'A':
  case 'a':
    return A;
  case 'C':
  case 'c':
    return C;
  case 'G':
  case 'g':
    return G;
  case 'U':
  case 'u':
  case 'T':
  case 't':
    return U;
  default:
    die("base_from_char: unknown base: \"%c\"", c);
    return A; /* never get here */
  }
}

char base_as_char(const base_t b)
{
  switch (b) {
  case X:
    return 'X';
  case A:
    return 'A';
  case C:
    return 'C';
  case G:
    return 'G';
  case U:
    return 'U';
  default:
    die("base_as_char: unknown base");
    return 0;
  }
}

static void read_line(FILE *f)
{
  char c;
  do { c = fgetc(f); } while (c != '\n' && c != EOF);
}

static void skip_header(FILE *f)
{
  int extra = 0;
  char c;
  for (c = fgetc(f); c == ';' || c == '>'; read_line(f), c = fgetc(f))
    if (c == ';')
      extra = 1;
    else
      extra = 0;
  ungetc(c,f);
  if (extra)
    read_line(f);
}

static int is_valid_base(char c)
{
  return strchr("XAaCcGgUuTt", c) != 0;
}

static int contains_only_valid_bases(const char *s)
{
  while (*s) {
    if (!is_valid_base(*s))
      return 0;
    s++;
  }
  return 1;
}

char *sequence(const char *arg)
{
  return contains_only_valid_bases(arg) ?
    strdup(arg) : sequence_from_file(arg);
}

char *sequence_from_file(const char *fn)
{
  char *s = 0;
  int n;
  char c;
  FILE *f = safe_fopen(fn, "r");
  skip_header(f);
  n = 0;
  while ((c = fgetc(f)), c != EOF && c != '1')
    if (!isspace(c))
      n++;
  s = (char *) safe_malloc(n+1);
  rewind(f);
  skip_header(f);
  n = 0;
  while ((c = fgetc(f)), c != EOF && c != '1')
    if (!isspace(c))
      s[n++] = c;
  s[n] = 0;
  fclose(f);
  return s;
}

void sequence_from_string(base_t *b, const char *s)
{
  for (; *s; s++, b++) {
    *b = base_from_char(*s);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/11: base.h
// RELATIVE PATH: prna-cuda/base.h
////////////////////////////////////////////////////////////////////////////////

#ifndef BASE_H
#define BASE_H

#ifdef __cplusplus
extern "C" {
#endif

#include "cu.h"

#define NBASE 5
typedef enum { X, A, C, G, U } base_t; 
char base_as_char(const base_t);
base_t base_from_char(const char);
char *sequence(const char *arg);
char *sequence_from_file(const char *fname);
void sequence_from_string(base_t *b, const char *s);

DEV HOST inline static int is_cp(const base_t i, const base_t j)
{
  return (i == A && j == U) || (i == C && j == G) || (i == G && j == U);
}

DEV HOST inline static int is_canonical_pair(const base_t i, const base_t j)
{
  return is_cp(i,j) || is_cp(j,i);
}

DEV inline static int contains_only_base(const base_t b, const int n, const base_t *seq)
{
  int i;
  for (i = 0; i < n; i++)
    if (seq[i] != b)
      return 0;
  return 1;
}

DEV inline static int sequences_match(const base_t *s1, const base_t *s2, int n)
{
  int i;
  for (i = 0; i < n; i++)
    if (s1[i] != s2[i])
      return 0;
  return 1;
}
 
#ifdef __cplusplus
}
#endif

#endif /* BASE_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 3/11: cu.h
// RELATIVE PATH: prna-cuda/cu.h
////////////////////////////////////////////////////////////////////////////////

#ifndef CU_H
#define CU_H

#ifdef __CUDACC__

#define CU(x) if ((x) != cudaSuccess) { die("%s:%d: CUDA error", __FILE__, __LINE__); }
#define DEV __device__
#define HOST __host__
#define GLOBAL __global__

#else

#define DEV
#define HOST
#define GLOBAL

#endif /* __CUDACC__ */

#endif /* CU_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 4/11: main.c
// RELATIVE PATH: prna-cuda/main.c
////////////////////////////////////////////////////////////////////////////////

#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>
#include <dirent.h>
#include <ctype.h>

#include "prna.h"
#include "util.h"
#include "base.h"


static const char Usage[] = 
  "Usage: %s [options] <sequence, or file containing one>\n"
  "\n"
  "options:\n"
  "-h:        show this message\n"
  "-b <file>: read parameters from <file>, in native binary format\n"
  "-d:        use DNA parameters\n"
  "-t <file>: write probability matrix as text to <file>\n"
  "-l <file>: write -log10 probabilities as text to <file>\n"
  "-p <file>: write ProbKnot structure in ct format to <file>\n"
  "-m <length>: set minimum helix length for ProbKnot\n"
  "             (default: 3 base pairs)\n"
  "-v:        show arrays\n\n"
  "If none of -t, -l, -p, or -v is chosen,\n"
  "writes ProbKnot structure in ct format to stdout\n";

inline static int cp(int i, int j, const base_t *s)
{
  return j-i-1 >= LOOP_MIN && is_canonical_pair(s[i],s[j]);
}

inline static int can_pair(int i, int j, int n, const base_t *s, const char *seq)
{
  if (!isupper(seq[i]) || !isupper(seq[j]))
    return 0;
  if (j < i) {
    const int tmp = i;
    i = j;
    j = tmp;
  }
  return cp(i,j,s) && ((i > 0 && j < n-1 && cp(i-1,j+1,s)) || cp(i+1,j-1,s));
}  
/*
void test_bcp(char *s){
  int n = strlen(s);
  
  int i, j;
  //int *neighboring_pair;

  base_t *seq = (base_t *) safe_malloc(n*sizeof(base_t));
  sequence_from_string(seq, s);

  for (i=0; i<n; i++){
    for (j=i+1; j<n; j++){
      if ((j-i < LOOP_MIN+1) || !isupper(s[i]) || !isupper(s[j])){
        if (can_pair(i,j,n,seq,s)!=0)
          printf("%d (%c) : %d (%c) Shouldn't Pair\n", i, s[i], j, s[j]);
      }
      else{

        if (can_pair(i,j,n,seq,s) != is_canonical_pair(seq[i],seq[j]) && ((i > 0 && j < n-1 && is_canonical_pair(seq[i-1],seq[j+1])) || (j-i>=LOOP_MIN+3 && is_canonical_pair(seq[i+1],seq[j-1]))))
          printf("%d (%c) : %d (%c) can_pair( %d ), bcp( %d )\n", i, s[i], j, s[j], can_pair(i,j,n,seq,s), is_canonical_pair(seq[i],seq[j]) && ((i > 0 && j < n-1 && is_canonical_pair(seq[i-1],seq[j+1])) || (is_canonical_pair(seq[i+1],seq[j-1]))));
      }
    }
  }
} 
//*/
int main(int argc, char **argv)
{
  const char *cmd = *argv;
  int use_dna_params = 0, min_helix_length = 3, verbose = 0;
  const char *neg_log10_filename = NULL;
  const char *text_matrix_filename = NULL;
  const char *probknot_filename = NULL; 
  const char *binary_parameter_filename = NULL;

  /* process command-line arguments */
  int c;
  while ((c = getopt(argc, argv, "hb:dt:l:p:m:v")) != EOF)
    if (c == 'h')
      die(Usage,cmd);
    else if (c == 'b')
      binary_parameter_filename = optarg;
    else if (c == 'd')
      use_dna_params = 1;
    else if (c == 't')
      text_matrix_filename = optarg;
    else if (c == 'l')
      neg_log10_filename = optarg;
    else if (c == 'p')
      probknot_filename = optarg;
    else if (c == 'm')
      min_helix_length = atoi(optarg);
    else if (c == 'v')
      verbose = 1;
    else
      die(Usage,cmd);
  argc -= optind;
  argv += optind;
  if (argc == 0)
    die(Usage,cmd);

  /* get sequence */
  char *seq = sequence(*argv);
  
  /* read parameters */
  struct param par;
  if (binary_parameter_filename) {
    param_read_from_binary(binary_parameter_filename, &par);
    if (par.use_dna_params != use_dna_params)
      die("%s: -d option %s, but '%s' %s DNA parameters", cmd,
	  use_dna_params ? "set" : "not set", 
	  binary_parameter_filename, 
	  par.use_dna_params ? "is from" : "is not from");
  } else {
    const char *path = getenv("DATAPATH");
    if (!path)
      die("%s: need to set environment variable $DATAPATH", cmd);
    param_read_from_text(path, &par, use_dna_params,0);
  }
  
  /* calculate partition function */
  //test_bcp(seq);
  
  prna_t p = prna_new(seq, &par,!verbose, generate_bcp(seq));
  
  //p->base_can_pair=generate_bcp(seq);

  /* output */
  if (neg_log10_filename)
    prna_write_neg_log10_probabilities(p,neg_log10_filename);
  if (text_matrix_filename)
    prna_write_probability_matrix(p,text_matrix_filename);
  if (probknot_filename)
    prna_write_probknot(p,probknot_filename,seq,min_helix_length);
  if (verbose)
    prna_show(p);

  if (!(neg_log10_filename ||
	text_matrix_filename ||
	probknot_filename || 
	verbose))
    prna_write_probknot(p,0,seq,min_helix_length);

  /* cleanup */
  prna_delete(p);
  free(seq);
  
  return 0;
  
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/11: param.c
// RELATIVE PATH: prna-cuda/param.c
////////////////////////////////////////////////////////////////////////////////

#include <unistd.h>
#include <string.h>
#include <stdio.h>
#include <sys/types.h>
#include <dirent.h>
#include <ctype.h>
#include "param.h"
#include "util.h"

const double T37 = RCONST(310.15);
const double R = RCONST(1.987213e-3); /* gas constant */
const double RT = RCONST(1.987213e-3)*RCONST(310.15);

real_t init_val(int *b, int n, real_t Xval)
{
  int i;
  for (i = 0; i < n; i++)
    if (b[i] == X)
      return Xval;
  return NOT_A_NUMBER;
}

static void init_tab3(tab3_t *t, real_t Xval)
{
  int i[3];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	(*t)[i[0]][i[1]][i[2]] = init_val(i,3,Xval);
}

static void init_tab4(tab4_t *t, real_t Xval)
{
  int i[4];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  (*t)[i[0]][i[1]][i[2]][i[3]] = init_val(i,4,Xval);
}

static void init_tab6(tab6_t *t, real_t Xval)
{
  int i[6];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  for (i[4] = 0; i[4] < NBASE; i[4]++)
	    for (i[5] = 0; i[5] < NBASE; i[5]++)
	      (*t)[i[0]][i[1]][i[2]][i[3]][i[4]][i[5]] = init_val(i,6,Xval);
}

static void init_tab7(tab7_t *t, real_t Xval)
{
  int i[7];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  for (i[4] = 0; i[4] < NBASE; i[4]++)
	    for (i[5] = 0; i[5] < NBASE; i[5]++)
	      for (i[6] = 0; i[6] < NBASE; i[6]++)
		(*t)[i[0]][i[1]][i[2]][i[3]][i[4]][i[5]][i[6]] = init_val(i,7,Xval);
}

static void init_tab8(tab8_t *t, real_t Xval)
{
  int i[8];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  for (i[4] = 0; i[4] < NBASE; i[4]++)
	    for (i[5] = 0; i[5] < NBASE; i[5]++)
	      for (i[6] = 0; i[6] < NBASE; i[6]++)
		for (i[7] = 0; i[7] < NBASE; i[7]++)
		  (*t)[i[0]][i[1]][i[2]][i[3]][i[4]][i[5]][i[6]][i[7]] = init_val(i,8,Xval);
}

#define MAXLINE 1024

FILE *parfile(const char *name, int use_dna_params, int use_enthalpy_params)
{
  char buf[MAXLINE+1];
  const char *prefix = use_dna_params ? "dna" : "rna";
  const char *extension = use_enthalpy_params ? "dh" : "dg";
  if (strlen(name) + 8 > MAXLINE)
    die("parfile: name too long: %s", name);
  sprintf(buf, "%s.%s.%s", prefix, name, extension);
  return safe_fopen(buf,"r");
}

static void look_for_line_containing(FILE *f, const char *s)
{
  char buf[MAXLINE+1];
  while (fgets(buf, MAXLINE, f))
    if (strstr(buf, s))
      return;
  die("look_for_line_starting_with: couldn't find %s", s);
}

static const char whitespace[] = " \f\n\r\t\v";

static int is_only_whitespace(const char *buf)
{
  const char *b;
  for (b = buf; *b; b++)
    if (!isspace(*b))
      return 0;
  return 1;
}

static int read_next_line(FILE *f, char *buf)
{
  if (!fgets(buf, MAXLINE, f))
    return 0;
  if (strlen(buf) >= MAXLINE)
    die("read_next_line: line too long");
  if (buf[0] == '#')
    return read_next_line(f, buf); /* comment */
  if (is_only_whitespace(buf))
    return read_next_line(f, buf); /* empty line */
  return 1;
}

static void expect_line_containing(FILE *f, const char *s)
{
  char buf[MAXLINE+1];
  if (!(read_next_line(f, buf) && strstr(buf, s)))
    die("expect_line_containing: did not find %s", s);
}

static void look_for_dashes(FILE *f)
{
  look_for_line_containing(f, "--------");
}

static void look_for_arrow(FILE *f)
{
  look_for_line_containing(f, "-->");
}

static real_t value_from_string(const char *s)
{
  return strcmp(s,".") ? STR_TO_REAL(s,0) / RT : NOT_A_NUMBER;
}

#define sqNBASEm1 ((NBASE-1)*(NBASE-1))
typedef char field_t[sqNBASEm1+1][MAXLINE+1];

static int split(char *buf, field_t *f)
{
  char *b;
  int n = 0;
  for (b = strtok(buf, whitespace); b; b = strtok(0, whitespace))
    strcpy(&(*f)[n++][0], b);
  return n;
}

static void split_expecting(char *buf, field_t *f, int nf_expected)
{
  const int nf = split(buf, f);
  if (nf != nf_expected)
    die("split_expecting: found %d fields, expected %d", nf, nf_expected);
}

static void read_stack(const char *name, int use_dna_params, tab4_t *p, int use_enthalpy_params)
{
  init_tab4(p,0);
  FILE *f = parfile(name, use_dna_params, use_enthalpy_params);
  const int coaxial = !strcmp(name,"coaxial");
  char buf[MAXLINE+1];
  field_t fld;
  base_t i, j, y[NBASE];
  while (read_next_line(f, buf)) {
    const int nf = split(buf, &fld);
    if (nf == 1) {
      if (fld[0][1] == 'X')
	i = base_from_char(fld[0][0]);
      else if (fld[0][1] == 'Y')
	j = base_from_char(fld[0][0]);
      else
	die("read_stack: expecting BX or BY, found %s", buf);
    } else if (nf == NBASE-1) {
      int ib;
      for (ib = 0; ib < NBASE-1; ib++)
	y[ib] = base_from_char(fld[ib][0]);
    } else if (nf == NBASE) {
      base_t k = base_from_char(fld[0][0]);
      int ib;
      for (ib = 0; ib < NBASE-1; ib++) {
	base_t l = y[ib];
	real_t val = value_from_string(fld[ib+1]);
	if (coaxial)
	  (*p)[j][i][k][l] = val;
	else
	  (*p)[i][j][k][l] = val;
      }
    } else {
      die("read_stack: found %d fields (expecting 1, %d, or %d) in %s", nf, NBASE-1, NBASE, buf);
    }
  }
  fclose(f);
}

static void read_loop(param_t p)
{
  FILE *f = parfile("loop", p->use_dna_params, p->use_enthalpy_params);
  look_for_dashes(f);
  char buf[MAXLINE+1];
  int i;
  for (i = 0; i <= LOOP_MAX; i++) {
    p->internal_loop_initiation[i] = NOT_A_NUMBER;
    p->bulge_loop_initiation[i] = NOT_A_NUMBER;
    p->hairpin_loop_initiation[i] = NOT_A_NUMBER;
  }
  while (fgets(buf, MAXLINE, f)) {
    if (strlen(buf) >= MAXLINE)
      die("read_loop: line too long");
    char fld[4][MAXLINE];
    if (sscanf(buf, "%s%s%s%s", fld[0], fld[1], fld[2], fld[3]) != 4)
      die("read_loop: could not find 4 fields");
    const int i = atoi(fld[0]);
    if (i <= 0 || i > LOOP_MAX)
      die("read_loop: index out of range");
    p->internal_loop_initiation[i] = value_from_string(fld[1]);
    p->bulge_loop_initiation[i] = value_from_string(fld[2]);
    p->hairpin_loop_initiation[i] = value_from_string(fld[3]);
  }
  fclose(f);
}

static real_t next_value(FILE *f)
{
  look_for_arrow(f);
  char buf[MAXLINE+1];
  read_next_line(f, buf);
  return value_from_string(strtok(buf,whitespace));
}

static void read_next_values(FILE *f, real_t *v, int n)
{
  char buf[MAXLINE+1];
  read_next_line(f, buf);
  int i;
  for (i = 0; i < n; i++)
    v[i] = value_from_string(strtok(i == 0 ? buf : 0, whitespace));
}

static void read_miscloop(param_t p)
{
  FILE *f = parfile("miscloop", p->use_dna_params,p->use_enthalpy_params);
  p->Extrapolation_for_large_loops = next_value(f);
  p->maximum_correction = next_value(f);
  p->fm_array_first_element = next_value(f);
  real_t tmp[3];
  look_for_arrow(f);
  read_next_values(f, tmp, 3);
  p->a = p->multibranched_loop_offset = tmp[0];
  p->b = p->multibranched_loop_per_nuc_penalty = tmp[1];
  p->c = p->multibranched_loop_helix_penalty = tmp[2];
  p->a_2c = p->a + 2*p->c;
  p->a_2b_2c = p->a + 2*p->b + 2*p->c;
  look_for_arrow(f); /* skip efn2 params */
  look_for_arrow(f); /* skip multiloop asym */
  look_for_arrow(f); /* skip multiloop strain */
  p->terminal_AU_penalty = next_value(f);
  p->bonus_for_GGG_hairpin = next_value(f);
  p->c_hairpin_slope = next_value(f);
  p->c_hairpin_intercept = next_value(f);
  p->c_hairpin_of_3 = next_value(f);
  look_for_arrow(f); /* skip Intermolecular initiation */
  p->Bonus_for_Single_C_bulges_adjacent_to_C = next_value(f);
  fclose(f);
}

static void read_small_loop(char *buf, base_t seq[], real_t *val, int n)
{
  char *b = strtok(buf, whitespace);
  int i;
  for (i = 0; i < n; i++)
    seq[i] = base_from_char(b[i]);
  b = strtok(0, whitespace);
  *val = value_from_string(b);
}

#define READ_SMALL_LOOP(X,N)						\
  static void read_##X##loop(param_t p)					\
  {									\
    int n = 0;								\
    FILE *f = parfile(#X"loop", p->use_dna_params,p->use_enthalpy_params);			\
    look_for_dashes(f);							\
    char buf[MAXLINE+1];						\
    while (fgets(buf, MAXLINE, f)) {					\
      if (strlen(buf) >= MAXLINE)					\
	die("read_triloop: line too long");				\
      if (is_only_whitespace(buf))					\
	continue;							\
      read_small_loop(buf, p->X##loop[n].seq, &p->X##loop[n].val, N);	\
      n++;								\
      if (n > LOOKUP_TABLE_MAX)						\
	die("read_"#X"loop: more than %d entries, need to increase LOOKUP_TABLE_MAX", LOOKUP_TABLE_MAX); \
    }									\
    p->n##X##loop = n;							\
    fclose(f);								\
  }

READ_SMALL_LOOP(tri,5)
READ_SMALL_LOOP(t,6)
READ_SMALL_LOOP(hexa,8)

#undef READ_SMALL_LOOP

static void read_dangle(int use_dna_params, int use_enthalpy_params, tab3_t *d3p, tab3_t *d5p)
{
  init_tab3(d3p,0);
  init_tab3(d5p,0);
  FILE *f = parfile("dangle", use_dna_params, use_enthalpy_params);
  char buf[MAXLINE+1];
  base_t i, j, x[NBASE];
  tab3_t *d = 0;
  while (read_next_line(f,buf)) {
    field_t fld0;
    const int nf = split(buf, &fld0);
    if (nf == 1) {
      field_t fld1;
      read_next_line(f,buf);
      split_expecting(buf, &fld1, 1);
      i = base_from_char(fld0[0][0]);
      j = base_from_char(fld1[0][0]);
      if (fld0[0][1] == 'X') {
	d = d3p;
      } else {
	if (fld1[0][1] != 'X')
	  die("read_dangle: expecting BX, found something else", buf);
	d = d5p;
      }
    } else if (nf == NBASE-1) {
      int ib;
      if (strchr(buf, '.'))
	for (ib = 0; ib < NBASE-1; ib++) {
	  base_t k = x[ib];
	  real_t val = value_from_string(fld0[ib]);
	  (*d)[i][j][k] = val;
	}
      else
	for (ib = 0; ib < NBASE-1; ib++) {
	  x[ib] = base_from_char(fld0[ib][0]);
	}
    }
  }
  fclose(f);
}

static void read_int11(int use_dna_params, int use_enthalpy_params, tab6_t *t)
{
  init_tab6(t,INF);
  FILE *f = parfile("int11", use_dna_params, use_enthalpy_params);
  char buf[MAXLINE+1];
  field_t fld;
  while (read_next_line(f, buf)) {
    if (!strstr(buf,"X"))
      die("read_int11: expecting 'X'");
    read_next_line(f, buf);
    split_expecting(buf, &fld, 2);
    const base_t i = base_from_char(fld[0][0]);
    const base_t k = base_from_char(fld[1][0]);
    read_next_line(f, buf);
    split_expecting(buf, &fld, 2);
    const base_t l = base_from_char(fld[1][0]);
    const base_t n = base_from_char(fld[0][0]);
    expect_line_containing(f, "Y");
    read_next_line(f, buf);
    if (split(buf, &fld) != NBASE-1)
      die("read_int11: expecting %d bases", NBASE-1);
    base_t y[NBASE];
    int ib;
    for (ib = 0; ib < NBASE-1; ib++)
      y[ib] = base_from_char(fld[ib][0]);
    for (ib = 0; ib < NBASE-1; ib++) {
      read_next_line(f, buf);
      split_expecting(buf, &fld, NBASE);
      const base_t j = base_from_char(fld[0][0]);
      int jb;
      for (jb = 0; jb < NBASE-1; jb++) {
	const base_t m = y[jb];
	const real_t val = value_from_string(fld[jb+1]);
	(*t)[i][j][k][l][m][n] = val;
      }
    }
  }
  fclose(f);
}

static void read_int22(int use_dna_params, int use_enthalpy_params, tab8_t *t)
{
//  printf("Size : %lu\n",sizeof(*t));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0]));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0][0]));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0][0][0]));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0][0][0][0]));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0][0][0][0][0]));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0][0][0][0][0][0]));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0][0][0][0][0][0][0]));
//  printf("Size : %lu\n",sizeof(*t)/sizeof((*t)[0][0][0][0][0][0][0][0]));

//  t = (tab8_t *) safe_malloc(sizeof(tab8_t));

/*
  (*t)[0][0][0][0][0][0][0][0]=0;
  (*t)[1][0][0][0][0][0][0][0]=0;
  (*t)[0][1][0][0][0][0][0][0]=0;
  (*t)[0][0][1][0][0][0][0][0]=0;
  (*t)[0][0][0][1][0][0][0][0]=0;
  (*t)[0][0][0][0][1][0][0][0]=0;
  (*t)[0][0][0][0][0][1][0][0]=0;
  (*t)[0][0][0][0][0][0][1][0]=0;
  (*t)[0][0][0][0][0][0][0][1]=0;

  (*t)[2][0][0][0][0][0][0][0]=0;
  (*t)[0][2][0][0][0][0][0][0]=0;
  (*t)[0][0][2][0][0][0][0][0]=0;
  (*t)[0][0][0][2][0][0][0][0]=0;
  (*t)[0][0][0][0][2][0][0][0]=0;
  (*t)[0][0][0][0][0][2][0][0]=0;
  (*t)[0][0][0][0][0][0][2][0]=0;
  (*t)[0][0][0][0][0][0][0][2]=0;

  (*t)[0][3][0][0][0][0][0][0]=0;
  (*t)[0][0][3][0][0][0][0][0]=0;
  (*t)[0][0][0][3][0][0][0][0]=0;
  (*t)[0][0][0][0][3][0][0][0]=0;
  (*t)[0][0][0][0][0][3][0][0]=0;
  (*t)[0][0][0][0][0][0][3][0]=0;
  (*t)[0][0][0][0][0][0][0][3]=0;
  (*t)[2][1][0][0][0][0][0][0]=0;
  (*t)[2][2][0][0][0][0][0][0]=0;
  (*t)[2][3][0][0][0][0][0][0]=0;
  (*t)[2][4][0][0][0][0][0][0]=0;
  (*t)[2][4][1][0][0][0][0][0]=0;
  (*t)[2][4][1][1][0][0][0][0]=0;
  (*t)[2][4][1][2][0][0][0][0]=0;
  (*t)[2][4][1][3][0][0][0][0]=0;
  (*t)[2][4][1][4][0][0][0][0]=0;
  (*t)[2][4][2][0][0][0][0][0]=0;
  (*t)[2][4][3][0][0][0][0][0]=0;
  (*t)[2][4][4][0][0][0][0][0]=0;
  (*t)[2][4][4][1][0][0][0][0]=0;
  (*t)[2][4][4][2][0][0][0][0]=0;
  (*t)[2][4][4][3][0][0][0][0]=0;
  (*t)[2][4][4][4][0][0][0][0]=0;
  (*t)[2][4][4][4][1][0][0][0]=0;
  (*t)[2][4][4][4][2][0][0][0]=0;
  (*t)[2][4][4][4][3][0][0][0]=0;
  (*t)[2][4][4][4][4][0][0][0]=0;
  (*t)[3][0][0][0][0][0][0][0]=0;

  (*t)[4][4][4][4][4][4][4][4]=0;
*/

  init_tab8(t,INF);
  FILE *f = parfile("int22", use_dna_params, use_enthalpy_params);
  char buf[MAXLINE+1];
  field_t fld;
  base_t y1[sqNBASEm1], y2[sqNBASEm1];
  while (read_next_line(f, buf)) {
    split_expecting(buf, &fld, 4);
    if (strcmp(fld[1], "X1"))
      die("read_int22: expecting 'X1'");
    if (strcmp(fld[2], "Y1"))
      die("read_int22: expecting 'Y1'");
    const base_t i = base_from_char(fld[0][0]);
    const base_t j = base_from_char(fld[3][0]);
    read_next_line(f, buf);
    split_expecting(buf, &fld, 4);
    if (strcmp(fld[1], "X2"))
      die("read_int22: expecting 'X2'");
    if (strcmp(fld[2], "Y2"))
      die("read_int22: expecting 'Y2'");
    const base_t k = base_from_char(fld[0][0]);
    const base_t l = base_from_char(fld[3][0]);
    read_next_line(f, buf);
    split_expecting(buf, &fld, sqNBASEm1);
    int ib;
    for (ib = 0; ib < sqNBASEm1; ib++)
      y1[ib] = base_from_char(fld[ib][0]);
    read_next_line(f, buf);
    split_expecting(buf, &fld, sqNBASEm1);
    for (ib = 0; ib < sqNBASEm1; ib++)
      y2[ib] = base_from_char(fld[ib][0]);
    for (ib = 0; ib < sqNBASEm1; ib++) {
      read_next_line(f, buf);
      split_expecting(buf, &fld, sqNBASEm1+1);
      const base_t m = base_from_char(fld[0][0]);
      const base_t o = base_from_char(fld[0][1]);
      int jb;
      for (jb = 0; jb < sqNBASEm1; jb++) {
	const base_t n = y1[jb];
	const base_t p = y2[jb];
	const real_t val = value_from_string(fld[jb+1]);
	(*t)[i][j][k][l][m][n][o][p] = val;
      }
    }
  }
  fclose(f);
}

static void read_int21(int use_dna_params, int use_enthalpy_params, tab7_t *t)
{
  init_tab7(t,INF);
  FILE *f = parfile("int21", use_dna_params,use_enthalpy_params);
  char buf[MAXLINE+1];
  field_t fld;
  while (read_next_line(f, buf)) {
    if (!strstr(buf,"X"))
      die("read_int21: expecting 'X'");
    read_next_line(f, buf);
    if (split(buf, &fld) != 2)
      die("read_int21: expecting two bases");
    const base_t i = base_from_char(fld[0][0]);
    const base_t n = base_from_char(fld[1][0]);
    read_next_line(f, buf);
    if (split(buf, &fld) != 2)
      die("read_int21: expecting two bases");
    const base_t j = base_from_char(fld[0][0]);
    const base_t o = base_from_char(fld[1][0]);
    read_next_line(f, buf);
    if (split(buf, &fld) != 1)
      die("read_int21: expecting one field");
    if (fld[0][0] != 'Y')
      die("read_int21: expecting YB");
    const base_t m = base_from_char(fld[0][1]);
    read_next_line(f, buf);
    if (split(buf, &fld) != NBASE-1)
      die("read_int11: expecting %d bases", NBASE-1);
    base_t y[NBASE];
    int ib;
    for (ib = 0; ib < NBASE-1; ib++)
      y[ib] = base_from_char(fld[ib][0]);
    for (ib = 0; ib < NBASE-1; ib++) {
      read_next_line(f, buf);
      if (split(buf, &fld) != NBASE)
	die("read_int11: expecting %d fields", NBASE);
      const base_t k = base_from_char(fld[0][0]);
      int jb;
      for (jb = 0; jb < NBASE-1; jb++) {
	const base_t l = y[jb];
	const real_t val = value_from_string(fld[jb+1]);
	(*t)[i][j][k][l][m][n][o] = val;
      }
    }
  }
}

void param_read_from_text(const char *path, param_t p, 
                          int use_dna_params/*=0*/, int use_enthalpy_params/*=0*/)
{
  DIR *cwd = opendir(".");
  if (!cwd)
    die("param_read_from_text: cannot open current directory");
  if (chdir(path))
    die("param_read_from_text: cannot change directories to %s", path);
  p->use_dna_params = use_dna_params;
  p->use_enthalpy_params = use_enthalpy_params;
#define READ_STACK(x) read_stack(#x, p->use_dna_params, &p->x, use_enthalpy_params)
  READ_STACK(coaxial);
  READ_STACK(coaxstack);
  READ_STACK(stack);
  READ_STACK(tstack);
  READ_STACK(tstackcoax);
  READ_STACK(tstackh);
  READ_STACK(tstacki);
  READ_STACK(tstacki1n);
  READ_STACK(tstacki23);
  READ_STACK(tstackm);
#undef READ_STACK
  read_loop(p);
  read_miscloop(p);
  read_triloop(p);
  read_tloop(p);
  read_hexaloop(p);
  read_dangle(p->use_dna_params, p->use_enthalpy_params, &p->dangle_3p, &p->dangle_5p);
  read_int11(p->use_dna_params, p->use_enthalpy_params, &p->int11);
  read_int22(p->use_dna_params, p->use_enthalpy_params, &p->int22);
  read_int21(p->use_dna_params, p->use_enthalpy_params, &p->int21);
  if (fchdir(dirfd(cwd)))
    die("param_read_from_text: cannot cd back to original working directory");
  closedir(cwd);
}

//calculate gibbs free energy parameters at arbitrary temperature
//using enthalpy and gibbs free energy at 37C
//dG(T) = dH-T(dH=dG(37))/37
real_t dgT(real_t dg, real_t dh, real_t temperature){
  //convert dg and dh back to 37C
  if(isnan(dg)) return dg; //"infinite energy" is represented as nan
  double new_RT = R*temperature;
  dg = dg*RT;
  dh = dh*RT;
  real_t free_energy = dh - (dh-dg)*temperature/T37;
  return free_energy/new_RT;
}

void convert3(tab3_t p, tab3_t dg, tab3_t dh, real_t temperature,
                            int i, int j, int k)
{
  p[i][j][k] = dgT(dg[i][j][k],dh[i][j][k],temperature);
}

void convert4(tab4_t p, tab4_t dg, tab4_t dh, real_t temperature,
                            int i, int j, int k, int l)
{
  p[i][j][k][l] = dgT(dg[i][j][k][l],dh[i][j][k][l],temperature);
}

void param_read_alternative_temperature(const char *path, param_t p, 
                                        real_t temperature, int use_dna_params)
{
  //printf("Read free energy parameters");
  struct param DG;
  struct param DH;
  param_t dg=&DG;//gibbs free energy parameters at 37C
  param_t dh=&DH;//enthalpy parameters
  //printf("Read free energy parameters");
  param_read_from_text(path, p, use_dna_params,0);
  //printf("Read free energy parameters");
  param_read_from_text(path, &DG, use_dna_params,0);
  //printf("Read enthalpy parameters");
  param_read_from_text(path, &DH, use_dna_params,1);
  p->use_dna_params = use_dna_params;
  p->use_enthalpy_params = 0;
  p->temperature = temperature;
  int i,j,k,l,m,n,o,pp;
  for(i=0;i<NBASE;i++){
    for(j=0;j<NBASE;j++){
      for(k=0;k<NBASE;k++){
        convert3(p->dangle_3p,dg->dangle_3p,dh->dangle_3p,p->temperature,i,j,k);
        convert3(p->dangle_5p,dg->dangle_5p,dh->dangle_5p,p->temperature,i,j,k);
        for(l=0;l<NBASE;l++){
          convert4(p->coaxial,dg->coaxial,dh->coaxial,p->temperature,i,j,k,l);
          convert4(p->coaxstack,dg->coaxstack,dh->coaxstack,p->temperature,i,j,k,l);
          convert4(p->stack,dg->stack,dh->stack,p->temperature,i,j,k,l);
          convert4(p->tstack,dg->tstack,dh->tstack,p->temperature,i,j,k,l);
          convert4(p->tstackcoax,dg->tstackcoax,dh->tstackcoax,p->temperature,i,j,k,l);
          convert4(p->tstackh,dg->tstackh,dh->tstackh,p->temperature,i,j,k,l);
          convert4(p->tstacki,dg->tstacki,dh->tstacki,p->temperature,i,j,k,l);
          convert4(p->tstacki1n,dg->tstacki1n,dh->tstacki1n,p->temperature,i,j,k,l);
          convert4(p->tstacki23,dg->tstacki23,dh->tstacki23,p->temperature,i,j,k,l);
          convert4(p->tstackm,dg->tstackm,dh->tstackm,p->temperature,i,j,k,l);
          for(m=0;m<NBASE;m++){
            for(n=0;n<NBASE;n++){
              p->int11[i][j][k][l][m][n] = dgT(dg->int11[i][j][k][l][m][n],dh->int11[i][j][k][l][m][n],p->temperature);
              for(o=0;o<NBASE;o++){
                p->int21[i][j][k][l][m][n][o] = dgT(dg->int21[i][j][k][l][m][n][o],dh->int21[i][j][k][l][m][n][o],p->temperature);
                for(pp=0;pp<NBASE;pp++){
                  p->int22[i][j][k][l][m][n][o][pp] = dgT(dg->int22[i][j][k][l][m][n][o][pp],dh->int22[i][j][k][l][m][n][o][pp],p->temperature);
                }
              }
            }
          }
        }
      }
    }
  }
  for(i=0;i<p->ntriloop;i++)
    p->triloop[i].val = dgT(dg->triloop[i].val,dh->triloop[i].val,p->temperature);
  for(i=0;i<p->ntloop;i++)
    p->tloop[i].val = dgT(dg->tloop[i].val,dh->tloop[i].val,p->temperature);
  for(i=0;i<p->nhexaloop;i++)
    p->hexaloop[i].val = dgT(dg->hexaloop[i].val,dh->hexaloop[i].val,p->temperature);
  for(i=0;i<LOOP_MAX+1;i++){
    p->internal_loop_initiation[i] = dgT(dg->internal_loop_initiation[i],dh->internal_loop_initiation[i],p->temperature);
    p->bulge_loop_initiation[i] = dgT(dg->bulge_loop_initiation[i],dh->bulge_loop_initiation[i],p->temperature);
    p->hairpin_loop_initiation[i] = dgT(dg->hairpin_loop_initiation[i],dh->hairpin_loop_initiation[i],p->temperature);
  }
  p->Extrapolation_for_large_loops = dgT(dg->Extrapolation_for_large_loops,dh->Extrapolation_for_large_loops,p->temperature);
  p->maximum_correction = dgT(dg->maximum_correction,dh->maximum_correction,p->temperature);
  p->fm_array_first_element = dgT(dg->fm_array_first_element,dh->fm_array_first_element,p->temperature);
  p->a = dgT(dg->a,dh->a,p->temperature);
  p->b = dgT(dg->b,dh->b,p->temperature);
  p->c = dgT(dg->c,dh->c,p->temperature);
  p->multibranched_loop_offset = p->a;
  p->multibranched_loop_per_nuc_penalty = p->b;
  p->multibranched_loop_helix_penalty = p->c;
  p->a_2c = p->a + 2*p->c;
  p->a_2b_2c = p->a + 2*p->b + 2*p->c;
  p->terminal_AU_penalty = dgT(dg->terminal_AU_penalty,dh->terminal_AU_penalty,p->temperature);
  p->bonus_for_GGG_hairpin = dgT(dg->bonus_for_GGG_hairpin,dh->bonus_for_GGG_hairpin,p->temperature);
  p->c_hairpin_slope = dgT(dg->c_hairpin_slope,dh->c_hairpin_slope,p->temperature);
  p->c_hairpin_intercept = dgT(dg->c_hairpin_intercept,dh->c_hairpin_intercept,p->temperature);
  p->c_hairpin_of_3 = dgT(dg->c_hairpin_of_3,dh->c_hairpin_of_3,p->temperature);
  p->Bonus_for_Single_C_bulges_adjacent_to_C = dgT(dg->Bonus_for_Single_C_bulges_adjacent_to_C,dh->Bonus_for_Single_C_bulges_adjacent_to_C,p->temperature);

  p->Extrapolation_for_large_loops = dgT(dg->Extrapolation_for_large_loops,dh->Extrapolation_for_large_loops,p->temperature);
}



static void show1(const char *name, real_t t[], int n)
{
  int i;
  for (i = 0; i < n; i++)
    printf("%s[%d] = %.1f\n", name, i, RT*t[i]);
}

static void show3(const char *name, tab3_t * const t)
{
  int i[3];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	printf("%s[%c][%c][%c] = %.1f\n", 
	       name, 
	       base_as_char((base_t) i[0]), 
	       base_as_char((base_t) i[1]), 
	       base_as_char((base_t) i[2]),
	       RT*(*t)[i[0]][i[1]][i[2]]);
}

static void show4(const char *name, tab4_t * const t)
{
  int i[4];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  printf("%s[%c][%c][%c][%c] = %.1f\n", 
		 name, 
		 base_as_char((base_t) i[0]), 
		 base_as_char((base_t) i[1]), 
		 base_as_char((base_t) i[2]),
		 base_as_char((base_t) i[3]),
		 RT*(*t)[i[0]][i[1]][i[2]][i[3]]);
}

static void show6(const char *name, tab6_t * const t)
{
  int i[6];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  for (i[4] = 0; i[4] < NBASE; i[4]++)
	    for (i[5] = 0; i[5] < NBASE; i[5]++)
	      printf("%s[%c][%c][%c][%c][%c][%c] = %.1f\n", 
		     name, 
		     base_as_char((base_t) i[0]), 
		     base_as_char((base_t) i[1]), 
		     base_as_char((base_t) i[2]),
		     base_as_char((base_t) i[3]),
		     base_as_char((base_t) i[4]), 
		     base_as_char((base_t) i[5]), 
		     RT*(*t)[i[0]][i[1]][i[2]][i[3]][i[4]][i[5]]);
}

static void show7(const char *name, tab7_t * const t)
{
  int i[7];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  for (i[4] = 0; i[4] < NBASE; i[4]++)
	    for (i[5] = 0; i[5] < NBASE; i[5]++)
	      for (i[6] = 0; i[6] < NBASE; i[6]++)
		  printf("%s[%c][%c][%c][%c][%c][%c][%c] = %.1f\n", 
			 name, 
			 base_as_char((base_t) i[0]), 
			 base_as_char((base_t) i[1]), 
			 base_as_char((base_t) i[2]),
			 base_as_char((base_t) i[3]),
			 base_as_char((base_t) i[4]), 
			 base_as_char((base_t) i[5]), 
			 base_as_char((base_t) i[6]),
			 RT*(*t)[i[0]][i[1]][i[2]][i[3]][i[4]][i[5]][i[6]]);
}

static void show8(const char *name, tab8_t * const t)
{
  int i[8];
  for (i[0] = 0; i[0] < NBASE; i[0]++)
    for (i[1] = 0; i[1] < NBASE; i[1]++)
      for (i[2] = 0; i[2] < NBASE; i[2]++)
	for (i[3] = 0; i[3] < NBASE; i[3]++)
	  for (i[4] = 0; i[4] < NBASE; i[4]++)
	    for (i[5] = 0; i[5] < NBASE; i[5]++)
	      for (i[6] = 0; i[6] < NBASE; i[6]++)
		for (i[7] = 0; i[7] < NBASE; i[7]++)
		  printf("%s[%c][%c][%c][%c][%c][%c][%c][%c] = %.1f\n", 
			 name, 
			 base_as_char((base_t) i[0]), 
			 base_as_char((base_t) i[1]), 
			 base_as_char((base_t) i[2]),
			 base_as_char((base_t) i[3]),
			 base_as_char((base_t) i[4]), 
			 base_as_char((base_t) i[5]), 
			 base_as_char((base_t) i[6]),
			 base_as_char((base_t) i[7]),
			 RT*(*t)[i[0]][i[1]][i[2]][i[3]][i[4]][i[5]][i[6]][i[7]]);
}

#define SHOW_SMALL_LOOP(X,N)			\
  static void show_##X##loop(const param_t p)	\
  {						\
    int i;					\
    printf("%s = %d\n", "n"#X"loop", p->n##X##loop);	\
    for (i = 0; i < p->n##X##loop; i++) {		\
      int j;						\
      for (j = 0; j < N; j++)				\
	printf("%s[%d].seq[%d] = %c\n", #X"loop", i, j, base_as_char(p->X##loop[i].seq[j])); \
      printf("%s[%d].val = %.1f\n", #X"loop", i, RT*p->X##loop[i].val);	\
    }									\
  }

SHOW_SMALL_LOOP(tri,5)
SHOW_SMALL_LOOP(t,6)
SHOW_SMALL_LOOP(hexa,8)

#undef SHOW_SMALL_LOOP

void param_show(const param_t p)
{
  printf("Using DNA parameters: %s\n", p->use_dna_params ? "yes" : "no");
#define SHOW(n,x) show##n(#x, &p->x)
  SHOW(4,coaxial);
  SHOW(4,coaxstack);
  SHOW(4,stack);
  SHOW(4,tstack);
  SHOW(4,tstackcoax);
  SHOW(4,tstackh);
  SHOW(4,tstacki);
  SHOW(4,tstacki1n);
  SHOW(4,tstacki23);
  SHOW(4,tstackm);
#define SHOW_LOOP(x) show1(#x, p->x, LOOP_MAX+1)
  SHOW_LOOP(internal_loop_initiation);
  SHOW_LOOP(bulge_loop_initiation);
  SHOW_LOOP(hairpin_loop_initiation);
#undef SHOW_LOOP
  printf("Extrapolation_for_large_loops = %g\n", RT*p->Extrapolation_for_large_loops);
#define SHOW_VAL(x) printf("%s = %.1f\n", #x, RT*p->x)
  SHOW_VAL(maximum_correction);
  SHOW_VAL(fm_array_first_element);
  SHOW_VAL(multibranched_loop_offset);
  SHOW_VAL(multibranched_loop_per_nuc_penalty);
  SHOW_VAL(multibranched_loop_helix_penalty);
  SHOW_VAL(terminal_AU_penalty);
  SHOW_VAL(bonus_for_GGG_hairpin);
  SHOW_VAL(c_hairpin_slope);
  SHOW_VAL(c_hairpin_intercept);
  SHOW_VAL(c_hairpin_of_3);
  SHOW_VAL(Bonus_for_Single_C_bulges_adjacent_to_C);
#undef SHOW_VAL
  show_triloop(p);
  show_tloop(p);
  show_hexaloop(p);
  SHOW(3,dangle_3p);
  SHOW(3,dangle_5p);
  SHOW(6,int11);
  SHOW(8,int22);
  SHOW(7,int21);
}

#define CHK 1.23456

void param_save_to_binary(const char *path, const param_t p)
{
  FILE *f = safe_fopen(path, "w");
  const real_t chk = CHK;
  fwrite(&chk, sizeof(chk), 1, f);
  fwrite(p, sizeof(struct param), 1, f);
  fclose(f);
}

void param_read_from_binary(const char *path, param_t p)
{
  FILE *f = safe_fopen(path, "r");
  real_t chk;
  fread(&chk, sizeof(chk), 1, f);
  if (chk != CHK)
    die("param_read_from_binary: %s: wrong format", path);
  fread(p, sizeof(struct param), 1, f);
  fclose(f);
}

#undef CHK


#ifdef OLD_FILE_FORMAT

static void read_stack_OLD(const char *name, int use_dna_params, tab4_t *p, int use_enthalpy_params)
{
  init_tab4(p);
  const int coaxial = !strcmp(name,"coaxial");
  FILE *f = parfile(name, use_dna_params, use_enthalpy_params);
  look_for_line_containing(f, "STACKING ");//used to stay "STACKING ENERGIES", altered to work with enthalpy
  char buf[MAXLINE+1];
  int i = 0, k = 0;
  while (fgets(buf, MAXLINE, f)) {
    if (strlen(buf) >= MAXLINE)
      die("read_stack: line too long");
    if (!strchr(buf,'.'))
      continue;
    int j = 0, l = 0;
    char *b;
    for (b = strtok(buf,whitespace); b; b = strtok(0,whitespace)) {
      if (coaxial)
	(*p)[j][i][k][l] = value_from_string(b);
      else
	(*p)[i][j][k][l] = value_from_string(b);
      l++;
      if (l == NBASE) {
	j++;
	l = 0;
      }
    }
    k++;
    if (k == NBASE) {
      i++;
      k = 0;
    }
  }
  fclose(f);
}

static void read_four_bases(const char *buf, base_t b[4])
{
  char a[4];
  const char *fmt = strchr(buf,'X') ? " %cX %cX %cX %cX" : " %c %c %c %c";
  if (sscanf(buf, fmt, &a[0], &a[1], &a[2], &a[3]) != 4)
    die("read_four_bases: error");
  int i;
  for (i = 0; i < 4; i++)
    b[i] = base_from_char(a[i]);
}

static void read_dangle_OLD(int use_dna_params, int use_enthalpy_params, tab3_t *d3p, tab3_t *d5p)
{
  init_tab3(d3p);
  init_tab3(d5p);
  FILE *f = parfile("dangle", use_dna_params, use_enthalpy_params);
  char buf[MAXLINE+1];
  while (fgets(buf, MAXLINE, f)) {
    if (strlen(buf) >= MAXLINE)
      die("read_dangle: line too long");
    if (is_only_whitespace(buf))
      continue;
    look_for_line_containing(f, "5' --> 3'");
    read_next_line(f, buf);
    tab3_t *d = strchr(buf,'X') ? d3p : d5p;
    base_t a[4], b[4];
    read_four_bases(buf, a);
    read_next_line(f, buf);
    read_four_bases(buf, b);
    expect_line_containing(f, "3' <-- 5'");
    real_t val[16];
    read_next_values(f, val, 16);
    int i, j;
    for (i = 0; i < 4; i++)
      for (j = 0; j < 4; j++)
	(*d)[a[i]][b[i]][j] = val[4*i+j];
  }
  fclose(f);
}

static void read_int11_OLD(int use_dna_params, int use_enthalpy_params, tab6_t *t)
{
  init_tab6(t);
  FILE *f = parfile("int11", use_dna_params, use_enthalpy_params);
  look_for_line_containing(f, "5' --> 3'");
  char buf[MAXLINE+1];
  while (fgets(buf, MAXLINE, f)) {
    if (strlen(buf) >= MAXLINE)
      die("read_int11: line too long");
    if (is_only_whitespace(buf))
      continue;
    look_for_line_containing(f, "5' --> 3'");
    expect_line_containing(f, "X");
    base_t b1[12], b2[12];
    read_next_line(f, buf);
    read_twelve_bases(buf, b1);
    read_next_line(f, buf);
    read_twelve_bases(buf, b2);
    expect_line_containing(f, "Y");
    expect_line_containing(f, "3' <-- 5'");
    int i;
    for (i = 0; i < 4; i++) {
      real_t val[24];
      read_next_values(f, val, 24);
      int j, k;
      for (j = 0; j < 6; j++)
	for (k = 0; k < 4; k++)
	  (*t)[b1[2*j]][i][b1[2*j+1]][b2[2*j+1]][k][b2[2*j]] = val[4*j+k];
    }
  }
  fclose(f);
}

static void read_six_bases(const char *buf, base_t b[6]) 
{
  char a[6];
  if (sscanf(buf, " Y%c Y%c Y%c Y%c Y%c Y%c", 
	     &a[0], &a[1], &a[2], &a[3], &a[4], &a[5]) != 6)
    die("read_six_bases: error");
  int i;
  for (i = 0; i < 6; i++)
    b[i] = base_from_char(a[i]);
}

static void read_twelve_bases(const char *buf, base_t b[12]) 
{
  char a[12];
  if (sscanf(buf, " %c %c %c %c %c %c %c %c %c %c %c %c", 
	     &a[0], &a[1], &a[2], &a[3],
	     &a[4], &a[5], &a[6], &a[7],
	     &a[8], &a[9], &a[10], &a[11]) != 12)
    die("read_twelve_bases: error");
  int i;
  for (i = 0; i < 12; i++)
    b[i] = base_from_char(a[i]);
}

static void read_int21_OLD(int use_dna_params, int use_enthalpy_params, tab7_t *t)
{
  init_tab7(t);
  FILE *f = parfile("int21", use_dna_params,use_enthalpy_params);
  look_for_line_containing(f, "5' --> 3'");
  char buf[MAXLINE+1];
  while (fgets(buf, MAXLINE, f)) {
    if (strlen(buf) >= MAXLINE)
      die("read_int21: line too long");
    if (is_only_whitespace(buf))
      continue;
    look_for_line_containing(f, "5' --> 3'");
    expect_line_containing(f, "X");
    base_t b1[12], b2[12], b3[6];
    read_next_line(f, buf);
    read_twelve_bases(buf, b1);
    read_next_line(f, buf);
    read_twelve_bases(buf, b2);
    read_next_line(f, buf);
    read_six_bases(buf, b3);
    expect_line_containing(f, "3' <-- 5'");
    int i;
    for (i = 0; i < 4; i++) {
      real_t val[24];
      read_next_values(f, val, 24);
      int j, k;
      for (j = 0; j < 6; j++)
	for (k = 0; k < 4; k++)
	  (*t)[b1[2*j]][b2[2*j]][i][k][b3[j]][b1[2*j+1]][b2[2*j+1]] = val[4*j+k];
    }
  }
  fclose(f);
}

static void read_int22_OLD(int use_dna_params, int use_enthalpy_params, tab8_t *t)
{
  init_tab8(t);
  FILE *f = parfile("int22", use_dna_params, use_enthalpy_params);
  look_for_line_containing(f, "5' ------> 3'");
  char buf[MAXLINE+1];
  while (fgets(buf, MAXLINE, f)) {
    if (strlen(buf) >= MAXLINE)
      die("read_int22: line too long");
    if (is_only_whitespace(buf))
      continue;
    look_for_line_containing(f, "5' ------> 3'");
    char a[4];
    if (!(fgets(buf, MAXLINE, f) && sscanf(buf, " %c \\/ \\_/ %c", &a[0], &a[1]) == 2))
      die("read_int22: couldn't read first line");
    if (!(fgets(buf, MAXLINE, f) && sscanf(buf, " %c /\\  |  %c", &a[2], &a[3]) == 2))
      die("read_int22: couldn't read second line");
    expect_line_containing(f, "3' <------ 5'");
    int i, j;
    base_t b[4];
    for (i = 0; i < 4; i++)
      b[i] = base_from_char(a[i]);
    for (i = 0; i < 4; i++)
      for (j = 0; j < 4; j++) {
	real_t val[16];
	read_next_values(f, val, 16);
	int k, l;
	for (k = 0; k < 4; k++)
	  for (l = 0; l < 4; l++)
	    (*t)[b[0]][b[1]][b[2]][b[3]][i][k][j][l] = val[4*k+l];
      }
  }
  fclose(f);
}

#endif /* OLD_FILE_FORMAT */





////////////////////////////////////////////////////////////////////////////////
// FILE 6/11: param.h
// RELATIVE PATH: prna-cuda/param.h
////////////////////////////////////////////////////////////////////////////////

#ifndef PARAM_H
#define PARAM_H

#include "base.h"
#include "real.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const double T37;// = RCONST(310.15);
extern const double R;// = RCONST(1.987213e-3);//gas constant
extern const double RT;// = RCONST(1.987213e-3)*RCONST(310.15);;
#define LOOP_MIN 3
#define LOOP_MAX 30
#define LOOKUP_TABLE_MAX 120

typedef real_t tab3_t[NBASE][NBASE][NBASE];
typedef real_t tab4_t[NBASE][NBASE][NBASE][NBASE];
typedef real_t tab6_t[NBASE][NBASE][NBASE][NBASE][NBASE][NBASE];
typedef real_t tab7_t[NBASE][NBASE][NBASE][NBASE][NBASE][NBASE][NBASE];
//typedef real_t tab8_t[NBASE][NBASE][NBASE][NBASE][NBASE][NBASE][NBASE][NBASE];
typedef real_t tab8_t[5][5][5][5][5][5][5][5];

typedef struct param
{
  int use_dna_params;
  int use_enthalpy_params;
  real_t temperature;

  tab4_t coaxial;
  tab4_t coaxstack;
  tab4_t stack;
  tab4_t tstack;
  tab4_t tstackcoax;
  tab4_t tstackh;
  tab4_t tstacki;
  tab4_t tstacki1n;
  tab4_t tstacki23;
  tab4_t tstackm;

  real_t internal_loop_initiation[LOOP_MAX+1];
  real_t bulge_loop_initiation[LOOP_MAX+1];
  real_t hairpin_loop_initiation[LOOP_MAX+1];
  real_t Extrapolation_for_large_loops;
  real_t maximum_correction;
  real_t fm_array_first_element;
  real_t a, multibranched_loop_offset;
  real_t b, multibranched_loop_per_nuc_penalty;
  real_t c, multibranched_loop_helix_penalty;
  real_t a_2c, a_2b_2c;
  real_t terminal_AU_penalty;
  real_t bonus_for_GGG_hairpin;
  real_t c_hairpin_slope;
  real_t c_hairpin_intercept;
  real_t c_hairpin_of_3;
  real_t Bonus_for_Single_C_bulges_adjacent_to_C;

  int ntriloop;
  struct triloop_t { base_t seq[5]; real_t val; } triloop[LOOKUP_TABLE_MAX];
  int ntloop;
  struct tloop_t { base_t seq[6]; real_t val; } tloop[LOOKUP_TABLE_MAX];
  int nhexaloop;
  struct hexaloop_t { base_t seq[8]; real_t val; } hexaloop[LOOKUP_TABLE_MAX];

  tab3_t dangle_3p;
  tab3_t dangle_5p;

  tab6_t int11;
  tab8_t int22;
  tab7_t int21;
  
} *param_t;

void param_read_from_text(const char *path, param_t p, int use_dna_params, int use_enthapy_params);
void param_read_from_binary(const char *path, param_t p);
void param_save_to_binary(const char *path, const param_t p);
void param_show(const param_t p);
void param_read_alternative_temperature(const char *path, param_t p, 
                                        real_t temperature, int use_dna_params);
#ifdef __cplusplus
}
#endif

#endif /* PARAM_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 7/11: prna.cu
// RELATIVE PATH: prna-cuda/prna.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <ctype.h>
#include "cu.h"
#include "base.h"
#include "prna.h"
#include "util.h"
#include "param.h"


/* penalty for a helix terminated by a pair containing a U */
DEV static real_t terminal_U_penalty(const base_t *s, const int i, const int j, param_t p)
{
  return s[i] == U || s[j] == U ? p->terminal_AU_penalty : RCONST(0.);
}

DEV static real_t dangle_3p_energy(const base_t *s,
				   const int i,
				   const int j,
				   const int ip1,
                                   param_t p)
{
  return p->dangle_3p[s[i]][s[j]][s[ip1]] + terminal_U_penalty(s,i,j,p);
}

DEV static real_t dangle_5p_energy(const base_t *s,
				   const int i,
				   const int j,
				   const int jm1,
                                   param_t p)
{
  return p->dangle_5p[s[i]][s[j]][s[jm1]] + terminal_U_penalty(s,i,j,p);
}

DEV static real_t terminal_stack(const base_t *s,
		                 const int i,
				 const int j,
				 const int ip1,
				 const int jm1,
                                 param_t p)
{
  return p->tstack[s[i]][s[j]][s[ip1]][s[jm1]] + terminal_U_penalty(s,i,j,p);
}

DEV static real_t terminal_stack_multibranch(const base_t *s,
					     const int i,
					     const int j,
					     const int ip1,
					     const int jm1,
					     param_t p)
{
  return p->tstackm[s[i]][s[j]][s[ip1]][s[jm1]] + terminal_U_penalty(s,i,j,p);
}


DEV static const real_t *lookup_find(const base_t *s, const int d, param_t p)
{
  int i;
  switch (d) {
  case 3:
    for (i = 0; i < p->ntriloop; i++)
      if (sequences_match(s, p->triloop[i].seq, d+2))
	return &p->triloop[i].val;
    break;
  case 4:
    for (i = 0; i < p->ntloop; i++)
      if (sequences_match(s, p->tloop[i].seq, d+2))
	return &p->tloop[i].val;
    break;
  case 6:
    for (i = 0; i < p->nhexaloop; i++)
      if (sequences_match(s, p->hexaloop[i].seq, d+2))
	return &p->hexaloop[i].val;
    break;
  }
  return 0;
}

/***
 * Energy of a hairpin loop with d unpaired bases, d = j-i-1
 * s[i] is paired with s[j]
 * s[i+1] is mismatched with s[j-1]
 ***/
DEV static real_t hairpin_loop_energy(const base_t *s, 
				      const int i, 
				      const int j, 
				      const int d,
                                      param_t p)
{
  /* Lookup tables for special hairpin loops */
  const real_t *val;
  if ((val = lookup_find(&s[i],d,p)))
    return *val;
  
  /* Hairpin loop initiation penalty */
  real_t e;
  if (d > LOOP_MAX)
    e = p->hairpin_loop_initiation[LOOP_MAX] + p->Extrapolation_for_large_loops * 
      LOG((real_t) d / LOOP_MAX);
  else
    e = p->hairpin_loop_initiation[d];
  
  if (d == 3) {
    if (contains_only_base(C,d,&s[i+1]))
      e += p->c_hairpin_of_3;
    e += terminal_U_penalty(s,i,j,p);
  } else {
    e += p->tstackh[s[i]][s[j]][s[i+1]][s[j-1]];
    if (contains_only_base(C,d,&s[i+1]))
      e += p->c_hairpin_slope*d + p->c_hairpin_intercept;
  }
  
  if (s[i] == G && s[j] == U && i > 1 && s[i-1] == G && s[i-2] == G)
    e += p->bonus_for_GGG_hairpin;
  
  return e;
  
}

DEV static real_t real_min(real_t a, real_t b) { return a < b ? a : b; }

/***
 * Energy of an internal/bulge loop with d1, d2 unpaired bases,
 *   d1 = ip-i-1,  d2 = j-jp-1
 * s[i] is paired with s[j]
 * s[i+1] is mismatched sith s[j-1]
 * s[ip-1] is mismatched with s[jp+1]
 * s[ip] is paired with s[jp]
 ***/
DEV static real_t internal_loop_energy(const base_t *s,
				       const int i,
				       const int j,
				       const int ip,
				       const int jp,
				       const int d1,
				       const int d2,
                                       param_t p)
{
  /* Bulge loops */
  if (d1 == 0 || d2 == 0) {
    real_t e = p->bulge_loop_initiation[d1+d2]; 
    if (d1 == 1 || d2 == 1) { /* single-nucleotide bulge */
      e += p->stack[s[i]][s[j]][s[ip]][s[jp]];
      if ((d1 == 1 && s[i+1] == C && (s[i] == C || s[i+2] == C)) ||
          (d2 == 1 && s[j-1] == C && (s[j] == C || s[j-2] == C)))
        e += p->Bonus_for_Single_C_bulges_adjacent_to_C;
    } else {
      e += terminal_U_penalty(s,i,j,p);
      e += terminal_U_penalty(s,ip,jp,p);
    }
    return e;
  } 

  /* Small internal loops */
  if (d1 == 1 && d2 == 1)
    return p->int11[s[i]][s[i+1]][s[i+2]][s[j-2]][s[j-1]][s[j]];
  if (d1 == 2 && d2 == 2)
    return p->int22[s[i]][s[ip]][s[j]][s[jp]][s[i+1]][s[i+2]][s[j-1]][s[j-2]];
  if (d1 == 1 && d2 == 2)
    return p->int21[s[i]][s[j]][s[i+1]][s[j-1]][s[jp+1]][s[ip]][s[jp]];
  if (d1 == 2 && d2 == 1)
    return p->int21[s[jp]][s[ip]][s[jp+1]][s[ip-1]][s[i+1]][s[j]][s[i]];
  
  /* Larger internal loops */
  tab4_t *sp;
  if (d1 == 1 || d2 == 1)
    sp = &p->tstacki1n;
  else if ((d1 == 2 && d2 == 3) || (d1 == 3 && d2 == 2))
    sp = &p->tstacki23;
  else
    sp = &p->tstacki;
  return p->internal_loop_initiation[d1+d2] + 
    real_min(p->fm_array_first_element * abs(d1-d2), p->maximum_correction) +
    (*sp)[s[i]][s[j]][s[i+1]][s[j-1]] +
    (*sp)[s[jp]][s[ip]][s[jp+1]][s[ip-1]];
}

/* return -ln(e^-a + e^-b) */
DEV static real_t free_energy_sum(const real_t a, const real_t b)
{
  if (a < b)
    return a - LOG1P(EXP(a-b));
  else if (b < a)
    return b - LOG1P(EXP(b-a));
  else
    return a - LOG(2);
}

DEV static void free_energy_accumulate(real_t *a, const real_t b)
{
  *a = free_energy_sum(*a,b);
}

DEV HOST static int int_min(int a, int b) { return a < b ? a : b; }

DEV HOST static int ind(int i, int j, int n) 
{ 
  return i*n + j;
}

DEV HOST static int upper_triangle_index(int i, int j)
{
  return (j*(j-1))/2 + i;
}

DEV HOST inline static int can_pair(int i, int j, int n, const int *bcp)
{
    if (i>=0 && j<=n-1 && i != j && j>=0 && i<=n-1){
      if (i < j)
        return bcp[upper_triangle_index(i, j)];
      else
        return bcp[upper_triangle_index(j, i)];
    }
    else
      return 0;
}

DEV static int wrap(int i, int n)
{
  return i >= n ? i-n : i;
}

DEV static int is_exterior(int i, int j)
{
  return j < i;
}

DEV static int is_interior(int i, int j)
{
  return i < j;
}

DEV HOST real_t* array_val(real_t *__restrict a, int i, int j, int n, const int *__restrict bcp)
{
  return can_pair(i,j,n,bcp) ? &a[ind(i,j,n)] : 0;
}


#ifdef __CUDACC__
#define ISTART blockIdx.x
#define IINC gridDim.x
#else
#define ISTART 0
#define IINC 1
#endif

GLOBAL static void calc_hairpin_stack_exterior_multibranch
(const int d, 
 const int n, 
 const base_t *__restrict s, 
 const int *__restrict bcp, 
 real_t *__restrict v, 
 const real_t *__restrict x, 
 const real_t *__restrict w5, 
 const real_t *__restrict w3, 
 const param_t p)
{
  int i;
  for (i = ISTART; i < n; i += IINC) {
    const int jtmp = i+d+1;
    const int j = wrap(jtmp,n);
    if ((is_exterior(i,j) && i-j <= LOOP_MIN) || !can_pair(i,j,n,bcp))
      continue;
    real_t vij = INF;
    if (i != n-1 && j != 0) {
      /* hairpin loop */
      if (is_interior(i,j))
        vij = hairpin_loop_energy(s,i,j,d,p);
      /* stack */
      if (can_pair(i+1,j-1,n,bcp) && !(is_interior(i,j) && d <= LOOP_MIN-2))
        free_energy_accumulate(&vij, p->stack[s[i]][s[j]][s[i+1]][s[j-1]] + v[ind(i+1,j-1,n)]);
    }
    /* exterior loop */
    if (is_exterior(i,j)) {
      free_energy_accumulate(&vij, w3[i+1] + w5[j-1] + terminal_U_penalty(s,i,j,p));
      if (i != n-1)
        free_energy_accumulate(&vij, w3[i+2] + w5[j-1] + dangle_3p_energy(s,i,j,i+1,p));
      if (j != 0)
        free_energy_accumulate(&vij, w3[i+1] + w5[j-2] + dangle_5p_energy(s,i,j,j-1,p));
      if (i != n-1 && j != 0)
        free_energy_accumulate(&vij, w3[i+2] + w5[j-2] + terminal_stack(s,i,j,i+1,j-1,p));
    }
    /* multibranch loop */
    if (d > 2*LOOP_MIN + 3 && i != n-1 && j != 0) {
      free_energy_accumulate(&vij, x[ind((d-2)%5,i+1,n)] + terminal_U_penalty(s,i,j,p) + p->a + p->c);
      if (i != n-2)
        free_energy_accumulate(&vij, x[ind((d-3)%5,i+2,n)] + dangle_3p_energy(s,i,j,i+1,p) + p->a + p->b + p->c);
      if (j != 1)
        free_energy_accumulate(&vij, x[ind((d-3)%5,i+1,n)] + dangle_5p_energy(s,i,j,j-1,p) + p->a + p->b + p->c);
      if (i != n-2 && j != 1)
        free_energy_accumulate(&vij, x[ind((d-4)%5,i+2,n)] + terminal_stack_multibranch(s,i,j,i+1,j-1,p) + p->a + 2*p->b + p->c);
    }
    v[ind(i,j,n)] = vij;
  }
}


#ifdef __CUDACC__

#define NTHREAD 128
#define THREAD_X 8
#define THREAD_Y 16

#if THREAD_X*THREAD_Y != NTHREAD
#error THREAD_X * THREAD_Y must be equal to NTHREAD
#endif

DEV static void free_energy_reduce(real_t *x, int tid, int nt)
{
  __shared__ real_t buf[NTHREAD];
  buf[tid] = *x;
  for (nt /= 2, __syncthreads(); nt > 0; nt /= 2, __syncthreads())
    if (tid < nt)
      free_energy_accumulate(&buf[tid], buf[tid+nt]);
  if (tid == 0)
    *x = buf[0];
}

#endif /* __CUDACC__ */

GLOBAL static void calc_internal
(const int d,
 const int n,
 const base_t *__restrict s,
 const int *__restrict bcp,
 real_t *__restrict v,
 const param_t p)
{
  int i;
  for (i = ISTART; i < n; i += IINC) {
    const int jtmp = i+d+1;
    const int j = wrap(jtmp,n);
    if ((is_exterior(i,j) && i-j <= LOOP_MIN) ||
	(is_interior(i,j) && d <= LOOP_MIN+2) ||
	!can_pair(i,j,n,bcp))
      continue;
    real_t vij = INF;
#ifdef __CUDACC__
    const int d1start = threadIdx.x;
    const int d1inc = blockDim.x;
#else
    const int d1start = 0;
    const int d1inc = 1;
#endif
    const int dmax = int_min(LOOP_MAX, d-2);
    const int d1max = int_min(dmax, n-i-2);
    int d1;
    for (d1 = d1start; d1 <= d1max; d1 += d1inc) {
      const int ip = i+d1+1;
      const int d2max = int_min(dmax-d1, j-1);
#ifdef __CUDACC__
      const int d2start = d1 > 0 ? threadIdx.y : threadIdx.y + 1;
      const int d2inc = blockDim.y;
#else
      const int d2start = d1 > 0 ? 0 : 1;
      const int d2inc = 1;
#endif
      int d2;
      for (d2 = d2start; d2 <= d2max; d2 += d2inc) {
        const int jp = j-d2-1;
        if (can_pair(ip,jp,n,bcp))
          free_energy_accumulate(&vij, internal_loop_energy(s,i,j,ip,jp,d1,d2,p)
				 + v[ind(ip,jp,n)]);
      }
    }
#ifdef __CUDACC__
    const int tid = threadIdx.x * blockDim.y + threadIdx.y;
    free_energy_reduce(&vij, tid, blockDim.x*blockDim.y);
    if (tid != 0)
      continue;
#endif
    free_energy_accumulate(&v[ind(i,j,n)], vij);
  }
}

DEV static real_t coaxial_flush(const base_t *s,
				const int i,
				const int j,
				const int ip,
				const int jp,
                                param_t p)
{
  return terminal_U_penalty(s,i,j,p) + terminal_U_penalty(s,ip,jp,p) +
    p->coaxial[s[i]][s[j]][s[ip]][s[jp]];
}

DEV static real_t coaxial_mismatch1(const base_t *s,
				    const int i,
				    const int j,
				    const int ip,
				    const int jp,
                                    param_t p)
{
  return terminal_U_penalty(s,i,j,p) + terminal_U_penalty(s,ip,jp,p) +
    p->tstackcoax[s[j]][s[i]][s[j+1]][s[i-1]] +
    p->coaxstack[s[j+1]][s[i-1]][s[ip]][s[jp]];
}

DEV static real_t coaxial_mismatch2(const base_t *s,
				    const int i,
				    const int j,
				    const int ip,
				    const int jp,
                                    param_t p)
{
  return terminal_U_penalty(s,i,j,p) + terminal_U_penalty(s,ip,jp,p) +
    p->tstackcoax[s[jp]][s[ip]][s[jp+1]][s[ip-1]] +
    p->coaxstack[s[j]][s[i]][s[j+1]][s[jp+1]];
} 

GLOBAL static void calc_coaxial
(const int d, /* diagonal - length of bases in between i and j, exclusive */
 const int n,
 const base_t *__restrict s,
 const int *__restrict bcp,
 real_t *__restrict v,
 const real_t *__restrict y,
 const real_t *__restrict w5,
 const real_t *__restrict w3,
 const param_t p) 
{
  int i;
  for (i = ISTART; i < n; i += IINC) {
    const int jtmp = i+d+1;
    const int j = wrap(jtmp,n);
    if ((is_exterior(i,j) && i-j <= LOOP_MIN) || !can_pair(i,j,n,bcp))
      continue;
    const real_t *v1;
    real_t vij = INF;
    /* exterior */
    if (is_exterior(i,j)) {
      int k, kstart;
#ifdef __CUDACC__
      kstart = threadIdx.x;
      const int kinc = blockDim.x;
#else
      kstart = 0;
      const int kinc = 1;
#endif
      for (k = kstart; k < j - LOOP_MIN; k += kinc) {
	if ((v1 = array_val(v,k,j-1,n,bcp)))
	  free_energy_accumulate(&vij, w3[i+1] + w5[k-1] + coaxial_flush(s,k,j-1,j,i,p) + (*v1));
	if (j-2 >= 0) {
	  if (i < n-1 && (v1 = array_val(v,k,j-2,n,bcp)))
	    free_energy_accumulate(&vij, w3[i+2] + w5[k-1] + coaxial_mismatch2(s,k,j-2,j,i,p) + (*v1));
	  if ((v1 = array_val(v,k+1,j-2,n,bcp)))
	    free_energy_accumulate(&vij, w3[i+1] + w5[k-1] + coaxial_mismatch1(s,k+1,j-2,j,i,p) + (*v1));
	}
      }
#ifdef __CUDACC__
      kstart = i+LOOP_MIN+1 + threadIdx.x;
#else
      kstart = i+LOOP_MIN+1;
#endif
      for (k = kstart; k < n; k += kinc) {
	if ((v1 = array_val(v,i+1,k,n,bcp)))
	  free_energy_accumulate(&vij, w3[k+1] + w5[j-1] + coaxial_flush(s,j,i,i+1,k,p) + (*v1));
	if (j > 0 && (v1 = array_val(v,i+2,k,n,bcp)))
	  free_energy_accumulate(&vij, w3[k+1] + w5[j-2] + coaxial_mismatch1(s,j,i,i+2,k,p) + (*v1));
	if ((v1 = array_val(v,i+2,k-1,n,bcp)))
	  free_energy_accumulate(&vij, w3[k+1] + w5[j-1] + coaxial_mismatch2(s,j,i,i+2,k-1,p) + (*v1));
      }
    } /* end exterior */
    
    /* multibranch */
    if (d > 2*LOOP_MIN + 3 && i != n-1 && j != 0) { 
      int ktmp;
#ifdef __CUDACC__
      int ktmpstart = i+2 + threadIdx.x;
      const int ktmpinc = blockDim.x;
#else
      int ktmpstart = i+2;
      const int ktmpinc = 1;
#endif
      for (ktmp = ktmpstart; ktmp < jtmp-2; ktmp += ktmpinc) {
	const int k = wrap(ktmp,n);
	if (k != n-1) {
	  if ((v1 = array_val(v,i+1,k,n,bcp)))
	    free_energy_accumulate(&vij, coaxial_flush(s,j,i,i+1,k,p) + (*v1) + p->a_2c + 
				   y[ind(k+1,j-1,n)]);
	  if (ktmp+2 < jtmp-1 && i+1 != n-1 && k+1 != n-1 && (v1 = array_val(v,i+2,k,n,bcp))) {
	    const real_t tmp = (*v1) + p->a_2b_2c;
	    free_energy_accumulate(&vij, coaxial_mismatch2(s,j,i,i+2,k,p) + tmp + y[ind(k+2,j-1,n)]);
	    if (j != 1) {
	      free_energy_accumulate(&vij, coaxial_mismatch1(s,j,i,i+2,k,p) + tmp + y[ind(k+1,j-2,n)]);          
	    }
	  }
	}
      }
#ifdef __CUDACC__
      ktmpstart = i+3 + threadIdx.x;
#else
      ktmpstart = i+3;
#endif
      for (ktmp = ktmpstart; ktmp < jtmp-1; ktmp += ktmpinc) {
	const int k = wrap(ktmp,n);
	if (k != 0) {
	  if ((v1 = array_val(v,k,j-1,n,bcp)))
	    free_energy_accumulate(&vij, coaxial_flush(s,k,j-1,j,i,p) + (*v1) + p->a_2c + 
				   y[ind(i+1,k-1,n)]);
	  if (j != 1 && ktmp > i+3 && (v1 = array_val(v,k,j-2,n,bcp))) {
	    const real_t tmp = (*v1) + p->a_2b_2c;
	    if (k != 1)
	      free_energy_accumulate(&vij, coaxial_mismatch1(s,k,j-2,j,i,p) + tmp + y[ind(i+1,k-2,n)]);
	    if (i != n-2)
	      free_energy_accumulate(&vij, coaxial_mismatch2(s,k,j-2,j,i,p) + tmp + y[ind(i+2,k-1,n)]);
	  }
	}
      }
    } /* end multibranch */
#ifdef __CUDACC__
    free_energy_reduce(&vij, threadIdx.x, blockDim.x);
    if (threadIdx.x != 0)
      continue;
#endif
    free_energy_accumulate(&v[ind(i,j,n)], vij);
  } /* end loop over i */
} /* end calc_coaxial */

/***
 * For arrays w, wl, xl, two diagonals are stored.
 * Element i of the current diagonal - that is, w(i,j) -
 * is referenced as w[d%2][i].
 * Element i of the previous diagonal - that is, w(i,j-1) -
 * is referenced as w((d-1)%2,i)
 *
 * For array x, five diagonals are stored.
 * Similarly to w, x[ind(d%5,i,n)] refers to element i on
 * the current diagonal, and x[ind((d-k)%5,i,n)] to element i
 * on a previous diagonal d-k.   
 * Specifically:
 *
 * x(i,j)       --> x(d%5,i,n)
 * x(i+1,j,n)   --> x((d-1)%5,i+1)
 * x(i+1,j-1,n) --> x((d-2)%5,i+1)
 * x(i+2,j-1,n) --> x((d-3)%5,i+1)
 * x(i+1,j-2,n) --> x((d-3)%5,i+1)
 * x(i+2,j-2,n) --> x((d-4)%5,i+1)
 ***/

GLOBAL static void calc_wl
(const int d, /* diagonal - length of bases in between i and j, exclusive */
 const int n,
 const base_t *__restrict s,
 const int *__restrict bcp,
 real_t *__restrict v,
 real_t *__restrict z,
 real_t *__restrict wq,
 real_t *__restrict w,
 real_t *__restrict wl,
 const param_t p) 
{
  int i;

  for (i = ISTART; i < n; i += IINC) {
    const int jtmp = i+d+1;
    const int j = wrap(jtmp,n);
    if (is_exterior(i,j) && i-j <= LOOP_MIN)
      continue;
    real_t wqtmp = INF, wltmp = INF; 
    const real_t *v1;
    if ((v1 = array_val(v,i,j,n,bcp))) {
      const real_t tmp = (*v1) + terminal_U_penalty(s,i,j,p);
      free_energy_accumulate(&wqtmp, tmp);
      free_energy_accumulate(&wltmp, tmp + p->c);
    }
    if (i != n-1 && (v1 = array_val(v,i+1,j,n,bcp))) {
      const real_t tmp = (*v1) + dangle_5p_energy(s,j,i+1,i,p);
      free_energy_accumulate(&wqtmp, tmp);
      free_energy_accumulate(&wltmp, tmp + p->b + p->c);
    }
    if (j != 0 && (v1 = array_val(v,i,j-1,n,bcp))) {
      const real_t tmp = (*v1) + dangle_3p_energy(s,j-1,i,j,p);
      free_energy_accumulate(&wqtmp, tmp);
      free_energy_accumulate(&wltmp, tmp + p->b + p->c);
    }
    if (i != n-1 && j != 0 && (v1 = array_val(v,i+1,j-1,n,bcp))) {
      const real_t tmp = (*v1) + terminal_stack_multibranch(s,j-1,i+1,j,i,p);
      free_energy_accumulate(&wqtmp, tmp);
      free_energy_accumulate(&wltmp, tmp + 2*p->b + p->c);
    }
    if (is_interior(i,j))
      wq[upper_triangle_index(i,j)] = wqtmp;
    /* WL array */
    wl[ind(d%2,i,n)] = z[ind(i,j,n)] = wltmp;
    if (i != n-1 && d > 0)
      free_energy_accumulate(&wl[ind(d%2,i,n)], wl[ind((d-1)%2,i+1,n)] + p->b);
    /* W array */
    w[ind(d%2,i,n)] = wl[ind(d%2,i,n)];
    if (j != 0 && d > 0)
      free_energy_accumulate(&w[ind(d%2,i,n)], w[ind((d-1)%2,i,n)] + p->b);
  } /* end loop over i */
} /* end calc_wl */

GLOBAL static void calc_xl
(const int d, /* diagonal - length of bases in between i and j, exclusive */
 const int n,
 const real_t *__restrict z,
 const real_t *__restrict yl,
 real_t *__restrict xl)
{
  int i;
  for (i = ISTART; i < n; i += IINC) {
    const int jtmp = i+d+1;
    const int j = wrap(jtmp,n);
    if (is_exterior(i,j) && i-j <= LOOP_MIN)
      continue;
#ifdef __CUDACC__
    if (threadIdx.x == 0)
      xl[ind(d%2,i,n)] = INF;
#else
    xl[ind(d%2,i,n)] = INF;
#endif
    if (is_interior(i,j) && d <= 2*LOOP_MIN+1)
      continue;
#ifdef __CUDACC__
    const int kstart = i+1 + threadIdx.x;
    const int kinc = blockDim.x;
#else
    const int kstart = i+1;
    const int kinc = 1;
#endif
    int ktmp;
    real_t tmp = INF;
    for (ktmp = kstart; ktmp < jtmp-1; ktmp += kinc) {
      if (ktmp != n-1) {
	const int k = wrap(ktmp,n);     
	free_energy_accumulate(&tmp, z[ind(i,k,n)] + yl[ind(k+1,j,n)]);	  
      }
    }
#ifdef __CUDACC__
    free_energy_reduce(&tmp, threadIdx.x, blockDim.x);
    if (threadIdx.x != 0)
      continue;
#endif
    free_energy_accumulate(&xl[ind(d%2,i,n)], tmp);
  } /* end loop over i */
} /* end calc_xl */

GLOBAL static void calc_z
(const int d, /* diagonal - length of bases in between i and j, exclusive */
 const int n,
 const base_t *__restrict s,
 const int *__restrict bcp,
 real_t *__restrict v,
 real_t *__restrict z,
 real_t *__restrict xl,
 real_t *__restrict wq,
 const param_t p) 
{
  int i;
  for (i = ISTART; i < n; i += IINC) {
    const int jtmp = i+d+1;
    const int j = wrap(jtmp,n);
    if ((is_exterior(i,j) && i-j <= LOOP_MIN) ||
	(is_interior(i,j) && d <= 2*LOOP_MIN+1))
      continue;
#ifdef __CUDACC__
    const int kstart = i+LOOP_MIN+1 + threadIdx.x;
    const int kinc = blockDim.x;
#else
    const int kstart = i+LOOP_MIN+1;
    const int kinc = 1;
#endif
    int ktmp;
    real_t tmp1 = INF, tmp2 = INF;
    for (ktmp = kstart; ktmp < jtmp-LOOP_MIN-1; ktmp += kinc) {
      const int k = wrap(ktmp,n);
      if (k == n-1)
	continue;
      real_t *v1, *v2;
      if ((v1 = array_val(v,i,k,n,bcp)) && (v2 = array_val(v,k+1,j,n,bcp)))
	free_energy_accumulate(&tmp1, (*v1) + (*v2) + coaxial_flush(s,i,k,k+1,j,p));
      if (j == 0 || k+1 == n-1)
	continue;
      if (i != n-1 && (v1 = array_val(v,i+1,k,n,bcp)) && (v2 = array_val(v,k+2,j,n,bcp)))
	free_energy_accumulate(&tmp2, (*v1) + (*v2) + coaxial_mismatch1(s,i+1,k,k+2,j,p));
      if ((v1 = array_val(v,i,k,n,bcp)) && (v2 = array_val(v,k+2,j-1,n,bcp)))
	free_energy_accumulate(&tmp2, (*v1) + (*v2) + coaxial_mismatch2(s,i,k,k+2,j-1,p));
    }
#ifdef __CUDACC__
    free_energy_reduce(&tmp1, threadIdx.x, blockDim.x);
    free_energy_reduce(&tmp2, threadIdx.x, blockDim.x);
    if (threadIdx.x != 0)
      continue;
#endif
    if (is_interior(i,j))
      free_energy_accumulate(&wq[upper_triangle_index(i,j)], free_energy_sum(tmp1,tmp2));
    const real_t wcoax = free_energy_sum(tmp1 + 2*p->c, tmp2 + 2*p->b + 2*p->c);
    free_energy_accumulate(&z[ind(i,j,n)], wcoax);
    free_energy_accumulate(&xl[ind(d%2,i,n)], wcoax);
  } /* end loop over i */
} /* end calc_z */

GLOBAL static void calc_x
(const int d, /* diagonal - length of bases in between i and j, exclusive */
 const int n,
 real_t *__restrict yl,
 real_t *__restrict y,
 const real_t *__restrict w,
 const real_t *__restrict wl,
 real_t *__restrict xl,
 real_t *__restrict x,
 const param_t p) 
{
  int i;
  for (i = ISTART; i < n; i += IINC) {
    const int jtmp = i+d+1;
    const int j = wrap(jtmp,n);
    if (is_exterior(i,j) && i-j <= LOOP_MIN)
      continue;
    x[ind(d%5,i,n)] = INF;
    if (d > 2*LOOP_MIN+1 || is_exterior(i,j)) {
      if (i != n-1)
	free_energy_accumulate(&xl[ind(d%2,i,n)], xl[ind((d-1)%2,i+1,n)] + p->b);
      /* x array */
      x[ind(d%5,i,n)] = xl[ind(d%2,i,n)];
      if (j != 0)
	free_energy_accumulate(&x[ind(d%5,i,n)], x[ind((d-1)%5,i,n)] + p->b);
    }
    yl[ind(i,j,n)] = free_energy_sum(wl[ind(d%2,i,n)], xl[ind(d%2,i,n)]);
    y[ind(i,j,n)] = free_energy_sum(w[ind(d%2,i,n)], x[ind(d%5,i,n)]);
  } /* end loop over i */
} /* end calc_x */

GLOBAL static void init_w5_and_w3(int n, real_t *w5, real_t *w3)
{
  w5[-1] = w5[0] = w3[n-1] = w3[n] = 0;
}

GLOBAL static void calc_w5_and_w3(
  const int d, 
  const int n, 
  real_t *__restrict w5,
  real_t *__restrict w3,
  const real_t *__restrict wq)
{
#ifdef __CUDACC__
  const int istart = threadIdx.x;
  const int iinc = blockDim.x;
#else
  const int istart = 0;
  const int iinc = 1;
#endif
  real_t w5tmp = INF, w3tmp = INF;
  int i;
  for (i = istart; i + LOOP_MIN <= d; i += iinc) {
    free_energy_accumulate(&w5tmp, w5[i-1] + wq[upper_triangle_index(i,d+1)]);
    free_energy_accumulate(&w3tmp, w3[n-i] + wq[upper_triangle_index(n-d-2,n-i-1)]);
  }
#ifdef __CUDACC__
  free_energy_reduce(&w5tmp, threadIdx.x, blockDim.x);
  free_energy_reduce(&w3tmp, threadIdx.x, blockDim.x);
  if (threadIdx.x != 0)
    return;
#endif
  w5[d+1] = w5[d];
  w3[n-d-2] = w3[n-d-1];
  free_energy_accumulate(&w5[d+1], w5tmp);
  free_energy_accumulate(&w3[n-d-2], w3tmp);
} /* end calc_w5_and_w3 */

prna_t prna_new(const char *s, param_t par, int quiet, int *base_cp)
{
  prna_t p = (prna_t) safe_malloc(sizeof(struct prna));
  memset(p, 0, sizeof(struct prna));

  const int n = p->n = strlen(s);
  printf("sequence length = %d\n", n);

  p->seq = (base_t *) safe_malloc(n*sizeof(base_t));
  p->base_can_pair = base_cp;
  sequence_from_string(p->seq, s);
  p->v = (real_t *) safe_malloc(n*n*sizeof(real_t));
  p->w5 = (real_t *) safe_malloc((n+1)*sizeof(real_t)) + 1;
  p->w3 = (real_t *) safe_malloc((n+1)*sizeof(real_t));
   
  real_t *z, *yl, *y, *wq, *w, *wl, *xl, *x;

#ifdef __CUDACC__ /* do multithreaded fill on GPU */
  printf("Performing Calculation on GPU\n");
  real_t *v, *w5, *w3;
  
#define ALLOC(a,sz) CU(cudaMalloc(&a,(sz)*sizeof(real_t)))
  
  ALLOC(v,n*n);
  ALLOC(w5,n+1);
  w5++;
  ALLOC(w3,n+1);
  ALLOC(z,n*n);
  ALLOC(yl,n*n);
  ALLOC(y,n*n);
  ALLOC(wq,n*(n-1)/2);
  ALLOC(w,2*n);
  ALLOC(wl,2*n);
  ALLOC(xl,2*n);
  ALLOC(x,5*n);

  param_t dev_par;
  CU(cudaMalloc(&dev_par, sizeof(struct param)));
  CU(cudaMemcpy(dev_par, par, sizeof(struct param), cudaMemcpyHostToDevice));
  
  base_t *dev_s;
  CU(cudaMalloc(&dev_s,n*sizeof(base_t)));
  CU(cudaMemcpy(dev_s, p->seq, n*sizeof(base_t), cudaMemcpyHostToDevice));

  int *dev_bcp;
  CU(cudaMalloc(&dev_bcp,(n*(n-1)/2)*sizeof(int)));
  CU(cudaMemcpy(dev_bcp, p->base_can_pair, (n*(n-1)/2)*sizeof(int), cudaMemcpyHostToDevice));

  init_w5_and_w3<<<1,1>>>(n,w5,w3);

  for (int d = 0; d < n-1; d++) {

    calc_hairpin_stack_exterior_multibranch<<<n,1>>>(d, n, dev_s, dev_bcp, v, x, w5, w3, dev_par);

    calc_internal<<<n,dim3(THREAD_X,THREAD_Y,1)>>>(d, n, dev_s, dev_bcp, v, dev_par);

    calc_coaxial<<<n,NTHREAD>>>(d, n, dev_s, dev_bcp, v, y, w5, w3, dev_par);

    calc_wl<<<n,1>>>(d, n, dev_s, dev_bcp, v, z, wq, w, wl, dev_par);

    calc_xl<<<n,NTHREAD>>>(d, n, z, yl, xl);

    calc_z<<<n,NTHREAD>>>(d, n, dev_s, dev_bcp, v, z, xl, wq, dev_par);

    calc_x<<<n,1>>>(d, n, yl, y, w, wl, xl, x, dev_par);
    
    calc_w5_and_w3<<<1,NTHREAD>>>(d, n, w5, w3, wq);
    
  }
  
  CU(cudaMemcpy(p->v, v, n*n*sizeof(base_t), cudaMemcpyDeviceToHost));  
  CU(cudaMemcpy(p->w5 - 1, w5 - 1, (n+1)*sizeof(base_t), cudaMemcpyDeviceToHost));  
  CU(cudaMemcpy(p->w3, w3, (n+1)*sizeof(base_t), cudaMemcpyDeviceToHost));  
  
  CU(cudaFree(v));
  CU(cudaFree(w5 - 1));
  CU(cudaFree(w3));
  CU(cudaFree(z));
  CU(cudaFree(yl));
  CU(cudaFree(y));
  CU(cudaFree(wq));
  CU(cudaFree(w));
  CU(cudaFree(wl));
  CU(cudaFree(xl));
  CU(cudaFree(x));
  CU(cudaFree(dev_par));    
  CU(cudaFree(dev_s));
  CU(cudaFree(dev_bcp));

#else /* do serial fill on CPU */

#define ALLOC(a,sz) a = (real_t *) safe_malloc((sz)*sizeof(real_t))

  printf("Performing Calculations on CPU\n");
  ALLOC(z,n*n);
  ALLOC(yl,n*n);
  ALLOC(y,n*n);
  ALLOC(wq,n*(n-1)/2);
  ALLOC(w,2*n);
  ALLOC(wl,2*n);
  ALLOC(xl,2*n);
  ALLOC(x,5*n);

  init_w5_and_w3(n,p->w5,p->w3);

  int d;
  for (d = 0; d < n-1; d++) {
    calc_hairpin_stack_exterior_multibranch(d, n, p->seq, p->base_can_pair, p->v, x, p->w5, p->w3, par);
    calc_internal(d, n, p->seq, p->base_can_pair, p->v, par);
    calc_coaxial(d, n, p->seq, p->base_can_pair, p->v, y, p->w5, p->w3, par);
    calc_wl(d, n, p->seq, p->base_can_pair, p->v, z, wq, w, wl, par);
    calc_xl(d, n, z, yl, xl);
    calc_z(d, n, p->seq, p->base_can_pair, p->v, z, xl, wq, par);
    calc_x(d, n, yl, y, w, wl, xl, x, par);
    calc_w5_and_w3(d, n, p->w5, p->w3, wq);
  }
   
  free(z);    
  free(yl);
  free(y);
  free(wq);
  free(w);
  free(wl);
  free(xl);
  free(x);
#endif /* __CUDACC__ */

  return p;


} /* end prna_new */

void prna_delete(prna_t p)
{
  if (p) {
    if (p->seq)
      free(p->seq);
    if (p->v)
      free(p->v);
    if (p->w5 - 1)
      free(p->w5 - 1);
    if (p->w3)
      free(p->w3);
    free(p);
  }
}

#define SHOWARR(a)	 \
  if (p->a) {		      \
    int i, j;	      \
    for (i = 0; i < n; i++) { \
      printf("%s%4d: ",#a,i+1);				\
      for (j = 0; j < n; j++) {				\
	const real_t *aij = array_val(p->a,i,j,n,bcp);	\
	printf(RF" ", aij ? (*aij)*RT : INF);	\
      }								\
      printf("\n");						\
    }								\
  }

#define SHOW(a)							\
  if (p->a) {								\
    int i;								\
    printf("%s: ",#a);							\
    for (i = 0; i < n; i++)						\
      printf(RF" ", p->a[i] * RT);				\
    printf("\n");							\
  }									\
  
void prna_show(const prna_t p)
{
  int i, n = p->n;
  const base_t *s = p->seq;
  const int *bcp = p->base_can_pair;
  printf("n: %d\n", n);
  printf("seq: ");
  for (i = 0; i < n; i++)
    printf("%c", base_as_char(s[i]));
  printf("\n");
  SHOWARR(v);
  SHOW(w5);
  SHOW(w3);
}

static real_t free_energy_of_pair(const prna_t p, int i, int j)
{
  const int n = p->n;
  //const base_t *s = p->seq;
  const int *bcp = p->base_can_pair;
  if (can_pair(i,j,n,bcp)){
    return *array_val(p->v,i,j,n,bcp) + *array_val(p->v,j,i,n,bcp) - p->w3[0];
  }
  else
    return INF;
}

real_t probability_of_pair(const prna_t p, int i, int j)
{
  return exp(-free_energy_of_pair(p,i,j));
}

real_t get_v_array(const prna_t p, int i, int j)
{
  const int n = p->n;
  const int *bcp = p->base_can_pair;
  
  if (can_pair(i,j,n,bcp)){
    return *array_val(p->v,i,j,n,bcp);
  }
  else
    return -INF;
}

real_t get_w3_array(const prna_t p, int i)
{
  return p->w3[i];
}

real_t get_w5_array(const prna_t p, int i)
{
  return p->w5[i];
}

void prna_write_neg_log10_probabilities(const prna_t p, const char *fn)
{
  FILE *f = safe_fopen(fn,"w");
  int i, j;
  fprintf(f,"%d\n%-8s%-8s-log10(probability)\n",p->n,"i","j");
  for (i = 0; i < p->n; i++)
    for (j = i+1; j < p->n; j++)
      if (can_pair(i,j,p->n,p->base_can_pair))
	fprintf(f,"%-8d%-8d" RF "\n", i+1, j+1,
	        free_energy_of_pair(p,i,j)/LOG(10));
  fclose(f);
}

void prna_write_probability_matrix(const prna_t p, const char *fn)
{
  FILE *f = safe_fopen(fn,"w");
  const int n = p->n;
  //const base_t *s = p->seq;
  const int *bcp = p->base_can_pair;
  int i, j;
  for (i = 0; i < n; i++) {
    for (j = 0; j < n; j++)
      fprintf(f,RF" ", 
	      can_pair(i,j,n,bcp) ? probability_of_pair(p,i,j) : 0);
    fprintf(f,"\n");
  }
  fclose(f);
}

static void write_ct_structure(FILE *f, const char *s, int n, const int *pair)
{
  char fmt[256];
  sprintf(fmt,"%d",n);
  int ns = strlen(fmt)+1;
  if (ns < 5)
    ns = 5;
  sprintf(fmt,"%%%dd",ns);
  int i;
  for (i = 0; i < n; i++) {
    fprintf(f,fmt,i+1);
    fprintf(f,"%2c   ",s[i]);
    fprintf(f,fmt,i);
    fprintf(f,fmt,i == n-1 ? 0 : i+2);
    fprintf(f,fmt,pair[i] == i ? 0 : pair[i]+1);
    fprintf(f,fmt,i+1);
    fprintf(f,"\n");
  }
}

static void unpair(int *pair, int i)
{
  const int j = pair[i];
  pair[i] = i;
  pair[j] = j;
}

static int is_paired(const int *pair, int i)
{
  return pair[i] != i;
}
       
static void remove_helices_shorter_than(int min_helix_length, int *pair, int n)
{
  int i;
  for (i = 0; i < n-2; i++) {
    int j = pair[i];
    if (j <= i)
      continue;
    int npair = 1;
    while (pair[i+1] == j-1 || pair[i+2] == j-1 || pair[i+1] == j-2) {
      if (pair[i+1] == j-1)
	;
      else if (pair[i+2] == j-1) {
	if (is_paired(pair,i+1))
	  unpair(pair,i+1);
	i++;
      } else
	j--;
      i++;
      j--;
      npair++;
    }
    if (npair < min_helix_length) {
      unpair(pair,i);
      if (i >= 2) {
	while (pair[i-1] == j+1 || pair[i-2] == j+1 || pair[i-1] == j+2) {
	  if (pair[i-1] == j+1)
	    unpair(pair,i-1);
	  else if (pair[i-2] == j+1) {
	    unpair(pair,i-2);
	    i--;
	  } else {
	    unpair(pair,i-1);
	    j++;
	  }
	  i--;
	  j++;
	}
      } else if (i == 1) {
	while (pair[i-1] == j+1 || pair[i-1] == j+2) {
	  if (pair[i-1] == j+1)
	    unpair(pair,i-1);
	  else {
	    unpair(pair,i-1);
	    j++;
	  }
	  i--;
	  j++;
	}
      }
    }
  }
} /* end remove_helices_shorter_than */

void prna_write_probknot(const prna_t p, const char *fn, const char *s, int min_helix_length)
{
  const int n = p->n;
  int *pair = (int *) safe_malloc(n*sizeof(int));
  int i;
  for (i = 0; i < n; i++) {
    pair[i] = i; /* unpaired */
    int j;
    for (j = 0; j < n; j++)
      if (free_energy_of_pair(p,i,j) < free_energy_of_pair(p,i,pair[i]))
	      pair[i] = j;
  }
  for (i = 0; i < n; i++)
    if (pair[pair[i]] != i)
      pair[i] = i; /* unpaired */
  if (min_helix_length > 1)
    remove_helices_shorter_than(min_helix_length,pair,n);
  /* write the structure */
  if (fn) {
    FILE *f = safe_fopen(fn,"w");
    write_ct_structure(f,s,n,pair);
    fclose(f);
  } else {
    write_ct_structure(stdout,s,n,pair);
  }
  free(pair);
}

int *generate_bcp(const char *s)
{
  int length = strlen(s);
  int i, j;
  
  int *base_cp = (int *) safe_malloc((length*(length-1)/2)*sizeof(int));
  
  base_t *seq = (base_t *) safe_malloc(length*sizeof(base_t));
  sequence_from_string(seq, s);

  for (i=0; i<length; i++){
    for (j=i+1; j<length; j++){
      if ((j-i < LOOP_MIN+1) || !isupper(s[i]) || !isupper(s[j])){
        base_cp[(j*(j-1))/2 + i]=0;
      }
      else{
          base_cp[upper_triangle_index(i,j)]=is_canonical_pair(seq[i],seq[j]) && ((i > 0 && j < length-1 && is_canonical_pair(seq[i-1],seq[j+1]))
            || (j-i>=LOOP_MIN+3 && is_canonical_pair(seq[i+1],seq[j-1])));
      }
    }
  }

  return base_cp;
} 



////////////////////////////////////////////////////////////////////////////////
// FILE 8/11: prna.h
// RELATIVE PATH: prna-cuda/prna.h
////////////////////////////////////////////////////////////////////////////////

#ifndef PRNA_H
#define PRNA_H

#include "param.h"

#ifdef __cplusplus
extern "C" {
#endif
struct prna
{
  int n; /* number of bases */
  base_t *seq;  /* sequence */
  int *base_can_pair; /* ?? (or is it constrained not to pair) */
  real_t *v; /* n x n array */
  real_t *w5, *w3; /* n elements */
};
  typedef struct prna *prna_t;
  prna_t prna_new(const char *s, param_t par, int quiet, int *base_cp);
  void prna_delete(prna_t);
  void prna_show(const prna_t);
  void prna_write_neg_log10_probabilities(const prna_t, const char *fn);
  void prna_write_probability_matrix(const prna_t, const char *fn);
  void prna_write_probknot(const prna_t, const char *fn, const char *s, int min_helix_length);
  DEV HOST real_t* array_val(real_t *a, int i, int j, int n, const int *bcp);
  real_t probability_of_pair(const prna_t p, int i, int j);
  
  int *generate_bcp(const char *s);

  real_t get_v_array(const prna_t p, int i, int j);
  real_t get_w3_array(const prna_t p, int i);
  real_t get_w5_array(const prna_t p, int i);

#ifdef __cplusplus
}
#endif

#endif /* PRNA_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 9/11: real.h
// RELATIVE PATH: prna-cuda/real.h
////////////////////////////////////////////////////////////////////////////////

#ifndef REAL_H
#define REAL_H

#include <math.h>
#if defined FLOAT

typedef float real_t;
#define RF "%.6g"
#define RCONST(x) x
#define ALMOST_ZERO RCONST(1e-7)
#define STR_TO_REAL(x,y) strtof(x,y)
#define MATHFN(x) x##f

#elif defined DOUBLE

typedef double real_t;
#define RF "%.14lg"
#define RCONST(x) x
#define ALMOST_ZERO RCONST(1e-15)
#define STR_TO_REAL(x,y) strtod(x,y)
#define MATHFN(x) x

#elif defined LONG_DOUBLE

typedef long double real_t;
#define RF "%.18Lg"
#define RCONST(x) x##L
#define ALMOST_ZERO RCONST(1e-19)
#define STR_TO_REAL(x,y) strtold(x,y)
#define MATHFN(x) x##l

#else

#error Must define one of FLOAT, DOUBLE, or LONG_DOUBLE

#endif

#define LOG MATHFN(log)
#define EXP MATHFN(exp)
#define LOG1P MATHFN(log1p)
#define COS MATHFN(cos)
#define SIN MATHFN(sin)
#define SQRT MATHFN(sqrt)
#define RINT MATHFN(rint)
#define FABS MATHFN(fabs)
#define HALF RCONST(0.5)
#define PI RCONST(3.1415926535897932384626433832795029)
#define INF (-LOG(0))
#define NOT_A_NUMBER (LOG(-1))

static inline real_t sq(real_t x) { return x*x; }

#endif /* REAL_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 10/11: util.c
// RELATIVE PATH: prna-cuda/util.c
////////////////////////////////////////////////////////////////////////////////

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdarg.h>
#include <ctype.h>
#include "util.h"

void die(const char *fmt, ...)
{
  va_list argp;
  va_start(argp, fmt);
  char *ret;
  vasprintf(&ret, fmt, argp);
  va_end(argp);
  fprintf(stderr, "%s\n", ret);
  free(ret);
  exit(1);
}

void *safe_malloc(size_t size)
{
  void *p = malloc(size);
  if (!p)
    die("safe_malloc: could not allocate %lu bytes", size);
  return p;
}

FILE *safe_fopen(const char *path, const char *mode)
{
  FILE *f = fopen(path,mode);
  if (!f)
    die("safe_fopen: could not open file \'%s\'", path);
  return f;
}

int end_of_file(FILE *f)
{
  int c = fgetc(f);
  if (c == EOF)
    return 1;
  ungetc(c, f);
  return 0;
}

int isdigits(const char *s)
{
  for ( ; *s; s++)
    if (!isdigit(*s))
      return 0;
  return 1;
}

int string_begins_with(const char *buf, const char *start)
{
  return !strncmp(buf, start, strlen(start));
}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/11: util.h
// RELATIVE PATH: prna-cuda/util.h
////////////////////////////////////////////////////////////////////////////////

#ifndef UTIL_H
#define UTIL_H

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

void die(const char *s, ...);
void *safe_malloc(size_t size);
FILE *safe_fopen(const char *path, const char *mode);
int end_of_file(FILE *f);
int isdigits(const char *);
int string_begins_with(const char *buf, const char *start);
  
#ifdef __cplusplus
}
#endif

#endif /* UTIL_H */


