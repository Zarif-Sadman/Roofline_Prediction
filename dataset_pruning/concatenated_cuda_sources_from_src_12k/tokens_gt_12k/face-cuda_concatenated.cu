================================================================================
PROGRAM: face-cuda
SOURCE FILES: 8
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/8: haar.cu
// RELATIVE PATH: face-cuda/haar.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 * In other words, you are welcome to use, share and improve this program.
 * You are forbidden to forbid anyone else to use, share and improve
 * what you give them.   Happy coding!
 */

#include <stdio.h>
#include <assert.h>
#include <cuda.h>
#include "haar.h"
#include "image.h"
#include "stdio-wrapper.h"

/* TODO: use matrices */
/* classifier parameters */
/************************************
 * Notes:
 * To paralleism the filter,
 * these monolithic arrays may
 * need to be splitted or duplicated
 ***********************************/
static int *stages_array;
static int *rectangles_array;
static int *weights_array;
static int *alpha1_array;
static int *alpha2_array;
static int *tree_thresh_array;
static int *stages_thresh_array;
static int **scaled_rectangles_array;

int clock_counter = 0;
float n_features = 0;

int iter_counter = 0;

/* compute integral images */
void integralImages( MyImage *src, MyIntImage *sum, MyIntImage *sqsum );

/* scale down the image */
void ScaleImage_Invoker( myCascade* _cascade, float _factor, int sum_row, int sum_col, std::vector<MyRect>& _vec);

/* compute scaled image */
void nearestNeighbor (MyImage *src, MyImage *dst);

/* rounding function */
inline int myRound( float value )
{
  return (int)(value + (value >= 0 ? 0.5 : -0.5));
}

/*******************************************************
 * Function: detectObjects
 * Description: It calls all the major steps
 ******************************************************/

std::vector<MyRect> detectObjects(
  MyImage* _img, MySize minSize, MySize maxSize, myCascade* cascade,
  float scaleFactor, int minNeighbors, int total_nodes)
{
  /* group overlaping windows */
  const float GROUP_EPS = 0.4f;
  /* pointer to input image */
  MyImage *img = _img;
  /***********************************
   * create structs for images
   * see haar.h for details 
   * img1: normal image (unsigned char)
   * sum1: integral image (int)
   * sqsum1: square integral image (int)
   **********************************/
  MyImage image1Obj;
  MyIntImage sum1Obj;
  MyIntImage sqsum1Obj;
  /* pointers for the created structs */
  MyImage *img1 = &image1Obj;
  MyIntImage *sum1 = &sum1Obj;
  MyIntImage *sqsum1 = &sqsum1Obj;

  /********************************************************
   * allCandidates is the preliminaray face candidate,
   * which will be refined later.
   *
   * std::vector is a sequential container 
   * http://en.wikipedia.org/wiki/Sequence_container_(C++) 
   *
   * Each element of the std::vector is a "MyRect" struct 
   * MyRect struct keeps the info of a rectangle (see haar.h)
   * The rectangle contains one face candidate 
   *****************************************************/
  std::vector<MyRect> allCandidates;

  /* scaling factor */
  float factor;

  /* maxSize */
  if( maxSize.height == 0 || maxSize.width == 0 )
  {
    maxSize.height = img->height;
    maxSize.width = img->width;
  }

  /* window size of the training set */
  MySize winSize0 = cascade->orig_window_size;

  /* malloc for img1: unsigned char */
  createImage(img->width, img->height, img1);
  /* malloc for sum1: unsigned char */
  createSumImage(img->width, img->height, sum1);
  /* malloc for sqsum1: unsigned char */
  createSumImage(img->width, img->height, sqsum1);

  /* initial scaling factor */
  factor = 1;

#ifdef GPU
  int *d_rectangles_array;
  cudaMalloc((void**)&d_rectangles_array, sizeof(int)*total_nodes*12);
  cudaMemcpy(d_rectangles_array, rectangles_array, sizeof(int)*total_nodes*12, cudaMemcpyHostToDevice);
#endif

  /* iterate over the image pyramid */
  for( factor = 1; ; factor *= scaleFactor )
  {
    /* iteration counter */
    iter_counter++;

    /* size of the image scaled up */
    MySize winSize = { myRound(winSize0.width*factor), myRound(winSize0.height*factor) };

    /* size of the image scaled down (from bigger to smaller) */
    MySize sz = { static_cast<int>( img->width/factor ), static_cast<int>( img->height/factor ) };

    /* difference between sizes of the scaled image and the original detection window */
    MySize sz1 = { sz.width - winSize0.width, sz.height - winSize0.height };

    /* if the actual scaled image is smaller than the original detection window, break */
    if( sz1.width < 0 || sz1.height < 0 )
      break;

    /* if a minSize different from the original detection window is specified, continue to the next scaling */
    if( winSize.width < minSize.width || winSize.height < minSize.height )
      continue;

    /*************************************
     * Set the width and height of 
     * img1: normal image (unsigned char)
     * sum1: integral image (int)
     * sqsum1: squared integral image (int)
     * see image.c for details
     ************************************/
    setImage(sz.width, sz.height, img1);
    setSumImage(sz.width, sz.height, sum1);
    setSumImage(sz.width, sz.height, sqsum1);

    /***************************************
     * Compute-intensive step:
     * building image pyramid by downsampling
     * downsampling using nearest neighbor
     **************************************/
    nearestNeighbor(img, img1);

    /***************************************************
     * Compute-intensive step:
     * At each scale of the image pyramid,
     * compute a new integral and squared integral image
     ***************************************************/
    integralImages(img1, sum1, sqsum1);

    /* sets images for haar classifier cascade */
    /**************************************************
     * Note:
     * Summing pixels within a haar window is done by
     * using four corners of the integral image:
     * http://en.wikipedia.org/wiki/Summed_area_table
     * 
     * This function loads the four corners,
     * but does not do compuation based on four coners.
     * The computation is done next in ScaleImage_Invoker
     *************************************************/
    setImageForCascadeClassifier(cascade, sum1, sqsum1, 
                                 #ifdef GPU
                                 d_rectangles_array, 
                                 #endif
                                 total_nodes);

    /* print out for each scale of the image pyramid */
    printf("detecting faces, iter := %d\n", iter_counter);

    /****************************************************
     * Process the current scale with the cascaded fitler.
     * The main computations are invoked by this function.
     * Optimization oppurtunity:
     * the same cascade filter is invoked each time
     ***************************************************/
    ScaleImage_Invoker(cascade, factor, sum1->height, sum1->width,
        allCandidates);
  } /* end of the factor loop, finish all scales in pyramid*/

  if( minNeighbors != 0)
  {
    groupRectangles(allCandidates, minNeighbors, GROUP_EPS);
  }

  freeImage(img1);
  freeSumImage(sum1);
  freeSumImage(sqsum1);
#ifdef GPU
  cudaFree(d_rectangles_array);
#endif
  return allCandidates;
}

/***********************************************
 * Note:
 * The int_sqrt is softwar integer squre root.
 * GPU has hardware for floating squre root (sqrtf).
 * In GPU, it is wise to convert an int variable
 * into floating point, and use HW sqrtf function.
 * More info:
 * http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#standard-functions
 **********************************************/
/*****************************************************
 * The int_sqrt is only used in runCascadeClassifier
 * If you want to replace int_sqrt with HW sqrtf in GPU,
 * simple look into the runCascadeClassifier function.
 *****************************************************/
unsigned int int_sqrt (unsigned int value)
{
  int i;
  unsigned int a = 0, b = 0, c = 0;
  for (i=0; i < (32 >> 1); i++)
  {
    c<<= 2;
#define UPPERBITS(value) (value>>30)
    c += UPPERBITS(value);
#undef UPPERBITS
    value <<= 2;
    a <<= 1;
    b = (a<<1) | 1;
    if (c >= b)
    {
      c -= b;
      a++;
    }
  }
  return a;
}

#ifdef GPU
__global__ 
void filter_kernel (const int*__restrict__ d_rectangles_array, 
                    int**__restrict__ d_scaled_rectangles_array, 
                    int*__restrict__ data, int width, int total_nodes)
{
  int gid = blockDim.x * blockIdx.x + threadIdx.x;
  if (gid >= total_nodes) return;

  int idx = gid * 12;
  for (int k = 0; k < 3; k++)
  {
    int tr_x = d_rectangles_array[idx + k * 4];
    int tr_y = d_rectangles_array[idx + 1 + k * 4];
    int tr_width = d_rectangles_array[idx + 2 + k * 4];
    int tr_height = d_rectangles_array[idx + 3 + k * 4];
    int *p0 = data + width * (tr_y) + (tr_x);
    int *p1 = data + width * (tr_y) + (tr_x + tr_width);
    int *p2 = data + width * (tr_y + tr_height) + (tr_x);
    int *p3 = data + width * (tr_y + tr_height) + (tr_x + tr_width);
    if (k < 2)
    {
      d_scaled_rectangles_array[idx + k * 4]     = p0;
      d_scaled_rectangles_array[idx + k * 4 + 1] = p1; 
      d_scaled_rectangles_array[idx + k * 4 + 2] = p2; 
      d_scaled_rectangles_array[idx + k * 4 + 3] = p3; 
    }
    else
    {
      bool z = ((tr_x == 0) && (tr_y == 0) && (tr_width == 0) && (tr_height == 0));
      d_scaled_rectangles_array[idx + k * 4]     = z ? NULL : p0;
      d_scaled_rectangles_array[idx + k * 4 + 1] = z ? NULL : p1;
      d_scaled_rectangles_array[idx + k * 4 + 2] = z ? NULL : p2;
      d_scaled_rectangles_array[idx + k * 4 + 3] = z ? NULL : p3;
    } /* end of branch if(k<2) */
  }   /* end of k loop */
}
#endif

void setImageForCascadeClassifier( myCascade* _cascade, MyIntImage* _sum, MyIntImage* _sqsum, 
#ifdef GPU
    int* d_rectangles_array, 
#endif
    int total_nodes)
{
  MyIntImage *sum = _sum;
  MyIntImage *sqsum = _sqsum;
  myCascade* cascade = _cascade;
  MyRect equRect;

  cascade->sum = *sum;
  cascade->sqsum = *sqsum;

  equRect.x = equRect.y = 0;
  equRect.width = cascade->orig_window_size.width;
  equRect.height = cascade->orig_window_size.height;

  cascade->inv_window_area = equRect.width*equRect.height;

  cascade->p0 = (sum->data) ;
  cascade->p1 = (sum->data +  equRect.width - 1) ;
  cascade->p2 = (sum->data + sum->width*(equRect.height - 1));
  cascade->p3 = (sum->data + sum->width*(equRect.height - 1) + equRect.width - 1);
  cascade->pq0 = (sqsum->data);
  cascade->pq1 = (sqsum->data +  equRect.width - 1) ;
  cascade->pq2 = (sqsum->data + sqsum->width*(equRect.height - 1));
  cascade->pq3 = (sqsum->data + sqsum->width*(equRect.height - 1) + equRect.width - 1);

#ifdef GPU
  /****************************************
   * Load the index of the four corners 
   * of the filter rectangle
   **************************************/
  int **d_scaled_rectangles_array;
  cudaMalloc((void**)&d_scaled_rectangles_array, sizeof(int*)*total_nodes*12);

  dim3 grid ((total_nodes+255)/256);
  dim3 block (256);
  filter_kernel<<<grid, block>>>(d_rectangles_array, 
      d_scaled_rectangles_array, sum->data, sum->width, total_nodes);

  cudaMemcpy(scaled_rectangles_array, d_scaled_rectangles_array, 
      sizeof(int*)*total_nodes*12, cudaMemcpyDeviceToHost);

  cudaFree(d_scaled_rectangles_array);
#else
  /****************************************
   * Load the index of the four corners 
   * of the filter rectangle
   **************************************/

  int r_index = 0;

  // collapsed the nested loop on the cpu too
  for (int i = 0; i < total_nodes; i++) 
  {
    /* loop over the number of rectangles */
    for(int k = 0; k < 3; k++)
    {
      MyRect tr;
      tr.x = rectangles_array[r_index + k*4];
      tr.width = rectangles_array[r_index + 2 + k*4];
      tr.y = rectangles_array[r_index + 1 + k*4];
      tr.height = rectangles_array[r_index + 3 + k*4];
      if (k < 2)
      {
        scaled_rectangles_array[r_index + k*4] = (sum->data + sum->width*(tr.y ) + (tr.x )) ;
        scaled_rectangles_array[r_index + k*4 + 1] = (sum->data + sum->width*(tr.y ) + (tr.x  + tr.width)) ;
        scaled_rectangles_array[r_index + k*4 + 2] = (sum->data + sum->width*(tr.y  + tr.height) + (tr.x ));
        scaled_rectangles_array[r_index + k*4 + 3] = (sum->data + sum->width*(tr.y  + tr.height) + (tr.x  + tr.width));
      }
      else
      {
        if ((tr.x == 0)&& (tr.y == 0) &&(tr.width == 0) &&(tr.height == 0))
        {
          scaled_rectangles_array[r_index + k*4] = NULL ;
          scaled_rectangles_array[r_index + k*4 + 1] = NULL ;
          scaled_rectangles_array[r_index + k*4 + 2] = NULL;
          scaled_rectangles_array[r_index + k*4 + 3] = NULL;
        }
        else
        {
          scaled_rectangles_array[r_index + k*4] = (sum->data + sum->width*(tr.y ) + (tr.x )) ;
          scaled_rectangles_array[r_index + k*4 + 1] = (sum->data + sum->width*(tr.y ) + (tr.x  + tr.width)) ;
          scaled_rectangles_array[r_index + k*4 + 2] = (sum->data + sum->width*(tr.y  + tr.height) + (tr.x ));
          scaled_rectangles_array[r_index + k*4 + 3] = (sum->data + sum->width*(tr.y  + tr.height) + (tr.x  + tr.width));
        }
      } /* end of branch if(k<2) */
    } /* end of k loop*/
    r_index+=12;
  } /* end i loop */
#endif
}

/****************************************************
 * evalWeakClassifier:
 * the actual computation of a haar filter.
 * More info:
 * http://en.wikipedia.org/wiki/Haar-like_features
 ***************************************************/
inline int evalWeakClassifier(int variance_norm_factor, int p_offset, int tree_index, int w_index, int r_index )
{
  /* the node threshold is multiplied by the standard deviation of the image */
  int t = tree_thresh_array[tree_index] * variance_norm_factor;

  int sum = (*(scaled_rectangles_array[r_index] + p_offset)
      - *(scaled_rectangles_array[r_index + 1] + p_offset)
      - *(scaled_rectangles_array[r_index + 2] + p_offset)
      + *(scaled_rectangles_array[r_index + 3] + p_offset))
    * weights_array[w_index];


  sum += (*(scaled_rectangles_array[r_index+4] + p_offset)
      - *(scaled_rectangles_array[r_index + 5] + p_offset)
      - *(scaled_rectangles_array[r_index + 6] + p_offset)
      + *(scaled_rectangles_array[r_index + 7] + p_offset))
    * weights_array[w_index + 1];

  if ((scaled_rectangles_array[r_index+8] != NULL))
    sum += (*(scaled_rectangles_array[r_index+8] + p_offset)
        - *(scaled_rectangles_array[r_index + 9] + p_offset)
        - *(scaled_rectangles_array[r_index + 10] + p_offset)
        + *(scaled_rectangles_array[r_index + 11] + p_offset))
      * weights_array[w_index + 2];

  if(sum >= t)
    return alpha2_array[tree_index];
  else
    return alpha1_array[tree_index];
}

int runCascadeClassifier( myCascade* _cascade, MyPoint pt, int start_stage )
{
  int p_offset, pq_offset;
  int i, j;
  unsigned int mean;
  unsigned int variance_norm_factor;
  int haar_counter = 0;
  int w_index = 0;
  int r_index = 0;
  int stage_sum;
  myCascade* cascade;
  cascade = _cascade;

  p_offset = pt.y * (cascade->sum.width) + pt.x;
  pq_offset = pt.y * (cascade->sqsum.width) + pt.x;

  /**************************************************************************
   * Image normalization
   * mean is the mean of the pixels in the detection window
   * cascade->pqi[pq_offset] are the squared pixel values (using the squared integral image)
   * inv_window_area is 1 over the total number of pixels in the detection window
   *************************************************************************/

  variance_norm_factor =  (cascade->pq0[pq_offset] - cascade->pq1[pq_offset] - cascade->pq2[pq_offset] + cascade->pq3[pq_offset]);
  mean = (cascade->p0[p_offset] - cascade->p1[p_offset] - cascade->p2[p_offset] + cascade->p3[p_offset]);

  variance_norm_factor = (variance_norm_factor*cascade->inv_window_area);
  variance_norm_factor =  variance_norm_factor - mean*mean;

  /***********************************************
   * Note:
   * The int_sqrt is softwar integer squre root.
   * GPU has hardware for floating squre root (sqrtf).
   * In GPU, it is wise to convert the variance norm
   * into floating point, and use HW sqrtf function.
   * More info:
   * http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#standard-functions
   **********************************************/
  if( variance_norm_factor > 0 )
    variance_norm_factor = int_sqrt(variance_norm_factor);
  else
    variance_norm_factor = 1;

  /**************************************************
   * The major computation happens here.
   * For each scale in the image pyramid,
   * and for each shifted step of the filter,
   * send the shifted window through cascade filter.
   *
   * Note:
   *
   * Stages in the cascade filter are independent.
   * However, a face can be rejected by any stage.
   * Running stages in parallel delays the rejection,
   * which induces unnecessary computation.
   *
   * Filters in the same stage are also independent,
   * except that filter results need to be merged,
   * and compared with a per-stage threshold.
   *************************************************/
  for( i = start_stage; i < cascade->n_stages; i++ )
  {

    /****************************************************
     * A shared variable that induces false dependency
     * 
     * To avoid it from limiting parallelism,
     * we can duplicate it multiple times,
     * e.g., using stage_sum_array[number_of_threads].
     * Then threads only need to sync at the end
     ***************************************************/
    stage_sum = 0;

    for( j = 0; j < stages_array[i]; j++ )
    {
      /**************************************************
       * Send the shifted window to a haar filter.
       **************************************************/
      stage_sum += evalWeakClassifier(variance_norm_factor, p_offset, haar_counter, w_index, r_index);
      n_features++;
      haar_counter++;
      w_index+=3;
      r_index+=12;
    } /* end of j loop */

    /**************************************************************
     * threshold of the stage. 
     * If the sum is below the threshold, 
     * no faces are detected, 
     * and the search is abandoned at the i-th stage (-i).
     * Otherwise, a face is detected (1)
     **************************************************************/

    /* the number "0.4" is empirically chosen for 5kk73 */
    if( stage_sum < 0.4*stages_thresh_array[i] ){
      return -i;
    } /* end of the per-stage thresholding */
  } /* end of i loop */
  return 1;
}

void ScaleImage_Invoker( myCascade* _cascade, float _factor, int sum_row, int sum_col, std::vector<MyRect>& _vec)
{
  myCascade* cascade = _cascade;

  float factor = _factor;
  MyPoint p;
  int result;
  int y1, y2, x2, x, y, step;
  std::vector<MyRect> *vec = &_vec;

  MySize winSize0 = cascade->orig_window_size;
  MySize winSize;

  winSize.width =  myRound(winSize0.width*factor);
  winSize.height =  myRound(winSize0.height*factor);
  y1 = 0;

  /********************************************
   * When filter window shifts to image boarder,
   * some margin need to be kept
   *********************************************/
  y2 = sum_row - winSize0.height;
  x2 = sum_col - winSize0.width;

  /********************************************
   * Step size of filter window shifting
   * Reducing step makes program faster,
   * but decreases quality of detection.
   * example:
   * step = factor > 2 ? 1 : 2;
   * 
   * For 5kk73, 
   * the factor and step can be kept constant,
   * unless you want to change input image.
   *
   * The step size is set to 1 for 5kk73,
   * i.e., shift the filter window by 1 pixel.
   *******************************************/  
  step = 1;

  /**********************************************
   * Shift the filter window over the image.
   * Each shift step is independent.
   * Shared data structure may limit parallelism.
   *
   * Some random hints (may or may not work):
   * Split or duplicate data structure.
   * Merge functions/loops to increase locality
   * Tiling to increase computation-to-memory ratio
   *********************************************/
  for( x = 0; x <= x2; x += step )
    for( y = y1; y <= y2; y += step )
    {
      p.x = x;
      p.y = y;

      /*********************************************
       * Optimization Oppotunity:
       * The same cascade filter is used each time
       ********************************************/
      result = runCascadeClassifier( cascade, p, 0 );

      /*******************************************************
       * If a face is detected,
       * record the coordinates of the filter window
       * the "push_back" function is from std:vec, more info:
       * http://en.wikipedia.org/wiki/Sequence_container_(C++)
       *
       * Note that, if the filter runs on GPUs,
       * the push_back operation is not possible on GPUs.
       * The GPU may need to use a simpler data structure,
       * e.g., an array, to store the coordinates of face,
       * which can be later memcpy from GPU to CPU to do push_back
       *******************************************************/
      if( result > 0 )
      {
        MyRect r = {myRound(x*factor), myRound(y*factor), winSize.width, winSize.height};
        vec->push_back(r);
      }
    }
}

/*****************************************************
 * Compute the integral image (and squared integral)
 * Integral image helps quickly sum up an area.
 * More info:
 * http://en.wikipedia.org/wiki/Summed_area_table
 ****************************************************/
void integralImages( MyImage *src, MyIntImage *sum, MyIntImage *sqsum )
{
  int x, y, s, sq, t, tq;
  unsigned char it;
  int height = src->height;
  int width = src->width;
  unsigned char *data = src->data;
  int * sumData = sum->data;
  int * sqsumData = sqsum->data;
  for( y = 0; y < height; y++)
  {
    s = 0;
    sq = 0;
    /* loop over the number of columns */
    for( x = 0; x < width; x ++)
    {
      it = data[y*width+x];
      /* sum of the current row (integer)*/
      s += it; 
      sq += it*it;

      t = s;
      tq = sq;
      if (y != 0)
      {
        t += sumData[(y-1)*width+x];
        tq += sqsumData[(y-1)*width+x];
      }
      sumData[y*width+x]=t;
      sqsumData[y*width+x]=tq;
    }
  }
}

/***********************************************************
 * This function downsample an image using nearest neighbor
 * It is used to build the image pyramid
 **********************************************************/
void nearestNeighbor (MyImage *src, MyImage *dst)
{
  int y;
  int j;
  int x;
  int i;
  unsigned char* t;
  unsigned char* p;
  int w1 = src->width;
  int h1 = src->height;
  int w2 = dst->width;
  int h2 = dst->height;

  int rat = 0;

  unsigned char* src_data = src->data;
  unsigned char* dst_data = dst->data;


  int x_ratio = (int)((w1<<16)/w2) +1;
  int y_ratio = (int)((h1<<16)/h2) +1;

  for (i=0;i<h2;i++)
  {
    t = dst_data + i*w2;
    y = ((i*y_ratio)>>16);
    p = src_data + y*w1;
    rat = 0;
    for (j=0;j<w2;j++)
    {
      x = (rat>>16);
      *t++ = p[x];
      //printf("x_ratio=%d y_ratio=%d downsampling at src image: row=%d col=%d\n", x_ratio, y_ratio, y, x);
      rat += x_ratio;
    }
  }
}

int readTextClassifier(const char *info_file, const char *class_file)
{
  /*number of stages of the cascade classifier*/
  int stages = 0;
  /*total number of weak classifiers (one node each)*/
  int total_nodes = 0;
  int i, j, k, l;
  char mystring [12];
  int r_index = 0;
  int w_index = 0;
  int tree_index = 0;
  FILE *finfo = fopen(info_file, "r");
  if (finfo == NULL) {
    fprintf(stderr, "Failed to open file %s. Exit\n", info_file);
    return -1;
  }

  FILE *fp = fopen(class_file, "r");
  if (fp == NULL) {
    fprintf(stderr, "Failed to open file %s. Exit\n", class_file);
    return -1;
  }

  /**************************************************
   * how many stages are in the cascaded filter? 
   * the first line of info.txt is the number of stages 
   **************************************************/
  if ( fgets (mystring , 12 , finfo) != NULL )
    stages = atoi(mystring);

  if (stages == 0) {
    printf("The number of stages in the cascaded filter must be postive\n");
    return -1;
  }

  stages_array = (int *)malloc(sizeof(int)*stages);

  /**************************************************
   * how many filters in each stage? 
   * They are specified in info.txt,
   * starting from second line.
   * (from line 2 to line 26)
   *************************************************/
  i = 0;
  while ( fgets (mystring , 12 , finfo) != NULL )
  {
    stages_array[i] = atoi(mystring);
    total_nodes += stages_array[i];
    i++;
  }
  fclose(finfo);


  /* TODO: use matrices where appropriate */
  /***********************************************
   * Allocate a lot of array structures
   * Note that, to increase parallelism,
   * some arrays need to be splitted or duplicated
   **********************************************/
  rectangles_array = (int*)malloc(sizeof(int)*total_nodes*12);
  scaled_rectangles_array = (int**)malloc(sizeof(int*)*total_nodes*12);
  weights_array = (int*)malloc(sizeof(int)*total_nodes*3);
  alpha1_array = (int*)malloc(sizeof(int)*total_nodes);
  alpha2_array = (int*)malloc(sizeof(int)*total_nodes);
  tree_thresh_array = (int*)malloc(sizeof(int)*total_nodes);
  stages_thresh_array = (int*)malloc(sizeof(int)*stages);

  /******************************************
   * Read the filter parameters in class.txt
   *
   * Each stage of the cascaded filter has:
   * 18 parameter per filter x tilter per stage
   * + 1 threshold per stage
   *
   * For example, 
   * the first stage has 9 filters,
   * the first stage is specified using
   * 18 * 9 + 1 = 163 parameters
   * They are line 1 to 163 of class.txt
   *
   * The 18 parameters for each filter are:
   * 1 to 4: coordinates of rectangle 1
   * 5: weight of rectangle 1
   * 6 to 9: coordinates of rectangle 2
   * 10: weight of rectangle 2
   * 11 to 14: coordinates of rectangle 3
   * 15: weight of rectangle 3
   * 16: threshold of the filter
   * 17: alpha 1 of the filter
   * 18: alpha 2 of the filter
   ******************************************/

  /* loop over n of stages */
  for (i = 0; i < stages; i++)
  {    /* loop over n of trees */
    for (j = 0; j < stages_array[i]; j++)
    {  /* loop over n of rectangular features */
      for(k = 0; k < 3; k++)
      {  /* loop over the n of vertices */
        for (l = 0; l <4; l++)
        {
          if (fgets (mystring , 12 , fp) != NULL)
            rectangles_array[r_index] = atoi(mystring);
          else
            break;
          r_index++;
        } /* end of l loop */
        if (fgets (mystring , 12 , fp) != NULL)
        {
          weights_array[w_index] = atoi(mystring);
          /* Shift value to avoid overflow in the haar evaluation */
          /*TODO: make more general */
          /*weights_array[w_index]>>=8; */
        }
        else
          break;
        w_index++;
      } /* end of k loop */
      if (fgets (mystring , 12 , fp) != NULL)
        tree_thresh_array[tree_index]= atoi(mystring);
      else
        break;
      if (fgets (mystring , 12 , fp) != NULL)
        alpha1_array[tree_index]= atoi(mystring);
      else
        break;
      if (fgets (mystring , 12 , fp) != NULL)
        alpha2_array[tree_index]= atoi(mystring);
      else
        break;
      tree_index++;
      if (j == stages_array[i]-1)
      {
        if (fgets (mystring , 12 , fp) != NULL)
          stages_thresh_array[i] = atoi(mystring);
        else
          break;
      }
    } /* end of j loop */
  } /* end of i loop */
  fclose(fp);
  return total_nodes;
}

void releaseTextClassifier()
{
  free(stages_array);
  free(rectangles_array);
  free(scaled_rectangles_array);
  free(weights_array);
  free(tree_thresh_array);
  free(alpha1_array);
  free(alpha2_array);
  free(stages_thresh_array);
}
/* End of file. */



////////////////////////////////////////////////////////////////////////////////
// FILE 2/8: haar.h
// RELATIVE PATH: face-cuda/haar.h
////////////////////////////////////////////////////////////////////////////////

/*
 *  TU Eindhoven
 *  Eindhoven, The Netherlands
 *
 *  Name            :   haar.h
 *
 *  Author          :   Francesco Comaschi (f.comaschi@tue.nl)
 *
 *  Date            :   November 12, 2012
 *
 *  Function        :   Haar features evaluation for face detection
 *
 *  History         :
 *      12-11-12    :   Initial version.
 *
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 * In other words, you are welcome to use, share and improve this program.
 * You are forbidden to forbid anyone else to use, share and improve
 * what you give them.   Happy coding!
 */

#ifndef __HAAR_H__
#define __HAAR_H__

#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "image.h"
#include "stdio-wrapper.h"

#define MAXLABELS 50

typedef  int sumtype;
typedef int sqsumtype;

typedef struct MyPoint
{
  int x;
  int y;
}
MyPoint;

typedef struct
{
  int width;
  int height;
}
MySize;

typedef struct
{
  int x;
  int y;
  int width;
  int height;
}
MyRect;

typedef struct myCascade
{
  // number of stages 
  int  n_stages;
  int total_nodes;
  float scale; 

  // size of the window used in the training set (20 x 20)
  MySize orig_window_size;

  int inv_window_area;

  MyIntImage sum;
  MyIntImage sqsum;

  // pointers to the corner of the actual detection window
  sqsumtype *pq0, *pq1, *pq2, *pq3;
  sumtype *p0, *p1, *p2, *p3;

} myCascade;



/* sets images for haar classifier cascade */
void setImageForCascadeClassifier( myCascade* cascade, MyIntImage* sum, MyIntImage* sqsum, 
#ifdef GPU
    int* d_rectangles_array,
#endif
    int total_nodes);

/* runs the cascade on the specified window */
int runCascadeClassifier( myCascade* cascade, MyPoint pt, int start_stage);

int readTextClassifier(const char* info_file, const char* class_file);
void releaseTextClassifier();


void groupRectangles(std::vector<MyRect>& _vec, int groupThreshold, float eps);

/* draw white bounding boxes around detected faces */
void drawRectangle(MyImage* image, MyRect r);

std::vector<MyRect> detectObjects( MyImage* image, MySize minSize, MySize maxSize,
    myCascade* cascade,
    float scale_factor,
    int min_neighbors, int total_nodes);


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/8: image.cu
// RELATIVE PATH: face-cuda/image.cu
////////////////////////////////////////////////////////////////////////////////

/*
 *  TU Eindhoven
 *  Eindhoven, The Netherlands
 *
 *  Name            :   image.c
 *
 *  Author          :   Francesco Comaschi (f.comaschi@tue.nl)
 *
 *  Date            :   November 12, 2012
 *
 *  Function        :   Functions to manage .pgm images and integral images
 *
 *  History         :
 *      12-11-12    :   Initial version.
 *
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 * In other words, you are welcome to use, share and improve this program.
 * You are forbidden to forbid anyone else to use, share and improve
 * what you give them.   Happy coding!
 */

#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include "image.h"
#include "stdio-wrapper.h"

char* strrev(char* str)
{
  char *p1, *p2;
  if (!str || !*str)
    return str;
  for (p1 = str, p2 = str + strlen(str) - 1; p2 > p1; ++p1, --p2)
  {
    *p1 ^= *p2;
    *p2 ^= *p1;
    *p1 ^= *p2;
  }
  return str;
}

//int chartoi(const char *string)
//{
//  int i;
//  i=0;
//  while(*string)
//  {
//    // i<<3 is equivalent of multiplying by 2*2*2 or 8
//    // so i<<3 + i<<1 means multiply by 10
//    i=(i<<3) + (i<<1) + (*string - '0');
//    string++;
//
//    // Dont increment i!
//
//  }
//  return(i);
//}

int myatoi (char* string)
{
  int sign = 1;
  // how many characters in the string
  int length = strlen(string);
  int i = 0;
  int number = 0;

  // handle sign
  if (string[0] == '-')
  {
    sign = -1;
    i++;
  }

  //  for (i; i < length; i++)
  while(i < length)
  {
    // handle the decimal place if there is one
    if (string[i] == '.')
      break;
    number = number * 10 + (string[i]- 48);
    i++;
  }

  number *= sign;

  return number;
}

void itochar(int x, char* szBuffer, int radix)
{
  int i = 0, n, xx;
  n = x;
  while (n > 0)
  {
    xx = n%radix;
    n = n/radix;
    szBuffer[i++] = '0' + xx;
  }
  szBuffer[i] = '\0';
  strrev(szBuffer);
}


int readPgm(char *fileName, MyImage *image)
{
  FILE *in_file;
  char ch;
  int type;
  char version[3];
  char line[100];
  char mystring [20];
  char *pch;
  int i;
  long int position;

  in_file = fopen(fileName, "r");
  if (in_file == NULL)
  {
    printf("ERROR: Unable to open file %s\n\n", fileName);
    return -1;
  }
  printf("\nReading image file: %s\n", fileName);
  // Determine image type (only pgm format is allowed)*/
  ch = fgetc(in_file);
  if(ch != 'P')
  {
    printf("ERROR: Not valid pgm file type\n");
    return -1;
  }

  ch = fgetc(in_file);


  /*convert the one digit integer currently represented as a character to

    an integer(48 == '0')*/

  type = ch - 48;

  if(type != 5)
  {
    printf("ERROR: only pgm raw format is allowed\n");
    return -1;
  }
  // Skip comments
  //  char line[100];
  while ((ch = fgetc(in_file)) != EOF && isspace(ch));
  position = ftell(in_file);


  // skip comments
  if (ch == '#')
  {
    fgets(line, sizeof(line), in_file);
    while ((ch = fgetc(in_file)) != EOF && isspace(ch));
    position = ftell(in_file);
  }

  fseek(in_file, position-1, SEEK_SET);

  fgets (mystring , 20, in_file);
  pch = (char *)strtok(mystring," ");
  image->width = atoi(pch);
  pch = (char *)strtok(NULL," ");
  image->height = atoi(pch);
  fgets (mystring , 5, in_file);
  image->maxgrey = atoi(mystring);
  image->data = (unsigned char*)malloc(sizeof(unsigned char)*(image->height*image->width));//new unsigned char[row*col];
  image->flag = 1;
  for(i=0;i<(image->height*image->width);i++)
  {  
    ch = fgetc(in_file);
    image->data[i] = (unsigned char)ch;
  }
  fclose(in_file);
  return 0;
}

int writePgm(char *fileName, MyImage *image)
{
  char parameters_str[5];
  int i;
  const char *format = "P5";
  if (image->flag == 0)
  {
    return -1;
  }
  FILE *fp = fopen(fileName, "w");
  if (!fp)
  {
    printf("Unable to open file %s\n", fileName);
    return -1;
  }
  fputs(format, fp);
  fputc('\n', fp);

  itochar(image->width, parameters_str, 10);
  fputs(parameters_str, fp);
  parameters_str[0] = 0;
  fputc(' ', fp);

  itochar(image->height, parameters_str, 10);
  fputs(parameters_str, fp);
  parameters_str[0] = 0;
  fputc('\n', fp);

  itochar(image->maxgrey, parameters_str, 10);
  fputs(parameters_str, fp);
  fputc('\n', fp);

  for (i = 0; i < (image->width * image->height); i++)
  {
    fputc(image->data[i], fp);
  }
  fclose(fp);
  return 0;
}

void createImage(int width, int height, MyImage *image)
{
  image->width = width;
  image->height = height;
  image->flag = 1;
  image->data = (unsigned char *)malloc(sizeof(unsigned char)*(height*width));
}

void createSumImage(int width, int height, MyIntImage *image)
{
  image->width = width;
  image->height = height;
  image->flag = 1;
  image->data = (int *)malloc(sizeof(int)*(height*width));
}

int freeImage(MyImage* image)
{
  if (image->flag == 0)
  {
    printf("no image to delete\n");
    return -1;
  }
  else
  {
    free(image->data); 
    return 0;
  }
}

int freeSumImage(MyIntImage* image)
{
  if (image->flag == 0)
  {
    printf("no image to delete\n");
    return -1;
  }
  else
  {
    free(image->data); 
    return 0;
  }
}

void setImage(int width, int height, MyImage *image)
{
  image->width = width;
  image->height = height;
}

void setSumImage(int width, int height, MyIntImage *image)
{
  image->width = width;
  image->height = height;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/8: image.h
// RELATIVE PATH: face-cuda/image.h
////////////////////////////////////////////////////////////////////////////////

/*
 *  TU Eindhoven
 *  Eindhoven, The Netherlands
 *
 *  Name            :   image.h
 *
 *  Author          :   Francesco Comaschi (f.comaschi@tue.nl)
 *
 *  Date            :   November 12, 2012
 *
 *  Function        :   Functions to manage .pgm images and integral images
 *
 *  History         :
 *      12-11-12    :   Initial version.
 *
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 * In other words, you are welcome to use, share and improve this program.
 * You are forbidden to forbid anyone else to use, share and improve
 * what you give them.   Happy coding!
 */

#ifndef __IMAGE_H__
#define __IMAGE_H__

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct 
{
  int width;
  int height;
  int maxgrey;
  unsigned char* data;
  int flag;
}
MyImage;

typedef struct 
{
  int width;
  int height;
  int* data;
  int flag;
}
MyIntImage;

int readPgm(char *fileName, MyImage* image);
int writePgm(char *fileName, MyImage* image);
int cpyPgm(MyImage *src, MyImage *dst);
void createImage(int width, int height, MyImage *image);
void createSumImage(int width, int height, MyIntImage *image);
int freeImage(MyImage* image);
int freeSumImage(MyIntImage* image);
void setImage(int width, int height, MyImage *image);
void setSumImage(int width, int height, MyIntImage *image);

#ifdef __cplusplus
}
#endif

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/8: main.cu
// RELATIVE PATH: face-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 *  TU Eindhoven
 *  Eindhoven, The Netherlands
 *
 *  Name            :   faceDetection.cpp
 *
 *  Author          :   Francesco Comaschi (f.comaschi@tue.nl)
 *
 *  Date            :   November 12, 2012
 *
 *  Function        :   Main function for face detection
 *
 *  History         :
 *      12-11-12    :   Initial version.
 *
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include "image.h"
#include "stdio-wrapper.h"
#include "haar.h"

using namespace std;

int main (int argc, char *argv[]) 
{
  if (argc != 5) {
    printf("Usage: %s <input image file> <classifier information> ", argv[0]);
    printf("<class information> <output image file>\n");
    exit(-1);
  }

  /* detection parameters */
  float scaleFactor = 1.2;
  int minNeighbours = 1;

  printf("-- entering main function --\r\n");
  printf("-- loading image --\r\n");

  MyImage imageObj;
  MyImage *image = &imageObj;

  int flag = readPgm(argv[1], image);
  if (flag == -1)
  {
    printf( "Unable to open input image\n");
    return 1;
  }

  /*return total number of weak classifiers (one node each)*/
  int total_nodes = readTextClassifier(argv[2], argv[3]);
  if (total_nodes == -1) return 1;

  printf("-- loading cascade classifier --\r\n");

  myCascade cascadeObj;
  myCascade *cascade = &cascadeObj;
  MySize minSize = {20, 20};
  MySize maxSize = {0, 0};

  /* classifier properties */
  cascade->n_stages = 25;
  cascade->total_nodes = 2913;
  cascade->orig_window_size.height = 24;
  cascade->orig_window_size.width = 24;

  printf("-- detecting faces --\r\n");
  std::vector<MyRect> result;

  auto start = std::chrono::steady_clock::now();

  result = detectObjects(image, minSize, maxSize, cascade, scaleFactor, minNeighbours, total_nodes);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Object detection time %f (s)\n", time * 1e-9f);

  for(unsigned int i = 0; i < result.size(); i++ )
  {
    MyRect r = result[i];
    drawRectangle(image, r);
  }

  printf("-- saving output --\r\n"); 
  flag = writePgm(argv[4], image); 

  printf("-- image saved --\r\n");

  /* delete image and free classifier */
  releaseTextClassifier();
  freeImage(image);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/8: rectangles.cu
// RELATIVE PATH: face-cuda/rectangles.cu
////////////////////////////////////////////////////////////////////////////////

#include "haar.h"

int partition(std::vector<MyRect>& _vec, std::vector<int>& labels, float eps);

int myMax(int a, int b)
{
  if (a >= b)
    return a;
  else
    return b;
}

int myMin(int a, int b)
{
  if (a <= b)
    return a;
  else
    return b;
}

inline  int  myRound( float value )
{
  return (int)(value + (value >= 0 ? 0.5 : -0.5));
}

int myAbs(int n)
{
  if (n >= 0)
    return n;
  else
    return -n;
}

int predicate(float eps, MyRect& r1, MyRect& r2)
{
  float delta = eps*(myMin(r1.width, r2.width) + myMin(r1.height, r2.height))*0.5;
  return myAbs(r1.x - r2.x) <= delta &&
    myAbs(r1.y - r2.y) <= delta &&
    myAbs(r1.x + r1.width - r2.x - r2.width) <= delta &&
    myAbs(r1.y + r1.height - r2.y - r2.height) <= delta;
}

void groupRectangles(std::vector<MyRect>& rectList, int groupThreshold, float eps)
{
  if( groupThreshold <= 0 || rectList.empty() )
    return;


  std::vector<int> labels;

  int nclasses = partition(rectList, labels, eps);

  std::vector<MyRect> rrects(nclasses);
  std::vector<int> rweights(nclasses);

  int i, j, nlabels = (int)labels.size();


  for( i = 0; i < nlabels; i++ )
    {
      int cls = labels[i];
      rrects[cls].x += rectList[i].x;
      rrects[cls].y += rectList[i].y;
      rrects[cls].width += rectList[i].width;
      rrects[cls].height += rectList[i].height;
      rweights[cls]++;
    }
  for( i = 0; i < nclasses; i++ )
    {
      MyRect r = rrects[i];
      float s = 1.f/rweights[i];
      rrects[i].x = myRound(r.x*s);
      rrects[i].y = myRound(r.y*s);
      rrects[i].width = myRound(r.width*s);
      rrects[i].height = myRound(r.height*s);

    }

  rectList.clear();

  for( i = 0; i < nclasses; i++ )
    {
      MyRect r1 = rrects[i];
      int n1 = rweights[i];
      if( n1 <= groupThreshold )
	continue;
      /* filter out small face rectangles inside large rectangles */
      for( j = 0; j < nclasses; j++ )
        {
	  int n2 = rweights[j];
	  /*********************************
	   * if it is the same rectangle, 
	   * or the number of rectangles in class j is < group threshold, 
	   * do nothing 
	   ********************************/
	  if( j == i || n2 <= groupThreshold )
	    continue;
	  MyRect r2 = rrects[j];

	  int dx = myRound( r2.width * eps );
	  int dy = myRound( r2.height * eps );

	  if( i != j &&
	      r1.x >= r2.x - dx &&
	      r1.y >= r2.y - dy &&
	      r1.x + r1.width <= r2.x + r2.width + dx &&
	      r1.y + r1.height <= r2.y + r2.height + dy &&
	      (n2 > myMax(3, n1) || n1 < 3) )
	    break;
        }

      if( j == nclasses )
        {
	  rectList.push_back(r1); // insert back r1
        }
    }

}


int partition(std::vector<MyRect>& _vec, std::vector<int>& labels, float eps)
{
  int i, j, N = (int)_vec.size();

  MyRect* vec = &_vec[0];

  const int PARENT=0;
  const int RANK=1;

  std::vector<int> _nodes(N*2);

  int (*nodes)[2] = (int(*)[2])&_nodes[0];

  /* The first O(N) pass: create N single-vertex trees */
  for(i = 0; i < N; i++)
    {
      nodes[i][PARENT]=-1;
      nodes[i][RANK] = 0;
    }

  /* The main O(N^2) pass: merge connected components */
  for( i = 0; i < N; i++ )
    {
      int root = i;

      /* find root */
      while( nodes[root][PARENT] >= 0 )
	root = nodes[root][PARENT];

      for( j = 0; j < N; j++ )
	{
	  if( i == j || !predicate(eps, vec[i], vec[j]))
	    continue;
	  int root2 = j;

	  while( nodes[root2][PARENT] >= 0 )
	    root2 = nodes[root2][PARENT];

	  if( root2 != root )
	    {
	      /* unite both trees */
	      int rank = nodes[root][RANK], rank2 = nodes[root2][RANK];
	      if( rank > rank2 )
		nodes[root2][PARENT] = root;
	      else
		{
		  nodes[root][PARENT] = root2;
		  nodes[root2][RANK] += rank == rank2;
		  root = root2;
		}

	      int k = j, parent;

	      /* compress the path from node2 to root */
	      while( (parent = nodes[k][PARENT]) >= 0 )
		{
		  nodes[k][PARENT] = root;
		  k = parent;
		}

	      /* compress the path from node to root */
	      k = i;
	      while( (parent = nodes[k][PARENT]) >= 0 )
		{
		  nodes[k][PARENT] = root;
		  k = parent;
		}
	    }
	}
    }

  /* Final O(N) pass: enumerate classes */
  labels.resize(N);
  int nclasses = 0;

  for( i = 0; i < N; i++ )
    {
      int root = i;
      while( nodes[root][PARENT] >= 0 )
	root = nodes[root][PARENT];
      /* re-use the rank as the class label */
      if( nodes[root][RANK] >= 0 )
	nodes[root][RANK] = ~nclasses++;
      labels[i] = ~nodes[root][RANK];
    }

  return nclasses;
}


/* draw white bounding boxes around detected faces */
void drawRectangle(MyImage* image, MyRect r)
{
	int i;
	int col = image->width;

	for (i = 0; i < r.width; i++)
	{
      image->data[col*r.y + r.x + i] = 255;
	}
	for (i = 0; i < r.height; i++)
	{
		image->data[col*(r.y+i) + r.x + r.width] = 255;
	}
	for (i = 0; i < r.width; i++)
	{
		image->data[col*(r.y + r.height) + r.x + r.width - i] = 255;
	}
	for (i = 0; i < r.height; i++)
	{
		image->data[col*(r.y + r.height - i) + r.x] = 255;
	}

}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/8: stdio-wrapper.cu
// RELATIVE PATH: face-cuda/stdio-wrapper.cu
////////////////////////////////////////////////////////////////////////////////

/*
 *  TU Eindhoven
 *  Eindhoven, The Netherlands
 *
 *  Name            :   stdio-wrapper.c
 *
 *  Author          :   Francesco Comaschi (f.comaschi@tue.nl)
 *
 *  Date            :   November 12, 2012
 *
 *  Function        :   Wrapper for Microblaze implementation
 *
 *  History         :
 *      12-11-12    :   Initial version.
 *
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 * In other words, you are welcome to use, share and improve this program.
 * You are forbidden to forbid anyone else to use, share and improve
 * what you give them.   Happy coding!
 */

#include "stdio-wrapper.h"

#ifdef microblaze
#include <filestatus.h>
#include <sysace_stdio.h>
#include <fat.h>

int sysace_fgetc(SYSACE_FILE *stream)
{
  int ret;
  unsigned char c;

  ret = sysace_fread(&c, 1, 1, stream);
  if( ret != 1 )
    return EOF;

  return (int)c;
}

int sysace_feof(SYSACE_FILE *stream)
{
  int ret;
  unsigned char c;

  ret = sysace_fread(&c, 1, 1, stream);
  if( ret != 1 )
    return -1;

  return 0;
}

int sysace_putc(int c, SYSACE_FILE *stream)
{
  int ret;
  unsigned char b = c;

  ret = sysace_fwrite(&b, 1, 1, stream);
  if( ret != 1 )
    return EOF;

  return c;
}

int sysace_fputs(const char *s, SYSACE_FILE *iop)
{
  int c;
  int d;

  while (c = *s++)
  {
    d = sysace_putc(c, iop);
    if (d == EOF)
      return d;
  }

  return 0;    
}

//char * sysace_fgets(char *buf, int bsize, SYSACE_FILE *fp)
char * sysace_fgets(char *s, int n, SYSACE_FILE *iop)

{
  int c;
  char *cs;

  cs = s;
  while (--n > 0 && (c = sysace_fgetc(iop)) != EOF)
    if ((*cs++ = c) == '\n')
      break;
  *cs = '\0';
  return (c == EOF && cs == s) ? NULL : s;
}

int sysace_fseek(SYSACE_FILE *stream, long offset, int whence)
{
  int readcount, n;
  int remaining;
  UINT32 sector;
  UINT32 filesize;
  UINT32 nsectors;
  UINT32 sector_offset;
  int byte_offset;
  FileStatus *fs = find_file_status(stream);

  /* Safety check */
  if (fs == 0 || !fs->read || offset < 0 || whence != SEEK_CUR)
    return -1;

  filesize = fs->wd->v.child.FileSize;

  if (fs->PositionInFile >= filesize)
    return -1;

  readcount = 0;

  /* Compute number of bytes left to read - may be limited
   * by size of users buf or by file size */
  remaining = filesize - fs->PositionInFile;
  if (offset < remaining)
    remaining = offset;

  while (fs->PositionInFile < filesize) {
    /* Which sector of this cluster did we leave off at last time ? */
    sector_offset = fs->PositionInCluster / SECTORSIZE;

    /* Which byte of that sector did we leave off at last time ? */
    byte_offset = fs->PositionInCluster % SECTORSIZE;

    /* Sector address to start reading this time */
    sector = starting_sector(fs->CurrentCluster, fs->wd->pi);
    if (sector == 0) {
      /* FAT problem ? */
      return -1;
    }
    sector += sector_offset;

    /* How many sectors left to read in this cluster */
    nsectors = fs->wd->pi->SectorsPerCluster - sector_offset;

    while (nsectors) {
      if (remaining <= (SECTORSIZE - byte_offset)) {
        /* End of file or end of buffer occurs in this sector
         * Read what's left and quit */
        fs->PositionInFile += remaining;
        fs->PositionInCluster += remaining;
        return -1; /* TODO seeking past EOF is not supported in current version */
      }
      /* End of file is beyond this sector */
      n = SECTORSIZE - byte_offset;
      fs->PositionInFile += n;
      fs->PositionInCluster += n;
      readcount += n;
      remaining -= n;

      /* Point to start of next sector in cluster */
      byte_offset = 0;
      sector += 1;
      nsectors -= 1;
    }  /* end of while */

    /* Done with that cluster, advance to the next one */
    fs->CurrentCluster = next_cluster(fs->CurrentCluster, fs->wd->pi);
    if (fs->CurrentCluster == BAD_CLUSTER) {
      /* Bad cluster address - this means that there is a FAT problem,
       * because we should have dtected that this was the last cluster
       * based on filesize. The file system is hosed. */
      return -1;
    }
    /* We are at the start of this new cluster */
    fs->PositionInCluster = 0;
  }

  return 0;
}

long sysace_ftell(SYSACE_FILE *stream)
{
  FileStatus *fs = find_file_status(stream);

  if(fs == NULL) return -1;

  return fs->PositionInFile;
}


#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 8/8: stdio-wrapper.h
// RELATIVE PATH: face-cuda/stdio-wrapper.h
////////////////////////////////////////////////////////////////////////////////

/*
 *  TU Eindhoven
 *  Eindhoven, The Netherlands
 *
 *  Name            :   stdio-wrapper.h
 *
 *  Author          :   Francesco Comaschi (f.comaschi@tue.nl)
 *
 *  Date            :   November 12, 2012
 *
 *  Function        :   Wrapper for Microblaze implementation
 *
 *  History         :
 *      12-11-12    :   Initial version.
 *
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 * In other words, you are welcome to use, share and improve this program.
 * You are forbidden to forbid anyone else to use, share and improve
 * what you give them.   Happy coding!
 */

#ifndef STDIO_WRAPPER_INCLUDED
#define STDIO_WRAPPER_INCLUDED

#define VERBOSE

#ifdef microblaze
# include <sysace_stdio.h>

# define  FILE	 SYSACE_FILE
# define  fopen  sysace_fopen
# define  fclose sysace_fclose
# define  fread  sysace_fread
# define  fwrite sysace_fwrite
# define  ftell  sysace_ftell
# define  fseek  sysace_fseek
# define  fgetc  sysace_fgetc
# define  putc   sysace_putc
# define  fputc   sysace_putc
# define  fgets  sysace_fgets
# define  fputs	 sysace_fputs
# define  feof	 sysace_feof
# define  printf  xil_printf
# define  fprintf  xil_printf

int sysace_fgetc(SYSACE_FILE *stream);
int sysace_putc(int c, SYSACE_FILE *stream);
char * sysace_fgets(char *buf, int bsize, SYSACE_FILE *fp);
int sysace_fputs(const char *s, SYSACE_FILE *iop);
int sysace_feof(SYSACE_FILE *stream);
long sysace_ftell(SYSACE_FILE *stream );
int sysace_fseek(SYSACE_FILE *stream, long offset, int whence );

#else
#include <stdio.h>
# define SYSACE_FILE   FILE
# define sysace_fopen  fopen
# define sysace_fclose fclose
# define sysace_fread  fread
# define sysace_fwrite fwrite
# define sysace_ftell  ftell
# define sysace_fseek  fseek
# define sysace_fgetc  fgetc
# define sysace_putc   putc
# define sysace_fgets  fgets
# define sysace_fputs  fputs
# define sysace_feof   feof
# define xil_printf    printf
#endif

#endif /* STDIO_WRAPPER_INCLUDED */



