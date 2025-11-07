================================================================================
PROGRAM: stsg-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: Filter.cu
// RELATIVE PATH: stsg-cuda/Filter.cu
////////////////////////////////////////////////////////////////////////////////

﻿#ifdef __CUDACC__
#include <cuda.h>
#endif
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

__global__ void Short_to_Float(const short *imgNDVI, const unsigned char *imgQA,
                               int n_X, int n_Y, int n_B, int n_Years,
                               float *__restrict__ img_NDVI,
                               float *__restrict__ img_QA)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_X)
    return;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (j >= n_Y)
    return;

  for (int k = 0; k < n_B; k++)
  {
    for (int y = 0; y < n_Years; y++)
    {
      int idx = i + j*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B;
      img_NDVI[idx] = float(imgNDVI[idx]) / 10000.f;
        img_QA[idx] = float(  imgQA[idx]);

      if (img_NDVI[idx] < -0.2f || img_NDVI[idx] > 1.f ||
            img_QA[idx] < -1.f || img_QA[idx] > 3.f)
        img_QA[idx] = -1.f;
    }
  }
}

__global__ void Generate_NDVI_reference(float cosyear, int win_NDVI,
                                        const float *__restrict__ img_NDVI,
                                        const float *__restrict__ img_QA,
                                        int n_X, int n_Y, int n_B, int n_Years, 
                                        float *__restrict__ reference_data,
                                        float *__restrict__ d_res_3,
                                        int *__restrict__ d_res_vec_res1)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_X)
    return;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (j >= n_Y)
    return;

  //calculating cosine similarity
  float* res_cosyear = &d_res_3[(i + j * n_X) * (n_Years + 1) * n_Years];
  for (int y_1 = 0; y_1 < n_Years; y_1++)
  {
    for (int y_2 = y_1 + 1; y_2 < n_Years; y_2++)
    {
      double xy_sum = 0;
      double x2_sum = 0;
      double y2_sum = 0;
      for (int k = 0; k < n_B; k++)
      {
        int idx1 = i + j * n_X + k * n_X * n_Y + y_1 * n_X * n_Y * n_B; 
        int idx2 = i + j * n_X + k * n_X * n_Y + y_2 * n_X * n_Y * n_B; 
        if ((img_QA[idx1] == 0.f || img_QA[idx1] == 1.f) &&
            (img_QA[idx2] == 0.f || img_QA[idx2] == 1.f))
        {
          xy_sum += img_NDVI[idx1] * img_NDVI[idx2];
          x2_sum += img_NDVI[idx1] * img_NDVI[idx1];
          y2_sum += img_NDVI[idx2] * img_NDVI[idx2];
        }
      }
      if (x2_sum != 0 && y2_sum != 0)
      {
        res_cosyear[y_2 + y_1 * n_Years] = xy_sum / sqrt(x2_sum * y2_sum);
        res_cosyear[y_1 + y_2 * n_Years] = xy_sum / sqrt(x2_sum * y2_sum);
        res_cosyear[y_1 + y_1 * n_Years] += xy_sum / sqrt(x2_sum * y2_sum);
        res_cosyear[y_2 + y_2 * n_Years] += xy_sum / sqrt(x2_sum * y2_sum);
      }
    }
    res_cosyear[y_1 + y_1 * n_Years] = res_cosyear[y_1 + y_1 * n_Years] / (n_Years - 1);
    res_cosyear[n_Years * n_Years] += res_cosyear[y_1 + y_1 * n_Years];
  }
  res_cosyear[n_Years * n_Years] = res_cosyear[n_Years * n_Years] / n_Years;

  for (int y = 0; y < n_Years; y++)
    res_cosyear[n_Years * n_Years + 1] += (res_cosyear[y + y * n_Years] - res_cosyear[n_Years * n_Years]) * 
                                          (res_cosyear[y + y * n_Years] - res_cosyear[n_Years * n_Years]);
  res_cosyear[n_Years * n_Years + 1] = sqrt(res_cosyear[n_Years * n_Years + 1] / n_Years);
  res_cosyear[n_Years * n_Years] = res_cosyear[n_Years * n_Years] - res_cosyear[n_Years * n_Years + 1];

  //window
  for (int y_1 = 0; y_1 < n_Years; y_1++)
    res_cosyear[y_1] = res_cosyear[y_1 + y_1 * n_Years];
  res_cosyear[n_Years] = res_cosyear[n_Years * n_Years];
  for (int y = n_Years + 1; y < ((n_Years + 1) * n_Years); y++)
    res_cosyear[y] = 0;

  for (int k = 0; k < n_B; k++)
  {
    int count_img_QA = 0;
    float mean_img_QA = 0;
    for (int y = 0; y < n_Years; y++)
    {
      if (res_cosyear[y] >= res_cosyear[n_Years] || res_cosyear[y] >= cosyear)
      {
        int idx = i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B; 
        if (img_QA[idx] == 0.f || img_QA[idx] == 1.f)
        {
          count_img_QA++;
          mean_img_QA += img_NDVI[idx];
        }
      }
    }
    if (count_img_QA >= 1)
      reference_data[i + j * n_X + k * n_X * n_Y] = mean_img_QA / count_img_QA;
  }

  int n_dissimilar_year = 0;
  for (int y_1 = 0; y_1 < n_Years; y_1++)
  {
    if (res_cosyear[y_1] < res_cosyear[n_Years] &&res_cosyear[y_1] < cosyear)
    {
      for (int k2 = -2; k2 <= 2; k2++)
      {
        if (k2 == 0)
          continue;
        double xy_sum = 0;
        double x2_sum = 0;
        double y2_sum = 0;
        for (int k = 0; k < n_B; k++)
        {
          if ((k + k2) < 0 || k + k2 >= n_B)
            continue;

          int idx = i + j * n_X + (k + k2) * n_X * n_Y + y_1 * n_X * n_Y * n_B; 
          int ridx = i + j * n_X + k * n_X * n_Y; 
          if ((img_QA[idx] == 0.f || img_QA[idx] == 1.f)
              && (reference_data[ridx] != 0.f))
          {
            xy_sum += img_NDVI[idx] * reference_data[ridx];
            x2_sum += img_NDVI[idx] * img_NDVI[idx];
            y2_sum += reference_data[ridx] * reference_data[ridx];
          }
        }
        if (x2_sum != 0 && y2_sum != 0)
        {
          res_cosyear[n_Years + 1] = xy_sum / sqrt(x2_sum * y2_sum);
          if (res_cosyear[n_Years + 1] > res_cosyear[y_1])
          {
            res_cosyear[y_1] = res_cosyear[n_Years + 1];
          }
        }
      }
      if (res_cosyear[y_1] >= res_cosyear[n_Years] || res_cosyear[y_1] >= cosyear)
        continue;

      for (int c_k = 0; c_k < n_B; c_k++)
      {
        int n_similar_year = 0;
        for (int y_2 = 0; y_2 < n_Years; y_2++)
        {
          if (res_cosyear[y_2] >= res_cosyear[n_Years] || (res_cosyear[y_2] >= cosyear
              && (img_QA[i + j * n_X + c_k * n_X * n_Y + y_1 * n_X * n_Y * n_B] == 0.f || img_QA[i + j * n_X + c_k * n_X * n_Y + y_1 * n_X * n_Y * n_B] == 1.f)
              && (img_QA[i + j * n_X + c_k * n_X * n_Y + y_2 * n_X * n_Y * n_B] == 0.f || img_QA[i + j * n_X + c_k * n_X * n_Y + y_2 * n_X * n_Y * n_B] == 1.f)))
          {
            double xy_sum = 0;
            double x2_sum = 0;
            double y2_sum = 0;
            for (int k = 1, n = 0; n < win_NDVI * 2 + 1&&((c_k + k)<n_B || (c_k - k) >= 0); k++)
            {
              if ((c_k - k) >= 0
                  && (img_QA[i + j * n_X + (c_k - k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] == 0.f || img_QA[i + j * n_X + (c_k - k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] == 1.f)
                  && (img_QA[i + j * n_X + (c_k - k) * n_X * n_Y + y_2 * n_X * n_Y * n_B] == 0.f || img_QA[i + j * n_X + (c_k - k) * n_X * n_Y + y_2 * n_X * n_Y * n_B] == 1.f))
              {
                xy_sum += img_NDVI[i + j * n_X + (c_k - k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] * img_NDVI[i + j * n_X + (c_k - k) * n_X * n_Y + y_2 * n_X * n_Y * n_B];
                x2_sum += img_NDVI[i + j * n_X + (c_k - k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] * img_NDVI[i + j * n_X + (c_k - k) * n_X * n_Y + y_1 * n_X * n_Y * n_B];
                y2_sum += img_NDVI[i + j * n_X + (c_k - k) * n_X * n_Y + y_2 * n_X * n_Y * n_B] * img_NDVI[i + j * n_X + (c_k - k) * n_X * n_Y + y_2 * n_X * n_Y * n_B];
                n++;
              }
              if ((c_k + k) < n_B
                  && (img_QA[i + j * n_X + (c_k + k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] == 0.f || img_QA[i + j * n_X + (c_k + k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] == 1.f)
                  && (img_QA[i + j * n_X + (c_k + k) * n_X * n_Y + y_2 * n_X * n_Y * n_B] == 0.f || img_QA[i + j * n_X + (c_k + k) * n_X * n_Y + y_2 * n_X * n_Y * n_B] == 1.f))
              {
                xy_sum += img_NDVI[i + j * n_X + (c_k + k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] * img_NDVI[i + j * n_X + (c_k + k) * n_X * n_Y + y_2 * n_X * n_Y * n_B];
                x2_sum += img_NDVI[i + j * n_X + (c_k + k) * n_X * n_Y + y_1 * n_X * n_Y * n_B] * img_NDVI[i + j * n_X + (c_k + k) * n_X * n_Y + y_1 * n_X * n_Y * n_B];
                y2_sum += img_NDVI[i + j * n_X + (c_k + k) * n_X * n_Y + y_2 * n_X * n_Y * n_B] * img_NDVI[i + j * n_X + (c_k + k) * n_X * n_Y + y_2 * n_X * n_Y * n_B];
                n++;
              }
            }
            if (x2_sum != 0 && y2_sum != 0)
            {
              res_cosyear[c_k + n_dissimilar_year * n_B + n_Years] += xy_sum / sqrt(x2_sum * y2_sum);
              n_similar_year++;
            }
          }
        }
        if (n_similar_year != 0)
          res_cosyear[c_k + n_dissimilar_year * n_B + n_Years+2] = res_cosyear[c_k + n_dissimilar_year * n_B + n_Years + 2] / n_similar_year;
      }
      n_dissimilar_year++;
    }
  }

  int count_vec_res1 = 0;
  int* res_vec_res1 = &d_res_vec_res1[(i + j * n_X) * n_B];
  for (int k = 0; k < n_B; k++)
  {
    int count_img_QA = 0;
    float mean_img_QA = 0;
    n_dissimilar_year = 0;
    for (int y = 0; y < n_Years; y++)
    {
      if (res_cosyear[y] >= res_cosyear[n_Years] ||res_cosyear[y] >= cosyear)
      {
        if (img_QA[i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B] == 0.f || 
            img_QA[i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B] == 1.f)
        {
          count_img_QA++;
          mean_img_QA += img_NDVI[i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B];
        }
      }
      else
      {
        if ((res_cosyear[k + n_dissimilar_year * n_B + n_Years + 2] >= res_cosyear[n_Years] ||
             res_cosyear[k + n_dissimilar_year * n_B + n_Years + 2] >= cosyear) &&
            (img_QA[i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B] == 0.f || 
            img_QA[i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B] == 1.f))
        {
          count_img_QA++;
          mean_img_QA += img_NDVI[i + j * n_X + k * n_X * n_Y + y * n_X * n_Y * n_B];
        }
        n_dissimilar_year++;
      }
    }
    if (count_img_QA >= 1)
    {
      reference_data[i + j*n_X + k*n_X*n_Y] = mean_img_QA / count_img_QA;
      res_vec_res1[count_vec_res1++] = k;
    }
  }

  if (count_vec_res1 < n_B && count_vec_res1 > 1)
  {
    double k;
    int x = 0;
    int l = 0;
    if (res_vec_res1[count_vec_res1 - 1] != n_B - 1)
    {
      k = (reference_data[i + j*n_X + res_vec_res1[count_vec_res1 - 1] * n_X*n_Y] - reference_data[i + j*n_X + res_vec_res1[count_vec_res1 - 2] * n_X*n_Y]) / (res_vec_res1[count_vec_res1 - 1] - res_vec_res1[count_vec_res1 - 2]);
      reference_data[i + j*n_X + (n_B - 1)*n_X*n_Y] = reference_data[i + j*n_X + (res_vec_res1[count_vec_res1 - 1])*n_X*n_Y] + k*(n_B - 1 - res_vec_res1[count_vec_res1 - 1]);
      res_vec_res1[count_vec_res1++] = n_B - 1;
    }
    int count_res_vec_res1 = count_vec_res1;
    while (count_vec_res1 < n_B&&x < count_res_vec_res1 - 1)
    {
      l = res_vec_res1[x + 1] - res_vec_res1[x];
      int n = 1;
      while (l > 1)
      {
        k = (reference_data[i + j*n_X + res_vec_res1[x + 1] * n_X*n_Y] - reference_data[i + j*n_X + res_vec_res1[x] * n_X*n_Y]) / (res_vec_res1[x + 1] - res_vec_res1[x]);
        reference_data[i + j*n_X + (res_vec_res1[x] + n)*n_X*n_Y] = reference_data[i + j*n_X + res_vec_res1[x] * n_X*n_Y] + k*n;
        count_vec_res1++;
        n++;
        l--;
      }
      x++;
    }
    if (res_vec_res1[0] != 0)
    {
      k = (reference_data[i + j*n_X + res_vec_res1[1] * n_X*n_Y] - reference_data[i + j*n_X + res_vec_res1[0] * n_X*n_Y]) / (res_vec_res1[1] - res_vec_res1[0]);
      l = res_vec_res1[0];
      int n = 0;
      do
      {
        reference_data[i + j*n_X + n*n_X*n_Y] = reference_data[i + j*n_X + res_vec_res1[0] * n_X*n_Y] - k*l;
        n++;
        l--;
      } while (l >= 1);
    }
  }
}

__global__ void Compute_d_res(const float *img_NDVI, const float*img_QA, const float *reference_data,
int StartY, int TotalY, int Buffer_Up, int Buffer_Dn, int n_X, int n_Y, int n_B, int n_Years, int win, float *d_res)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_X)
    return;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (j >= n_Y - Buffer_Dn- Buffer_Up )
    return;

  float *corr_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4];
  float *Slope_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1)];
  float *Intercept_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 2];
  float *new_corr_similar_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3];
  for (int sj = 0; sj <= win; sj++)
  {
    for (int si = -1 * win; si <= win; si++)
    {
      if (i + si >= 0 && i + si < n_X&&j + sj + StartY >= 0 && j + sj + StartY < TotalY)
      {
        double x_sum = 0;
        double y_sum = 0;
        double x_mean = 0;
        double y_mean = 0;
        double xy_sum = 0;
        double x2_sum = 0;
        double y2_sum = 0;
        for (int k = 0; k < n_B; k++)
        {
          x_sum += reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y];
          y_sum += reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y];
        }
        x_mean = x_sum / n_B;
        y_mean = y_sum / n_B;
        for (int k = 0; k < n_B; k++)
        {
          xy_sum += (reference_data[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean) * (reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean);
          x2_sum += (reference_data[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean) * (reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean);
          y2_sum += (reference_data[i + (j + Buffer_Up)*n_X + k *n_X*n_Y] - y_mean) * (reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean);
        }
        corr_res[si + win + (sj + win)*(2 * win + 1)] = xy_sum / sqrt(x2_sum*y2_sum);
        d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 - si + win + (-1 * sj + win)*(2 * win + 1)] = xy_sum / sqrt(x2_sum*y2_sum);

        int count_tempQA = 0;
        x_sum = 0;
        y_sum = 0;
        x_mean = 0;
        y_mean = 0;
        xy_sum = 0;
        x2_sum = 0;
        y2_sum = 0;
        for (int k = 0; k < n_B; k++)
        {
          for (int y = 0; y < n_Years; y++)
          {
            if ((img_QA[i + (j + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 0.f || 
                 img_QA[i + (j + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 1.f)
                && (img_QA[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 0.f || 
                    img_QA[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 1.f) &&
                    reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] != 0.f &&
                    reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] != 0.f)
            {
              count_tempQA++;
              x_sum += img_NDVI[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y];
              y_sum += img_NDVI[i + (j + Buffer_Up) *n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y];
              xy_sum += (img_NDVI[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean) * (img_NDVI[i + (j + Buffer_Up) *n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean);
              x2_sum += (img_NDVI[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean) * (img_NDVI[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean);
              y2_sum += (img_NDVI[i + (j + Buffer_Up) *n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean) * (img_NDVI[i + (j + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean);
            }
          }
        }
        if (count_tempQA >= 30)
        {
          Slope_res[si + win + (sj + win)*(2 * win + 1)] = (xy_sum*count_tempQA - x_sum*y_sum) / (x2_sum*count_tempQA - x_sum*x_sum);
          Intercept_res[si + win + (sj + win)*(2 * win + 1)] = (x2_sum*y_sum - x_sum*xy_sum) / (x2_sum*count_tempQA - x_sum*x_sum);
          d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) - si + win + (-1 * sj + win)*(2 * win + 1)] = (xy_sum*count_tempQA - y_sum*x_sum) / (y2_sum*count_tempQA - y_sum*y_sum);
          d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 2 - si + win + (-1 * sj + win)*(2 * win + 1)] = (y2_sum*x_sum - y_sum*xy_sum) / (y2_sum*count_tempQA - y_sum*y_sum);

          x_mean = x_sum / count_tempQA;
          y_mean = y_sum / count_tempQA;
          xy_sum = 0;
          x2_sum = 0;
          y2_sum = 0;
          for (int k = 0; k < n_B; k++)
          {
            for (int y = 0; y < n_Years; y++)
            {
              if ((img_QA[i + (j + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 0.f ||
                   img_QA[i + (j + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 1.f) &&
                   (img_QA[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 0.f ||
                    img_QA[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] == 1.f) &&
                    reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] != 0.f &&
                    reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] != 0.f)
              {
                xy_sum += (img_NDVI[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean) * (img_NDVI[i + (j + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean);
                x2_sum += (img_NDVI[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean) * (img_NDVI[i + si + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + k*n_X*n_Y] - x_mean);
                y2_sum += (img_NDVI[i + (j + Buffer_Up)*n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean) * (img_NDVI[i + (j + Buffer_Up) *n_X + k*n_X*n_Y + y*n_X*n_Y*n_B] / reference_data[i + (j + Buffer_Up)*n_X + k*n_X*n_Y] - y_mean);
              }
            }
          }
          new_corr_similar_res[si + win + (sj + win)*(2 * win + 1)] = xy_sum / sqrt(x2_sum*y2_sum);
          d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3 - si + win + (-1 * sj + win)*(2 * win + 1)] = xy_sum / sqrt(x2_sum*y2_sum);
        }

        if (reference_data[(i + si) + (j + sj + Buffer_Up)*n_X + 3 * n_X*n_Y] == 0) //Why 3?
        {
          corr_res[si + win + (sj + win)*(2 * win + 1)] = 0;
          Slope_res[si + win + (sj + win)*(2 * win + 1)] = 0;
          Intercept_res[si + win + (sj + win)*(2 * win + 1)] = 0;
          new_corr_similar_res[si + win + (sj + win)*(2 * win + 1)] = 0;
        }
        if (reference_data[i + (j + Buffer_Up)*n_X + 3 * n_X*n_Y] == 0)
        {
          d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 - si + win + (-1 * sj + win)*(2 * win + 1)] = 0;
          d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) - si + win + (-1 * sj + win)*(2 * win + 1)] = 0;
          d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 2 - si + win + (-1 * sj + win)*(2 * win + 1)] = 0;
          d_res[(i + si + (j + sj)*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3 - si + win + (-1 * sj + win)*(2 * win + 1)] = 0;
        }
      }
    }
  }
}

__global__ void STSG_filter(const float *__restrict__ img_NDVI,
                            const float *__restrict__ img_QA,
                            const float *__restrict__ reference_data,
                            int StartY, int TotalY, int Buffer_Up, int Buffer_Dn,
                            int n_X, int n_Y, int n_B, int n_Years, int win,
                            float sampcorr, int snow_address,
                            float *__restrict__ vector_out,
                            float *__restrict__ d_vector_in,
                            float *__restrict__ d_res,
                            float *__restrict__ d_res_3,
                            int *__restrict__ d_index)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_X)
    return;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (j >= n_Y)
    return;

  int samp = 0;
  int aap = 0;
  int *similar_index = &d_index[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 3];
  float *slope_intercept = &d_res_3[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 3];
  float *corr_similar = &d_res_3[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 3 + (2 * win + 1)*(2 * win + 1) * 2];
  for (int y = 0; y < n_Years; y++)
  {
    float *vector_in = &d_vector_in[(i + j*n_X)*n_B];
    for (int k = 0; k < n_B; k++)
      vector_in[k] = img_NDVI[i + (j + Buffer_Up) *n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B];

    float vector_in_max_1 = vector_in[0];
    float vector_in_max_2 = vector_in[1];
    float vector_in_max_3 = vector_in[2];
    if (vector_in_max_2 >= vector_in_max_1)
    {
      vector_in_max_2 = vector_in_max_1;
      vector_in_max_1 = vector_in[1];
    }
    if (vector_in_max_3 >= vector_in_max_1)
    {
      vector_in_max_3 = vector_in_max_2;
      vector_in_max_2 = vector_in_max_1;
      vector_in_max_1 = vector_in[2];
    }
    else if (vector_in_max_3 >= vector_in_max_2&&vector_in_max_3 < vector_in_max_1)
    {
      vector_in_max_3 = vector_in_max_2;
      vector_in_max_2 = vector_in[2];
    }
    for (int k = 3; k < n_B; k++)
    {
      if (vector_in[k] >= vector_in_max_1)
      {
        vector_in_max_3 = vector_in_max_2;
        vector_in_max_2 = vector_in_max_1;
        vector_in_max_1 = vector_in[k];
      }
      else if (vector_in[k] >= vector_in_max_2&&vector_in[k] < vector_in_max_1)
      {
        vector_in_max_3 = vector_in_max_2;
        vector_in_max_2 = vector_in[k];
      }
      else if (vector_in[k] >= vector_in_max_3&&vector_in[k] < vector_in_max_2)
        vector_in_max_3 = vector_in[k];
    }

    if (((vector_in_max_1 + vector_in_max_2 + vector_in_max_3) / 3) > 0.15f)  //Why top 3?
    {
      int indic = 0;
      //searching similar pixels
      if (y == 0)
      {
        float *corr_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4];
        float *Slope_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1)];
        float *Intercept_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 2];
        float *new_corr_similar_res = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3];
        int count_corr_Slope = 0;
        for (int m = 0; m < (2 * win + 1)*(2 * win + 1); m++)
        {
          if (corr_res[m] >= sampcorr&&Slope_res[m] != 0.f)
            count_corr_Slope++;
        }
        if (count_corr_Slope >= 2)
        {
          samp = count_corr_Slope - 1;
          int *new_corr = &d_index[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 3 + (2 * win + 1)*(2 * win + 1) * 2];
          for (int m = 0; m < (2 * win + 1)*(2 * win + 1); m++)
            new_corr[m] = m;
          for (int m = 0; m < count_corr_Slope; m++)
          {
            for (int n = m + 1; n < (2 * win + 1)*(2 * win + 1); n++)
            {
              if (corr_res[new_corr[m]] < corr_res[new_corr[n]])
              {
                int temp = new_corr[m];
                new_corr[m] = new_corr[n];
                new_corr[n] = temp;
              }
            }
          }

          for (int k = 0; k < samp; k++)
          {
            similar_index[1 + k * 2] = int(new_corr[k + 1] / (2 * win + 1)) + j - win;
            similar_index[k * 2] = new_corr[k + 1] - int(new_corr[k + 1] / (2 * win + 1))*(2 * win + 1) + i - win;
            slope_intercept[1 + k * 2] = Slope_res[int(new_corr[k + 1] / (2 * win + 1)) + (2 * win + 1)*(new_corr[k + 1] - int(new_corr[k + 1] / (2 * win + 1))*(2 * win + 1))];
            slope_intercept[k * 2] = Intercept_res[int(new_corr[k + 1] / (2 * win + 1)) + (2 * win + 1)*(new_corr[k + 1] - int(new_corr[k + 1] / (2 * win + 1))*(2 * win + 1))];
            corr_similar[k] = new_corr_similar_res[int(new_corr[k + 1] / (2 * win + 1)) + (2 * win + 1)* (new_corr[k + 1] - int(new_corr[k + 1] / (2 * win + 1))*(2 * win + 1))];
          }
          aap = 1;
        }
        else
          aap = 0;
      }

      //generate the trend curve
      float *trend_NDVI = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4];
      if (aap == 1)
      {
        int count_trend_NDVI = 0;
        int nocount_trend_NDVI = 0;
        int *res_trend_NDVI = &d_index[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 3 + (2 * win + 1)*(2 * win + 1) * 2];
        int *nores_trend_NDVI = &res_trend_NDVI[n_B];
        int count_conres = 0;
        for (int k = 0; k < n_B; k++)
        {
          float *temp_NDVI = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1)];
          int count_temp_NDVI = 0;
          float total_new_corr_similar = 0;
          float total_new_temp = 0;
          for (int m = 0; m < samp; m++)
          {
            if (similar_index[m * 2] >= 0 && similar_index[m * 2] < n_X && similar_index[m * 2 + 1] + Buffer_Up >= 0 && similar_index[m * 2 + 1] + Buffer_Up < TotalY
                && (img_QA[similar_index[m * 2] + (similar_index[1 + m * 2] + Buffer_Up) * n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 0.f || img_QA[similar_index[m * 2] + (similar_index[1 + m * 2] + Buffer_Up) * n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 1.f)
                && reference_data[similar_index[m * 2] + (similar_index[1 + m * 2] + Buffer_Up) *n_X + k*n_X * (n_Y + Buffer_Up + Buffer_Dn)] != 0.f)
            {
              float new_ratio = img_NDVI[similar_index[m * 2] + (similar_index[1 + m * 2] + Buffer_Up) * n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] / reference_data[similar_index[m * 2] + (similar_index[1 + m * 2] + Buffer_Up)* n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn)];
              temp_NDVI[m] = (slope_intercept[m * 2] + new_ratio*slope_intercept[1 + m * 2])*reference_data[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn)];
              if (temp_NDVI[m] >= 1.f || temp_NDVI[m] <= -0.2f)
                temp_NDVI[m] = 0.f;
              if (temp_NDVI[m] != 0.f)
              {
                count_temp_NDVI++;
                total_new_corr_similar += corr_similar[m];
              }
            }
            else
              temp_NDVI[m] = 0.f;
          }
          if (count_temp_NDVI != 0)
          {
            for (int m = 0; m < samp; m++)
            {
              if (temp_NDVI[m] != 0)
                total_new_temp += corr_similar[m] / total_new_corr_similar * temp_NDVI[m];
            }
            trend_NDVI[k] = total_new_temp;
            if (trend_NDVI[k] != 0)
            {
              res_trend_NDVI[count_trend_NDVI++] = k;
              if (count_trend_NDVI > 1 && k - res_trend_NDVI[count_trend_NDVI - 2] >= 3)
                count_conres++;
            }
            else
              nores_trend_NDVI[nocount_trend_NDVI++] = k;
          }
          else
          {
            trend_NDVI[k] = 0;
            nores_trend_NDVI[nocount_trend_NDVI++] = k;
          }
        }

        //generating the trend_NDVI
        if (count_trend_NDVI >= n_B / 2 && count_conres == 0)
        {
          for (int m = 0; m < nocount_trend_NDVI; m++)
          {
            int sta = 0;
            if (nores_trend_NDVI[m] < res_trend_NDVI[0])
              sta = 0;
            else if (nores_trend_NDVI[m] > res_trend_NDVI[count_trend_NDVI - 1])
              sta = count_trend_NDVI - 4;
            else
            {
              for (int n = 0; n < count_trend_NDVI - 1; n++)
              {
                if (res_trend_NDVI[n] < nores_trend_NDVI[m] && nores_trend_NDVI[m] < res_trend_NDVI[n + 1])
                {
                  if (n - 1 < 0)
                    sta = 0;
                  else if (count_trend_NDVI - n < 4)
                    sta = count_trend_NDVI - 4;
                  else
                    sta = n - 1;
                  break;
                }
              }
            }

            float x[4], y[4];
            for (int n = 0; n < 4; n++)
            {
              x[n] = res_trend_NDVI[sta + n];
              y[n] = trend_NDVI[res_trend_NDVI[sta + n]];
            }
            float sig, p;
            float y2[4] = { 0 };
            float u[4] = { 0 };
            for (int n = 1; n < 3; n++)
            {
              sig = (x[n] - x[n - 1]) / (x[n + 1] - x[n - 1]);
              p = sig*y2[n - 1] + 2.f;
              y2[n] = (sig - 1) / p;
              u[n] = (y[n + 1] - y[n]) / (x[n + 1] - x[n]) - (y[n] - y[n - 1]) / (x[n] - x[n - 1]);
              u[n] = (6.f*u[n] / (x[n + 1] - x[n - 1]) - sig*u[n - 1]) / p;
            }
            for (int n = 3; n >= 0; n--)
              y2[n] = y2[n] * y2[n + 1] + u[n];

            int klo = 0;
            int khi = 3;
            while (khi - klo > 1)            
            {
              int k = (khi + klo) >> 1;
              if (x[k] > nores_trend_NDVI[m])
                khi = k;
              else klo = k;
            }
            float h = x[khi] - x[klo];
            float a = (x[khi] - nores_trend_NDVI[m]) / h;
            float b = (nores_trend_NDVI[m] - x[klo]) / h;
            trend_NDVI[nores_trend_NDVI[m]] = a*y[klo] + b*y[khi] + ((a*a*a - a)*y2[klo] + (b*b*b - b)*y2[khi])*h*h / 6.f;
          }
          indic = 1;
        }
        else
          indic = 0;
      }
      else
        indic = 0;

      //begin; STSG
      if (indic == 1)
      {
        if (snow_address == 1)
        {
          //processing contaminated NDVI by snow
          int count_vector_QA = 0;
          for (int k = 0; k < n_B; k++)
          {
            if (img_QA[i + (j + Buffer_Up) *n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 2.f)
              count_vector_QA++;
          }
          if (count_vector_QA != 0)
          {
            int bv_count = 0;
            float bv_total = 0.;
            for (int yeari = 0; yeari < n_Years; yeari++)
            {
              for (int k = 0; k < 6; k++)
              {
                if (img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + yeari*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 0.f ||
                    img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + yeari*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 1.f)
                {
                  bv_count++;
                  bv_total = bv_total + img_NDVI[i + (j + Buffer_Up) *n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + yeari*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B];
                }
              }
            }
            if (bv_count != 0)
            {
              float bv = bv_total / bv_count;
              for (int k = 0; k < n_B; k++)
              {
                if (img_QA[i + (j + Buffer_Up) *n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 2.f)
                {
                  vector_in[k] = bv;
                  trend_NDVI[k] = bv;
                }
              }
            }
          }
        }

        //Calculate the weights for each point
        float gdis = 0.f;
        float *fl = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 2];
        int count_fl = 0;
        float mean_fl = 0;
        for (int k = 0; k < n_B; k++)
        {
          if (img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 0.f ||
              img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 1.f)
          {
            fl[k] = vector_in[k] - trend_NDVI[k];
            count_fl++;
            mean_fl += fl[k];
          }
          else
            fl[k] = -1.f;
        }
        if (count_fl != 0)
          mean_fl = mean_fl / count_fl;
        for (int k = 0; k < n_B; k++)
        {
          if (fl[k] == -1.f)
            fl[k] = mean_fl;
        }

        for (int k = 0; k < n_B; k++)
        {
          float min_fl = 0;
          float max_fl = 0;
          for (int k = 0; k < n_B; k++)
          {
            if (min_fl > fl[k])
              min_fl = fl[k];
            if (max_fl < fl[k])
              max_fl = fl[k];
          }
          fl[k] = (fl[k] - min_fl) / (max_fl - min_fl);
          if ((vector_in[k] - trend_NDVI[k]) >= 0.f)
            gdis = gdis + fl[k] * (vector_in[k] - trend_NDVI[k]);
          else
            gdis = gdis + fl[k] * (trend_NDVI[k] - vector_in[k]);
        }

        for (int k = 0; k < n_B; k++)
        {
          if (img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 0.f)
            trend_NDVI[k] = vector_in[k];
          if (img_QA[i + (j + Buffer_Up) *n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] != 0.f &&
              img_QA[i + (j + Buffer_Up) *n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] != 1.f)
            vector_in[k] = trend_NDVI[k];
        }

        float *vec_fil = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3];
        float ormax = gdis;
        int loop_times = 1;
        while (gdis <= ormax && loop_times < 50)
        {
          loop_times = loop_times + 1;
          for (int k = 0; k < n_B; k++)
            vec_fil[k] = trend_NDVI[k];
          //The Savitzky - Golay fitting
          //savgolFilter = SAVGOL(4, 4, 0, 6); set the window width(4, 4) and degree(6) for repetition
          double savgolFilter[] = { -0.00543880, 0.0435097, -0.152289, 0.304585, 0.619267, 0.304585, -0.152289, 0.0435097, -0.00543880 };
          int savgolFilterW = sizeof(savgolFilter) / sizeof(savgolFilter[0]);
          int ra4W = n_B;
          float *new_ra4 = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3 + n_B];
          for (int ii = 0; ii < savgolFilterW + ra4W - 1; ii++)
          {
            if (ii < (savgolFilterW - 1) / 2)
              new_ra4[ii] = ((vector_in[0] >= trend_NDVI[0]) ? vector_in[0] : trend_NDVI[0]);
            else if (ii >((savgolFilterW - 1) / 2 + ra4W - 1))
              new_ra4[ii] = ((vector_in[ra4W - 1] >= trend_NDVI[ra4W - 1]) ? vector_in[ra4W - 1] : trend_NDVI[ra4W - 1]);
            else
              new_ra4[ii] = ((vector_in[ii - (savgolFilterW - 1) / 2] >= trend_NDVI[ii - (savgolFilterW - 1) / 2]) ? vector_in[ii - (savgolFilterW - 1) / 2] : trend_NDVI[ii - (savgolFilterW - 1) / 2]);
          }
          for (int ii = 0; ii < ra4W; ii++)
          {
            float temp = 0;
            for (int jj = 0; jj < savgolFilterW; jj++)
              temp += savgolFilter[jj] * new_ra4[ii + jj];
            trend_NDVI[ii] = temp;
          }
          ormax = gdis;
          //Calculate the fitting - effect index
          gdis = 0.f;
          for (int k = 0; k < n_B; k++)
          {
            if ((vector_in[k] - trend_NDVI[k]) >= 0)
              gdis = gdis + fl[k] * (vector_in[k] - trend_NDVI[k]);
            else
              gdis = gdis + fl[k] * (trend_NDVI[k] - vector_in[k]);
          }
        }

        for (int k = 0; k < n_B; k++)
          vector_out[i + (j + StartY)*n_X + k*n_X*TotalY + y*n_X*TotalY*n_B] = vec_fil[k];
        for (int smi = 0; smi < n_B - 4; smi++)
        {
          float a1 = vec_fil[smi];
          float a2 = vec_fil[smi + 1];
          float a3 = vec_fil[smi + 2];
          float a4 = vec_fil[smi + 3];
          float a5 = vec_fil[smi + 4];
          if ((a1 > a2) && (a2 < a3) && (a3 > a4) && (a4 < a5))
          {
            vector_out[i + (j + StartY)*n_X + (smi + 1) * n_X*TotalY + y*n_X*TotalY*n_B] = (a1 + a3) / 2.f;
            vector_out[i + (j + StartY)*n_X + (smi + 3) * n_X*TotalY + y*n_X*TotalY*n_B] = (a3 + a5) / 2.f;
          }
        }
      }

      // SG filter
      if (indic == 0)
      {
        if (snow_address == 1)
        {
          //processing contaminated NDVI by snow
          int count_vector_QA = 0;
          for (int k = 0; k < n_B; k++)
          {
            if (img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 2.f)
              count_vector_QA++;
          }
          if (count_vector_QA != 0)
          {
            int bv_count = 0;
            float bv_total = 0.;
            for (int yeari = 0; yeari < n_Years; yeari++)
            {
              for (int k = 0; k < 6; k++)
              {
                if (img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + yeari*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 0.f ||
                    img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + yeari*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 1.f)
                {
                  bv_count++;
                  bv_total = bv_total + img_NDVI[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + yeari*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B];
                }
              }
            }
            if (bv_count != 0)
            {
              float bv = bv_total / bv_count;
              for (int k = 0; k < n_B; k++)
              {
                if (img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] == 2.f)
                {
                  vector_in[k] = bv;
                  trend_NDVI[k] = bv;
                }
              }
            }
          }
        }

        int count_vector_QA = 0;
        int *res_vector_QA = &d_index[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 3 + (2 * win + 1)*(2 * win + 1) * 2];
        for (int k = 0; k < n_B; k++)
        {
          if (img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] <= 2.f &&
              img_QA[i + (j + Buffer_Up)*n_X + k*n_X*(n_Y + Buffer_Up + Buffer_Dn) + y*n_X*(n_Y + Buffer_Up + Buffer_Dn)*n_B] != -1.f)
            res_vector_QA[count_vector_QA++] = k;
        }
        if (count_vector_QA < n_B&&count_vector_QA>1)
        {
          double k;
          int x = 0;
          int l = 0;
          if (res_vector_QA[count_vector_QA - 1] != n_B - 1)
          {
            k = (vector_in[res_vector_QA[count_vector_QA - 1]] - vector_in[res_vector_QA[count_vector_QA - 2]]) / (res_vector_QA[count_vector_QA - 1] - res_vector_QA[count_vector_QA - 2]);
            vector_in[n_B - 1] = vector_in[res_vector_QA[count_vector_QA - 1]] + k*(n_B - 1 - res_vector_QA[count_vector_QA - 1]);
            res_vector_QA[count_vector_QA++] = n_B - 1;
          }
          int count_res_vector_QA = count_vector_QA;
          while (count_vector_QA < n_B&&x < count_res_vector_QA - 1)
          {
            l = res_vector_QA[x + 1] - res_vector_QA[x];
            int n = 1;
            while (l > 1)
            {
              k = (vector_in[res_vector_QA[x + 1]] - vector_in[res_vector_QA[x]]) / (res_vector_QA[x + 1] - res_vector_QA[x]);
              vector_in[res_vector_QA[x] + n] = vector_in[res_vector_QA[x]] + k*n;
              count_vector_QA++;
              n++;
              l--;
            }
            x++;
          }
          if (res_vector_QA[0] != 0)
          {
            k = (vector_in[res_vector_QA[1]] - vector_in[res_vector_QA[0]]) / (res_vector_QA[1] - res_vector_QA[0]);
            l = res_vector_QA[0];
            int n = 0;
            do
            {
              vector_in[n] = vector_in[res_vector_QA[0]] - k*l;
              n++;
              l--;
            } while (l >= 1);
          }
        }

        float* rst = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3];
        //savgolFilter = SAVGOL(4, 4, 0, 2); set the window width(4, 4) and degree(2) for computing trend curve
        double savgolFilter[] = { -0.0909091, 0.0606061, 0.168831, 0.233766, 0.255411, 0.233766, 0.168831, 0.0606061, -0.0909091 };
        int savgolFilterW = sizeof(savgolFilter) / sizeof(savgolFilter[0]);
        int vector_inW = n_B;
        float *new_vector_in = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3 + n_B];
        for (int ii = 0; ii < savgolFilterW + vector_inW - 1; ii++)
        {
          if (ii < (savgolFilterW - 1) / 2)
            new_vector_in[ii] = vector_in[0];
          else if (ii >((savgolFilterW - 1) / 2 + vector_inW - 1))
            new_vector_in[ii] = vector_in[vector_inW - 1];
          else
            new_vector_in[ii] = vector_in[ii - (savgolFilterW - 1) / 2];
        }
        for (int ii = 0; ii < vector_inW; ii++)
        {
          float temp = 0;
          for (int jj = 0; jj < savgolFilterW; jj++)
            temp += savgolFilter[jj] * new_vector_in[ii + jj];
          rst[ii] = temp;
        }

        //Calculate the weights for each point
        float gdis = 0.0;
        float *fl = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 2];
        float maxdif = 0;
        for (int k = 0; k < n_B; k++)
        {
          if ((vector_in[k] - rst[k]) >= 0)
            fl[k] = vector_in[k] - rst[k];
          else
            fl[k] = rst[k] - vector_in[k];
          if (k == 0)
            maxdif = fl[k];
          else
          {
            if (maxdif < fl[k])
              maxdif = fl[k];
          }
        }
        for (int k = 0; k < n_B; k++)
        {
          if (vector_in[k] >= rst[k])
          {
            fl[k] = 1.f;
            gdis = gdis + fl[k] * (vector_in[k] - rst[k]);
          }
          else
          {
            fl[k] = 1.f - (rst[k] - vector_in[k]) / maxdif;
            gdis = gdis + fl[k] * (rst[k] - vector_in[k]);
          }
        }

        float ormax = gdis;
        int loop_times = 1;
        while (gdis <= ormax && loop_times < 15)
        {
          loop_times = loop_times + 1;
          for (int k = 0; k < n_B; k++)
            vector_out[i + (j + StartY)*n_X + k*n_X*TotalY + y*n_X*TotalY*n_B] = rst[k];
          //The Savitzky - Golay fitting
          //savgolFilter = SAVGOL(4, 4, 0, 6); set the window width(4, 4) and degree(6) for repetition
          double savgolFilter[] = { -0.00543880, 0.0435097, -0.152289, 0.304585, 0.619267, 0.304585, -0.152289, 0.0435097, -0.00543880 };
          int savgolFilterW = sizeof(savgolFilter) / sizeof(savgolFilter[0]);
          int ra4W = n_B;
          float *new_ra4 = &d_res[(i + j*n_X)*(2 * win + 1)*(2 * win + 1) * 4 + (2 * win + 1)*(2 * win + 1) * 3 + n_B];
          for (int ii = 0; ii < savgolFilterW + ra4W - 1; ii++)
          {
            if (ii < (savgolFilterW - 1) / 2)
              new_ra4[ii] = (vector_in[0] >= rst[0]) ? vector_in[0] : rst[0];
            else if (ii >((savgolFilterW - 1) / 2 + ra4W - 1))
              new_ra4[ii] = (vector_in[ra4W - 1] >= rst[ra4W - 1]) ? vector_in[ra4W - 1] : rst[ra4W - 1];
            else
              new_ra4[ii] = (vector_in[ii - (savgolFilterW - 1) / 2] >= rst[ii - (savgolFilterW - 1) / 2]) ? vector_in[ii - (savgolFilterW - 1) / 2] : rst[ii - (savgolFilterW - 1) / 2];
          }
          for (int ii = 0; ii < ra4W; ii++)
          {
            float temp = 0;
            for (int jj = 0; jj < savgolFilterW; jj++)
              temp += savgolFilter[jj] * new_ra4[ii + jj];
            rst[ii] = temp;
          }
          ormax = gdis;
          //Calculate the fitting - effect index
          gdis = 0.f;
          for (int k = 0; k < n_B; k++)
          {
            if ((vector_in[k] - rst[k]) >= 0)
              gdis = gdis + fl[k] * (vector_in[k] - rst[k]);
            else
              gdis = gdis + fl[k] * (rst[k] - vector_in[k]);
          }
        }
      }
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: Filter.h
// RELATIVE PATH: stsg-cuda/Filter.h
////////////////////////////////////////////////////////////////////////////////

#pragma once

#ifndef FILTER_H
#define FILTER_H


__global__ void Short_to_Float(const short *imgNDVI, const unsigned char *imgQA, int n_X, int n_Y, int n_B, int n_Years,
float *__restrict__ img_NDVI, float *__restrict__ img_QA);

__global__ void Generate_NDVI_reference(float cosyear, int win_NDVI, const float *img_NDVI, const float *img_QA, int n_X, int n_Y, int n_B, int n_Years, 
float *__restrict__ reference_data, float *__restrict__ d_res_3, int *__restrict__ d_res_vec_res1);

__global__ void Compute_d_res(const float *img_NDVI, const float*img_QA, const float *reference_data,
int StartY, int TotalY, int Buffer_Up, int Buffer_Dn, int n_X, int n_Y, int n_B, int n_Years, int win, float *d_res);

__global__ void STSG_filter(const float *img_NDVI, const float *img_QA, const float *reference_data, int StartY, int TotalY, int Buffer_Up, int Buffer_Dn, int n_X, int n_Y, int n_B, int n_Years, int win, float sampcorr, int snow_address,
float *__restrict__ vector_out, float *__restrict__ d_vector_in, float *__restrict__ d_res, float *__restrict__ d_res_3, int *__restrict__ d_index);

#endif // !FILTER_H



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: stsg-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

//******************************************************************
//cuSTSG is used to reconstruct high-quality NDVI time series data(MODIS/SPOT) based on STSG
//
//This procedure cuSTSG is the source code for the first version of cuSTSG.
//This is a parallel computing code using GPU.
//
//Coded by Yang Xue
// Reference:Xue Yang, Jin Chen, Qingfeng Guan, Huan Gao, and Wei Xia.
// Enhanced Spatial-Temporal Savitzky-Golay Method for Reconstructing High-quality NDVI Time Series: Reduced Sensitivity
// to Quality Flags and Improved Computational Efficiency.Transactions on Geoscience and Remote Sensing
//******************************************************************

#include <iostream>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <cuda.h>
#include <gdal/gdal_priv.h>
#include "Filter.h"

using namespace std;

int main(int argc, char *argv[])
{
  GDALAllRegister();

  //parameters
  if (argc != 2)
  {
    cout << "No parameter file!" << endl;
    return 1;
  }

  ifstream parameter(argv[1]);
  if (!parameter)
  {
    cout << "Can't open parameter file!" << endl;
    return 1;
  }

  int* Years = nullptr;
  string NDVI_path, Reliability_path, STSG_Test_path;
  float cosyear, sampcorr;
  int win_year, win, snow_address, n_Years;
  string par;
  while (getline(parameter, par))
  {
    if (par.substr(0, 2) == "//" || par == "")
      continue;

    for (int i = 0; i < par.size(); )
    {
      if (isspace(par[i]))
        par.erase(i,1);
      else
        i++;
    }
    if (par.substr(0, par.find("=")) == "Years")
    {
      vector<int> year;
      while (par.rfind(",") < par.size())
      {
        year.push_back(stoi(par.substr(par.rfind(",") + 1)));
        par = par.substr(0, par.rfind(","));
      }
      year.push_back(stoi(par.substr(par.rfind("=") + 1)));

      n_Years = year.size();
      Years = new int[n_Years];
      for (int i = 0; i < n_Years; i++)
        Years[i] = year[n_Years - i - 1];
    }
    else if (par.substr(0, par.find("=")) == "NDVI_path")
      NDVI_path = par.substr(par.find("=") + 1);
    else if (par.substr(0, par.find("=")) == "Reliability_path")
      Reliability_path = par.substr(par.find("=") + 1);
    else if (par.substr(0, par.find("=")) == "STSG_Test_path")
      STSG_Test_path = par.substr(par.find("=") + 1);
    else if (par.substr(0, par.find("=")) == "cosyear")
      cosyear = stof(par.substr(par.find("=") + 1));
    else if (par.substr(0, par.find("=")) == "win_year")
      win_year = stoi(par.substr(par.find("=") + 1));
    else if (par.substr(0, par.find("=")) == "win")
      win = stoi(par.substr(par.find("=") + 1));
    else if (par.substr(0, par.find("=")) == "sampcorr")
      sampcorr = stof(par.substr(par.find("=") + 1));
    else if (par.substr(0, par.find("=")) == "snow_address")
      snow_address = stoi(par.substr(par.find("=") + 1));
  }
  parameter.close();

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  cout << "Device name:" << prop.name << endl;
  size_t const totalGlobalMem = std::min(prop.totalGlobalMem, 4UL*1024*1024*1024);
  cout << "Device global memory used: " << totalGlobalMem / 1024 / 1024 << " MB" << endl;

  vector<GDALDataset*> NDVI(n_Years);
  vector<GDALDataset*> QA(n_Years);
  int n_X, n_Y, n_B;
  GDALDataType type_NDVI, type_QA;
  for (int i = 0; i < n_Years; i++)
  {
    string FileName = NDVI_path + to_string(Years[i]);
    NDVI[i] = (GDALDataset*)GDALOpen(FileName.c_str(), GA_ReadOnly);
    if (i == 0)
    {
      n_X = NDVI[i]->GetRasterXSize();
      n_Y = NDVI[i]->GetRasterYSize();
      n_B = NDVI[i]->GetRasterCount();
      type_NDVI = NDVI[i]->GetRasterBand(1)->GetRasterDataType();
    }

    FileName = Reliability_path + to_string(Years[i]);
    QA[i] = (GDALDataset*)GDALOpen(FileName.c_str(), GA_ReadOnly);
    if (i == 0)
      type_QA = QA[i]->GetRasterBand(1)->GetRasterDataType();
  }

  cout << "Execution start " << endl;
  size_t PerYSize = n_X*n_B *(n_Years * sizeof(short) + n_Years * sizeof(unsigned char) + 2 * n_Years * sizeof(float) + sizeof(int) + sizeof(float) + n_Years * sizeof(float)) + n_X*(2 * win + 1)*(2 * win + 1) *(7 * sizeof(float) + 3 * sizeof(int));
  if (totalGlobalMem <= 2 * win*n_X*n_B* (n_Years * sizeof(short) + n_Years * sizeof(unsigned char) + 2 * n_Years * sizeof(float) + sizeof(float)) + n_X*n_Y*n_B*n_Years*sizeof(float))
  {
    cout << "Size of vector_out is larger than total device global memory. Exit!" << endl;
    return 1;
  }

  size_t PerStep = (totalGlobalMem - 2 * win*n_X*n_B* (n_Years * sizeof(short) + n_Years * sizeof(unsigned char) + 2 * n_Years * sizeof(float) + sizeof(float)) - n_X*n_Y*n_B*n_Years*sizeof(float)) / PerYSize;
  int Loops = 1;
  if (PerStep < n_Y)
  {
    Loops = n_Y / PerStep + 1;
    PerStep = n_Y / Loops + 1;
  }

  float *d_vector_out;
  size_t nBytes = n_X*n_Y*n_B*n_Years * sizeof(float);
  cudaMalloc((void**)&d_vector_out, nBytes);
  cudaMemset((void*)d_vector_out, 0, nBytes);
  nBytes = win*n_X*(2 * win + 1)*(2 * win + 1) * 4 * sizeof(float);
  float *res = (float*)malloc(nBytes);
  memset((void*)res, 0, nBytes);
  int last_Buffer_Dn = 0;

  printf("Number of loops: %d\n", Loops);
  for (int i = 1, StartY = 0; i <= Loops && StartY < n_Y; i++, StartY += PerStep)
  {
    cout << "Loop " << i << endl;
    if (i == Loops)
      PerStep = n_Y - StartY;

    int Buffer_Up = 0;
    int Buffer_Dn = 0;
    if (StartY + PerStep < n_Y - win)
      Buffer_Dn = win;
    else
      Buffer_Dn = n_Y - PerStep - StartY;
    if (StartY >= win)
      Buffer_Up = win;
    else
      Buffer_Up = StartY;

    int blkwidth = 16;
    int blkheight = 16;
    dim3 blocks(blkwidth, blkheight);
    dim3 grids(n_X % blkwidth == 0 ? n_X / blkwidth : n_X / blkwidth + 1, (PerStep + Buffer_Up + Buffer_Dn) % blkheight == 0 ? (PerStep + Buffer_Up + Buffer_Dn) / blkheight : (PerStep + Buffer_Up + Buffer_Dn) / blkheight + 1);

    short *img_NDVI = new short[(PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B*n_Years];
    unsigned char *img_QA = new unsigned char[(PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B*n_Years];
    for (int i = 0; i < n_Years; i++)
    {
      NDVI[i]->RasterIO(GF_Read, 0, StartY - Buffer_Up, n_X, (PerStep + Buffer_Up + Buffer_Dn), &img_NDVI[i*(PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B], n_X, (PerStep + Buffer_Up + Buffer_Dn), type_NDVI, n_B, nullptr, 0, 0, 0);
      QA[i]->RasterIO(GF_Read, 0, StartY - Buffer_Up, n_X, (PerStep + Buffer_Up + Buffer_Dn), &img_QA[i*(PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B], n_X, (PerStep + Buffer_Up + Buffer_Dn), type_QA, n_B, nullptr, 0, 0, 0);
    }

    short *d_imgNDVI;
    nBytes = (PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B*n_Years * sizeof(short);
    cudaMalloc((void**)&d_imgNDVI, nBytes);
    cudaMemcpy((void*)d_imgNDVI, (void*)img_NDVI, nBytes, cudaMemcpyHostToDevice);
    unsigned char *d_imgQA;
    nBytes = (PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B*n_Years * sizeof(unsigned char);
    cudaMalloc((void**)&d_imgQA, nBytes);
    cudaMemcpy((void*)d_imgQA, (void*)img_QA, nBytes, cudaMemcpyHostToDevice);
    float *d_img_NDVI, *d_img_QA;
    nBytes = (PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B*n_Years * sizeof(float);
    cudaMalloc((void**)&d_img_NDVI, nBytes);
    cudaMalloc((void**)&d_img_QA, nBytes);
    cudaMemset((void*)d_img_NDVI, 0, nBytes);
    cudaMemset((void*)d_img_QA, 0, nBytes);
    float *d_NDVI_Reference, *d_res;
    nBytes = (PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B * sizeof(float);
    cudaMalloc((void**)&d_NDVI_Reference, nBytes);
    cudaMemset((void*)d_NDVI_Reference, 0, nBytes);
    nBytes = (PerStep + Buffer_Dn)*n_X*(2 * win + 1)*(2 * win + 1) * 4 * sizeof(float);
    cudaMalloc((void**)&d_res, nBytes);
    cudaMemset((void*)d_res, 0, nBytes);
    nBytes = last_Buffer_Dn*n_X*(2 * win + 1)*(2 * win + 1) * 4 * sizeof(float);
    cudaMemcpy((void*)d_res, (void*)res, nBytes, cudaMemcpyHostToDevice);

    int *d_res_vec_res1;
    nBytes = (PerStep + Buffer_Up + Buffer_Dn)*n_X*n_B * sizeof(int);
    cudaMalloc((void**)&d_res_vec_res1, nBytes);
    cudaMemset((void*)d_res_vec_res1, 0, nBytes);
    float *d_vector_in, *d_res_3;
    nBytes = PerStep*n_X* n_B * sizeof(float);
    cudaMalloc((void**)&d_vector_in, nBytes);
    cudaMemset((void*)d_vector_in, 0, nBytes);
    nBytes = PerStep*n_X*(2 * win + 1)*(2 * win + 1) * 3 * sizeof(float);
    cudaMalloc((void**)&d_res_3, nBytes);//(slope_intercept(2);corr_similar;)
    cudaMemset((void*)d_res_3, 0, nBytes);
    int *d_index;
    nBytes = PerStep*n_X*(2 * win + 1)*(2 * win + 1) * 3 * sizeof(int);
    cudaMalloc((void**)&d_index, nBytes);//(similar_index(2);new_corr;)
    cudaMemset((void*)d_index, 0, nBytes);
    cudaDeviceSynchronize();

    auto start = std::chrono::steady_clock::now();
    Short_to_Float <<<grids, blocks >>>(d_imgNDVI, d_imgQA, n_X, (PerStep + Buffer_Up + Buffer_Dn), n_B, n_Years, d_img_NDVI, d_img_QA);

    Generate_NDVI_reference <<<grids, blocks >>>(cosyear, win_year, d_img_NDVI, d_img_QA, n_X, (PerStep + Buffer_Up + Buffer_Dn), n_B, n_Years, d_NDVI_Reference, d_res_3, d_res_vec_res1);

    nBytes = PerStep*n_X*(2 * win + 1)*(2 * win + 1) * 3 * sizeof(float);
    cudaMemset((void*)d_res_3, 0, nBytes);

    Compute_d_res <<<grids, blocks >>>(d_img_NDVI, d_img_QA, d_NDVI_Reference, StartY, n_Y, Buffer_Up, Buffer_Dn, n_X, (PerStep + Buffer_Up + Buffer_Dn), n_B, n_Years, win, d_res);

    STSG_filter <<<grids, blocks >>>(d_img_NDVI, d_img_QA, d_NDVI_Reference, StartY, n_Y, Buffer_Up, Buffer_Dn, n_X, PerStep, n_B, n_Years, win, sampcorr, snow_address, d_vector_out, d_vector_in, d_res, d_res_3, d_index);

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    cout << "Total kernel time: " << time * 1e-9f  << " s" << endl;

    nBytes = win*n_X*(2 * win + 1)*(2 * win + 1) * 4 * sizeof(float);
    memset((void*)res, 0, nBytes);
    nBytes = Buffer_Dn*n_X*(2 * win + 1)*(2 * win + 1) * 4 * sizeof(float);
    cudaMemcpy((void*)res, (void*)&d_res[(PerStep + Buffer_Dn - win)*n_X*(2 * win + 1)*(2 * win + 1) * 4], nBytes, cudaMemcpyDeviceToHost);
    last_Buffer_Dn = Buffer_Dn;

    delete[] img_NDVI;
    delete[] img_QA;
    cudaFree((void*)d_imgNDVI);
    cudaFree((void*)d_imgQA);
    cudaFree((void*)d_img_NDVI);
    cudaFree((void*)d_img_QA);
    cudaFree((void*)d_NDVI_Reference);
    cudaFree((void*)d_res);
    cudaFree((void*)d_res_vec_res1);
    cudaFree((void*)d_vector_in);
    cudaFree((void*)d_res_3);
    cudaFree((void*)d_index);
  }
  free((void*)res);

  float *vector_out = new float[n_X*n_Y*n_B*n_Years];
  nBytes = n_X*n_Y*n_B*n_Years* sizeof(float);
  cudaMemcpy((void*)vector_out, (void*)d_vector_out, nBytes, cudaMemcpyDeviceToHost);
  cudaFree((void*)d_vector_out);

  long cnt = 0;
  double sum = 0;
  for (int i = 0; i < n_X*n_Y*n_B*n_Years; i++) {
    if (vector_out[i] < 1.f || vector_out[i] > 0.f) {
      sum += vector_out[i];
      cnt++;
    }
  }
  cout << "Checksum: " << sum << " " << cnt << " " << sum / cnt << endl;

  delete[] vector_out;

  return 0;
}


