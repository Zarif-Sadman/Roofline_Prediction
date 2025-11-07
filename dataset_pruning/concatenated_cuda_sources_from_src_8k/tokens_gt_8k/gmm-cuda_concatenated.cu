================================================================================
PROGRAM: gmm-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: cluster.cu
// RELATIVE PATH: gmm-cuda/cluster.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Inverts a square matrix (stored as a 1D float array)
 * 
 * actualsize - the dimension of the matrix
 *
 * written by Mike Dinolfo 12/98
 * version 1.0
 */
void invert_cpu(float* data, int actualsize, float* log_determinant)  {
  int maxsize = actualsize;
  int n = actualsize;
  *log_determinant = 0.0;

  if (actualsize == 1) { // special case, dimensionality == 1
    *log_determinant = ::logf(data[0]);
    data[0] = 1.0 / data[0];
  } else if(actualsize >= 2) { // dimensionality >= 2
    for (int i=1; i < actualsize; i++) data[i] /= data[0]; // normalize row 0
    for (int i=1; i < actualsize; i++)  { 
      for (int j=i; j < actualsize; j++)  { // do a column of L
        float sum = 0.0;
        for (int k = 0; k < i; k++)  
          sum += data[j*maxsize+k] * data[k*maxsize+i];
        data[j*maxsize+i] -= sum;
      }
      if (i == actualsize-1) continue;
      for (int j=i+1; j < actualsize; j++)  {  // do a row of U
        float sum = 0.0;
        for (int k = 0; k < i; k++)
          sum += data[i*maxsize+k]*data[k*maxsize+j];
        data[i*maxsize+j] = 
          (data[i*maxsize+j]-sum) / data[i*maxsize+i];
      }
    }

    for(int i=0; i<actualsize; i++) {
      *log_determinant += ::log10(fabs(data[i*n+i]));
      //printf("log_determinant: %e\n",*log_determinant); 
    }
    for ( int i = 0; i < actualsize; i++ )  // invert L
      for ( int j = i; j < actualsize; j++ )  {
        float x = 1.0;
        if ( i != j ) {
          x = 0.0;
          for ( int k = i; k < j; k++ ) 
            x -= data[j*maxsize+k]*data[k*maxsize+i];
        }
        data[j*maxsize+i] = x / data[j*maxsize+j];
      }
    for ( int i = 0; i < actualsize; i++ )   // invert U
      for ( int j = i; j < actualsize; j++ )  {
        if ( i == j ) continue;
        float sum = 0.0;
        for ( int k = i; k < j; k++ )
          sum += data[k*maxsize+j]*( (i==k) ? 1.0 : data[i*maxsize+k] );
        data[i*maxsize+j] = -sum;
      }
    for ( int i = 0; i < actualsize; i++ )   // final inversion
      for ( int j = 0; j < actualsize; j++ )  {
        float sum = 0.0;
        for ( int k = ((i>j)?i:j); k < actualsize; k++ )  
          sum += ((j==k)?1.0:data[j*maxsize+k])*data[k*maxsize+i];
        data[j*maxsize+i] = sum;
      }

  } else {
    PRINT("Error: Invalid dimensionality for invert(...)\n");
  }
}

///////////////////////////////////////////////////////////////////////////////
// Validate command line arguments
///////////////////////////////////////////////////////////////////////////////
int validateArguments(int argc, char** argv, int* num_clusters, int* target_num_clusters) {
  if(argc <= 5 && argc >= 4) {
    // parse num_clusters
    if(!sscanf(argv[1],"%d",num_clusters)) {
      printf("Invalid number of starting clusters\n\n");
      printUsage(argv);
      return 1;
    } 

    // Check bounds for num_clusters
    if(*num_clusters < 1) {
      printf("Invalid number of starting clusters\n\n");
      printUsage(argv);
      return 1;
    }

    // parse infile
    FILE* infile = fopen(argv[2],"r");
    if(!infile) {
      printf("Invalid infile.\n\n");
      printUsage(argv);
      return 2;
    } 

    // parse target_num_clusters
    if(argc == 5) {
      if(!sscanf(argv[4],"%d",target_num_clusters)) {
        printf("Invalid number of desired clusters.\n\n");
        printUsage(argv);
        return 4;
      }
      if(*target_num_clusters > *num_clusters) {
        printf("target_num_clusters must be less than equal to num_clusters\n\n");
        printUsage(argv);
        return 4;
      }
    } else {
      *target_num_clusters = 0;
    }

    // Clean up so the EPA is happy
    fclose(infile);
    return 0;
  } else {
    printUsage(argv);
    return 1;
  }
}

///////////////////////////////////////////////////////////////////////////////
// Print usage statement
///////////////////////////////////////////////////////////////////////////////
void printUsage(char** argv)
{
  printf("Usage: %s num_clusters infile outfile [target_num_clusters]\n",argv[0]);
  printf("\t num_clusters: The number of starting clusters\n");
  printf("\t infile: ASCII space-delimited FCS data file\n");
  printf("\t outfile: Clustering results output file\n");
  printf("\t target_num_clusters: A desired number of clusters. Must be less than or equal to num_clusters\n");
}

void writeCluster(FILE* f, clusters_t &clusters, const int c, const int num_dimensions) {
  fprintf(f,"Probability: %f\n", clusters.pi[c]);
  fprintf(f,"N: %f\n",clusters.N[c]);
  fprintf(f,"Means: ");
  for(int i=0; i<num_dimensions; i++){
    fprintf(f,"%f ",clusters.means[c*num_dimensions+i]);
  }
  fprintf(f,"\n");

  fprintf(f,"\nR Matrix:\n");
  for(int i=0; i<num_dimensions; i++) {
    for(int j=0; j<num_dimensions; j++) {
      fprintf(f,"%f ", clusters.R[c*num_dimensions*num_dimensions+i*num_dimensions+j]);
    }
    fprintf(f,"\n");
  }
  fflush(f);   
}

void add_clusters(clusters_t &clusters, const int c1, const int c2, clusters_t &temp_cluster, const int num_dimensions) {
  float wt1,wt2;

  wt1 = (clusters.N[c1]) / (clusters.N[c1] + clusters.N[c2]);
  wt2 = 1.0f - wt1;

  // Compute new weighted means
  for(int i=0; i<num_dimensions;i++) {
    temp_cluster.means[i] = wt1*clusters.means[c1*num_dimensions+i] + wt2*clusters.means[c2*num_dimensions+i];
  }

  // Compute new weighted covariance
  for(int i=0; i<num_dimensions; i++) {
    for(int j=i; j<num_dimensions; j++) {
      // Compute R contribution from cluster1
      temp_cluster.R[i*num_dimensions+j] = ((temp_cluster.means[i]-clusters.means[c1*num_dimensions+i])
          *(temp_cluster.means[j]-clusters.means[c1*num_dimensions+j])
          +clusters.R[c1*num_dimensions*num_dimensions+i*num_dimensions+j])*wt1;
      // Add R contribution from cluster2
      temp_cluster.R[i*num_dimensions+j] += ((temp_cluster.means[i]-clusters.means[c2*num_dimensions+i])
          *(temp_cluster.means[j]-clusters.means[c2*num_dimensions+j])
          +clusters.R[c2*num_dimensions*num_dimensions+i*num_dimensions+j])*wt2;
      // Because its symmetric...
      temp_cluster.R[j*num_dimensions+i] = temp_cluster.R[i*num_dimensions+j];
    }
  }

  // Compute pi
  temp_cluster.pi[0] = clusters.pi[c1] + clusters.pi[c2];

  // compute N
  temp_cluster.N[0] = clusters.N[c1] + clusters.N[c2];

  float log_determinant;
  // Copy R to Rinv matrix
  memcpy(temp_cluster.Rinv,temp_cluster.R,sizeof(float)*num_dimensions*num_dimensions);
  // Invert the matrix
  invert_cpu(temp_cluster.Rinv,num_dimensions,&log_determinant);
  // Compute the constant
  temp_cluster.constant[0] = (-num_dimensions)*0.5f*::logf(2.0f*PI)-0.5f*log_determinant;

  // avgvar same for all clusters
  temp_cluster.avgvar[0] = clusters.avgvar[0];
}

void copy_cluster(clusters_t &dest, const int c_dest, clusters_t &src, const int c_src, const int num_dimensions) {
  dest.N[c_dest] = src.N[c_src];
  dest.pi[c_dest] = src.pi[c_src];
  dest.constant[c_dest] = src.constant[c_src];
  dest.avgvar[c_dest] = src.avgvar[c_src];
  memcpy(&(dest.means[c_dest*num_dimensions]),&(src.means[c_src*num_dimensions]),sizeof(float)*num_dimensions);
  memcpy(&(dest.R[c_dest*num_dimensions*num_dimensions]),&(src.R[c_src*num_dimensions*num_dimensions]),sizeof(float)*num_dimensions*num_dimensions);
  memcpy(&(dest.Rinv[c_dest*num_dimensions*num_dimensions]),&(src.Rinv[c_src*num_dimensions*num_dimensions]),sizeof(float)*num_dimensions*num_dimensions);
  // do we need to copy memberships?
}

void printCluster(clusters_t &clusters, const int c, const int num_dimensions) {
  writeCluster(stdout,clusters,c,num_dimensions);
}

float cluster_distance(clusters_t &clusters, const int c1, const int c2, clusters_t &temp_cluster, const int num_dimensions) {
  // Add the clusters together, this updates pi,means,R,N and stores in temp_cluster
  add_clusters(clusters,c1,c2,temp_cluster,num_dimensions);

  return clusters.N[c1]*clusters.constant[c1] + clusters.N[c2]*clusters.constant[c2] - temp_cluster.N[0]*temp_cluster.constant[0];
}


// Free the cluster data structures on host
void freeCluster(clusters_t* c) {
  free(c->N);
  free(c->pi);
  free(c->constant);
  free(c->avgvar);
  free(c->means);
  free(c->R);
  free(c->Rinv);
  free(c->memberships);
}

// Free the cluster data structures on device
void freeClusterDevice(clusters_t* c) {
  CUDA_SAFE_CALL(cudaFree(c->N));
  CUDA_SAFE_CALL(cudaFree(c->pi));
  CUDA_SAFE_CALL(cudaFree(c->constant));
  CUDA_SAFE_CALL(cudaFree(c->avgvar));
  CUDA_SAFE_CALL(cudaFree(c->means));
  CUDA_SAFE_CALL(cudaFree(c->R));
  CUDA_SAFE_CALL(cudaFree(c->Rinv));
  CUDA_SAFE_CALL(cudaFree(c->memberships));
}

// Setup the cluster data structures on host
void setupCluster(clusters_t* c, const int num_clusters, const int num_events, const int num_dimensions) {
  c->N = (float*) malloc(sizeof(float)*num_clusters);
  c->pi = (float*) malloc(sizeof(float)*num_clusters);
  c->constant = (float*) malloc(sizeof(float)*num_clusters);
  c->avgvar = (float*) malloc(sizeof(float)*num_clusters);
  c->means = (float*) malloc(sizeof(float)*num_dimensions*num_clusters);
  c->R = (float*) malloc(sizeof(float)*num_dimensions*num_dimensions*num_clusters);
  c->Rinv = (float*) malloc(sizeof(float)*num_dimensions*num_dimensions*num_clusters);
  c->memberships = (float*) malloc(sizeof(float)*num_events*num_clusters);
}

// Setup the cluster data structures on device
clusters_t* setupClusterDevice(clusters_t* c, const int num_clusters, const int num_events, const int num_dimensions) {
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->N, sizeof(float)*num_clusters));
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->pi, sizeof(float)*num_clusters));
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->constant, sizeof(float)*num_clusters));
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->avgvar, sizeof(float)*num_clusters));
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->means, sizeof(float)*num_dimensions*num_clusters));
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->R, sizeof(float)*num_dimensions*num_dimensions*num_clusters));
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->Rinv, sizeof(float)*num_dimensions*num_dimensions*num_clusters));
  CUDA_SAFE_CALL(cudaMalloc((void**) &c->memberships, 
        sizeof(float)*num_events*(num_clusters+NUM_CLUSTERS_PER_BLOCK-num_clusters % NUM_CLUSTERS_PER_BLOCK)));

  clusters_t* d_clusters;
  CUDA_SAFE_CALL(cudaMalloc((void**) &d_clusters, sizeof(clusters_t)));

  // Copy Cluster data to device
  CUDA_SAFE_CALL(cudaMemcpy(d_clusters, c, sizeof(clusters_t), cudaMemcpyHostToDevice));
  DEBUG("Finished copying cluster data to device.\n");
  return d_clusters;
}

void copyClusterFromDevice(clusters_t* c, clusters_t *c_tmp, clusters_t* d_c, const int num_clusters, const int num_dimensions) {
  if (d_c != NULL)
    CUDA_SAFE_CALL(cudaMemcpy(c_tmp, d_c, sizeof(clusters_t),cudaMemcpyDeviceToHost));
  // copy all of the arrays from the structs
  CUDA_SAFE_CALL(cudaMemcpy(c->N, c_tmp->N, sizeof(float)*num_clusters,cudaMemcpyDeviceToHost));
  CUDA_SAFE_CALL(cudaMemcpy(c->pi, c_tmp->pi, sizeof(float)*num_clusters,cudaMemcpyDeviceToHost));
  CUDA_SAFE_CALL(cudaMemcpy(c->constant, c_tmp->constant, sizeof(float)*num_clusters,cudaMemcpyDeviceToHost));
  CUDA_SAFE_CALL(cudaMemcpy(c->avgvar, c_tmp->avgvar, sizeof(float)*num_clusters,cudaMemcpyDeviceToHost));
  CUDA_SAFE_CALL(cudaMemcpy(c->means, c_tmp->means, sizeof(float)*num_dimensions*num_clusters,cudaMemcpyDeviceToHost));
  CUDA_SAFE_CALL(cudaMemcpy(c->R, c_tmp->R, sizeof(float)*num_dimensions*num_dimensions*num_clusters,cudaMemcpyDeviceToHost));
  CUDA_SAFE_CALL(cudaMemcpy(c->Rinv, c_tmp->Rinv, sizeof(float)*num_dimensions*num_dimensions*num_clusters,cudaMemcpyDeviceToHost));
}

void copyClusterToDevice(clusters_t* c, clusters_t *c_tmp, const int num_clusters, const int num_dimensions) {
  CUDA_SAFE_CALL(cudaMemcpy(c_tmp->N, c->N, sizeof(float)*num_clusters,cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(c_tmp->pi, c->pi, sizeof(float)*num_clusters,cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(c_tmp->constant, c->constant, sizeof(float)*num_clusters,cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(c_tmp->avgvar, c->avgvar, sizeof(float)*num_clusters,cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(c_tmp->means, c->means, sizeof(float)*num_dimensions*num_clusters,cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(c_tmp->R, c->R, sizeof(float)*num_dimensions*num_dimensions*num_clusters,cudaMemcpyHostToDevice));
  CUDA_SAFE_CALL(cudaMemcpy(c_tmp->Rinv, c->Rinv, sizeof(float)*num_dimensions*num_dimensions*num_clusters,cudaMemcpyHostToDevice));
}

clusters_t* cluster(int original_num_clusters, int desired_num_clusters, 
    int* final_num_clusters, int num_dimensions, int num_events, 
    float* fcs_data_by_event) {

  int regroup_iterations = 0;
  int params_iterations = 0;
  int reduce_iterations = 0;
  int ideal_num_clusters = original_num_clusters;
  int stop_number;

  // Number of clusters to stop iterating at.
  if(desired_num_clusters == 0) {
    stop_number = 1;
  } else {
    stop_number = desired_num_clusters;
  }

  // Transpose the event data (allows coalesced access pattern in E-step kernel)
  // This has consecutive values being from the same dimension of the data 
  // (num_dimensions by num_events matrix)
  float* fcs_data_by_dimension  = (float*) malloc(sizeof(float)*num_events*num_dimensions);

  for(int e=0; e<num_events; e++) {
    for(int d=0; d<num_dimensions; d++) {
      if(isnan(fcs_data_by_event[e*num_dimensions+d])) {
        printf("Error: Found NaN value in input data. Exiting.\n");
        return NULL;
      }
      fcs_data_by_dimension[d*num_events+e] = fcs_data_by_event[e*num_dimensions+d];
    }
  }    


  PRINT("Number of events: %d\n",num_events);
  PRINT("Number of dimensions: %d\n\n",num_dimensions);
  PRINT("Starting with %d cluster(s), will stop at %d cluster(s).\n",original_num_clusters,stop_number);

  // This the shared memory space between the GPUs
  clusters_t clusters;
  setupCluster(&clusters, original_num_clusters, num_events, num_dimensions);


  // another set of clusters for saving the results of the best configuration
  clusters_t *saved_clusters = (clusters_t*) malloc(sizeof(clusters_t));
  setupCluster(saved_clusters, original_num_clusters, num_events, num_dimensions);

  DEBUG("Finished allocating shared cluster structures on host\n");

  // hold the result from regroup kernel
  float* shared_likelihoods = (float*) malloc(sizeof(float)*NUM_BLOCKS);
  float likelihood, old_likelihood;
  float min_rissanen = FLT_MAX;

  // Used as a temporary cluster for combining clusters in "distance" computations
  clusters_t scratch_cluster;
  setupCluster(&scratch_cluster, 1, num_events, num_dimensions);

  DEBUG("Finished allocating memory on host for clusters.\n");

  // Setup the cluster data structures on device
  // First allocate structures on the host, CUDA malloc the arrays
  // Then CUDA malloc structures on the device and copy them over
  clusters_t temp_clusters;
  clusters_t *d_clusters = setupClusterDevice(&temp_clusters, original_num_clusters, num_events, num_dimensions);

  // allocate device memory for FCS data
  float* d_fcs_data_by_event;
  float* d_fcs_data_by_dimension;

  // allocate and copy relavant FCS data to device.
  int mem_size = num_dimensions * num_events * sizeof(float);
  CUDA_SAFE_CALL(cudaMalloc( (void**) &d_fcs_data_by_event, mem_size));
  CUDA_SAFE_CALL(cudaMalloc( (void**) &d_fcs_data_by_dimension, mem_size));
  CUDA_SAFE_CALL(cudaMemcpy( d_fcs_data_by_event, fcs_data_by_event, mem_size,cudaMemcpyHostToDevice) );
  CUDA_SAFE_CALL(cudaMemcpy( d_fcs_data_by_dimension, fcs_data_by_dimension, mem_size,cudaMemcpyHostToDevice) );

  DEBUG("GPU: Finished copying FCS data to device.\n");

  //////////////// Initialization done, starting kernels //////////////// 
  DEBUG("Invoking seed_clusters kernel.\n");

  // seed_clusters sets initial pi values, 
  // finds the means / covariances and copies it to all the clusters
  seed_clusters_kernel<<< 1, NUM_THREADS_MSTEP >>>( d_fcs_data_by_event, d_clusters, num_dimensions, original_num_clusters, num_events);

  // Computes the R matrix inverses, and the gaussian constant
  constants_kernel<<<original_num_clusters, NUM_THREADS_MSTEP>>>(d_clusters,original_num_clusters,num_dimensions);

  // copy clusters from the device
  copyClusterFromDevice(&clusters, &temp_clusters, d_clusters, original_num_clusters, num_dimensions);

  DEBUG("Starting Clusters\n");
  for(int c=0; c < original_num_clusters; c++) {
    DEBUG("Cluster #%d\n",c);

    DEBUG("\tN: %f\n",clusters.N[c]); 
    DEBUG("\tpi: %f\n",clusters.pi[c]); 

    // means
    DEBUG("\tMeans: ");
    for(int d=0; d < num_dimensions; d++) {
      DEBUG("%.2f ",clusters.means[c*num_dimensions+d]);
    }
    DEBUG("\n");

    DEBUG("\tR:\n\t");
    for(int d=0; d < num_dimensions; d++) {
      for(int e=0; e < num_dimensions; e++)
        DEBUG("%.2f ",clusters.R[c*num_dimensions*num_dimensions+d*num_dimensions+e]);
      DEBUG("\n\t");
    }
    DEBUG("R-inverse:\n\t");
    for(int d=0; d < num_dimensions; d++) {
      for(int e=0; e < num_dimensions; e++)
        DEBUG("%.2f ",clusters.Rinv[c*num_dimensions*num_dimensions+d*num_dimensions+e]);
      DEBUG("\n\t");
    }
    DEBUG("\n");
    DEBUG("\tAvgvar: %e\n",clusters.avgvar[c]);
    DEBUG("\tConstant: %e\n",clusters.constant[c]);

  }

  // synchronize after first gpu does the seeding, copy result to all gpus
  copyClusterToDevice(&clusters, &temp_clusters, original_num_clusters, num_dimensions);

  // Calculate an epsilon value
  float epsilon = (1+num_dimensions+0.5f*(num_dimensions+1)*num_dimensions)*
    ::logf((float)num_events*num_dimensions)*0.001f;
  int iters;

  //epsilon = 1e-6;
  PRINT("Gaussian.cu: epsilon = %f\n",epsilon);

  float* d_likelihoods;
  CUDA_SAFE_CALL(cudaMalloc((void**) &d_likelihoods, sizeof(float)*NUM_BLOCKS));

  // Variables for GMM reduce order
  float distance, min_distance = 0.0;
  float rissanen;
  int min_c1, min_c2;

  for(int num_clusters=original_num_clusters; num_clusters >= stop_number; num_clusters--) {
    /*************** EM ALGORITHM *****************************/

    // do initial E-step
    // Calculates a cluster membership probability
    // for each event and each cluster.
    DEBUG("Invoking E-step kernels.");
    estep1<<<dim3(num_clusters,NUM_BLOCKS), NUM_THREADS_ESTEP>>>(d_fcs_data_by_dimension,d_clusters,num_dimensions,num_events);
    estep2<<<NUM_BLOCKS, NUM_THREADS_ESTEP>>>(d_fcs_data_by_dimension,d_clusters,num_dimensions,num_clusters,num_events,d_likelihoods);
    regroup_iterations++;

    // Copy the likelihood totals from each block, sum them up to get a total
    CUDA_SAFE_CALL(cudaMemcpy(shared_likelihoods,d_likelihoods,sizeof(float)*NUM_BLOCKS,cudaMemcpyDeviceToHost));
    likelihood = 0.0;
    for(int i=0;i<NUM_BLOCKS;i++) {
      likelihood += shared_likelihoods[i]; 
    }
    DEBUG("Likelihood: %e\n",likelihood);

    float change = epsilon*2;

    PRINT("Performing EM algorithm on %d clusters.\n",num_clusters);
    iters = 0;
    // This is the iterative loop for the EM algorithm.
    // It re-estimates parameters, re-computes constants, and then regroups the events
    // These steps keep repeating until the change in likelihood is less than some epsilon        
    while(iters < MIN_ITERS || (fabs(change) > epsilon && iters < MAX_ITERS)) {
      old_likelihood = likelihood;

      DEBUG("Invoking reestimate_parameters (M-step) kernel.");

      // This kernel computes a new N, pi isn't updated until compute_constants though
      mstep_N<<<num_clusters, NUM_THREADS_MSTEP>>>(d_clusters,num_dimensions,num_clusters,num_events);

      CUDA_SAFE_CALL(cudaMemcpy(clusters.N,temp_clusters.N,sizeof(float)*num_clusters,cudaMemcpyDeviceToHost));

      dim3 gridDim1(num_clusters, num_dimensions);
      dim3 blockDim1(NUM_THREADS_MSTEP, 1);
      mstep_means<<<gridDim1, blockDim1>>>(d_fcs_data_by_dimension,d_clusters,
          num_dimensions,num_clusters,num_events);
      CUDA_SAFE_CALL(cudaMemcpy(clusters.means,temp_clusters.means,
            sizeof(float)*num_clusters*num_dimensions,cudaMemcpyDeviceToHost));

      // Reduce means for all clusters, copy back to device
      for(int c=0; c < num_clusters; c++) {
        DEBUG("Cluster %d  Means:", c);
        for(int d=0; d < num_dimensions; d++) {
          if(clusters.N[c] > 0.5f) {
            clusters.means[c*num_dimensions+d] /= clusters.N[c];
          } else {
            clusters.means[c*num_dimensions+d] = 0.0f;
          }
          DEBUG(" %f",clusters.means[c*num_dimensions+d]);
        }
        DEBUG("\n");
      }
      CUDA_SAFE_CALL(cudaMemcpy(temp_clusters.means,clusters.means,
            sizeof(float)*num_clusters*num_dimensions,cudaMemcpyHostToDevice));

      // Covariance is symmetric, so we only need to compute N*(N+1)/2 matrix elements per cluster
      dim3 gridDim2((num_clusters+NUM_CLUSTERS_PER_BLOCK-1)/NUM_CLUSTERS_PER_BLOCK,
          num_dimensions*(num_dimensions+1)/2);
      mstep_covariance2<<<gridDim2, blockDim1>>>(d_fcs_data_by_dimension,d_clusters,
          num_dimensions,num_clusters,num_events);
      CUDA_SAFE_CALL(cudaMemcpy(clusters.R,temp_clusters.R,
            sizeof(float)*num_clusters*num_dimensions*num_dimensions,cudaMemcpyDeviceToHost));

    DEBUG("After cov2\tR:\n\t");
    for(int c=0; c < num_clusters; c++) 
     for(int d=0; d < num_dimensions; d++) 
       for(int e=0; e < num_dimensions; e++)
         DEBUG("%.2f ",clusters.R[c*num_dimensions*num_dimensions+d*num_dimensions+e]);
    DEBUG("\n");
    
      // Reduce R for all clusters, copy back to device
      {
        for(int c=0; c < num_clusters; c++) {
          if(clusters.N[c] > 0.5f) {
            for(int d=0; d < num_dimensions*num_dimensions; d++) {
              clusters.R[c*num_dimensions*num_dimensions+d] /= clusters.N[c];
            }
          } else {
            for(int i=0; i < num_dimensions; i++) {
              for(int j=0; j < num_dimensions; j++) {
                if(i == j) {
                  clusters.R[c*num_dimensions*num_dimensions+i*num_dimensions+j] = 1.0;
                } else {
                  clusters.R[c*num_dimensions*num_dimensions+i*num_dimensions+j] = 0.0;
                }
              }
            }
          }
        }
      }
      CUDA_SAFE_CALL(cudaMemcpy(temp_clusters.R,clusters.R,
            sizeof(float)*num_clusters*num_dimensions*num_dimensions,cudaMemcpyHostToDevice));

      //CUT_CHECK_ERROR("M-step Kernel execution failed: ");
      params_iterations++;

      DEBUG("Invoking constants kernel.");

      // Inverts the R matrices, computes the constant, normalizes cluster probabilities
      constants_kernel<<<num_clusters, NUM_THREADS_MSTEP>>>(d_clusters,num_clusters,num_dimensions);
      CUDA_SAFE_CALL(cudaMemcpy(clusters.constant, temp_clusters.constant, 
            sizeof(float)*num_clusters,cudaMemcpyDeviceToHost));
      for(int temp_c=0; temp_c < num_clusters; temp_c++)
        DEBUG("Cluster %d constant: %e\n",temp_c,clusters.constant[temp_c]);

      DEBUG("Invoking regroup (E-step) kernel with %d blocks.\n",NUM_BLOCKS);
      // Compute new cluster membership probabilities for all the events
      estep1<<<dim3(num_clusters,NUM_BLOCKS), NUM_THREADS_ESTEP>>>(d_fcs_data_by_dimension,d_clusters,num_dimensions,num_events);
      estep2<<<NUM_BLOCKS, NUM_THREADS_ESTEP>>>(d_fcs_data_by_dimension,d_clusters,num_dimensions,num_clusters,num_events,d_likelihoods);
      regroup_iterations++;

      // check if kernel execution generated an error
      //CUT_CHECK_ERROR("Kernel execution failed");

      // Copy the likelihood totals from each block, sum them up to get a total
      CUDA_SAFE_CALL(cudaMemcpy(shared_likelihoods,d_likelihoods,sizeof(float)*NUM_BLOCKS,cudaMemcpyDeviceToHost));
      {
        likelihood = 0.0;
        for(int i=0;i<NUM_BLOCKS;i++) {
          likelihood += shared_likelihoods[i]; 
        }
        DEBUG("Likelihood: %e\n",likelihood);
      }
      change = likelihood - old_likelihood;
      DEBUG("GPU 0: Change in likelihood: %e\n",change);

      iters++;
    }

    DEBUG("GPU done with EM loop\n");

    // copy all of the arrays from the device
    copyClusterFromDevice(&clusters, &temp_clusters, NULL, num_clusters, num_dimensions);

    CUDA_SAFE_CALL(cudaMemcpy(clusters.memberships, temp_clusters.memberships, sizeof(float)*num_events*num_clusters,cudaMemcpyDeviceToHost));

    DEBUG("GPU done with copying cluster data from device\n");

    // Calculate Rissanen Score
    rissanen = -likelihood + 0.5f*(num_clusters*(1.0f+num_dimensions+0.5f*(num_dimensions+1.0f)*num_dimensions)-1.0f)*::logf((float)num_events*num_dimensions);
    PRINT("\nLikelihood: %e\n",likelihood);
    PRINT("\nRissanen Score: %e\n",rissanen);

    // Save the cluster data the first time through, so we have a base rissanen score and result
    // Save the cluster data if the solution is better and the user didn't specify a desired number
    // If the num_clusters equals the desired number, stop
    if(num_clusters == original_num_clusters || (rissanen < min_rissanen && desired_num_clusters == 0) || (num_clusters == desired_num_clusters)) {
      min_rissanen = rissanen;
      ideal_num_clusters = num_clusters;
      memcpy(saved_clusters->N,clusters.N,sizeof(float)*num_clusters);
      memcpy(saved_clusters->pi,clusters.pi,sizeof(float)*num_clusters);
      memcpy(saved_clusters->constant,clusters.constant,sizeof(float)*num_clusters);
      memcpy(saved_clusters->avgvar,clusters.avgvar,sizeof(float)*num_clusters);
      memcpy(saved_clusters->means,clusters.means,sizeof(float)*num_dimensions*num_clusters);
      memcpy(saved_clusters->R,clusters.R,sizeof(float)*num_dimensions*num_dimensions*num_clusters);
      memcpy(saved_clusters->Rinv,clusters.Rinv,sizeof(float)*num_dimensions*num_dimensions*num_clusters);
      memcpy(saved_clusters->memberships,clusters.memberships,sizeof(float)*num_events*num_clusters);
    }
    /**************** Reduce GMM Order ********************/
    // Don't want to reduce order on the last iteration
    if(num_clusters > stop_number) {
      //startTimer(timers.cpu);
      {
        // First eliminate any "empty" clusters 
        for(int i=num_clusters-1; i >= 0; i--) {
          if(clusters.N[i] < 0.5) {
            DEBUG("Cluster #%d has less than 1 data point in it.\n",i);
            for(int j=i; j < num_clusters-1; j++) {
              copy_cluster(clusters,j,clusters,j+1,num_dimensions);
            }
            num_clusters--;
          }
        }

        min_c1 = 0;
        min_c2 = 1;
        DEBUG("Number of non-empty clusters: %d\n",num_clusters); 
        // For all combinations of subclasses...
        // If the number of clusters got really big might need to do a non-exhaustive search
        // Even with 100*99/2 combinations this doesn't seem to take too long
        for(int c1=0; c1<num_clusters;c1++) {
          for(int c2=c1+1; c2<num_clusters;c2++) {
            // compute distance function between the 2 clusters
            distance = cluster_distance(clusters,c1,c2,scratch_cluster,num_dimensions);

            // Keep track of minimum distance
            if((c1 ==0 && c2 == 1) || distance < min_distance) {
              min_distance = distance;
              min_c1 = c1;
              min_c2 = c2;
            }
          }
        }

        PRINT("\nMinimum distance between (%d,%d). Combining clusters\n",min_c1,min_c2);
        // Add the two clusters with min distance together
        add_clusters(clusters,min_c1,min_c2,scratch_cluster,num_dimensions);

        // Copy new combined cluster into the main group of clusters, compact them
        copy_cluster(clusters,min_c1,scratch_cluster,0,num_dimensions);

        for(int i=min_c2; i < num_clusters-1; i++) {
          //printf("Copying cluster %d to cluster %d\n",i+1,i);
          copy_cluster(clusters,i,clusters,i+1,num_dimensions);
        }
      }

      // Copy the clusters back to the device
      copyClusterToDevice(&clusters, &temp_clusters, num_clusters, num_dimensions);

    } // GMM reduction block 
    reduce_iterations++;

  } // outer loop from M to 1 clusters
  PRINT("\nFinal rissanen Score was: %f, with %d clusters.\n",min_rissanen,ideal_num_clusters);


  CUDA_SAFE_CALL(cudaFree(d_likelihoods));
  CUDA_SAFE_CALL(cudaFree(d_fcs_data_by_event));
  CUDA_SAFE_CALL(cudaFree(d_fcs_data_by_dimension));
  CUDA_SAFE_CALL(cudaFree(d_clusters));

  freeCluster(&scratch_cluster);
  freeCluster(&clusters);
  freeClusterDevice(&temp_clusters);
  free(fcs_data_by_dimension);
  free(shared_likelihoods);

  *final_num_clusters = ideal_num_clusters;
  return saved_clusters;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: gaussian.h
// RELATIVE PATH: gmm-cuda/gaussian.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Parameters file for gaussian mixture model based clustering application
 *
 * Written By: Andrew Pangborn
 * 09/2009
 *
 * Department of Computer Engineering
 * Rochester Institute of Technology
 *
 */

#include <stdio.h> // for FILE typedef

#ifndef GAUSSIAN_H
#define GAUSSIAN_H

#define PI  3.1415926535897931f
#define COVARIANCE_DYNAMIC_RANGE 1E6

// if 0, uses random, else picks events uniformly distributed in data set
#define UNIFORM_SEED 0

// if 1, removes data points such that the total is a multiple of 16*num_gpus
// Ensures memory alignment and therefore maximum performance
// set to 0 if losing data points is unacceptable
#define TRUNCATE 1

// Number of blocks per cluster for the E-step
#define	NUM_BLOCKS 24
#define NUM_THREADS_ESTEP 256 // should be a power of 2 for parallel reductions to work
#define NUM_THREADS_MSTEP 256 // should be a power of 2 for parallel reductions to work
#define NUM_DIMENSIONS 24
#define NUM_CLUSTERS_PER_BLOCK 6

// Which GPU to use, if more than 1
#define DEVICE 0

// Using only diagonal covariance matrix, thus all dimensions are considered independent
// Reduces computation complexity of some kernels by a factor of D
#define DIAG_ONLY 0

// Maximum number of iterations for the EM convergence loop
#define MAX_ITERS 200
#define MIN_ITERS 1

// Prints verbose output during the algorithm
// Enables the DEBUG macro
#define ENABLE_DEBUG 0

// Used to enable regular print outs (such as the Rissanen scores, clustering results)
// This should be enabled for general use and disabled for performance evaluations only
#define ENABLE_PRINT 1

// Used to enable output of cluster results to .results and .summary files
// Disable for performance testing
#define ENABLE_OUTPUT 1

// Used to enable EMUPRINT macro, this can only be used when compiled for
// in emulation mode. It is used to print out during cuda kernels
#define EMU 0

#if ENABLE_DEBUG
#define DEBUG(fmt, ...) printf(fmt, ## __VA_ARGS__)
#else
#define DEBUG(fmt, ...)
#endif

#if ENABLE_PRINT
#define PRINT(fmt, ...) printf(fmt, ## __VA_ARGS__)
#else
#define PRINT(fmt, ...)
#endif

#ifdef EMU
#define EMUPRINT(fmt, ...) printf(fmt, ## __VA_ARGS__)
#else
#define EMUPRINT(fmt, ...)
#endif

#define CUDA_SAFE_CALL( call) do {                                 \
    cudaError err = call;                                                    \
    if( cudaSuccess != err) {                                                \
        fprintf(stderr, "Cuda error in file '%s' in line %i : %s.\n",        \
            __FILE__, __LINE__, cudaGetErrorString( err) );                  \
             exit(EXIT_FAILURE);                                             \
    } } while (0)


typedef struct 
{
    // Key for array lengths
    //  N = number of events
    //  M = number of clusters
    //  D = number of dimensions
    float* N;        // expected # of pixels in cluster: [M]
    float* pi;       // probability of cluster in GMM: [M]
    float* constant; // Normalizing constant [M]
    float* avgvar;    // average variance [M]
    float* means;   // Spectral mean for the cluster: [M*D]
    float* R;      // Covariance matrix: [M*D*D]
    float* Rinv;   // Inverse of covariance matrix: [M*D*D]
    float* memberships; // Fuzzy memberships: [N*M]
} clusters_t;

int validateArguments(int argc, char** argv, int* num_clusters, FILE** infile, FILE** outfile);
void printUsage(char** argv);
#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: gaussian_kernel.cu
// RELATIVE PATH: gmm-cuda/gaussian_kernel.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * CUDA Kernels for Expectation Maximization with Gaussian Mixture Models
 *
 * Author: Andrew Pangborn
 * 
 * Department of Computer Engineering
 * Rochester Institute of Technology
 */


#ifndef _TEMPLATE_KERNEL_H_
#define _TEMPLATE_KERNEL_H_

#include "gaussian.h"

/*
 * Compute the multivariate mean of the FCS data
 */ 
__device__ void mvtmeans(float* fcs_data, int num_dimensions, int num_events, float* means) {
  int tid = threadIdx.x;

  if(tid < num_dimensions) {
    means[tid] = 0.0;

    // Sum up all the values for each dimension
    for(int i = 0; i < num_events; i++) {
      means[tid] += fcs_data[i*num_dimensions+tid];
    }

    // Divide by the # of elements to get the average
    means[tid] /= (float) num_events;
  }
}

__device__ void averageVariance(float* fcs_data, float* means, int num_dimensions, int num_events, float* avgvar) {
  int tid = threadIdx.x;

  __shared__ float variances[NUM_DIMENSIONS];
  __shared__ float total_variance;

  // Compute average variance for each dimension
  if(tid < num_dimensions) {
    variances[tid] = 0.0;
    // Sum up all the variance
    for(int i = 0; i < num_events; i++) {
      // variance = (data - mean)^2
      variances[tid] += (fcs_data[i*num_dimensions + tid])*(fcs_data[i*num_dimensions + tid]);
    }
    variances[tid] /= (float) num_events;
    variances[tid] -= means[tid]*means[tid];
  }

  __syncthreads();

  if(tid == 0) {
    total_variance = 0.0;
    for(int i=0; i<num_dimensions;i++) {
      total_variance += variances[i];
    }
    *avgvar = total_variance / (float) num_dimensions;
  }
}

// Inverts an NxN matrix 'data' stored as a 1D array in-place
// 'actualsize' is N
// Computes the log of the determinant of the origianl matrix in the process
__device__ void invert(float* data, int actualsize, float* log_determinant)  {
  int maxsize = actualsize;
  int n = actualsize;

  if(threadIdx.x == 0) {
    *log_determinant = 0.0;

    // sanity check        
    if (actualsize == 1) {
      *log_determinant = logf(data[0]);
      data[0] = 1.f / data[0];
    } else {

      for (int i=1; i < actualsize; i++) data[i] /= data[0]; // normalize row 0
      for (int i=1; i < actualsize; i++)  { 
        for (int j=i; j < actualsize; j++)  { // do a column of L
          float sum = 0.0;
          for (int k = 0; k < i; k++)  
            sum += data[j*maxsize+k] * data[k*maxsize+i];
          data[j*maxsize+i] -= sum;
        }
        if (i == actualsize-1) continue;
        for (int j=i+1; j < actualsize; j++)  {  // do a row of U
          float sum = 0.0;
          for (int k = 0; k < i; k++)
            sum += data[i*maxsize+k]*data[k*maxsize+j];
          data[i*maxsize+j] = 
            (data[i*maxsize+j]-sum) / data[i*maxsize+i];
        }
      }

      for(int i=0; i<actualsize; i++) {
        *log_determinant += logf(fabs(data[i*n+i]));
      }

      for ( int i = 0; i < actualsize; i++ )  // invert L
        for ( int j = i; j < actualsize; j++ )  {
          float x = 1.f;
          if ( i != j ) {
            x = 0.0;
            for ( int k = i; k < j; k++ ) 
              x -= data[j*maxsize+k]*data[k*maxsize+i];
          }
          data[j*maxsize+i] = x / data[j*maxsize+j];
        }
      for ( int i = 0; i < actualsize; i++ )   // invert U
        for ( int j = i; j < actualsize; j++ )  {
          if ( i == j ) continue;
          float sum = 0.0;
          for ( int k = i; k < j; k++ )
            sum += data[k*maxsize+j]*( (i==k) ? 1.f : data[i*maxsize+k] );
          data[i*maxsize+j] = -sum;
        }
      for ( int i = 0; i < actualsize; i++ )   // final inversion
        for ( int j = 0; j < actualsize; j++ )  {
          float sum = 0.0;
          for ( int k = ((i>j)?i:j); k < actualsize; k++ )  
            sum += ((j==k)?1.f:data[j*maxsize+k])*data[k*maxsize+i];
          data[j*maxsize+i] = sum;
        }
    }
  }
}


__device__ void compute_pi(clusters_t* clusters, int num_clusters) {
  __shared__ float sum;

  if(threadIdx.x == 0) {
    sum = 0.0;
    for(int i=0; i<num_clusters; i++) {
      sum += clusters->N[i];
    }
  }

  __syncthreads();

  for(int c = threadIdx.x; c < num_clusters; c += blockDim.x) {
    if(clusters->N[c] < 0.5f) {
      clusters->pi[threadIdx.x] = 1e-10;
    } else {
      clusters->pi[threadIdx.x] = clusters->N[c] / sum;
    }
  }

  __syncthreads();
}


__device__ void compute_constants(clusters_t* clusters, int num_clusters, int num_dimensions) {
  int tid = threadIdx.x;
  int num_threads = blockDim.x;
  int num_elements = num_dimensions*num_dimensions;

  __shared__ float determinant_arg; // only one thread computes the inverse so we need a shared argument

  float log_determinant;

  __shared__ float matrix[NUM_DIMENSIONS*NUM_DIMENSIONS];

  // Invert the matrix for every cluster
  int c = blockIdx.x;
  // Copy the R matrix into shared memory for doing the matrix inversion
  for(int i=tid; i<num_elements; i+= num_threads ) {
    matrix[i] = clusters->R[c*num_dimensions*num_dimensions+i];
  }

  __syncthreads(); 
#if DIAG_ONLY
  if(tid == 0) { 
    determinant_arg = 1.0f;
    for(int i=0; i < num_dimensions; i++) {
      determinant_arg *= matrix[i*num_dimensions+i];
      matrix[i*num_dimensions+i] = 1.0f / matrix[i*num_dimensions+i];
    }
    determinant_arg = logf(determinant_arg);
  }
#else 
  invert(matrix,num_dimensions,&determinant_arg);
#endif
  __syncthreads(); 
  log_determinant = determinant_arg;

  // Copy the matrx from shared memory back into the cluster memory
  for(int i=tid; i<num_elements; i+= num_threads) {
    clusters->Rinv[c*num_dimensions*num_dimensions+i] = matrix[i];
  }

  __syncthreads();

  // Compute the constant
  // Equivilent to: log(1/((2*PI)^(M/2)*det(R)^(1/2)))
  // This constant is used in all E-step likelihood calculations
  if(tid == 0) {
    clusters->constant[c] = -num_dimensions*0.5f*logf(2.0f*PI) - 0.5f*log_determinant;
  }
}

/*
 * Computes the constant, pi, Rinv for each cluster
 * 
 * Needs to be launched with the number of blocks = number of clusters
 */
__global__ void
constants_kernel(clusters_t* clusters, int num_clusters, int num_dimensions) {

  // compute_constants(clusters,num_clusters,num_dimensions);

  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int num_threads = blockDim.x;
  int num_elements = num_dimensions*num_dimensions;

  __shared__ float determinant_arg; // only one thread computes the inverse so we need a shared argument
  __shared__ float sum;
  __shared__ float matrix[NUM_DIMENSIONS*NUM_DIMENSIONS];

  float log_determinant;


  // Invert the matrix for every cluster

  // Copy the R matrix into shared memory for doing the matrix inversion
  for(int i=tid; i<num_elements; i+= num_threads ) {
    matrix[i] = clusters->R[bid*num_dimensions*num_dimensions+i];
  }

  __syncthreads(); 
#if DIAG_ONLY
  if(tid == 0) { 
    determinant_arg = 1.0f;
    for(int i=0; i < num_dimensions; i++) {
      determinant_arg *= matrix[i*num_dimensions+i];
      matrix[i*num_dimensions+i] = 1.0f / matrix[i*num_dimensions+i];
    }
    determinant_arg = logf(determinant_arg);
  }
#else 
  invert(matrix,num_dimensions,&determinant_arg);
#endif
  __syncthreads(); 
  log_determinant = determinant_arg;

  // Copy the matrx from shared memory back into the cluster memory
  for(int i=tid; i<num_elements; i+= num_threads) {
    clusters->Rinv[bid*num_dimensions*num_dimensions+i] = matrix[i];
  }

  __syncthreads();

  // Compute the constant
  // Equivilent to: log(1/((2*PI)^(M/2)*det(R)^(1/2)))
  // This constant is used in all E-step likelihood calculations
  if(tid == 0) {
    clusters->constant[bid] = -num_dimensions*0.5f*logf(2.0f*PI) - 0.5f*log_determinant;
  }

  __syncthreads();

  if(bid == 0) {
    // compute_pi(clusters,num_clusters);

    if(tid == 0) {
      sum = 0.0;
      for(int i=0; i<num_clusters; i++) {
        sum += clusters->N[i];
      }
    }

    __syncthreads();

    for(int i = tid; i < num_clusters; i += num_threads) {
      if(clusters->N[i] < 0.5f) {
        clusters->pi[tid] = 1e-10;
      } else {
        clusters->pi[tid] = clusters->N[i] / sum;
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////
//! @param fcs_data         FCS data: [num_events]
//! @param clusters         Clusters: [num_clusters]
//! @param num_dimensions   number of dimensions in an FCS event
//! @param num_events       number of FCS events
////////////////////////////////////////////////////////////////////////////////
  __global__ void
seed_clusters_kernel( const float* fcs_data, 
    clusters_t* clusters, 
    const int num_dimensions, 
    const int num_clusters, 
    const int num_events) 
{
  int tid = threadIdx.x;
  int num_threads = blockDim.x;
  int row, col;
  float seed;

  // Number of elements in the covariance matrix
  int num_elements = num_dimensions*num_dimensions; 

  // shared memory
  __shared__ float means[NUM_DIMENSIONS];
  __shared__ float avgvar;
  __shared__ float variances[NUM_DIMENSIONS];
  __shared__ float total_variance;

  // Compute the means
  // mvtmeans(fcs_data, num_dimensions, num_events, means);

  if(tid < num_dimensions) {
    means[tid] = 0.0;

    // Sum up all the values for each dimension
    for(int i = 0; i < num_events; i++) {
      means[tid] += fcs_data[i*num_dimensions+tid];
    }

    // Divide by the # of elements to get the average
    means[tid] /= (float) num_events;
  }

  __syncthreads();

  // Compute the average variance
  // averageVariance(fcs_data, means, num_dimensions, num_events, &avgvar);

  // Compute average variance for each dimension
  if(tid < num_dimensions) {
    variances[tid] = 0.0;
    // Sum up all the variance
    for(int i = 0; i < num_events; i++) {
      // variance = (data - mean)^2
      variances[tid] += (fcs_data[i*num_dimensions + tid])*(fcs_data[i*num_dimensions + tid]);
    }
    variances[tid] /= (float) num_events;
    variances[tid] -= means[tid]*means[tid];
  }

  __syncthreads();

  if(tid == 0) {
    total_variance = 0.0;
    for(int i=0; i<num_dimensions;i++) {
      total_variance += variances[i];
    }
    avgvar = total_variance / (float) num_dimensions;
  }

  __syncthreads();

  if(num_clusters > 1) {
    seed = (num_events-1.0f)/(num_clusters-1.0f);
  } else {
    seed = 0.0;
  }

  // Seed the pi, means, and covariances for every cluster
  for(int c=0; c < num_clusters; c++) {
    if(tid < num_dimensions) {
      clusters->means[c*num_dimensions+tid] = fcs_data[((int)(c*seed))*num_dimensions+tid];
    }

    for(int i=tid; i < num_elements; i+= num_threads) {
      // Add the average variance divided by a constant, this keeps the cov matrix from becoming singular
      row = (i) / num_dimensions;
      col = (i) % num_dimensions;

      if(row == col) {
        clusters->R[c*num_dimensions*num_dimensions+i] = 1.0f;
      } else {
        clusters->R[c*num_dimensions*num_dimensions+i] = 0.0f;
      }
    }
    if(tid == 0) {
      clusters->pi[c] = 1.0f/((float)num_clusters);
      clusters->N[c] = ((float) num_events) / ((float)num_clusters);
      clusters->avgvar[c] = avgvar / COVARIANCE_DYNAMIC_RANGE;
    }
  }
}

__device__ float parallelSum(float* data, const unsigned int ndata) {
  const unsigned int tid = threadIdx.x;
  float t;

  __syncthreads();

  // Butterfly sum.  ndata MUST be a power of 2.
  for(unsigned int bit = ndata >> 1; bit > 0; bit >>= 1) {
    t = data[tid] + data[tid^bit];  __syncthreads();
    data[tid] = t;                  __syncthreads();
  }
  return data[tid];
}

__device__ void compute_indices(int num_events, int* start, int* stop) {
  // Break up the events evenly between the blocks
  int num_pixels_per_block = num_events / NUM_BLOCKS;
  // Make sure the events being accessed by the block are aligned to a multiple of 16
  num_pixels_per_block = num_pixels_per_block - (num_pixels_per_block % 16);

  *start = blockIdx.y * num_pixels_per_block + threadIdx.x;

  // Last block will handle the leftover events
  if(blockIdx.y == gridDim.y-1) {
    *stop = num_events;
  } else { 
    *stop = (blockIdx.y+1) * num_pixels_per_block;
  }
}

__global__ void
estep1(float* data, clusters_t* clusters, int num_dimensions, int num_events) {

  // Cached cluster parameters
  __shared__ float means[NUM_DIMENSIONS];
  __shared__ float Rinv[NUM_DIMENSIONS*NUM_DIMENSIONS];
  float cluster_pi;
  float constant;
  const unsigned int tid = threadIdx.x;

  int start_index;
  int end_index;

  int c = blockIdx.x;

  compute_indices(num_events,&start_index,&end_index);

  float like;

  // This loop computes the expectation of every event into every cluster
  //
  // P(k|n) = L(x_n|mu_k,R_k)*P(k) / P(x_n)
  //
  // Compute log-likelihood for every cluster for each event
  // L = constant*exp(-0.5*(x-mu)*Rinv*(x-mu))
  // log_L = log_constant - 0.5*(x-u)*Rinv*(x-mu)
  // the constant stored in clusters[c].constant is already the log of the constant

  // copy the means for this cluster into shared memory
  if(tid < num_dimensions) {
    means[tid] = clusters->means[c*num_dimensions+tid];
  }

  // copy the covariance inverse into shared memory
  for(int i=tid; i < num_dimensions*num_dimensions; i+= NUM_THREADS_ESTEP) {
    Rinv[i] = clusters->Rinv[c*num_dimensions*num_dimensions+i]; 
  }

  cluster_pi = clusters->pi[c];
  constant = clusters->constant[c];

  // Sync to wait for all params to be loaded to shared memory
  __syncthreads();

  for(int event=start_index; event<end_index; event += NUM_THREADS_ESTEP) {
    like = 0.0f;
    // this does the loglikelihood calculation
#if DIAG_ONLY
    for(int j=0; j<num_dimensions; j++) {
      like += (data[j*num_events+event]-means[j]) * (data[j*num_events+event]-means[j]) * Rinv[j*num_dimensions+j];
    }
#else
    for(int i=0; i<num_dimensions; i++) {
      for(int j=0; j<num_dimensions; j++) {
        like += (data[i*num_events+event]-means[i]) * (data[j*num_events+event]-means[j]) * Rinv[i*num_dimensions+j];
      }
    }
#endif
    // numerator of the E-step probability computation
    clusters->memberships[c*num_events+event] = -0.5f * like + constant + logf(cluster_pi);
  }
}

__global__ void
estep2(float* fcs_data, clusters_t* clusters, int num_dimensions, int num_clusters, int num_events, float* likelihood) {
  float temp;
  float thread_likelihood = 0.0f;
  __shared__ float total_likelihoods[NUM_THREADS_ESTEP];
  float max_likelihood;
  float denominator_sum;

  // Break up the events evenly between the blocks
  int num_pixels_per_block = num_events / gridDim.x;
  // Make sure the events being accessed by the block are aligned to a multiple of 16
  num_pixels_per_block = num_pixels_per_block - (num_pixels_per_block % 16);
  int tid = threadIdx.x;

  int start_index;
  int end_index;
  start_index = blockIdx.x * num_pixels_per_block + tid;

  // Last block will handle the leftover events
  if(blockIdx.x == gridDim.x-1) {
    end_index = num_events;
  } else {
    end_index = (blockIdx.x+1) * num_pixels_per_block;
  }

  total_likelihoods[tid] = 0.0;

  // P(x_n) = sum of likelihoods weighted by P(k) (their probability, cluster[c].pi)
  //  log(a+b) != log(a) + log(b) so we need to do the log of the sum of the exponentials

  //  For the sake of numerical stability, we first find the max and scale the values
  //  That way, the maximum value ever going into the exp function is 0 and we avoid overflow

  //  log-sum-exp formula:
  //  log(sum(exp(x_i)) = max(z) + log(sum(exp(z_i-max(z))))
  for(int pixel=start_index; pixel<end_index; pixel += NUM_THREADS_ESTEP) {
    // find the maximum likelihood for this event
    max_likelihood = clusters->memberships[pixel];
    for(int c=1; c<num_clusters; c++) {
      max_likelihood = fmaxf(max_likelihood,clusters->memberships[c*num_events+pixel]);
    }

    // Compute P(x_n), the denominator of the probability (sum of weighted likelihoods)
    denominator_sum = 0.0;
    for(int c=0; c<num_clusters; c++) {
      temp = expf(clusters->memberships[c*num_events+pixel]-max_likelihood);
      denominator_sum += temp;
    }
    denominator_sum = max_likelihood + logf(denominator_sum);
    thread_likelihood += denominator_sum;

    // Divide by denominator, also effectively normalize probabilities
    // exp(log(p) - log(denom)) == p / denom
    for(int c=0; c<num_clusters; c++) {
      clusters->memberships[c*num_events+pixel] = expf(clusters->memberships[c*num_events+pixel] - denominator_sum);
      //printf("Probability that pixel #%d is in cluster #%d: %f\n",pixel,c,clusters->memberships[c*num_events+pixel]);
    }
  }

  total_likelihoods[tid] = thread_likelihood;
  __syncthreads();

  temp = parallelSum(total_likelihoods,NUM_THREADS_ESTEP);
  if(tid == 0) {
    likelihood[blockIdx.x] = temp;
  }
}


/*
 * Means kernel
 * MultiGPU version, sums up all of the elements, but does not divide by N. 
 * This task is left for the host after combing results from multiple GPUs
 *
 * Should be launched with [M x D] grid
 */
__global__ void
mstep_means(float* fcs_data, clusters_t* clusters, int num_dimensions, int num_clusters, int num_events) {
  // One block per cluster, per dimension:  (M x D) grid of blocks
  int tid = threadIdx.x;
  int num_threads = blockDim.x;
  int c = blockIdx.x; // cluster number
  int d = blockIdx.y; // dimension number

  __shared__ float temp_sum[NUM_THREADS_MSTEP];
  float sum = 0.0f;

  for(int event=tid; event < num_events; event+= num_threads) {
    sum += fcs_data[d*num_events+event]*clusters->memberships[c*num_events+event];
  }
  temp_sum[tid] = sum;

  __syncthreads();

  // Reduce partial sums
  sum = parallelSum(temp_sum,NUM_THREADS_MSTEP);
  if(tid == 0) {
    clusters->means[c*num_dimensions+d] = sum;
  }

  /*if(tid == 0) {
    for(int i=1; i < num_threads; i++) {
    temp_sum[0] += temp_sum[i];
    }
    clusters->means[c*num_dimensions+d] = temp_sum[0];
  //clusters->means[c*num_dimensions+d] = temp_sum[0] / clusters->N[c];
  }*/
}

/*
 * Computes the size of each cluster, N
 * Should be launched with M blocks (where M = number of clusters)
 */
__global__ void
mstep_N(clusters_t* clusters, int num_dimensions, int num_clusters, int num_events) {

  int tid = threadIdx.x;
  int num_threads = blockDim.x;
  int c = blockIdx.x;


  // Need to store the sum computed by each thread so in the end
  // a single thread can reduce to get the final sum
  __shared__ float temp_sums[NUM_THREADS_MSTEP];

  // Compute new N
  float sum = 0.0f;
  // Break all the events accross the threads, add up probabilities
  for(int event=tid; event < num_events; event += num_threads) {
    sum += clusters->memberships[c*num_events+event];
  }
  temp_sums[tid] = sum;

  __syncthreads();

  sum = parallelSum(temp_sums,NUM_THREADS_MSTEP);
  if(tid == 0) {
    clusters->N[c] = sum;
    clusters->pi[c] = sum;
  }

  // Let the first thread add up all the intermediate sums
  // Could do a parallel reduction...doubt it's really worth it for so few elements though
  /*if(tid == 0) {
    clusters->N[c] = 0.0;
    for(int j=0; j<num_threads; j++) {
    clusters->N[c] += temp_sums[j];
    }
  //printf("clusters[%d].N = %f\n",c,clusters[c].N);

  // Set PI to the # of expected items, and then normalize it later
  clusters->pi[c] = clusters->N[c];
  }*/
}

/*
 * Computes the row and col of a square matrix based on the index into
 * a lower triangular (with diagonal) matrix
 * 
 * Used to determine what row/col should be computed for covariance
 * based on a block index.
 */
__device__ void compute_row_col(int n, int* row, int* col) {
  int i = 0;
  for(int r=0; r < n; r++) {
    for(int c=0; c <= r; c++) {
      if(i == blockIdx.y) {  
        *row = r;
        *col = c;
        return;
      }
      i++;
    }
  }
}

/*
 * Computes the covariance matrices of the data (R matrix)
 * Must be launched with a M x D*D grid of blocks: 
 *  i.e. dim3 gridDim(num_clusters,num_dimensions*num_dimensions)
 */
__global__ void
mstep_covariance1(float* fcs_data, clusters_t* clusters, int num_dimensions, int num_clusters, int num_events) {
  int tid = threadIdx.x; // easier variable name for our thread ID

  // Determine what row,col this matrix is handling, also handles the symmetric element
  int row,col,c;
  compute_row_col(num_dimensions, &row, &col);
  //row = blockIdx.y / num_dimensions;
  //col = blockIdx.y % num_dimensions;

  __syncthreads();

  c = blockIdx.x; // Determines what cluster this block is handling    

  int matrix_index = row * num_dimensions + col;

#if DIAG_ONLY
  if(row != col) {
    clusters->R[c*num_dimensions*num_dimensions+matrix_index] = 0.0;
    matrix_index = col*num_dimensions+row;
    clusters->R[c*num_dimensions*num_dimensions+matrix_index] = 0.0;
    return;
  }
#endif 

  // Store the means in shared memory to speed up the covariance computations
  __shared__ float means[NUM_DIMENSIONS];
  // copy the means for this cluster into shared memory
  if(tid < num_dimensions) {
    means[tid] = clusters->means[c*num_dimensions+tid];
  }

  // Sync to wait for all params to be loaded to shared memory
  __syncthreads();

  __shared__ float temp_sums[NUM_THREADS_MSTEP];

  float cov_sum = 0.0;

  for(int event=tid; event < num_events; event+=NUM_THREADS_MSTEP) {
    cov_sum += (fcs_data[row*num_events+event]-means[row])*
      (fcs_data[col*num_events+event]-means[col])*clusters->memberships[c*num_events+event]; 
  }
  temp_sums[tid] = cov_sum;

  __syncthreads();

  cov_sum = parallelSum(temp_sums,NUM_THREADS_MSTEP);

  if(tid == 0) {
    clusters->R[c*num_dimensions*num_dimensions+matrix_index] = cov_sum;
    // Set the symmetric value
    matrix_index = col*num_dimensions+row;
    clusters->R[c*num_dimensions*num_dimensions+matrix_index] = cov_sum;

    // Regularize matrix - adds some variance to the diagonal elements
    // Helps keep covariance matrix non-singular (so it can be inverted)
    // The amount added is scaled down based on COVARIANCE_DYNAMIC_RANGE constant defined at top of this file
    if(row == col) {
      clusters->R[c*num_dimensions*num_dimensions+matrix_index] += clusters->avgvar[c];
    }
  }
}

__global__ void
mstep_covariance2(float* fcs_data, clusters_t* clusters, int num_dimensions, int num_clusters, int num_events) {
  int tid = threadIdx.x; // easier variable name for our thread ID

  // Determine what row,col this matrix is handling, also handles the symmetric element
  int row,col,c1;
  compute_row_col(num_dimensions, &row, &col);

  __syncthreads();

  c1 = blockIdx.x * NUM_CLUSTERS_PER_BLOCK; // Determines what cluster this block is handling    

#if DIAG_ONLY
  if(row != col) {
    clusters->R[c*num_dimensions*num_dimensions+row*num_dimensions+col] = 0.0f;
    clusters->R[c*num_dimensions*num_dimensions+col*num_dimensions+row] = 0.0f;
    return;
  }
#endif 

  // Store the means in shared memory to speed up the covariance computations
  __shared__ float means_row[NUM_CLUSTERS_PER_BLOCK];
  __shared__ float means_col[NUM_CLUSTERS_PER_BLOCK];

  //if(tid < NUM_CLUSTERS_PER_BLOCK) {  
  if ( (tid < min(num_clusters, NUM_CLUSTERS_PER_BLOCK))  // c1 = 0
      && (c1+tid < num_clusters)) { 
    means_row[tid] = clusters->means[(c1+tid)*num_dimensions+row];
    means_col[tid] = clusters->means[(c1+tid)*num_dimensions+col];
  }

  // Sync to wait for all params to be loaded to shared memory
  __syncthreads();

  // 256 * 6
  __shared__ float temp_sums[NUM_THREADS_MSTEP*NUM_CLUSTERS_PER_BLOCK];

  float cov_sum1 = 0.0f;
  float cov_sum2 = 0.0f;
  float cov_sum3 = 0.0f;
  float cov_sum4 = 0.0f;
  float cov_sum5 = 0.0f;
  float cov_sum6 = 0.0f;
  float val1,val2;

  for(int c=0; c < NUM_CLUSTERS_PER_BLOCK; c++) {
    temp_sums[c*NUM_THREADS_MSTEP+tid] = 0.0;
  } 

  for(int event=tid; event < num_events; event+=NUM_THREADS_MSTEP) {
    val1 = fcs_data[row*num_events+event];
    val2 = fcs_data[col*num_events+event];
    cov_sum1 += (val1-means_row[0])*(val2-means_col[0])*clusters->memberships[c1*num_events+event]; 
    cov_sum2 += (val1-means_row[1])*(val2-means_col[1])*clusters->memberships[(c1+1)*num_events+event]; 
    cov_sum3 += (val1-means_row[2])*(val2-means_col[2])*clusters->memberships[(c1+2)*num_events+event]; 
    cov_sum4 += (val1-means_row[3])*(val2-means_col[3])*clusters->memberships[(c1+3)*num_events+event]; 
    cov_sum5 += (val1-means_row[4])*(val2-means_col[4])*clusters->memberships[(c1+4)*num_events+event]; 
    cov_sum6 += (val1-means_row[5])*(val2-means_col[5])*clusters->memberships[(c1+5)*num_events+event]; 
  }
  temp_sums[0*NUM_THREADS_MSTEP+tid] = cov_sum1;
  temp_sums[1*NUM_THREADS_MSTEP+tid] = cov_sum2;
  temp_sums[2*NUM_THREADS_MSTEP+tid] = cov_sum3;
  temp_sums[3*NUM_THREADS_MSTEP+tid] = cov_sum4;
  temp_sums[4*NUM_THREADS_MSTEP+tid] = cov_sum5;
  temp_sums[5*NUM_THREADS_MSTEP+tid] = cov_sum6;

  __syncthreads();

  for(int c=0; c < NUM_CLUSTERS_PER_BLOCK; c++) {
    temp_sums[c*NUM_THREADS_MSTEP+tid] = parallelSum(&temp_sums[c*NUM_THREADS_MSTEP],NUM_THREADS_MSTEP);
    __syncthreads();
  }

  if(tid == 0) {
    for(int c=0; c < NUM_CLUSTERS_PER_BLOCK && (c+c1) < num_clusters; c++) {
      int offset = (c+c1)*num_dimensions*num_dimensions;
      cov_sum1 = temp_sums[c*NUM_THREADS_MSTEP];
      clusters->R[offset+row*num_dimensions+col] = cov_sum1;
      // Set the symmetric value
      clusters->R[offset+col*num_dimensions+row] = cov_sum1;

      // Regularize matrix - adds some variance to the diagonal elements
      // Helps keep covariance matrix non-singular (so it can be inverted)
      // The amount added is scaled down based on COVARIANCE_DYNAMIC_RANGE constant defined in gaussian.h
      if(row == col) {
        clusters->R[offset+row*num_dimensions+col] += clusters->avgvar[c+c1];
      }
    }
  }
}

#endif // #ifndef _TEMPLATE_KERNEL_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: main.cu
// RELATIVE PATH: gmm-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * CUDA Expectation Maximization with Gaussian Mixture Models
 * Multi-GPU implemenetation using OpenMP
 *
 * Written By: Andrew Pangborn
 * 09/2009
 *
 * Department of Computer Engineering
 * Rochester Institute of Technology
 *
 */

// includes, system
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h> // for clock(), clock_t, CLOCKS_PER_SEC
#include <stdlib.h>
#include <float.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <vector>
#include <cuda.h>
#include "gaussian.h"

#include "gaussian_kernel.cu"
#include "cluster.cu"
#include "readData.cu"


////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main( int argc, char** argv) {
  int original_num_clusters, desired_num_clusters, ideal_num_clusters;

  // Validate the command-line arguments, parse # of clusters, etc 

  // Don't continue if we had a problem with the program arguments
  if(validateArguments(argc,argv,&original_num_clusters,&desired_num_clusters))
    return 1;

  int num_dimensions;
  int num_events;

  // Read FCS data   
  PRINT("Parsing input file...");
  // This stores the data in a 1-D array with consecutive values being the dimensions from a single event
  // (num_events by num_dimensions matrix)
  float* fcs_data_by_event = readData(argv[2],&num_dimensions,&num_events);   

  if(!fcs_data_by_event) {
    printf("Error parsing input file. This could be due to an empty file ");
    printf("or an inconsistent number of dimensions. Aborting.\n");
    return 1;
  }

  auto start = std::chrono::steady_clock::now();

  clusters_t* clusters = cluster(original_num_clusters, desired_num_clusters, &ideal_num_clusters, 
      num_dimensions, num_events, fcs_data_by_event);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  clusters_t saved_clusters;
  memcpy(&saved_clusters,clusters,sizeof(clusters_t));

  const char* result_suffix = ".results";
  const char* summary_suffix = ".summary";
  int filenamesize1 = strlen(argv[3]) + strlen(result_suffix) + 1;
  int filenamesize2 = strlen(argv[3]) + strlen(summary_suffix) + 1;
  char* result_filename = (char*) malloc(filenamesize1);
  char* summary_filename = (char*) malloc(filenamesize2);
  strcpy(result_filename,argv[3]);
  strcpy(summary_filename,argv[3]);
  strcat(result_filename,result_suffix);
  strcat(summary_filename,summary_suffix);

  PRINT("Summary filename: %s\n",summary_filename);
  PRINT("Results filename: %s\n",result_filename);

  // Open up the output file for cluster summary
  FILE* outf = fopen(summary_filename,"w");
  if(!outf) {
    printf("ERROR: Unable to open file '%s' for writing.\n",argv[3]);
    return -1;
  }

  // Print the clusters with the lowest rissanen score to the console and output file
  for(int c=0; c<ideal_num_clusters; c++) {
    if(ENABLE_PRINT) {
      PRINT("Cluster #%d\n",c);
      printCluster(saved_clusters,c,num_dimensions);
      PRINT("\n\n");
    }

    if(ENABLE_OUTPUT) {
      fprintf(outf,"Cluster #%d\n",c);
      writeCluster(outf,saved_clusters,c,num_dimensions);
      fprintf(outf,"\n\n");
    }
  }
  fclose(outf);

  if(ENABLE_OUTPUT) { 
    // Open another output file for the event level clustering results
    FILE* fresults = fopen(result_filename,"w");

    char header[1000];
    FILE* input_file = fopen(argv[2],"r");
    fgets(header,1000,input_file);
    fclose(input_file);
    fprintf(fresults,"%s",header);

    for(int i=0; i<num_events; i++) {
      for(int d=0; d<num_dimensions-1; d++) {
        fprintf(fresults,"%f,",fcs_data_by_event[i*num_dimensions+d]);
      }
      fprintf(fresults,"%f",fcs_data_by_event[i*num_dimensions+num_dimensions-1]);
      fprintf(fresults,"\t");
      for(int c=0; c<ideal_num_clusters-1; c++) {
        fprintf(fresults,"%f,",saved_clusters.memberships[c*num_events+i]);
      }
      fprintf(fresults,"%f",saved_clusters.memberships[(ideal_num_clusters-1)*num_events+i]);
      fprintf(fresults,"\n");
    }
    fclose(fresults);
  }

  // cleanup host memory
  free(fcs_data_by_event);
  freeCluster(&saved_clusters);

  printf("Execution time of the cluster function %f (s)\n", time * 1e-9f);

  return 0;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: readData.cu
// RELATIVE PATH: gmm-cuda/readData.cu
////////////////////////////////////////////////////////////////////////////////

/*
 *  Created on: Nov 4, 2008
 *      Author: Doug Roberts
 *      Modified by: Andrew Pangborn
 */


using namespace std;

float* readData(char* f, int* ndims, int* nevents);
float* readBIN(char* f, int* ndims, int* nevents);
float* readCSV(char* f, int* ndims, int* nevents);

float* readData(char* f, int* ndims, int* nevents) {
    int length = strlen(f);
    printf("File Extension: %s\n",f+length-3);
    if(strcmp(f+length-3,"bin") == 0) {
        return readBIN(f,ndims,nevents);
    } else {
        return readCSV(f,ndims,nevents);
    }
}

float* readBIN(char* f, int* ndims, int* nevents) {
    FILE* fin = fopen(f,"rb");

    fread(nevents,4,1,fin);
    fread(ndims,4,1,fin);
    printf("Number of elements removed for memory alignment: %d\n",*nevents % (16 * 2));
    *nevents -= *nevents % (16 * 2) ; // 2 gpus
    int num_elements = (*ndims)*(*nevents);
    printf("Number of rows: %d\n",*nevents);
    printf("Number of cols: %d\n",*ndims);
    float* data = (float*) malloc(sizeof(float)*num_elements);
    fread(data,sizeof(float),num_elements,fin);
    fclose(fin);
    return data;
}

float* readCSV(char* f, int* ndims, int* nevents) {
    string line1;
    ifstream file(f);
    vector<string> lines;
    int num_dims = 0;
    char* temp;
    float* data;

    if (file.is_open()) {
        while(!file.eof()) {
            getline(file, line1);

            if (!line1.empty()) {
                lines.push_back(line1);
            }
        }

        file.close();
    }
    else {
        cout << "Unable to read the file " << f << endl;
        return NULL;
    }
   
    if(lines.size() > 0) {
        line1 = lines[0];
        string line2 (line1.begin(), line1.end());

        temp = strtok((char*)line1.c_str(), ",");

        while(temp != NULL) {
            num_dims++;
            temp = strtok(NULL, ",");
        }

        lines.erase(lines.begin()); // Remove first line, assumed to be header
        int num_events = (int)lines.size();
        
        #if TRUNCATE == 1
            printf("Number of events removed to ensure memory alignment %d\n",num_events % (16 * 2));
            num_events -= num_events % (16 * 2);
        #endif

        // Allocate space for all the FCS data
        data = (float*)malloc(sizeof(float) * num_dims * (num_events));
        if(!data){
            printf("Cannot allocate enough memory for FCS data.\n");
            return NULL;
        }

        for (int i = 0; i < num_events; i++) {
            temp = strtok((char*)lines[i].c_str(), ",");

            for (int j = 0; j < num_dims; j++) {
                if(temp == NULL) {
                    free(data);
                    return NULL;
                }
                data[i * num_dims + j] = atof(temp);
                temp = strtok(NULL, ",");
            }
        }

        *ndims = num_dims;
        *nevents = num_events;

        return data;    
    } else {
        return NULL;
    }
    
    
}


