================================================================================
PROGRAM: sss-cuda
SOURCE FILES: 9
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/9: DPmixGGM.cpp
// RELATIVE PATH: sss-cuda/DPmixGGM.cpp
////////////////////////////////////////////////////////////////////////////////

#define DPMIXGGM_CPP
#ifndef GRAPH_CPP
#include "graph.cpp"
#endif
#ifndef GWISH_CPP
#include "gwish.cpp"
#endif

typedef class DPmixGGM *State;

class DPmixGGM {
  //-------- Variables ---------------
public:
  int n;
  int p;
  Real *X;
  myInt *xi;
  myInt L;
  LPGraph *graphlist;
  Real plp;  // log-prior of the partition
  Real *pll; // array of log-likelihood for the cluster
  Real alpha;

  //--------- Functions --------------
public:
  DPmixGGM(Real *data, myInt L_start, myInt n_obs, myInt p_model,
           Real edgeInclusionProb, ifstream &initfile);
  DPmixGGM(State a);
  ~DPmixGGM();

  void RandomStartAllXi(myInt L);
  void RandomStartAllG(myInt L, Real edgeInclusionProb);

  void RandomStart(myInt L, Real edgeInclusionProb);
  void InformedStart(ifstream &initfile);

  void ReadState(ifstream &initfile);
  void WriteState(ofstream &out, int itr);
  void CopyState(State a);

  Real partitionlogPrior(myInt theL, myInt *thexi, Real thealpha);
  Real lA(myInt the_n, myInt m, myInt k);

  Real cluster_k_loglikelihood(myInt k, myInt *thexi, LPGraph thegraph);
  Real predictiveDistribution(myInt k, myInt l, myInt *thexi, LPGraph thegraph);
};

//--------- This is the initializer ----------------------
DPmixGGM::DPmixGGM(Real *data, myInt L_start, myInt n_obs, myInt p_model,
                   Real edgeInclusionProb, ifstream &initfile) {
  myInt i;
  X = data;
  n = n_obs;
  p = p_model;
  L = L_start;
  xi = new myInt[n];
  graphlist = new LPGraph[L];
  for (i = 0; i < L; i++) {
    graphlist[i] = new Graph();
    graphlist[i]->InitGraph(p);
  };
  pll = new Real[L];

  // alpha = 20;
  alpha = 1;

#ifdef RANDOMSTART
  RandomStartAllXi(L);
  RandomStartAllG(L, edgeInclusionProb);
#else
  ReadState(initfile);
#endif

  plp = partitionlogPrior(L, xi, alpha);
  for (i = 0; i < L; i++) {
    pll[i] = cluster_k_loglikelihood(i, xi, graphlist[i]);
  }
}

DPmixGGM::DPmixGGM(State a) {
  myInt i;

  n = a->n;
  p = a->p;
  L = a->L;
  X = a->X;
  alpha = a->alpha;
  plp = a->plp;
  xi = new myInt[n];
  for (i = 0; i < n; i++) {
    xi[i] = a->xi[i];
  }
  graphlist = new LPGraph[L];
  pll = new Real[L];
  for (i = 0; i < L; i++) {
    graphlist[i] = new Graph();
    graphlist[i]->InitGraph(p);
    graphlist[i]->CopyGraph(a->graphlist[i]);
    pll[i] = a->pll[i];
  }
}

//-------- Destructor ------------------------------
DPmixGGM::~DPmixGGM() {
  myInt i;
  delete[] xi;
  for (i = 0; i < L; i++) {
    delete graphlist[i];
  };
  delete[] graphlist;
  delete[] pll;
}

void DPmixGGM::RandomStartAllXi(myInt L_start) {
  for (myInt i = 0; i < n; i++) {
    xi[i] = (myInt)(L_start * gsl_ran_flat(rnd, 0.0, 1.0)) / 1;
  }
}

void DPmixGGM::RandomStartAllG(myInt L_start, Real edgeInclusionProb) {
  myInt i, k, l;
  bool temp;

  for (i = 0; i < L_start; i++) {
    for (k = 0; k < p - 1; k++) {
      graphlist[i]->Edge[k][k] = 0;
      for (l = k + 1; l < p; l++) {
        temp = (gsl_ran_flat(rnd, 0.0, 1.0) < edgeInclusionProb);
        graphlist[i]->Edge[k][l] = temp;
        graphlist[i]->Edge[l][k] = temp;
      }
    }
    graphlist[i]->Edge[p - 1][p - 1] = 0;
    TurnFillInGraph(graphlist[i]);
    graphlist[i]->GenerateAllCliques();
  }
}

void DPmixGGM::RandomStart(myInt L_start, Real edgeInclusionProb) {
  myInt i;
  for (i = 0; i < L; i++) {
    delete graphlist[i];
  };
  delete graphlist;
  delete pll;
  L = L_start;
  graphlist = new LPGraph[L];
  for (i = 0; i < L; i++) {
    graphlist[i] = new Graph();
    graphlist[i]->InitGraph(p);
  };
  pll = new Real[L];

  RandomStartAllXi(L);
  RandomStartAllG(L, edgeInclusionProb);

  plp = partitionlogPrior(L, xi, alpha);
  for (i = 0; i < L; i++) {
    pll[i] = cluster_k_loglikelihood(i, xi, graphlist[i]);
  }
}

void DPmixGGM::InformedStart(ifstream &initfile) {
  ReadState(initfile);
  plp = partitionlogPrior(L, xi, alpha);
  for (myInt i = 0; i < L; i++) {
    pll[i] = cluster_k_loglikelihood(i, xi, graphlist[i]);
  }
}

void DPmixGGM::ReadState(ifstream &initfile) {
  myInt i, j, k, l;

  for (l = 0; l < L; l++) {
    delete graphlist[l];
  }
  delete[] graphlist;
  delete[] pll;

  int supern, superp;
  initfile >> supern;
  initfile >> superp;
  initfile >> L; // cout << "supern = " << supern << " superp = " << superp << "
                 // L = " << L << endl; fflush(stdout);
  for (i = 0; i < n; i++) {
    initfile >> xi[i];
    xi[i]--;
  };
  for (i = n; i < supern; i++) {
    initfile >> j;
  }
  graphlist = new LPGraph[L];
  pll = new Real[L];
  for (i = 0; i < L; i++) {
    graphlist[i] = new Graph();
    graphlist[i]->InitGraph(p);
    for (k = 0; k < p; k++) {
      for (l = 0; l < p; l++) {
        initfile >> graphlist[i]->Edge[k][l];
      };
      for (l = p; l < superp; l++) {
        initfile >> j;
      }
    }
    for (k = p; k < superp; k++) {
      for (l = 0; l < superp; l++) {
        initfile >> j;
      }
    }
    TurnFillInGraph(graphlist[i]);
    graphlist[i]->GenerateAllCliques();
  }

  // cout << "end of ReadState" << endl; fflush(stdout);
}

void DPmixGGM::WriteState(ofstream &out, int itr) {
  myInt i, j, l, q, r;
  Real score = plp;
  for (l = 0; l < L; l++) {
    score += pll[l];
  }

  out << L << " " << score << " " << itr << " ";
  for (i = 0; i < n; i++) {
    out << xi[i] << " ";
  }
  for (l = 0; l < L; l++) {
    for (q = 0; q < p - 1; q++) {
      for (r = q + 1; r < p; r++) {
        out << graphlist[l]->Edge[q][r] << " ";
      }
    }
  }
  for (l = 0; l < L; l++) {
    out << graphlist[l]->nCliques << " ";
    for (i = 0; i < (graphlist[l]->nCliques); i++) {
      out << graphlist[l]->CliquesDimens[i] << " ";
      for (j = 0; j < (graphlist[l]->CliquesDimens[i]); j++) {
        out << graphlist[l]->Cliques[i][j] << " ";
      }
    }

    out << graphlist[l]->nTreeEdges << " ";
    for (i = 0; i < (graphlist[l]->nTreeEdges); i++) {
      out << graphlist[l]->TreeEdgeA[i] << " " << graphlist[l]->TreeEdgeB[i]
          << " ";
    }

    out << (graphlist[l]->nSeparators) << " ";
    for (i = 0; i < (graphlist[l]->nSeparators); i++) {
      out << graphlist[l]->SeparatorsDimens[i] << " ";
      for (j = 0; j < (graphlist[l]->SeparatorsDimens[i]); j++) {
        out << graphlist[l]->Separators[i][j] << " ";
      }
    }
  }
  out << endl;
}

void DPmixGGM::CopyState(State a) {
  myInt i;
  myInt oldL = L;

  n = a->n;
  p = a->p;
  X = a->X;
  alpha = a->alpha;
  plp = a->plp;
  for (i = 0; i < n; i++) {
    xi[i] = a->xi[i];
  };
  if (L != a->L) {
    L = a->L;
    pll = new Real[L];
    for (i = 0; i < oldL; i++) {
      delete graphlist[i];
    };
    delete[] graphlist;
    graphlist = new LPGraph[L];
    for (i = 0; i < L; i++) {
      graphlist[i] = new Graph();
      graphlist[i]->InitGraph(p);
    }
  }
  for (i = 0; i < L; i++) {
    graphlist[i]->CopyGraph(a->graphlist[i]);
    pll[i] = a->pll[i];
  }
}

#ifdef JEFFREYS_PRIOR
struct f_params {
  int n;
  int m;
  int k;
};
double f(double beta, void *params) {
  struct f_params *iparams = (f_params *)params;
  int k = iparams->k;
  int n = iparams->n;
  int m = iparams->m;
  double s;
  double sum = 0;
  for (int j = 1; j < m; j++) {
    s = beta + j;
    sum += ((Real)j) / (s * s);
  }
  return exp(lgamma(beta) - lgamma(beta + n) + lgamma(n + 1.0) +
             (k - 0.5) * log(beta) + log(sqrt(sum)));
}

Real DPmixGGM::lA(myInt the_n, myInt m, myInt k) {
  struct f_params params = {the_n, m, k};
  F.function = &f;
  F.params = &params;
  double result, error;
  gsl_integration_qagiu(&F, 0.0, 1e-7, 1e-7, GSL_INTEGRATION_GRIDSIZE, w,
                        &result, &error);
  return log(result);
}
#endif

//--------------------------------------------------------------------
// This returns the partition prior probability -- normalising constant ignored
// assuming alpha is fixed maxL is maximum number of clusters, effective number
// of clusters can be smaller
Real DPmixGGM::partitionlogPrior(myInt maxL, myInt *thexi, Real thealpha) {
  myInt i, j;
  Real siz;
  Real pri = 0;
  myInt effectiveL = 0;
  for (i = 0; i < maxL; i++) {
    siz = 0.0;
    for (j = 0; j < n; j++) {
      if (thexi[j] == i)
        siz = siz + 1;
    };
    if (siz > 0) {
      pri += lgamma(siz);
      effectiveL++;
    }
  }

#ifdef JEFFREYS_PRIOR
  struct f_params params = {n, n, effectiveL};
  F.function = &f;
  F.params = &params;
  double result, error;
  gsl_integration_qagiu(&F, 0.0, 1e-7, 1e-7, GSL_INTEGRATION_GRIDSIZE, w,
                        &result, &error);
  return pri + log(result);
#else
  return pri + effectiveL * log(thealpha);
#endif
}

// This returns the likelihood of the observations in cluster k
Real DPmixGGM::cluster_k_loglikelihood(myInt k, myInt *thexi,
                                       LPGraph thegraph) {
  //-------- Variables, follows paper ---------------
  int i, j, ii;
  Real n0 = N0;
  Real *mu0 = new Real[p];
  for (i = 0; i < p; i++)
    mu0[i] = 0;
  Real *xbar = new Real[p];
  Real *mu_bar = new Real[p];
  Real *D_prior = new Real[p * (p + 1) / 2];
  Real *D_post = new Real[p * (p + 1) / 2];
  myInt n_sub = 0;
  Real J_G;
  Real Norm_terms;

  for (i = 0; i < n; i++) {
    if (thexi[i] == k)
      n_sub++;
  } // count the number in cluster k
  if (n_sub == 0) {
    delete[] D_post;
    delete[] D_prior;
    delete[] xbar;
    delete[] mu_bar;
    delete[] mu0;
    return (0);
  }
  // cout << "l = " << k << ", n_sub = " << n_sub << endl; fflush(stdout);

  //----------- Form the sufficient statistics ----------
  make_sub_means_and_cov(X, thexi, k, p, n, n_sub, xbar, D_post);

  //------------------ Update these ---------------------
  for (i = 0; i < p; i++)
    mu_bar[i] = (n_sub * xbar[i] + n0 * mu0[i]) / (n_sub + n0);
  for (i = 0; i < p * (p + 1) / 2; i++)
    D_prior[i] = 0;
  for (i = 0; i < p; i++)
    D_prior[i * (i + 1) / 2 + i] = 1;
  for (i = 0; i < p; i++)
    D_post[i * (i + 1) / 2 + i] += 1;

  //----------------- Factor in the mean for the matrix D_posterior
  //-------------
  for (i = 0; i < p; i++) {
    ii = i * (i + 1) / 2;
    for (j = 0; j <= i; j++) {
      D_post[ii + j] += (-(n_sub + n0) * mu_bar[i] * mu_bar[j] +
                         n_sub * xbar[i] * xbar[j] + n0 * mu0[i] * mu0[j]);
    }
  }

  //------------ Calculate the score
  //---------------------------------------------
  J_G = j_g_decomposable(thegraph, D_prior, D_post, DELTA0, n_sub, 0);
  Norm_terms =
      -(Real(n_sub * p) / 2) * log_2_pi + Real(p) / 2 * log(n0 / (n_sub + n0));

  delete[] D_post;
  delete[] D_prior;
  delete[] xbar;
  delete[] mu_bar;
  delete[] mu0;
  return (Norm_terms + J_G);
}

//--------------------------------------------------------------------
// This returns the predictive distribution score for observation k, if it were
// to belong to cluster l thegraph is the graph associated with cluster l
Real DPmixGGM::predictiveDistribution(myInt k, myInt l, myInt *thexi,
                                      LPGraph thegraph) {
  int i, j, ii;
  Real a;
  Real n0 = N0;
  Real *mu0 = new Real[p];
  Real *xbar = new Real[p];
  Real *mu_bar = new Real[p];
  Real *mu_tilde = new Real[p];
  for (i = 0; i < p; i++) {
    mu0[i] = 0;
  }
  Real *D_prior = new Real[p * (p + 1) / 2];
  Real *D_post = new Real[p * (p + 1) / 2];
  myInt n_sub = 0;
  Real coef;
  Real J_G;
  Real Norm_terms;

  for (i = 0; i < n; i++) {
    if (thexi[i] == l) {
      n_sub++;
    }
  } // count the number in this cluster
#ifdef JEFFREYS_PRIOR
  if (l == L) {
    coef = lA(n, n, L + 1) - lA(n - 1, n, L);
  } else if (n_sub > 0) {
    coef = log(n_sub) + lA(n, n, L) - lA(n - 1, n, L);
  } else {
    coef = 0;
  }
#else
  if (l == L) {
    coef = log(alpha);
  } else if (n_sub > 0) {
    coef = log(n_sub);
  } else {
    coef = 0;
  }
#endif

  //----------- Form the sufficient statistics ----------
  make_sub_means_and_cov(X, thexi, l, p, n, n_sub, xbar, D_prior);

  //------------------ Update these ---------------------
  for (i = 0; i < p; i++)
    mu_bar[i] = (n_sub * xbar[i] + n0 * mu0[i]) / (n_sub + n0);
  for (i = 0; i < p; i++)
    D_prior[i * (i + 1) / 2 + i] += 1;
  //----------------- Factor in the mean for the matrix D_prior -------------
  for (i = 0; i < p; i++) {
    ii = i * (i + 1) / 2;
    for (j = 0; j <= i; j++) {
      D_prior[ii + j] += -(n_sub + n0) * mu_bar[i] * mu_bar[j] +
                         n_sub * xbar[i] * xbar[j] + n0 * mu0[i] * mu0[j];
    }
  }

  //--------------  Get the posterior information ----------------------------
  for (i = 0; i < p * (p + 1) / 2; i++)
    D_post[i] = D_prior[i];
  for (i = 0; i < p; i++)
    mu_tilde[i] = (X[k * p + i] + (n_sub + n0) * mu_bar[i]) / (n_sub + n0 + 1);
  for (i = 0; i < p; i++) {
    ii = i * (i + 1) / 2;
    for (j = 0; j <= i; j++) {
      a = -(n_sub + 1 + n0) * mu_tilde[i] * mu_tilde[j] +
          X[k * p + i] * X[k * p + j] + (n_sub + n0) * mu_bar[i] * mu_bar[j];
      D_post[ii + j] += a;
    }
  }

  //------------ Calculate the score
  //---------------------------------------------
  J_G = j_g_decomposable(thegraph, D_prior, D_post, DELTA0 + n_sub, 1, 1);
  Norm_terms =
      -(p / 2) * log_2_pi + (p / 2) * log((n_sub + n0) / (n_sub + 1 + n0));

  delete[] D_post;
  delete[] D_prior;
  delete[] xbar;
  delete[] mu_bar;
  delete[] mu_tilde;
  delete[] mu0;
  return (coef + Norm_terms + J_G);
}


////////////////////////////////////////////////////////////////////////////////
// FILE 2/9: DPmixGGM_Lists.cpp
// RELATIVE PATH: sss-cuda/DPmixGGM_Lists.cpp
////////////////////////////////////////////////////////////////////////////////

#define LISTS_CPP
#ifndef GRAPH_CPP
#include "graph.cpp"
#endif
#ifndef GWISH_CPP
#include "gwish.cpp"
#endif
#ifndef DPMIXGGM_CPP
#include "DPmixGGM.cpp"
#endif

typedef class DPmixGGMlist *List;

class DPmixGGMlist {
  // variables
public:
  int n;
  int p;
  myInt M;

  myInt *L_list;
  myInt *xi_list;
  myInt *edge_list;
  Real *score_list;

  myInt ind_minOfListScores;
  Real minOfListScores;

  // functions
public:
  DPmixGGMlist(myInt size, int n, int p);
  // DPmixGGMlist (myInt size, State a);
  ~DPmixGGMlist();

  void FlushList(State a);
  void WriteList(ofstream &out);
  void ReadFromList(State a, myInt m);

  void UpdateList(myInt L, myInt *xi, LPGraph *graphlist, Real score);
  void UpdateList(State a);

  LPGraph ProposeGraph(myInt NN_xi, myInt *which_xi, Real sFactor);
};

DPmixGGMlist::DPmixGGMlist(myInt size, int in_n, int in_p) {
  int i;
  n = in_n;
  p = in_p;
  M = size;
  int ee = p * (p - 1) / 2;

  L_list = new myInt[M];
  for (i = 0; i < M; i++) {
    L_list[i] = -1;
  }
  xi_list = new myInt[M * n];
  for (i = 0; i < M * n; i++) {
    xi_list[i] = -1;
  }
  edge_list = new myInt[M * n * ee];
  for (i = 0; i < (M * n * ee); i++) {
    edge_list[i] = -1;
  }
  score_list = new Real[M];
  for (i = 0; i < M; i++) {
    score_list[i] = NEG_INF;
  }

  ind_minOfListScores = 0;
  minOfListScores = NEG_INF;
}

DPmixGGMlist::~DPmixGGMlist() {
  delete[] L_list;
  delete[] xi_list;
  delete[] edge_list;
  delete[] score_list;
}

void DPmixGGMlist::FlushList(State a) {
  int i;
  int ee = p * (p - 1) / 2;

  for (i = 0; i < M; i++) {
    L_list[i] = -1;
  }
  for (i = 0; i < M * n; i++) {
    xi_list[i] = -1;
  }
  for (i = 0; i < (M * n * ee); i++) {
    edge_list[i] = -1;
  }
  for (i = 0; i < M; i++) {
    score_list[i] = NEG_INF;
  }

  int q, r, l;
  L_list[0] = a->L;
  for (i = 0; i < n; i++) {
    xi_list[i] = a->xi[i];
  }
  for (i = 0; i < n; i++) {
    l = 0;
    for (q = 0; q < p - 1; q++) {
      for (r = q + 1; r < p; r++) {
        edge_list[i * ee + l] = a->graphlist[a->xi[i]]->Edge[q][r];
        l++;
      }
    }
  }
  score_list[0] = a->plp;
  for (i = 0; i < (a->L); i++) {
    score_list[0] += a->pll[i];
  }

  ind_minOfListScores = 1;
  minOfListScores = NEG_INF;
}

void DPmixGGMlist::WriteList(ofstream &out) {
  int i, j, l, L, q, r, t;
  int ee = p * (p - 1) / 2;

  for (t = 0; t < M; t++) {
    if (L_list[t] == -1) {
      continue;
    }

    L = L_list[t];
    out << L << " " << score_list[t] << " ";
    for (i = 0; i < n; i++) {
      out << xi_list[t * n + i] << " ";
    }

    LPGraph *graphlist = new LPGraph[L];
    for (l = 0; l < L; l++) {
      graphlist[l] = new Graph();
      graphlist[l]->InitGraph(p);
    }
    for (l = 0; l < L; l++) {
      for (i = 0; i < n; i++) {
        if (xi_list[t * n + i] == l)
          break;
      }
      j = 0;
      for (q = 0; q < p - 1; q++) {
        graphlist[l]->Edge[q][q] = 0;
        for (r = q + 1; r < p; r++) {
          graphlist[l]->Edge[q][r] = edge_list[t * n * ee + i * ee + j];
          graphlist[l]->Edge[r][q] = graphlist[l]->Edge[q][r];
          out << graphlist[l]->Edge[q][r] << " ";
          j++;
        }
      }
      graphlist[l]->Edge[p - 1][p - 1] = 0;
      graphlist[l]->GenerateAllCliques();
    }

    for (l = 0; l < L; l++) {
      out << graphlist[l]->nCliques << " ";
      for (i = 0; i < (graphlist[l]->nCliques); i++) {
        out << graphlist[l]->CliquesDimens[i] << " ";
        for (j = 0; j < (graphlist[l]->CliquesDimens[i]); j++) {
          out << graphlist[l]->Cliques[i][j] << " ";
        }
      }

      out << graphlist[l]->nTreeEdges << " ";
      for (i = 0; i < (graphlist[l]->nTreeEdges); i++) {
        out << graphlist[l]->TreeEdgeA[i] << " " << graphlist[l]->TreeEdgeB[i]
            << " ";
      }

      out << graphlist[l]->nSeparators << " ";
      for (i = 0; i < (graphlist[l]->nSeparators); i++) {
        out << graphlist[l]->SeparatorsDimens[i] << " ";
        for (j = 0; j < (graphlist[l]->SeparatorsDimens[i]); j++) {
          out << graphlist[l]->Separators[i][j] << " ";
        }
      }
    }

    out << endl;
    for (l = 0; l < L; l++) {
      delete graphlist[l];
    };
    delete[] graphlist;
  }
}

void DPmixGGMlist::ReadFromList(State a, myInt m) {
  int i, j, k, l, L, t;
  int ee = p * (p - 1) / 2;

  for (l = 0; l < (a->L); l++) {
    delete a->graphlist[l];
  };
  delete[] a->graphlist;
  delete[] a->pll; // delete previous memory spaces
  L = L_list[m];
  a->L = L;
  a->pll = new Real[L];
  a->graphlist = new LPGraph[L];
  for (l = 0; l < L; l++) {
    a->graphlist[l] = new Graph();
    a->graphlist[l]->InitGraph(p);
  }
  for (i = 0; i < n; i++) {
    a->xi[i] = xi_list[m * n + i];
  }
  for (l = 0; l < L; l++) {
    for (k = 0; k < n; k++) {
      if (a->xi[k] == l) {
        break;
      }
    };
    t = 0;
    for (i = 0; i < (p - 1); i++) {
      for (j = (i + 1); j < p; j++) {
        a->graphlist[l]->Edge[i][j] = edge_list[m * n * ee + k * ee + t];
        a->graphlist[l]->Edge[j][i] = a->graphlist[l]->Edge[i][j];
        t++;
      }
    }
    a->graphlist[l]->GenerateAllCliques();
  }
}

// OVERWRITES A GIVEN LIST OF MODELS WITH A GIVEN MODEL IF IT HAS HIGHER SCORE
void DPmixGGMlist::UpdateList(myInt L, myInt *xi, LPGraph *graphlist,
                              Real score) {
  int i, j, k, l, q, r, t;
  int ee = p * (p - 1) / 2;

  // check if the candidate model deserve to be in the list of models -- if so,
  // do the necessary
  bool flag;
  int count;
  myInt *xi_new = new myInt[n];
  myInt *index_set = new myInt[L];
  for (i = 0; i < n; i++) {
    xi_new[i] = -1;
  }

  if (score > minOfListScores) {
    // reindexing (lexicographically) the incoming model -- if there is a
    // redundant index, getting rid of it
    myInt xi_temp = xi[0];
    index_set[0] = xi_temp;
    for (i = 0; i < n; i++) {
      if (xi[i] == xi_temp) {
        xi_new[i] = 0;
      }
    }

    j = 1;
    l = 0;
    while (j < n) {
      k = j;
      l++;
      while (k < n) // finding a new cluster index
      {
        flag = 1;
        for (t = 0; t < l; t++) {
          if (xi[k] == index_set[t]) {
            flag = 0;
            break;
          }
        }
        if (flag) {
          xi_temp = xi[k];
          index_set[l] = xi_temp;
          for (i = 0; i < n; i++) {
            if (xi[i] == xi_temp) {
              xi_new[i] = l;
            }
          }
          break;
        } else {
          k++;
        }
      }
      j = k + 1;
    }
    k = l;

    // check if this model is already in the list of models
    count = 0;
    for (t = 0; t < M; t++) {
      flag = 0;
      if (L_list[t] != k) {
        flag = 1;
      }

      if (flag == 0) {
        for (i = 0; i < n; i++) {
          if (xi_list[t * n + i] != xi_new[i]) {
            flag = 1;
            break;
          }
        }
      };

      if (flag == 0) {
        for (l = 0; l < k; l++) {
          for (i = 0; i < n; i++) {
            if (xi_list[t * n + i] == l)
              break;
          } // finiding an observation with cluster index l

          j = 0;
          for (q = 0; q < p - 1; q++) {
            for (r = q + 1; r < p; r++) {
              if (edge_list[t * n * ee + i * ee + j] !=
                  graphlist[xi[i]]->Edge[q][r]) {
                flag = 1;
                break;
              };
              j++;
            }
            if (flag)
              break;
          }
          if (flag)
            break;
        }
      }

      if (flag)
        count++;
    }

    // if the model is not in list, substitute the lowest scoring model with the
    // candidate
    if (count == M) {
      L_list[ind_minOfListScores] = k; // cout << "effective L = " << k << endl;
      for (i = 0; i < n; i++) {
        xi_list[ind_minOfListScores * n + i] = xi_new[i];
        t = 0;
        for (q = 0; q < p - 1; q++) {
          for (r = q + 1; r < p; r++) {
            edge_list[ind_minOfListScores * n * ee + i * ee + t] =
                graphlist[xi[i]]->Edge[q][r];
            t++;
          }
        }
      }
      score_list[ind_minOfListScores] = score;

      // searching for minimum scoring model in the list
      ind_minOfListScores = 0;
      minOfListScores = score_list[0];
      for (t = 1; t < M; t++) {
        if (score_list[t] < minOfListScores) {
          minOfListScores = score_list[t];
          ind_minOfListScores = t;
        }
      }
    }
  }

  delete[] xi_new;
  delete[] index_set;
}

void DPmixGGMlist::UpdateList(State a) {
  Real score = a->plp;
  for (myInt i = 0; i < a->L; i++) {
    score += a->pll[i];
  }
  UpdateList(a->L, a->xi, a->graphlist, score);
}

// PROPOSES A DECOMPOSABLE GRAPH
LPGraph DPmixGGMlist::ProposeGraph(myInt NN_xi, myInt *which_xi, Real sFactor) {
  int i, j, k, l, m, t;
  Real a, s;
  bool temp;
  int ee = p * (p - 1) / 2;

  LPGraph newgraph = new Graph();
  newgraph->InitGraph(p);

  // feature extraction
  l = 0;
  for (i = 0; i < p - 1; i++) {
    newgraph->Edge[i][i] = 0;
    for (j = i + 1; j < p; j++) {
      s = NN_xi * M * sFactor;
      a = s;

      for (m = 0; m < M; m++) {
        for (k = 0; k < NN_xi; k++) {
          t = edge_list[m * n * ee + which_xi[k] * ee + l];
          if (t != -1) {
            a += Real((bool)t);
            s += 1.0;
          }
        }
      }
      l++;

      temp = (gsl_ran_flat(rnd, 0.0, 1.0) < a / s);
      newgraph->Edge[i][j] = temp;
      newgraph->Edge[j][i] = temp;
    }
  }
  newgraph->Edge[p - 1][p - 1] = 0;
  TurnFillInGraph(newgraph);
  newgraph->GenerateAllCliques();

  return newgraph;
}


////////////////////////////////////////////////////////////////////////////////
// FILE 3/9: DPmixGGM_SSSmoves.cpp
// RELATIVE PATH: sss-cuda/DPmixGGM_SSSmoves.cpp
////////////////////////////////////////////////////////////////////////////////

#define SSSMOVES_CPP

#ifndef GRAPH_CPP
#include "graph.cpp"
#endif
#ifndef GWISH_CPP
#include "gwish.cpp"
#endif
#ifndef DPMIXGGM_CPP
#include "DPmixGGM.cpp"
#endif
#ifndef LISTS_CPP
#include "DPmixGGM_Lists.cpp"
#endif

#ifdef USE_GPU
#ifndef KERNELS
#include "kernels.cu"
#endif
#endif

// Shotgun search all decomposable neighbors of G_l
int updateOneEdgeInOneG(myInt l, myInt nBestLeft, LPGraph G, myInt *xi, State a,
                        List bestlist) {
  // Making a local copy of DPmixGGM class
  int n = a->n;
  int p = a->p;
  Real *X = a->X;
  myInt L = a->L;
  LPGraph *graphlist = a->graphlist;
  Real plp = a->plp;
  Real *pll = a->pll;

  // Other declarations
  int i, j, ii;
  int ee = p * (p - 1) / 2;

  // Variables, follows paper
  Real n0 = N0;
  Real *mu0 = new Real[p];
  for (i = 0; i < p; i++)
    mu0[i] = 0;
  Real *xbar = new Real[p];
  Real *mu_bar = new Real[p];
  Real *D_prior = new Real[p * (p + 1) / 2];
  Real *D_post = new Real[p * (p + 1) / 2];

  // Collect Cluster Information
  myInt n_sub = 0;
  for (i = 0; i < n; i++) {
    if (xi[i] == l)
      n_sub++;
  };
  make_sub_means_and_cov(X, xi, l, p, n, n_sub, xbar, D_post);
  for (i = 0; i < p; i++)
    mu_bar[i] = (n_sub * xbar[i] + n0 * mu0[i]) / (n_sub + n0);
  for (i = 0; i < p * (p + 1) / 2; i++)
    D_prior[i] = 0;
  for (i = 0; i < p; i++)
    D_prior[i * (i + 1) / 2 + i] = 1;
  for (i = 0; i < p; i++)
    D_post[i * (i + 1) / 2 + i] += 1;

  // Factor in the mean for the matrix D_posterior
  for (i = 0; i < p; i++) {
    ii = i * (i + 1) / 2;
    for (j = 0; j <= i; j++) {
      D_post[ii + j] += -(n_sub + n0) * mu_bar[i] * mu_bar[j] +
                        n_sub * xbar[i] * xbar[j] + n0 * mu0[i] * mu0[j];
    }
  }

  // More declarations
  int *which = new int[ee];
  Real *score = new Real[ee + 1];
  int which_ab;
  Real temp_score = j_g_decomposable(G, D_prior, D_post, DELTA0, n_sub, 0);
  Real sumpll = plp;
  for (i = 0; i < L; i++) {
    if (i != l) {
      sumpll += pll[i];
    }
  };
  Real Norm_terms =
      -(Real(n_sub * p) / 2) * log_2_pi + Real(p) / 2 * log(n0 / (n_sub + n0));

  // determine edges for CanAddEdge and CanDeleteEdge
  int n_add = 0;
  int n_delete = 0;
  int d = 0;
  int *a_add = new int[ee];
  int *b_add = new int[ee];
  int *a_delete = new int[ee];
  int *b_delete = new int[ee];
  for (i = 0; i < p - 1; i++) {
    for (j = i + 1; j < p; j++) {
      ii = G->Edge[i][j];
      d += ii;
      if (ii) {
        a_delete[n_delete] = i;
        b_delete[n_delete] = j;
        n_delete++;
      } else {
        a_add[n_add] = i;
        b_add[n_add] = j;
        n_add++;
      }
    }
  }

  // Decomposability check and score computation as in Giudici & Green 1999
#ifndef USE_GPU
  int ndecomp = 0;
  for (i = 0; i < n_delete; i++) {
    which_ab = G->CanDeleteEdge(a_delete[i], b_delete[i]);
    if (which_ab != -1) {
      which[ndecomp] = i;
      score[ndecomp] =
          G->ScoreDeleteEdge(a_delete[i], b_delete[i], which_ab, D_prior,
                             D_post, DELTA0, n_sub, temp_score, d);
      if (bestlist != NULL) {
        graphlist[l]->Edge[a_delete[i]][b_delete[i]] = 0;
        graphlist[l]->Edge[b_delete[i]][a_delete[i]] = 0;
        bestlist->UpdateList(L, xi, graphlist,
                             (sumpll + score[ndecomp] + Norm_terms));
        graphlist[l]->Edge[a_delete[i]][b_delete[i]] = 1;
        graphlist[l]->Edge[b_delete[i]][a_delete[i]] = 1;
      }
      ndecomp++;
    }
  }
  int num_CanDelete = ndecomp;

  for (i = 0; i < n_add; i++) {
    if (G->CanAddEdge(a_add[i], b_add[i])) {
      which[ndecomp] = i;
      score[ndecomp] = G->ScoreAddEdge(a_add[i], b_add[i], D_prior, D_post,
                                       DELTA0, n_sub, temp_score, d);
      if (bestlist != NULL) {
        graphlist[l]->Edge[a_add[i]][b_add[i]] = 1;
        graphlist[l]->Edge[b_add[i]][a_add[i]] = 1;
        bestlist->UpdateList(L, xi, graphlist,
                             (sumpll + score[ndecomp] + Norm_terms));
        graphlist[l]->Edge[a_add[i]][b_add[i]] = 0;
        graphlist[l]->Edge[b_add[i]][a_add[i]] = 0;
      }
      ndecomp++;
    }
  }

#else
  ////////////////////////////////////////////////////////////////////////////////////

  // Variable declarations
  int k, r = 0, n_add_till_now;
  int last;
  size_t size_temp;
  int ndecomp = 0;
  myInt buffsiz;

  // Make CanDeleteEdge buffer and transfer to the GPUs
  device.n_delete = n_delete;
  last = 0;
  device.h_in_delete[last] = p;
  last++;
  device.h_in_delete[last] = G->nCliques;
  last++;
  for (j = 0; j < G->nCliques; j++) {
    device.h_in_delete[last + j] = G->CliquesDimens[j];
  };
  last += G->nCliques;
  for (j = 0; j < G->nCliques; j++) {
    for (k = 0; k < p; k++) {
      device.h_in_delete[last + j * p + k] = G->Cliques[j][k];
    }
  };
  last += p * (G->nCliques);
  device.h_in_delete[last] = device.n_delete;
  last++;
  for (j = 0; j < device.n_delete; j++) {
    device.h_in_delete[last + j] = a_delete[r * (device.n_delete) + j];
  };
  last += device.n_delete;
  for (j = 0; j < device.n_delete; j++) {
    device.h_in_delete[last + j] = b_delete[r * (device.n_delete) + j];
  };
  last += device.n_delete;

  size_temp =
      sizeof(myInt) * (3 + (G->nCliques) * (1 + p) + 2 * device.n_delete);
  cudaMemcpyAsync(device.d_in_delete, device.h_in_delete, size_temp,
                  cudaMemcpyHostToDevice, device.delete_stream);

  // Submit CanDeleteEdge (on device 0)
  CanDeleteEdge<<<device.n_delete, BLOCK_SIZE, 0, device.delete_stream>>>(
      device.d_in_delete, device.d_which_delete);

  // Make CanAddEdge buffer and transfer to the GPUs
  buffsiz = sizeof(myInt) * (p + 2 * (G->nTreeEdges) +
                             BLOCK_SIZE); // Shared memory-size for CanAddEdge
  // cout << "buffsiz = " << buffsiz << endl;
  n_add_till_now = 0;
  device.n_add = (int)n_add;
  last = 0;
  n_add_till_now += device.n_add;
  while (n_add_till_now > n_add) {
    device.n_add--;
    n_add_till_now--;
  }
  // cout << "device.n_add = " << device.n_add << ", "; fflush(stdout);
  for (j = 0; j < p; j++) {
    device.h_in_add[last + j] = G->Labels[j];
  };
  last += p;
  device.h_in_add[last] = G->nSeparators;
  last++;
  for (j = 0; j < G->nSeparators; j++) {
    device.h_in_add[last + j] = G->SeparatorsDimens[j];
  };
  last += G->nSeparators;
  for (j = 0; j < G->nSeparators; j++) {
    for (k = 0; k < p; k++) {
      device.h_in_add[last + j * p + k] = G->Separators[j][k];
    }
  };
  last += p * (G->nSeparators);
  device.h_in_add[last] = G->nTreeEdges;
  last++;
  for (j = 0; j < G->nTreeEdges; j++) {
    device.h_in_add[last + j] = G->TreeEdgeA[j];
  };
  last += G->nTreeEdges;
  for (j = 0; j < G->nTreeEdges; j++) {
    device.h_in_add[last + j] = G->TreeEdgeB[j];
  };
  last += G->nTreeEdges;
  for (j = 0; j < p; j++) {
    for (k = 0; k < p; k++) {
      device.h_in_add[last + j * p + k] = G->Edge[j][k];
    }
  };
  last += p * p;
  device.h_in_add[last] = device.n_add;
  last++;
  for (j = 0; j < device.n_add; j++) {
    device.h_in_add[last + j] = a_add[(n_add_till_now - device.n_add) + j];
  };
  last += device.n_add;
  for (j = 0; j < device.n_add; j++) {
    device.h_in_add[last + j] = b_add[(n_add_till_now - device.n_add) + j];
  };
  last += device.n_add;

  size_temp = sizeof(myInt) * (3 + p + (G->nSeparators) * (1 + p) +
                               2 * (G->nTreeEdges) + p * p + 2 * device.n_add);
  cudaMemcpyAsync(device.d_in_add, device.h_in_add, size_temp,
                  cudaMemcpyHostToDevice, device.add_stream);
  CanAddEdge<<<device.n_add, BLOCK_SIZE, buffsiz, device.add_stream>>>(
      device.d_in_delete, device.d_in_add, device.d_which_add);

  // Get CanDeleteEdge results for the GPU
  size_temp = sizeof(myInt) * (device.n_delete);
  cudaMemcpyAsync(device.which_delete, device.d_which_delete, size_temp,
                  cudaMemcpyDeviceToHost, device.delete_stream);

  // DeleteEdge
  cudaStreamSynchronize(device.delete_stream);
  for (k = 0; k < device.n_delete; k++) {
    if (device.which_delete[k] != -1) {
      which[ndecomp] = k;
      score[ndecomp] =
          G->ScoreDeleteEdge(a_delete[k], b_delete[k], device.which_delete[k],
                             D_prior, D_post, DELTA0, n_sub, temp_score, d);
      if (bestlist != NULL) {
        graphlist[l]->Edge[a_delete[k]][b_delete[k]] = 0;
        graphlist[l]->Edge[b_delete[k]][a_delete[k]] = 0;
        bestlist->UpdateList(L, xi, graphlist,
                             (sumpll + score[ndecomp] + Norm_terms));
        graphlist[l]->Edge[a_delete[k]][b_delete[k]] = 1;
        graphlist[l]->Edge[b_delete[k]][a_delete[k]] = 1;
      }
      ndecomp++;
    }
  }
  int num_CanDelete = ndecomp;

  // Get CanAddEdge results from the GPU
  size_temp = sizeof(myInt) * (device.n_add);
  cudaMemcpyAsync(device.which_add, device.d_which_add, size_temp,
                  cudaMemcpyDeviceToHost, device.add_stream);

  // AddEdge
  n_add_till_now = 0;
  cudaStreamSynchronize(device.add_stream);
  for (k = 0; k < device.n_add; k++) {
    j = n_add_till_now + k;
    if (j >= n_add) {
      break;
    };
    if (device.which_add[k]) {
      which[ndecomp] = j; // cout << j << " ";
      score[ndecomp] = G->ScoreAddEdge(a_add[j], b_add[j], D_prior, D_post,
                                       DELTA0, n_sub, temp_score, d);
      if (bestlist != NULL) {
        graphlist[l]->Edge[a_add[j]][b_add[j]] = 1;
        graphlist[l]->Edge[b_add[j]][a_add[j]] = 1;
        bestlist->UpdateList(L, xi, graphlist,
                             (sumpll + score[ndecomp] + Norm_terms));
        graphlist[l]->Edge[a_add[j]][b_add[j]] = 0;
        graphlist[l]->Edge[b_add[j]][a_add[j]] = 0;
      }
      ndecomp++;
    }
  }
  n_add_till_now += device.n_add;

////////////////////////////////////////////////////////////////////////////////////
#endif

  // ndecomp+1-th graph is true-graph
  score[ndecomp] = temp_score;

  // Samling the new model
  Real maxScore;
  int maxI;
  for (i = 0; i < nBestLeft; i++) {
    maxScore = score[0];
    maxI = 0;
    for (j = 1; j <= ndecomp; j++) {
      if (score[j] > maxScore) {
        maxScore = score[j];
        maxI = j;
      }
    };
    score[maxI] = NEG_INF;
  }
  maxScore = score[0];
  for (i = 1; i <= ndecomp; i++) {
    if (score[i] > maxScore) {
      maxScore = score[i];
    }
  };
  for (i = 0; i <= ndecomp; i++) {
    score[i] -= maxScore;
  }
  Real sumScore = 0;
  for (i = 0; i <= ndecomp; i++) {
    sumScore += exp(score[i]);
  };
  for (i = 0; i <= ndecomp; i++) {
    score[i] = exp(score[i]) / sumScore;
  }
  i = rand_int_weighted(ndecomp + 1, score);
  int which_change = which[i];

  // Necessary changes in G
  if (i < num_CanDelete) {
    G->Edge[a_delete[which_change]][b_delete[which_change]] = 0;
    G->Edge[b_delete[which_change]][a_delete[which_change]] = 0;
    if (!G->IsDecomposable()) {
      cout << "Error in CanDeleteEdge." << endl;
      TurnFillInGraph(G);
      G->GenerateAllCliques();
    }
  } else if (i < ndecomp) {
    G->Edge[a_add[which_change]][b_add[which_change]] = 1;
    G->Edge[b_add[which_change]][a_add[which_change]] = 1;
    if (!G->IsDecomposable()) {
      cout << "Error in CanAddEdge." << endl;
      TurnFillInGraph(G);
      G->GenerateAllCliques();
    }
  }

  // memory cleanup and exit
  delete[] mu0;
  delete[] xbar;
  delete[] mu_bar;
  delete[] D_prior;
  delete[] D_post;
  delete[] which;
  delete[] score;
  delete[] a_add;
  delete[] b_add;
  delete[] a_delete;
  delete[] b_delete;

  return (ee);
}

long int updateOneEdgeInEveryG(myInt L, myInt *thisl, myInt nBestLeft,
                               LPGraph *graphlist, Real *pll, myInt *thisxi,
                               State a, List bestlist) {
  long int num_cases = 0;
  myInt *xi;
  for (myInt l = 0; l < L; l++) {
    if (thisxi == NULL) {
      xi = a->xi;
    } else {
      xi = thisxi + l * a->n;
    }
    if (thisl == NULL) {
      num_cases +=
          updateOneEdgeInOneG(l, nBestLeft, graphlist[l], xi, a, bestlist);
      if (pll != NULL) {
        pll[l] = a->cluster_k_loglikelihood(l, xi, graphlist[l]);
      }
    } else {
      num_cases += updateOneEdgeInOneG(thisl[l], nBestLeft, graphlist[l], xi, a,
                                       bestlist);
      if (pll != NULL) {
        pll[l] = a->cluster_k_loglikelihood(thisl[l], xi, graphlist[l]);
      }
    }
  }

  return (num_cases);
}

// Shotgun global move for graphs
long int globalJumpOneG(myInt l, myInt size, myInt lookForwardLength,
                        Real sFactor, bool force, State a, List list,
                        List bestlist) {
  myInt i, j;
  long int num_cases = 0;

  // Making a local copy of DMPState class
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  myInt L = a->L;
  LPGraph *graphlist = a->graphlist;
  Real plp = a->plp;
  Real *pll = a->pll;
  Real alpha = a->alpha;

  myInt how_many = 0;
  myInt which_ones[n];
  for (i = 0; i < n; i++) {
    if (xi[i] == l) {
      which_ones[how_many] = i;
      how_many++;
    }
  }
  Real sumpll = plp;
  for (i = 0; i < L; i++) {
    if (i != l) {
      sumpll += pll[i];
    }
  }
  LPGraph newgraph[size];
  Real newscore[size + 1];
  Real pll_new[size];
  LPGraph tempgraph;
  myInt thisl[how_many];
  for (i = 0; i < how_many; i++) {
    thisl[i] = l;
  }
  for (i = 0; i < size; i++) {
    newgraph[i] = list->ProposeGraph(how_many, which_ones, sFactor);
  }
  for (j = 0; j < lookForwardLength; j++) {
    num_cases += updateOneEdgeInEveryG(size, thisl, 0, newgraph, NULL, NULL, a,
                                       bestlist);
  }

  for (i = 0; i < size; i++) {
    pll_new[i] = a->cluster_k_loglikelihood(l, xi, newgraph[i]);
    newscore[i] = pll_new[i];
    if (bestlist != NULL) {
      tempgraph = graphlist[l];
      graphlist[l] = newgraph[i];
      bestlist->UpdateList(L, xi, graphlist, (sumpll + newscore[i]));
      graphlist[l] = tempgraph;
    }
  }
  if (!force) {
    newscore[size] = pll[l];
  } else {
    newscore[size] = NEG_INF;
  }

  // SAMPLE THE NEXT MOVE
  Real maxscore = newscore[0];
  for (i = 1; i <= size; i++) {
    if (newscore[i] > maxscore) {
      maxscore = newscore[i];
    }
  }
  Real totalscore = 0;
  for (i = 0; i <= size; i++) {
    newscore[i] = exp(newscore[i] - maxscore);
    totalscore += newscore[i];
  }
  for (i = 0; i <= size; i++) {
    newscore[i] = newscore[i] / totalscore;
  };
  myInt which_change = rand_myInt_weighted(size + 1, newscore);

  if (which_change < size) {
    delete graphlist[l];
    graphlist[l] = newgraph[which_change];
    pll[l] = pll_new[which_change];
  }
  for (i = 0; i < size; i++) {
    if (i != which_change) {
      delete newgraph[i];
    }
  }

  return (num_cases);
}

long int globalJumpAllG(myInt size, bool force, myInt lookForwardLength,
                        Real sFactor, State a, List list, List bestlist) {
  long int num_cases = 0;
  for (myInt l = 0; l < a->L;
       l++) { // cout << "l = " << l << endl; fflush(stdout);
    num_cases += globalJumpOneG(l, size, lookForwardLength, sFactor, force, a,
                                list, bestlist);
  }
  return (num_cases);
}

// ------ Global update the cluster parameter (xi) :: Split-Merge --------------
long int splitMerge(State a, List list, List bestlist, myInt lookForwardLength,
                    Real sFactor, bool force, myInt nSplit, myInt T) {
  // Making a local copy of DMPState class
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  myInt L = a->L;
  LPGraph *graphlist = a->graphlist;
  Real plp = a->plp;
  Real *pll = a->pll;
  Real alpha = a->alpha;
  myInt i, j, k, l, m, r, t;
  myInt flag;
  myInt ee = L * nSplit + L * (L - 1) + 1;
  long int num_cases = 0;

  LPGraph *newgraphlist1 = new LPGraph[L * nSplit + L * (L - 1) / 2];
  LPGraph *newgraphlist2 = new LPGraph[L * nSplit + L * (L - 1) / 2];
  LPGraph buffergraph;

  Real *pll_clus_old = new Real[ee];
  Real *pll_clus_new = new Real[ee];
  Real *plp_store = new Real[ee];
  myInt *xi_new = new myInt[n];
  Real sumpll = 0;
  for (l = 0; l < L; l++) {
    sumpll += pll[l];
  };
  Real *score = new Real[ee];

  // split move
  myInt *xi_store = new myInt[nSplit * L * n];
  Real u, v;
  myInt *thisl = new myInt[L * nSplit];
  for (l = 0; l < L; l++) {
    for (r = 0; r < nSplit; r++) {
      thisl[l * nSplit + r] = l;
    }
  }
  myInt *thisL = new myInt[L * nSplit];
  for (l = 0; l < L; l++) {
    for (r = 0; r < nSplit; r++) {
      thisL[l * nSplit + r] = L;
    }
  }
  myInt how_many;
  myInt *which_ones = new myInt[n];

  // partition initialisations at random
  for (l = 0; l < L; l++) {
    for (r = 0; r < nSplit; r++) {
      for (i = 0; i < n; i++) {
        if (xi[i] == l) {
          if (gsl_ran_flat(rnd, 0.0, 1.0) < 0.5) {
            xi_store[(l * nSplit + r) * n + i] = l;
          } else {
            xi_store[(l * nSplit + r) * n + i] = L;
          }
        } else {
          xi_store[(l * nSplit + r) * n + i] = xi[i];
        }
      }
    }
  }

  // graph proposal
  for (l = 0; l < L; l++) {
    if (!force) {
      for (r = 0; r < nSplit; r++) {
        newgraphlist1[l * nSplit + r] = new Graph();
        newgraphlist1[l * nSplit + r]->InitGraph(p);
        newgraphlist1[l * nSplit + r]->CopyGraph(graphlist[l]);
        newgraphlist2[l * nSplit + r] = new Graph();
        newgraphlist2[l * nSplit + r]->InitGraph(p);
        newgraphlist2[l * nSplit + r]->CopyGraph(graphlist[l]);
      }
    }
    if (force) {
      how_many = 0;
      for (i = 0; i < n; i++) {
        if (xi[i] == l) {
          which_ones[how_many] = i;
          how_many++;
        }
      }
      for (r = 0; r < nSplit; r++) {
        newgraphlist1[l * nSplit + r] =
            list->ProposeGraph(how_many, which_ones, sFactor);
        newgraphlist2[l * nSplit + r] =
            list->ProposeGraph(how_many, which_ones, sFactor);
      }
    }
  }

  // Initial lookforward, if no Gibbs steps
  if (T == 0) {
    for (j = 0; j < lookForwardLength; j++) {
      num_cases += updateOneEdgeInEveryG(L * nSplit, thisl, 0, newgraphlist1,
                                         NULL, xi_store, a, (List)NULL);
      num_cases += updateOneEdgeInEveryG(L * nSplit, thisL, 0, newgraphlist2,
                                         NULL, xi_store, a, (List)NULL);
    }
  }

  // RGMS(t)
  for (t = 0; t < T; t++) {
    for (l = 0; l < L; l++) {
      for (r = 0; r < nSplit; r++) {
        for (i = 0; i < n; i++) {
          if (xi[i] != l) {
            continue;
          }

          xi_store[(l * nSplit + r) * n + i] = l;
          u = a->cluster_k_loglikelihood(l, xi_store + (l * nSplit + r) * n,
                                         newgraphlist1[l * nSplit + r]);
          u += a->cluster_k_loglikelihood(L, xi_store + (l * nSplit + r) * n,
                                          newgraphlist2[l * nSplit + r]);
          u += a->partitionlogPrior(L + 1, xi_store + (l * nSplit + r) * n,
                                    alpha);

          xi_store[(l * nSplit + r) * n + i] = L;
          v = a->cluster_k_loglikelihood(l, xi_store + (l * nSplit + r) * n,
                                         newgraphlist1[l * nSplit + r]);
          v += a->cluster_k_loglikelihood(L, xi_store + (l * nSplit + r) * n,
                                          newgraphlist2[l * nSplit + r]);
          v += a->partitionlogPrior(L + 1, xi_store + (l * nSplit + r) * n,
                                    alpha);

          if (u > v) {
            v = exp(v - u);
            u = 1.0;
          } else {
            u = exp(u - v);
            v = 1.0;
          }
          if (gsl_ran_flat(rnd, 0.0, 1.0) < (u / (u + v))) {
            xi_store[(l * nSplit + r) * n + i] = l;
          } else {
            xi_store[(l * nSplit + r) * n + i] = L;
          }
        }
      }
    }

    for (j = 0; j < lookForwardLength; j++) {
      num_cases += updateOneEdgeInEveryG(L * nSplit, thisl, 0, newgraphlist1,
                                         NULL, xi_store, a, (List)NULL);
      num_cases += updateOneEdgeInEveryG(L * nSplit, thisL, 0, newgraphlist2,
                                         NULL, xi_store, a, (List)NULL);
    }
  }

  for (l = 0; l < L; l++) {
    for (r = 0; r < nSplit; r++) {
      pll_clus_old[l * nSplit + r] = a->cluster_k_loglikelihood(
          l, xi_store + (l * nSplit + r) * n, newgraphlist1[l * nSplit + r]);
      pll_clus_new[l * nSplit + r] = a->cluster_k_loglikelihood(
          L, xi_store + (l * nSplit + r) * n, newgraphlist2[l * nSplit + r]);
      plp_store[l * nSplit + r] =
          a->partitionlogPrior(L + 1, xi_store + (l * nSplit + r) * n, alpha);
      score[l * nSplit + r] = sumpll - pll[l] + pll_clus_old[l * nSplit + r] +
                              pll_clus_new[l * nSplit + r] +
                              plp_store[l * nSplit + r];

      if (bestlist != NULL) {
        LPGraph graphlist_new[L + 1];
        for (i = 0; i < L; i++) {
          graphlist_new[i] = graphlist[i];
        }
        graphlist_new[l] = newgraphlist1[l * nSplit + r];
        graphlist_new[L] = newgraphlist2[l * nSplit + r];
        bestlist->UpdateList(L + 1, xi_store + (l * nSplit + r) * n,
                             graphlist_new, score[l * nSplit + r]);
      }
    }
  }

  // All possible merge-moves -- loop through (i,j) pairs, i<j and merge them.
  // Try both graphs to see which one is better
  myInt start = L * nSplit - 1;
  for (i = 0; i < L - 1; i++) {
    for (j = i + 1; j < L; j++) {
      start++;
      for (k = 0; k < n; k++) {
        if (xi[k] == j) {
          xi_new[k] = i;
        } else {
          xi_new[k] = xi[k];
        }
      }

      newgraphlist1[start] = new Graph();
      newgraphlist1[start]->InitGraph(p);
      newgraphlist1[start]->CopyGraph(graphlist[i]);
      for (k = 0; k < lookForwardLength; k++) {
        num_cases += updateOneEdgeInOneG(i, 0, newgraphlist1[start], xi_new, a,
                                         (List)NULL);
      }
      pll_clus_old[start] =
          a->cluster_k_loglikelihood(i, xi_new, newgraphlist1[start]);

      newgraphlist2[start] = new Graph();
      newgraphlist2[start]->InitGraph(p);
      newgraphlist2[start]->CopyGraph(graphlist[j]);
      for (k = 0; k < lookForwardLength; k++) {
        num_cases += updateOneEdgeInOneG(i, 0, newgraphlist2[start], xi_new, a,
                                         (List)NULL);
      }
      pll_clus_new[start] =
          a->cluster_k_loglikelihood(i, xi_new, newgraphlist2[start]);

      plp_store[start] = a->partitionlogPrior(L - 1, xi_new, alpha);

      score[start] =
          sumpll - pll[i] - pll[j] + pll_clus_old[start] + plp_store[start];
      score[L * (L - 1) / 2 + start] =
          sumpll - pll[i] - pll[j] + pll_clus_new[start] + plp_store[start];

      if (bestlist != NULL) {
        LPGraph graphlist_new[L - 1];
        for (l = 0; l < j - 1; l++) {
          graphlist_new[l] = graphlist[l];
        };
        for (l = j; l < L - 1; l++) {
          graphlist_new[l] = graphlist[l + 1];
        }
        graphlist_new[i] = newgraphlist1[start];
        bestlist->UpdateList(L - 1, xi_new, graphlist_new, score[start]);
        graphlist_new[i] = newgraphlist2[start];
        bestlist->UpdateList(L - 1, xi_new, graphlist_new,
                             score[L * (L - 1) / 2 + start]);
      }
    }
  }

  if (!force) {
    score[ee - 1] = sumpll + plp;
  } else {
    score[ee - 1] = NEG_INF;
  }

  Real maxscore = score[0];
  Real totalscore = 0;
  for (i = 1; i < ee; i++) {
    if (score[i] > maxscore)
      maxscore = score[i];
  };
  for (i = 0; i < ee; i++) {
    score[i] = exp(score[i] - maxscore);
    totalscore += score[i];
  }
  for (i = 0; i < ee; i++) {
    score[i] = score[i] / totalscore;
  };
  myInt which_change = rand_myInt_weighted(ee, score);

  // saving the new model
  Real *pll_new;
  LPGraph *graphlist_new;
  if (which_change < L * nSplit) // split
  {
    for (j = 0; j < n; j++) {
      xi[j] = xi_store[n * which_change + j];
    }

    l = which_change / nSplit;

    // Check if both l & L are present
    bool flagl = 0;
    for (i = 0; i < n; i++) {
      if (xi[i] == l) {
        flagl = 1;
        break;
      }
    }
    bool flagL = 0;
    for (i = 0; i < n; i++) {
      if (xi[i] == L) {
        flagL = 1;
        break;
      }
    }

    if (flagl && flagL) {
      pll_new = new Real[L + 1];
      for (i = 0; i < L; i++) {
        pll_new[i] = pll[i];
      }
      pll_new[l] = pll_clus_old[which_change];
      pll_new[L] = pll_clus_new[which_change];
      delete[] pll;
      a->pll = pll_new;
      pll = a->pll;

      delete graphlist[l];
      graphlist_new = new LPGraph[L + 1];
      for (i = 0; i < L; i++) {
        graphlist_new[i] = graphlist[i];
      }
      graphlist_new[l] = newgraphlist1[which_change];
      graphlist_new[L] = newgraphlist2[which_change];
      delete[] graphlist;
      a->graphlist = graphlist_new;
      graphlist = a->graphlist;
      for (i = 0; i < L * nSplit + L * (L - 1) / 2; i++) {
        if (i != which_change) {
          delete newgraphlist1[i];
          delete newgraphlist2[i];
        }
      }

      L++;
      a->L = L;
    } else if (flagl) {
      pll[l] = pll_clus_old[which_change];
      delete graphlist[l];
      graphlist[l] = newgraphlist1[which_change];
      for (i = 0; i < L * nSplit + L * (L - 1) / 2; i++) {
        if (i != which_change) {
          delete newgraphlist1[i];
        }
        delete newgraphlist2[i];
      }
    } else {
      for (j = 0; j < n; j++) {
        if (xi[j] == L) {
          xi[j] = l;
        }
      }
      pll[l] = pll_clus_new[which_change];
      delete graphlist[l];
      graphlist[l] = newgraphlist2[which_change];
      for (i = 0; i < L * nSplit + L * (L - 1) / 2; i++) {
        if (i != which_change) {
          delete newgraphlist2[i];
        }
        delete newgraphlist1[i];
      }
    }

    plp = plp_store[which_change];
    a->plp = plp;

  } else if (which_change <
             (L * nSplit +
              L * (L - 1) / 2)) // merge, graph = graph of cluster i
  {
    flag = 0;
    start = L * nSplit - 1;
    for (i = 0; i < L - 1; i++) {
      for (j = i + 1; j < L; j++) {
        start++;
        if (start == which_change) {
          flag = 1;
          break;
        }
      };
      if (flag)
        break;
    }
    if ((i == L - 1) && (j == L)) {
      i--;
      j--;
    }

    for (k = 0; k < n; k++) {
      if (xi[k] == j) {
        xi[k] = i;
      } else if (xi[k] > j) {
        xi[k] = xi[k] - 1;
      }
    }

    pll_new = new Real[L - 1];
    for (l = 0; l < j; l++)
      pll_new[l] = pll[l];
    for (l = j + 1; l < L; l++)
      pll_new[l - 1] = pll[l];
    pll_new[i] = pll_clus_old[which_change];
    a->pll = pll_new;
    delete[] pll;
    pll = a->pll;
    plp = plp_store[which_change];
    a->plp = plp;

    graphlist_new = new LPGraph[L - 1];
    delete graphlist[i];
    delete graphlist[j];
    for (l = 0; l <= j - 1; l++) {
      graphlist_new[l] = graphlist[l];
    };
    for (l = j + 1; l < L; l++) {
      graphlist_new[l - 1] = graphlist[l];
    }
    graphlist_new[i] = newgraphlist1[which_change];
    a->graphlist = graphlist_new;
    delete[] graphlist;
    graphlist = a->graphlist;
    for (i = 0; i < L * nSplit + L * (L - 1) / 2; i++) {
      if (i != which_change) {
        delete newgraphlist1[i];
      };
      delete newgraphlist2[i];
    }

    L--;
    a->L = L;
  } else if (which_change <
             L * nSplit + L * (L - 1)) // merge, graph = graph of cluster j
  {
    flag = 0;
    start = L * nSplit + L * (L - 1) / 2 - 1;
    for (i = 0; i < L - 1; i++) {
      for (j = i + 1; j < L; j++) {
        start++;
        if (start == which_change) {
          flag = 1;
          break;
        }
      }
      if (flag)
        break;
    }
    if ((i == L - 1) && (j == L)) {
      i--;
      j--;
    }
    for (k = 0; k < n; k++) {
      if (xi[k] == j) {
        xi[k] = i;
      } else if (xi[k] > j) {
        xi[k] = xi[k] - 1;
      }
    }

    pll_new = new Real[L - 1];
    for (l = 0; l < j; l++)
      pll_new[l] = pll[l];
    for (l = j + 1; l < L; l++)
      pll_new[l - 1] = pll[l];
    pll_new[i] = pll_clus_new[which_change - L * (L - 1) / 2];
    a->pll = pll_new;
    delete[] pll;
    pll = a->pll;

    plp = plp_store[which_change - L * (L - 1) / 2];
    a->plp = plp;

    graphlist_new = new LPGraph[L - 1];
    delete graphlist[i];
    delete graphlist[j];
    for (l = 0; l <= j - 1; l++) {
      graphlist_new[l] = graphlist[l];
    };
    graphlist_new[i] = graphlist[j];
    for (l = j + 1; l < L; l++) {
      graphlist_new[l - 1] = graphlist[l];
    };
    graphlist_new[i] = newgraphlist2[which_change - L * (L - 1) / 2];
    a->graphlist = graphlist_new;
    delete[] graphlist;
    graphlist = a->graphlist;
    for (i = 0; i < L * nSplit + L * (L - 1) / 2; i++) {
      if (i != (which_change - L * (L - 1) / 2)) {
        delete newgraphlist2[i];
      };
      delete newgraphlist1[i];
    }

    L--;
    a->L = L;
  }

  delete[] score;
  delete[] xi_store;
  delete[] pll_clus_old;
  delete[] pll_clus_new;
  delete[] plp_store;
  delete[] newgraphlist1;
  delete[] newgraphlist2;
  delete[] thisl;
  delete[] thisL;
  delete[] which_ones;
  return (num_cases);
}

// ------ Global update the cluster parameter (xi) :: Split-Merge --------------
int Merge(State a, List bestlist, myInt lookForwardLength, bool force) {
  // Making a local copy of DMPState class
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  myInt L = a->L;
  LPGraph *graphlist = a->graphlist;
  Real plp = a->plp;
  Real *pll = a->pll;
  Real alpha = a->alpha;
  myInt i, j, k, l, m, r, t;
  myInt flag;
  long int num_cases = 0;

  LPGraph *newgraphlist1 = new LPGraph[L * (L - 1) / 2];
  LPGraph *newgraphlist2 = new LPGraph[L * (L - 1) / 2];

  Real *pll_clus_old = new Real[L * (L - 1)];
  Real *pll_clus_new = new Real[L * (L - 1)];
  Real *plp_store = new Real[L * (L - 1)];
  myInt *xi_new = new myInt[n];
  Real sumpll = 0;
  for (l = 0; l < L; l++) {
    sumpll += pll[l];
  };
  Real *score = new Real[L * (L - 1) + 1];

  // All possible merge-moves -- loop through (i,j) pairs, i<j and merge them.
  // Try both graphs to see which one is better
  myInt start = -1;
  for (i = 0; i < L - 1; i++) {
    for (j = i + 1; j < L; j++) {
      start++;
      for (k = 0; k < n; k++) {
        if (xi[k] == j) {
          xi_new[k] = i;
        } else {
          xi_new[k] = xi[k];
        }
      }

      newgraphlist1[start] = new Graph();
      newgraphlist1[start]->InitGraph(p);
      newgraphlist1[start]->CopyGraph(graphlist[i]);
      for (k = 0; k < lookForwardLength; k++) {
        num_cases += updateOneEdgeInOneG(i, 0, newgraphlist1[start], xi_new, a,
                                         (List)NULL);
      }
      pll_clus_old[start] =
          a->cluster_k_loglikelihood(i, xi_new, newgraphlist1[start]);

      newgraphlist2[start] = new Graph();
      newgraphlist2[start]->InitGraph(p);
      newgraphlist2[start]->CopyGraph(graphlist[j]);
      for (k = 0; k < lookForwardLength; k++) {
        num_cases += updateOneEdgeInOneG(i, 0, newgraphlist2[start], xi_new, a,
                                         (List)NULL);
      }
      pll_clus_new[start] =
          a->cluster_k_loglikelihood(i, xi_new, newgraphlist2[start]);

      plp_store[start] = a->partitionlogPrior(L - 1, xi_new, alpha);

      score[start] =
          sumpll - pll[i] - pll[j] + pll_clus_old[start] + plp_store[start];
      score[L * (L - 1) / 2 + start] =
          sumpll - pll[i] - pll[j] + pll_clus_new[start] + plp_store[start];

      if (bestlist != NULL) {
        LPGraph graphlist_new[L - 1];
        for (l = 0; l < j - 1; l++) {
          graphlist_new[l] = graphlist[l];
        };
        for (l = j; l < L - 1; l++) {
          graphlist_new[l] = graphlist[l + 1];
        }
        graphlist_new[i] = newgraphlist1[start];
        bestlist->UpdateList(L - 1, xi_new, graphlist_new, score[start]);
        graphlist_new[i] = newgraphlist2[start];
        bestlist->UpdateList(L - 1, xi_new, graphlist_new,
                             score[L * (L - 1) / 2 + start]);
      }
    }
  }

  if (!force) {
    score[L * (L - 1)] = sumpll + plp;
  } else {
    score[L * (L - 1)] = NEG_INF;
  }

  Real maxscore = score[0];
  for (i = 1; i <= L * (L - 1); i++) {
    if (score[i] > maxscore)
      maxscore = score[i];
  }
  Real totalscore = 0;
  for (i = 0; i <= L * (L - 1); i++) {
    score[i] = exp(score[i] - maxscore);
    totalscore += score[i];
  }
  for (i = 0; i <= L * (L - 1); i++) {
    score[i] = score[i] / totalscore;
  };
  myInt which_change = rand_myInt_weighted(L * (L - 1) + 1, score);

  // saving the new model
  Real *pll_new;
  LPGraph *graphlist_new;

  if (which_change < L * (L - 1) / 2) // merge, graph = graph of cluster i
  {
    flag = 0;
    start = -1;
    for (i = 0; i < L - 1; i++) {
      for (j = i + 1; j < L; j++) {
        start++;
        if (start == which_change) {
          flag = 1;
          break;
        }
      };
      if (flag)
        break;
    }
    if ((i == L - 1) && (j == L)) {
      i--;
      j--;
    }

    for (k = 0; k < n; k++) {
      if (xi[k] == j) {
        xi[k] = i;
      } else if (xi[k] > j) {
        xi[k] = xi[k] - 1;
      }
    }

    pll_new = new Real[L - 1];
    for (l = 0; l < j; l++)
      pll_new[l] = pll[l];
    for (l = j + 1; l < L; l++)
      pll_new[l - 1] = pll[l];
    pll_new[i] = pll_clus_old[which_change];
    a->pll = pll_new;
    delete[] pll;
    pll = a->pll;
    plp = plp_store[which_change];
    a->plp = plp;

    graphlist_new = new LPGraph[L - 1];
    delete graphlist[i];
    delete graphlist[j];
    for (l = 0; l <= j - 1; l++) {
      graphlist_new[l] = graphlist[l];
    };
    for (l = j + 1; l < L; l++) {
      graphlist_new[l - 1] = graphlist[l];
    }
    graphlist_new[i] = newgraphlist1[which_change];
    a->graphlist = graphlist_new;
    delete[] graphlist;
    graphlist = a->graphlist;
    for (i = 0; i < L * (L - 1) / 2; i++) {
      if (i != which_change) {
        delete newgraphlist1[i];
      };
      delete newgraphlist2[i];
    }

    L--;
    a->L = L;
  } else if (which_change < L * (L - 1)) // merge, graph = graph of cluster j
  {
    flag = 0;
    start = L * (L - 1) / 2 - 1;
    for (i = 0; i < L - 1; i++) {
      for (j = i + 1; j < L; j++) {
        start++;
        if (start == which_change) {
          flag = 1;
          break;
        }
      }
      if (flag)
        break;
    }
    if ((i == L - 1) && (j == L)) {
      i--;
      j--;
    }

    for (k = 0; k < n; k++) {
      if (xi[k] == j) {
        xi[k] = i;
      } else if (xi[k] > j) {
        xi[k] = xi[k] - 1;
      }
    }

    pll_new = new Real[L - 1];
    for (l = 0; l < j; l++)
      pll_new[l] = pll[l];
    for (l = j + 1; l < L; l++)
      pll_new[l - 1] = pll[l];
    pll_new[i] = pll_clus_new[which_change - L * (L - 1) / 2];
    a->pll = pll_new;
    delete[] pll;
    pll = a->pll;

    plp = plp_store[which_change - L * (L - 1) / 2];
    a->plp = plp;

    graphlist_new = new LPGraph[L - 1];
    delete graphlist[i];
    delete graphlist[j];
    for (l = 0; l <= j - 1; l++) {
      graphlist_new[l] = graphlist[l];
    };
    graphlist_new[i] = graphlist[j];
    for (l = j + 1; l < L; l++) {
      graphlist_new[l - 1] = graphlist[l];
    };
    graphlist_new[i] = newgraphlist2[which_change - L * (L - 1) / 2];
    a->graphlist = graphlist_new;
    delete[] graphlist;
    graphlist = a->graphlist;
    for (i = 0; i < L * (L - 1) / 2; i++) {
      if (i != (which_change - L * (L - 1) / 2)) {
        delete newgraphlist2[i];
      };
      delete newgraphlist1[i];
    }

    L--;
    a->L = L;
  }

  delete[] score;
  delete[] pll_clus_old;
  delete[] pll_clus_new;
  delete[] plp_store;
  delete newgraphlist1;
  delete newgraphlist2;
  return (num_cases);
}

//------ Update multiple xi at the same time : to be partly parallelized later
//--------------
int updateManyXiInOneScan(myInt NN_xi, myInt *which_xi, State a,
                          List bestlist) {
  // Making a local copy of DPmixGGM class
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  myInt L = a->L;
  LPGraph *graphlist = a->graphlist;
  Real plp = a->plp;
  Real *pll = a->pll;
  Real alpha = a->alpha;

  // other declarations and initialisations
  myInt i, j, k, l;
  myInt temp;
  myInt *allClus = new myInt[2 * NN_xi];

  myInt num_cases = 1;
  for (i = 0; i < NN_xi; i++) {
    num_cases *= L;
  }

  // Setting cluster index for observations other than those in 'which_xi'
  myInt *xi_old = new myInt[NN_xi];
  for (j = 0; j < NN_xi; j++) {
    xi_old[j] = xi[which_xi[j]];
  }
  Real *qs = new Real[num_cases];
  Real sumpll = 0;
  for (l = 0; l < L; l++) {
    sumpll += pll[l];
  }

  // adding a graph for a new cluster
  LPGraph *graphlist_new;
  Real *pll_new;

  myInt tot, flag;
  Real *pll_new_store = new Real[num_cases * L];
  Real *plp_store = new Real[num_cases];
  myInt *xi_new = new myInt[n];
  for (j = 0; j < n; j++) {
    xi_new[j] = xi[j];
  };
  Real qs_temp;

  for (i = 0; i < num_cases * L; i++) {
    pll_new_store[i] = -1.0;
  }

  for (i = 0; i < num_cases; i++) { // first, complete the new cluster proposal
    tot = i;
    for (j = 0; j < NN_xi; j++) {
      xi_new[which_xi[j]] = tot % L;
      tot /= L;
    }

    qs_temp = sumpll;
    for (j = 0; j < NN_xi; j++) {
      allClus[j] = xi_new[which_xi[j]];
    };
    for (j = 0; j < NN_xi; j++) {
      allClus[NN_xi + j] = xi_old[j];
    }
    for (j = 0; j < 2 * NN_xi; j++) {
      l = allClus[j];
      flag = 1;
      for (k = 0; k < j; k++) {
        if (l == allClus[k]) {
          flag = 0;
          break;
        }
      }

      if (flag) // computes only once for each cluster index
      {
        pll_new_store[i * L + l] =
            a->cluster_k_loglikelihood(l, xi_new, graphlist[l]);
        qs_temp = qs_temp - pll[l] + pll_new_store[i * L + l];
      } else {
        pll_new_store[i * L + l] = pll_new_store[i * L + allClus[k]];
      }
    }
    plp_store[i] = a->partitionlogPrior(
        L, xi_new, alpha); // if effective number of clusters is smaller, it's
                           // taken care of
    qs[i] = qs_temp + plp_store[i];

    if (bestlist != NULL) {
      bestlist->UpdateList(L, xi_new, graphlist, qs[i]);
    }
  }
  delete[] xi_new;

  //------------ Now that we've scored everything, choose a model ----------
  Real maxq = qs[0];
  for (i = 1; i < num_cases; i++) {
    if (qs[i] > maxq) {
      maxq = qs[i];
    }
  };
  for (i = 0; i < num_cases; i++) {
    qs[i] -= maxq;
  }
  Real sumq = 0;
  for (i = 0; i < num_cases; i++) {
    sumq += exp(qs[i]);
  };
  for (i = 0; i < num_cases; i++) {
    qs[i] = exp(qs[i]) / sumq;
  }
  k = rand_int_weighted(num_cases, qs);

  //------ Put observation in new cluster and make sure things are
  //consistent----------
  tot = k;
  for (j = 0; j < NN_xi; j++) {
    xi[which_xi[j]] = tot % L;
    tot /= L;
  }
  for (j = 0; j < NN_xi; j++) {
    pll[xi_old[j]] = pll_new_store[k * L + xi_old[j]];
  }
  for (j = 0; j < NN_xi; j++) {
    pll[xi[which_xi[j]]] = pll_new_store[k * L + xi[which_xi[j]]];
  }
  plp = plp_store[k];
  a->plp = plp;

  // Drop redundant clusters
  myInt count = 0;

  // find redundant clusters
  for (l = 0; l < L; l++) {
    flag = 1;
    for (i = 0; i < n; i++) {
      if (xi[i] == l) {
        flag = 0;
        break;
      }
    }
    if (flag) {
      allClus[count] = l;
      count++;
    }
  }

  // reindexing
  for (i = 0; i < n; i++) {
    for (j = 0; j < count; j++) {
      if (xi[i] > allClus[j]) {
        xi[i] = xi[i] - 1;
      }
    }
  }

  // resizing graphlist and pll-list
  graphlist_new = new LPGraph[L - count];
  pll_new = new Real[L - count];
  for (j = 0; j < count; j++) {
    delete graphlist[allClus[j]];
  }
  for (l = 0; l < L; l++) {
    k = 0;
    flag = 0;
    for (j = 0; j < count; j++) {
      if (l == allClus[j]) {
        flag = 1;
        break;
      } else if (l > allClus[j])
        k++;
    };
    if (flag)
      continue;
    graphlist_new[l - k] = graphlist[l];
    pll_new[l - k] = pll[l];
  }
  a->graphlist = graphlist_new;
  delete[] graphlist;
  graphlist = a->graphlist;
  a->pll = pll_new;
  delete pll;
  pll = a->pll;

  // finally redefine number of clusters
  L = L - count;
  a->L = L;

  // cleanup and return
  delete[] pll_new_store;
  delete[] plp_store;
  delete[] xi_old;
  delete[] qs;
  delete[] allClus;
  return (num_cases);
}

int updateAllXis(myInt chunkSize, State a, List bestlist) // random_order ??
{
  myInt i, j;
  myInt current_xi = 0;
  long int num_cases = 0;
  myInt *which_xi = new myInt[chunkSize];

  for (i = 0; i < ceil(Real(a->n) / Real(chunkSize)); i++) {
    for (j = 0; j < chunkSize; j++) {
      which_xi[j] = current_xi % a->n;
      current_xi++;
    }
    num_cases += updateManyXiInOneScan(chunkSize, which_xi, a, bestlist);
  }

  delete[] which_xi;
  return (num_cases);
}

///////////////////////////// RESAMPLING MOVES ///////////////////////////

void resampleOneG(myInt l, State a, List featurelist) {
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  LPGraph *graphlist = a->graphlist;
  Real *pll = a->pll;
  myInt M = featurelist->M;
  myInt *L_list = featurelist->L_list;
  myInt *edge_list = featurelist->edge_list;

  myInt i, j, q, r;
  myInt ee = p * (p - 1) / 2;

  r = 1;
  for (i = 1; i < M; i++) {
    if (L_list[i] == -1) {
      break;
    };
    r++;
  };
  myInt t = rand_myInt(r); // randomly choose one of the list models

  // copy stored values
  for (i = 0; i < n; i++) {
    if (xi[i] == l) {
      break;
    }
  }

  j = 0;
  for (q = 0; q < p - 1; q++) {
    graphlist[l]->Edge[q][q] = 0;
    for (r = q + 1; r < p; r++) {
      graphlist[l]->Edge[q][r] = edge_list[t * n * ee + i * ee + j];
      graphlist[l]->Edge[r][q] = graphlist[l]->Edge[q][r];
      j++;
    }
  }
  graphlist[l]->Edge[p - 1][p - 1] = 0;
  graphlist[l]->GenerateAllCliques();
  a->pll[l] = a->cluster_k_loglikelihood(l, xi, graphlist[l]);
}

void resampleAllGindividually(State a, List featurelist) {
  for (myInt l = 0; l < (a->L); l++) {
    resampleOneG(l, a, featurelist);
  }
}

void resampleAllG(State a, List featurelist) {
  // Making a local copy of DMPState class
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  myInt L = a->L;
  LPGraph *graphlist = a->graphlist;
  Real *pll = a->pll;
  myInt M = featurelist->M;
  myInt *L_list = featurelist->L_list;
  myInt *edge_list = featurelist->edge_list;

  myInt i, j, l, q, r;
  myInt ee = p * (p - 1) / 2;

  r = 1;
  for (i = 1; i < M; i++) {
    if (L_list[i] == -1) {
      break;
    };
    r++;
  };
  myInt t = rand_myInt(r); // randomly choose one of the list models

  // copy stored values
  for (l = 0; l < L; l++) {
    for (i = 0; i < n; i++) {
      if (xi[i] == l) {
        break;
      }
    }

    j = 0;
    for (q = 0; q < p - 1; q++) {
      graphlist[l]->Edge[q][q] = 0;
      for (r = q + 1; r < p; r++) {
        graphlist[l]->Edge[q][r] = edge_list[t * n * ee + i * ee + j];
        graphlist[l]->Edge[r][q] = graphlist[l]->Edge[q][r];
        j++;
      }
    }
    graphlist[l]->Edge[p - 1][p - 1] = 0;
    graphlist[l]->GenerateAllCliques();
  }

  for (l = 0; l < L; l++) {
    a->pll[l] = a->cluster_k_loglikelihood(l, xi, graphlist[l]);
  }
}

void resampleState(State a, List featurelist) {
  // Making a local copy of DMPState class
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  myInt L = a->L;
  LPGraph *graphlist = a->graphlist;
  Real plp = a->plp;
  Real *pll = a->pll;
  Real alpha = a->alpha;

  myInt M = featurelist->M;
  myInt *L_list = featurelist->L_list;
  myInt *xi_list = featurelist->xi_list;
  myInt *edge_list = featurelist->edge_list;

  myInt i, j, l, q, r;
  myInt ee = p * (p - 1) / 2;

  // deleting existing DPmixGGM model memory
  for (l = 0; l < L; l++) {
    delete graphlist[l];
  };
  delete[] graphlist;
  delete[] pll;

  r = 1;
  for (i = 1; i < M; i++) {
    if (L_list[i] == -1) {
      break;
    };
    r++;
  };
  myInt t = rand_myInt(r); // randomly choose one of the list models

  L = L_list[t];
  a->L = L;

  // assign new DPmixGGM model memory
  a->graphlist = new LPGraph[L];
  graphlist = a->graphlist;
  for (l = 0; l < L; l++) {
    graphlist[l] = new Graph();
    graphlist[l]->InitGraph(p);
  }
  a->pll = new Real[L];
  pll = a->pll;

  // copy stored values
  for (i = 0; i < n; i++) {
    xi[i] = xi_list[t * n + i];
  }
  for (l = 0; l < L; l++) {
    for (i = 0; i < n; i++) {
      if (xi[i] == l) {
        break;
      }
    }

    j = 0;
    for (q = 0; q < p - 1; q++) {
      graphlist[l]->Edge[q][q] = 0;
      for (r = q + 1; r < p; r++) {
        graphlist[l]->Edge[q][r] = edge_list[t * n * ee + i * ee + j];
        graphlist[l]->Edge[r][q] = graphlist[l]->Edge[q][r];
        j++;
      }
    }
    graphlist[l]->Edge[p - 1][p - 1] = 0;
    graphlist[l]->GenerateAllCliques();
  }

  for (l = 0; l < L; l++) {
    a->pll[l] = a->cluster_k_loglikelihood(l, xi, graphlist[l]);
  }
  a->plp = a->partitionlogPrior(L, xi, alpha);
}

///////////////////////////// RESTARTING MOVES ///////////////////////////

void randomRestart(myInt L, State a, Real edgeInclusionProb) {
  myInt n = a->n;
  myInt p = a->p;
  myInt *xi = a->xi;
  myInt oldL = a->L;
  LPGraph *graphlist = a->graphlist;
  Real plp = a->plp;
  Real *pll = a->pll;
  Real alpha = a->alpha;

  myInt l;
  for (l = 0; l < oldL; l++) {
    delete graphlist[l];
  };
  delete[] graphlist;
  delete[] pll;
  a->graphlist = new LPGraph[L];
  graphlist = a->graphlist;
  for (l = 0; l < L; l++) {
    graphlist[l] = new Graph();
    graphlist[l]->InitGraph(p);
  }
  a->pll = new Real[L];
  pll = a->pll;
  a->L = L;

  a->RandomStartAllXi(L);
  a->RandomStartAllG(L, edgeInclusionProb);
  plp = a->partitionlogPrior(L, xi, alpha);
  for (l = 0; l < L; l++) {
    pll[l] = a->cluster_k_loglikelihood(l, xi, graphlist[l]);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/9: graph.cpp
// RELATIVE PATH: sss-cuda/graph.cpp
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GRAPH_CPP
#ifndef GRAPH_H
#include "graph.h"
#endif
#ifndef GWISH_CPP
#include "gwish.cpp"
#endif

// class Graph::Begins
Graph::Graph() {
  nVertices = 0;
  Edge = NULL;
  Labels = NULL;
  nLabels = 0;
  Cliques = NULL;
  CliquesDimens = NULL;
  nCliques = 0;
  TreeEdgeA = NULL;
  TreeEdgeB = NULL;
  nTreeEdges = 0;
  Separators = NULL;
  SeparatorsDimens = NULL;
  nSeparators = 0;
  localord = NULL;
  return;
}

Graph::Graph(LPGraph InitialGraph) {
  nVertices = 0;
  Edge = NULL;
  Labels = NULL;
  nLabels = 0;
  Cliques = NULL;
  CliquesDimens = NULL;
  nCliques = 0;
  TreeEdgeA = NULL;
  TreeEdgeB = NULL;
  nTreeEdges = 0;
  Separators = NULL;
  SeparatorsDimens = NULL;
  nSeparators = 0;
  localord = NULL;

  ///////////////////////////////////////
  myInt i, j;
  InitGraph(InitialGraph->nVertices);
  for (i = 0; i < nVertices; i++) {
    for (j = 0; j < nVertices; j++) {
      Edge[i][j] = InitialGraph->Edge[i][j];
    }
  }

  return;
}

Graph::~Graph() {
  myInt i; // cout << "-> "; fflush(stdout);

  for (i = 0; i < nVertices; i++) {
    delete[] Edge[i];
    Edge[i] = NULL;
  }
  delete[] Edge;
  Edge = NULL;

  delete[] Labels;
  Labels = NULL;

  delete[] Cliques[0]; // for(i=0; i<nVertices; i++) { delete[] Cliques[i];
                       // Cliques[i] = NULL; }
  delete[] Cliques;
  Cliques = NULL;
  delete[] CliquesDimens;
  CliquesDimens = NULL;

  delete[] TreeEdgeA;
  TreeEdgeA = NULL;
  delete[] TreeEdgeB;
  TreeEdgeB = NULL;

  delete[] Separators[0]; // for(i=0; i<nVertices; i++) { delete[]
                          // Separators[i]; Separators[i] = NULL; }
  delete[] Separators;
  Separators = NULL;
  delete[] SeparatorsDimens;
  SeparatorsDimens = NULL;

  delete[] localord;
  localord = NULL;

  return;
}

void Graph::InitGraph(myInt n) {
  myInt i;

  // memory initialised to zeros when necessary
  nVertices = n;

  Edge = new myInt *[nVertices];
  for (i = 0; i < n; i++) {
    Edge[i] = new myInt[nVertices];
  }

  nLabels = 0;
  Labels = new myInt[nVertices];

  nCliques = 0;

  Cliques = new myInt *[nVertices];
  Cliques[0] = new myInt[nVertices * nVertices];
  for (i = 1; i < n; i++) {
    Cliques[i] = Cliques[i - 1] + nVertices;
  }
  CliquesDimens = new myInt[nVertices];

  nTreeEdges = 0;
  TreeEdgeA = new myInt[nVertices];
  TreeEdgeB = new myInt[nVertices];

  Separators = new myInt *[nVertices];
  Separators[0] = new myInt[nVertices * nVertices];
  for (i = 1; i < n; i++) {
    Separators[i] = Separators[i - 1] + nVertices;
  }
  SeparatorsDimens = new myInt[nVertices];

  localord = new myInt[nVertices];

  return;
}

void Graph::CopyGraph(LPGraph G) {
  int i, j;
  myInt n = G->nVertices;
  for (i = 0; i < n; i++) {
    for (j = 0; j < n; j++) {
      Edge[i][j] = G->Edge[i][j];
    }
  }
  nLabels = G->nLabels;
  for (i = 0; i < n; i++) {
    Labels[i] = G->Labels[i];
  }
  nCliques = G->nCliques;
  for (i = 0; i < n; i++) {
    CliquesDimens[i] = G->CliquesDimens[i];
    for (j = 0; j < n; j++) {
      Cliques[i][j] = G->Cliques[i][j];
    }
  }
  nTreeEdges = G->nTreeEdges;
  for (i = 0; i < n; i++) {
    TreeEdgeA[i] = G->TreeEdgeA[i];
    TreeEdgeB[i] = G->TreeEdgeB[i];
  }
  nSeparators = G->nSeparators;
  for (i = 0; i < n; i++) {
    SeparatorsDimens[i] = G->SeparatorsDimens[i];
    for (j = 0; j < n; j++) {
      Separators[i][j] = G->Separators[i][j];
    }
  }
  for (i = 0; i < n; i++) {
    localord[i] = G->localord[i];
  }
}

void Graph::GenerateCliques(myInt label) {
  myInt i, j, k, p, r;
  myInt n = nVertices;
  myInt *clique = new myInt[nVertices];
  memset(clique, 0, nVertices * sizeof(myInt));

  myInt countA, countB;
  myInt *listA = new myInt[n];
  myInt *listB2 = new myInt[n];

  // clean memory
  memset(localord, 0, nVertices * sizeof(myInt));

  myInt v, vk;
  myInt PrevCard = 0;
  myInt NewCard;
  myInt s = nCliques - 1; // cout << "s = " << s << endl;

  countA = 0;
  for (i = 0; i < n; i++) {
    if (Labels[i] == label) {
      listA[countA] = i;
      countA++;
    }
  };
  countB = 0;

  for (i = n; i >= 0; i--) {
    NewCard = -1;

    // choose a vertex v...
    for (j = 0; j < countA; j++) {
      myInt maxj = 0;
      for (r = 0; r < countB; r++) {
        if (Edge[listA[j]][listB2[r]]) {
          maxj++;
        }
      }
      if (maxj > NewCard) {
        v = listA[j];
        NewCard = maxj;
      }
    }

    // printf("i=%d, NewCard=%d, PrevCard=%d countA=%d,
    // countB=%d\n",i,NewCard,PrevCard,countA,countB);

    if (NewCard == -1) {
      break;
    }

    localord[v] = i;
    if (NewCard <= PrevCard) { // begin new clique
      s++;

      for (r = 0; r < countB; r++) {
        if (Edge[v][listB2[r]]) {
          Cliques[s][CliquesDimens[s]] = listB2[r];
          CliquesDimens[s]++;
        }
      }

      if (NewCard != 0) { // get edge to parent
        vk = Cliques[s][0];
        k = localord[vk]; // cout << "(" << clique[Cliques[s][0]] << " ";
        for (r = 1; r < CliquesDimens[s]; r++) {
          if (localord[Cliques[s][r]] < k) {
            vk = Cliques[s][r];
            k = localord[vk];
          }; // cout << clique[Cliques[s][r]] << " ";
        }
        // cout << "| ";
        // for(r=0; r<CliquesDimens[s]; r++) { cout << Cliques[s][r] << " " <<
        // localord[Cliques[s][r]] << " : "; }; cout << endl;

        p = clique[vk];
        TreeEdgeA[nTreeEdges] = s;
        TreeEdgeB[nTreeEdges] = p;
        nTreeEdges++; // cout << s << "-" << p << ") ";
      }
    }
    clique[v] = s;
    Cliques[s][CliquesDimens[s]] = v;
    CliquesDimens[s]++;

    for (j = 0; j < countA; j++) {
      if (listA[j] == v) {
        break;
      }
    };
    listA[j] = listA[countA - 1];
    countA--;
    listB2[countB] = v;
    countB++;
    PrevCard = NewCard;
  }

  nCliques = s + 1;

  delete[] clique;
  delete[] listA;
  delete[] listB2;
  return;
}

myInt Graph::CheckCliques(myInt start, myInt end) {
  myInt i, j, k;

  for (i = start; i < end; i++) {
    for (j = 0; j < CliquesDimens[i] - 1; j++) {
      for (k = j + 1; k < CliquesDimens[i]; k++) {
        if (Edge[Cliques[i][j]][Cliques[i][k]] == 0) {
          return (-i - 1);
        }
      }
    }
  }

  return 1;
}

void Graph::GenerateSeparators() {
  myInt i, j, k;
  myInt FirstClique, SecondClique;
  myInt v;

  for (i = 0; i < nTreeEdges; i++) {
    FirstClique = TreeEdgeA[i];
    SecondClique = TreeEdgeB[i];

    for (j = 0; j < CliquesDimens[FirstClique]; j++) {
      v = Cliques[FirstClique][j];
      for (k = 0; k < CliquesDimens[SecondClique]; k++) {
        if (v == Cliques[SecondClique][k]) {
          Separators[i][SeparatorsDimens[i]] = v;
          SeparatorsDimens[i]++;
          break;
        }
      }
    }
  }

  nSeparators = nTreeEdges;
  return;
}

void Graph::AttachLabel(myInt v, myInt label) {
  myInt i;

  // only if v has not been labeled yet
  if (Labels[v] == 0) {
    Labels[v] = label;
    for (i = 0; i < nVertices; i++) {
      if (Edge[v][i] == 1) {
        AttachLabel(i, label);
      }
    }
  }
  return;
}

void Graph::GenerateLabels() {
  myInt i;
  myInt NotFinished = 1;
  myInt label = 0;
  myInt v;

  nLabels = 0;
  memset(Labels, 0, nVertices * sizeof(myInt));

  while (NotFinished) {
    v = -1;
    for (i = 0; i < nVertices; i++) {
      if (Labels[i] == 0) {
        v = i;
        break;
      }
    }

    if (v == -1) {
      NotFinished = 0;
    } else {
      label++;
      AttachLabel(v, label);
    }
  }
  nLabels = label;
  return;
}

myInt Graph::GenerateAllCliques() {
  myInt i;
  myInt n = nVertices;
  myInt label;
  myInt start;
  GenerateLabels();

  // clean memory for cliques
  nCliques = 0;
  for (i = 0; i < n; i++) {
    memset(Cliques[i], 0, n * sizeof(myInt));
  };
  memset(CliquesDimens, 0, n * sizeof(myInt));
  nTreeEdges = 0;
  memset(TreeEdgeA, 0, n * sizeof(myInt));
  memset(TreeEdgeB, 0, n * sizeof(myInt));

  for (label = 1; label <= nLabels; label++) {
    start = nCliques;
    GenerateCliques(label);
    if (CheckCliques(start, nCliques) < 0) {
      return 0;
    } // this is not a decomposable model
  }

  nSeparators = 0;
  for (i = 0; i < n; i++) {
    memset(Separators[i], 0, n * sizeof(myInt));
  };
  memset(SeparatorsDimens, 0, n * sizeof(myInt));
  GenerateSeparators();
  return 1;
}

// Just does not generate separators
myInt Graph::IfDecomposable() {
  myInt i;
  myInt n = nVertices;
  myInt label;
  myInt start;

  GenerateLabels(); // cout << "nLabels = " << nLabels << endl;

  // clean memory for cliques
  nCliques = 0;
  for (i = 0; i < n; i++) {
    memset(Cliques[i], 0, n * sizeof(myInt));
  };
  memset(CliquesDimens, 0, n * sizeof(myInt));
  nTreeEdges = 0;
  memset(TreeEdgeA, 0, n * sizeof(myInt));
  memset(TreeEdgeB, 0, n * sizeof(myInt));

  for (label = 1; label <= nLabels; label++) {
    start = nCliques; // cout << "label = " << label << ", start = " << start <<
                      // " " << endl;
    GenerateCliques(label); // cout << "nCliques = " << nCliques << endl;
    if (CheckCliques(start, nCliques) < 0) {
      return 0;
    } // this is not a decomposable model
  }

  nSeparators = 0;
  for (i = 0; i < n; i++) {
    memset(Separators[i], 0, n * sizeof(myInt));
  };
  memset(SeparatorsDimens, 0, n * sizeof(myInt));
  // GenerateSeparators();
  return 1;
}

myInt Graph::SearchVertex() {
  myInt x, u, v;
  myInt okay;
  myInt *sxAdj = new myInt[nVertices];
  memset(sxAdj, 0, nVertices * sizeof(myInt));

  for (x = 0; x < nVertices; x++) {
    memmove(sxAdj, Edge[x], nVertices * sizeof(myInt));
    sxAdj[x] = 1;
    okay = 1;
    for (u = 0; u < nVertices; u++) {
      if ((u != x) && (Edge[x][u] == 1)) {
        sxAdj[u] = 0; // we take u out
        for (v = u + 1; v < nVertices; v++) {
          if ((v != x) && (Edge[x][v] == 1) && (Edge[u][v] == 0)) {
            sxAdj[v] = 0; // we take v out
            SectionGraph sgraph(this, sxAdj);
            okay = sgraph.IsChain(u, v);
            sxAdj[v] = 1; // now put v back in the adjacency list of x
          }
          if (!okay)
            break;
        }
        sxAdj[u] = 1; // we put u back
      }
      if (!okay)
        break;
    }
    if (okay)
      break;
  }
  delete[] sxAdj;
  if (x == nVertices)
    x = -1;
  return x;
}

void Graph::FlipEdge(myInt which) {
  myInt i, j, k = 0;
  myInt p = nVertices;

  for (i = 0; i < p - 1; i++) {
    for (j = i + 1; j < p; j++) {
      if (k == which) {
        Edge[i][j] = 1 - Edge[i][j];
        Edge[j][i] = 1 - Edge[j][i];
        return;
      }
      k++;
    }
  }
}

myInt Graph::IsDecomposable() { return GenerateAllCliques(); }
// class Graph::Ends

// class SectionGraph::Begins
SectionGraph::SectionGraph(LPGraph InitialGraph, myInt *velim)
    : Graph(InitialGraph) {
  myInt i, j;

  Eliminated = new myInt[nVertices];
  memset(Eliminated, 0, nVertices * sizeof(myInt));
  nEliminated = 0;
  for (i = 0; i < nVertices; i++) {
    if (velim[i]) {
      Eliminated[i] = 1;
      nEliminated++;
    }
  }
  // delete all the edges corresponding to the vertices we eliminated
  for (i = 0; i < nVertices; i++) {
    if (Eliminated[i]) {
      for (j = 0; j < nVertices; j++) {
        if (1 == Edge[i][j]) {
          Edge[i][j] = Edge[j][i] = 0;
        }
      }
    }
  }
  return;
}

SectionGraph::~SectionGraph() {
  delete[] Eliminated;
  nEliminated = 0;
  return;
}

myInt SectionGraph::IsChain(myInt u, myInt v) {
  if (nLabels == 0) {
    GenerateLabels();
  }
  if (Eliminated[u] || Eliminated[v]) {
    printf("One of the vertices %d,%d has been eliminated...\n", u, v);
    exit(1);
  }
  if (Labels[u] == Labels[v])
    return 1;
  return 0;
}
// class SectionGraph::Ends

// class EliminationGraph::Begins
EliminationGraph::EliminationGraph(LPGraph InitialGraph, myInt vertex)
    : Graph(InitialGraph) {
  Eliminated = new myInt[nVertices]; // CheckPomyInter(Eliminated);
  memset(Eliminated, 0, nVertices * sizeof(myInt));
  nEliminated = 0;
  EliminateVertex(vertex);
  return;
}

EliminationGraph::~EliminationGraph() {
  delete[] Eliminated;
  nEliminated = 0;
  return;
}

void EliminationGraph::EliminateVertex(myInt x) {
  myInt i, j;

  // adding edges in Def(Adj(x)) so that Adj(x) becomes a clique
  for (i = 0; i < nVertices; i++) {
    if ((i != x) && (!Eliminated[i]) && (Edge[x][i] == 1)) {
      for (j = i + 1; j < nVertices; j++) {
        if ((j != x) && (!Eliminated[j]) && (Edge[x][j] == 1) &&
            (Edge[i][j] == 0)) {
          Edge[i][j] = Edge[j][i] = 1;
        }
      }
    }
  }

  // eliminate all edges incident to x
  for (i = 0; i < nVertices; i++) {
    if ((i != x) && (!Eliminated[i]) && (Edge[x][i] == 1)) {
      Edge[x][i] = Edge[i][x] = 0;
    }
  }

  // eliminate vertex x
  Eliminated[x] = 1;
  nEliminated++;
  return;
}

myInt EliminationGraph::SearchVertex() {
  myInt x, u, v;
  myInt okay;
  myInt *sxAdj = new myInt[nVertices];
  memset(sxAdj, 0, nVertices * sizeof(myInt));

  for (x = 0; x < nVertices; x++) {
    if (Eliminated[x])
      continue;
    memmove(sxAdj, Edge[x], nVertices * sizeof(myInt));
    sxAdj[x] = 1;
    okay = 1;
    for (u = 0; u < nVertices; u++) {
      if (Eliminated[u])
        continue;
      if ((u != x) && (Edge[x][u] == 1)) {
        sxAdj[u] = 0; // we take u out
        for (v = u + 1; v < nVertices; v++) {
          if (Eliminated[v])
            continue;
          if ((v != x) && (Edge[x][v] == 1) && (Edge[u][v] == 0)) {
            sxAdj[v] = 0; // we take v out
            SectionGraph sgraph(this, sxAdj);
            okay = sgraph.IsChain(u, v);
            sxAdj[v] = 1; // now put v back in the adjacency list of x
          }
          if (!okay)
            break;
        }
        sxAdj[u] = 1; // we put u back
      }
      if (!okay)
        break;
    }
    if (okay)
      break;
  }
  delete[] sxAdj;
  if (x == nVertices)
    x = -1;
  return x;
}
// class EliminationGraph::Ends

void TurnFillInGraph(LPGraph graph) {
  myInt u, v;
  myInt i;

  LPGraph gfill = graph;
  // if the graph is decomposable, there is no need to do anything
  if (gfill->IsDecomposable())
    return;

  myInt v1 = gfill->SearchVertex();
  // add edges to Def(Adj(x)) so that Adj(x) becomes a clique
  for (u = 0; u < gfill->nVertices; u++) {
    if (gfill->Edge[v1][u] == 1) {
      for (v = u + 1; v < gfill->nVertices; v++) {
        if ((gfill->Edge[v1][v] == 1) && (gfill->Edge[u][v] == 0)) {
          gfill->Edge[v][u] = gfill->Edge[u][v] = 1;
        }
      }
    }
  }
  LPEliminationGraph egraph = new EliminationGraph(graph, v1);
  for (i = 1; i < graph->nVertices - 1; i++) {
    v1 = egraph->SearchVertex();
    for (u = 0; u < egraph->nVertices; u++) {
      if (egraph->Eliminated[u])
        continue;
      if (egraph->Edge[v1][u] == 1) {
        for (v = u + 1; v < egraph->nVertices; v++) {
          if (egraph->Eliminated[v])
            continue;
          if ((egraph->Edge[v1][v] == 1) && (egraph->Edge[u][v] == 0)) {
            gfill->Edge[v][u] = gfill->Edge[u][v] = 1;
            // these are the edges that are added to the initial graph
          }
        }
      }
    }
    egraph->EliminateVertex(v1);
  }
  delete egraph;
  return;
}

// -----------------------------------------------------------------------------------------------
// Based on Scott & Carvalho 2008

bool Graph::CanAddEdge(myInt a, myInt b) {
  myInt i, j, k;
  bool canadd = 0;
  int n = (int)nVertices;
  myInt nS = 0, pR, pT;
  myInt *R = new myInt[nTreeEdges];
  myInt *T = new myInt[nTreeEdges];
  myInt *S = new myInt[n];
  myInt common_parent = 0;
  myInt contain_a, contain_b, contain_S;

  if (Labels[a] != Labels[b]) {
    canadd = 1;
  } // else ..
  else {

    nS = 0;
    for (j = 0; j < n; j++) {
      if (Edge[a][j] && Edge[b][j]) {
        S[nS] = j;
        nS++;
      }
    }
    if (nS == 0) {
      canadd = 0;
    }      // else ....
    else { // HERE;

      // find higest-indexed cliques containing (a & S) and (b & S)
      myInt aSi = -1, bSi = -1;
      for (i = 0; i < nCliques; i++) {
        contain_a = 0;
        contain_b = 0;
        contain_S = 0;
        for (j = 0; j < CliquesDimens[i]; j++) {
          if (Cliques[i][j] == a) {
            contain_a = 1;
          };
          if (Cliques[i][j] == b) {
            contain_b = 1;
          }
          for (k = 0; k < nS; k++) {
            if (Cliques[i][j] == S[k]) {
              contain_S++;
            }
          }
        }
        if (contain_a && (contain_S == nS)) {
          aSi = i;
        }
        if (contain_b && (contain_S == nS)) {
          bSi = i;
        }
      }

      // find the path from aSi to root
      R[0] = -1;
      pR = -1;
      for (i = 0; i < nTreeEdges; i++) {
        if (TreeEdgeA[i] == aSi) {
          R[0] = i;
          pR = 0;
          break;
        }
      }
      for (i = R[0]; i >= 0; i--) {
        if (TreeEdgeA[i] == TreeEdgeB[R[pR]]) {
          pR++;
          R[pR] = i;
        }
      }

      // find the path from bSi to root
      T[0] = -1;
      pT = -1;
      for (i = 0; i < nTreeEdges; i++) {
        if (TreeEdgeA[i] == bSi) {
          T[0] = i;
          pT = 0;
          break;
        }
      }
      for (i = T[0]; i >= 0; i--) {
        if (TreeEdgeA[i] == TreeEdgeB[T[pT]]) {
          pT++;
          T[pT] = i;
        }
      }

      // find the branching point
      k = (pR < pT) ? pR : pT; // min(pR,pT);
      for (i = 0; i <= k; i++) {
        if (TreeEdgeB[R[pR - i]] == TreeEdgeB[T[pT - i]]) {
          common_parent = i;
        } else {
          break;
        }
      }
      if (k != -1) {
        if (TreeEdgeA[R[pR - common_parent]] ==
            TreeEdgeA[T[pT - common_parent]]) {
          common_parent++;
        }
      }

      // check if S is in the path from R[0] to common_parent
      for (i = 0; i <= (pR - common_parent); i++) {
        if (SeparatorsDimens[R[i]] == nS) {
          contain_S = 0;
          for (j = 0; j < SeparatorsDimens[R[i]]; j++) {
            for (k = 0; k < nS; k++) {
              if (Separators[R[i]][j] == S[k]) {
                contain_S++;
              }
            }
          }
          if (contain_S == nS) {
            canadd = 1;
          }
        }
        if (canadd) {
          break;
        }
      }

      // else: check if S is in the path from T[0] to common_parent
      if (!canadd) {
        for (i = 0; i <= (pT - common_parent); i++) {
          if (SeparatorsDimens[T[i]] == nS) {
            contain_S = 0;
            for (j = 0; j < SeparatorsDimens[T[i]]; j++) {
              for (k = 0; k < nS; k++) {
                if (Separators[T[i]][j] == S[k]) {
                  contain_S++;
                }
              }
            }
            if (contain_S == nS) {
              canadd = 1;
            }
          }
          if (canadd) {
            break;
          }
        }
      }
    }
  }

  delete[] R;
  delete[] T;
  delete[] S;

  return (canadd);
}

Real Graph::ScoreAddEdge(myInt a, myInt b, Real *D_prior, Real *D_post,
                         myInt delta, myInt n_sub, Real score, int nEdges) {
  myInt j;
  int n = (int)nVertices;
  myInt nS = 0;
  myInt *S = new myInt[n];

  nS = 0;
  for (j = 0; j < n; j++) {
    if (Edge[a][j] && Edge[b][j]) {
      S[nS] = j;
      nS++;
    }
  }

  {
    myInt *C = new myInt[n];
    myInt nC;
    Real *sub_D = new Real[n * (n + 1) / 2];
    Real cScore;

    nC = nS + 2;
    for (j = 0; j < nS; j++) {
      C[j] = S[j];
    };
    C[nS] = a;
    C[nS + 1] = b;
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(n, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score += cScore;

    nC = nS + 1;
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(n, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score -= cScore;

    nC = nS + 1;
    C[nS] = b;
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(n, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score -= cScore;

    nC = nS;
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(n, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score += cScore; // cout << nS << "->";

    delete[] S;
    delete[] C;
    delete[] sub_D;
    return score;
  }
}

myInt Graph::CanDeleteEdge(myInt a, myInt b) {
  myInt i, j;
  myBool contain_a, contain_b;
  myInt count = 0, which_ab;

  for (i = 0; i < nCliques; i++) {
    contain_a = 0;
    contain_b = 0;
    for (j = 0; j < CliquesDimens[i]; j++) {
      if (Cliques[i][j] == a) {
        contain_a = 1;
      };
      if (Cliques[i][j] == b) {
        contain_b = 1;
      }
    }
    if (contain_a && contain_b) {
      which_ab = i;
      count++;
    }
  }

  if (count == 1) {
    return (which_ab);
  } else {
    return (-1);
  }
}

Real Graph::ScoreDeleteEdge(myInt a, myInt b, myInt which_ab, Real *D_prior,
                            Real *D_post, myInt delta, myInt n_sub, Real score,
                            int nEdges) {
  myInt j;

  {
    myInt p = nVertices;
    myInt *C = new myInt[p];
    myInt nC;
    Real *sub_D = new Real[p * (p + 1) / 2];
    Real cScore;

    nC = 0;
    for (j = 0; j < CliquesDimens[which_ab]; j++) {
      if ((Cliques[which_ab][j] != a) && (Cliques[which_ab][j] != b)) {
        C[nC] = Cliques[which_ab][j];
        nC++;
      }
    };
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(p, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score -= cScore;

    nC = CliquesDimens[which_ab] - 1;
    C[nC - 1] = a;
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(p, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score += cScore;

    nC = CliquesDimens[which_ab] - 1;
    C[nC - 1] = b;
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(p, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score += cScore;

    nC = CliquesDimens[which_ab];
    C[nC - 2] = a;
    C[nC - 1] = b;
    cScore = 0;
    cScore -= gwish_nc_complete(delta, nC, sub_D, 0);
    make_sub_mat_dbl(p, nC, C, D_post, sub_D);
    cScore += gwish_nc_complete(delta + n_sub, nC, sub_D, 1);
    score -= cScore;

    delete[] C;
    delete[] sub_D;
    return score;
  }
}


////////////////////////////////////////////////////////////////////////////////
// FILE 5/9: graph.h
// RELATIVE PATH: sss-cuda/graph.h
////////////////////////////////////////////////////////////////////////////////

#define GRAPH_H

typedef class Graph *LPGraph;

class Graph {
public:
  // data members
  myInt nVertices;
  myInt *d_nVertices; // number of vertices in the graph
  myInt **Edge;
  int *d_EdgeField; // matrix containing the edges of the graph

  myInt *Labels;
  myInt *d_Labels; // identifies the connected components of the graph
  myInt nLabels;
  myInt *d_nLabels;     // number of labels or connected components
  myInt **Cliques;      // storage for cliques
  myInt *CliquesDimens; // number of vertices in each clique
  myInt nCliques;
  myInt *d_nCliques; // number of cliques

public:
  myInt *TreeEdgeA; // edges of the clique tree
  myInt *TreeEdgeB;
  myInt nTreeEdges; // number of edges in the generated clique tree
public:
  myInt **Separators; // storage for separators
  myInt *SeparatorsDimens;
  myInt nSeparators;
  // private:
  myInt *localord;

  // methods
public:
  Graph();                     // constructor
  Graph(LPGraph InitialGraph); // constructor
  ~Graph();                    // destructor
public:
  myInt SearchVertex();       // identifies the next vertex to be eliminated
  void FlipEdge(myInt which); // flips an edge on a graph which is a myInteger
                              // between 0 and the total number of edges

public:
  // the MSS (Minimal Sufficient Statistics) are the maximal cliques for our
  // graph
  void InitGraph(myInt n);
  void CopyGraph(LPGraph G);
  void GenerateCliques(myInt label);
  myInt CheckCliques(myInt start,
                     myInt end); // checks whether each generated component is
                                 // complete in the given graph
  myInt IsClique(
      myInt *vect,
      myInt nvect); // checks if the vertices in vect form a clique in our graph

  void GenerateSeparators();
  void AttachLabel(myInt v, myInt label);
  void GenerateLabels();
  myInt GenerateAllCliques();
  myInt IsDecomposable();
  myInt IfDecomposable();

  myInt CanDeleteEdge(myInt a, myInt b);
  bool CanAddEdge(myInt a, myInt b);

  Real ScoreDeleteEdge(myInt a, myInt b, myInt which_ab, Real *D_prior,
                       Real *D_post, myInt delta, myInt n_sub, Real score,
                       int nEdges);
  Real ScoreAddEdge(myInt a, myInt b, Real *D_prior, Real *D_post, myInt delta,
                    myInt n_sub, Real score, int nEdges);
};

//////////////////////////////////////////////////////////////////////

typedef class SectionGraph *LPSectionGraph;

class SectionGraph : public Graph {
public:
  myInt *
      Eliminated; // shows which vertices were eliminated from the initial graph
  myInt nEliminated; // number of vertices we eliminated

  // methods
public:
  SectionGraph(LPGraph InitialGraph, myInt *velim); // constructor
  ~SectionGraph();                                  // destructor

public:
  myInt IsChain(myInt u, myInt v); // see if there is a chain between u and v
                                   // or, equivalently, checks if u and v are in
                                   // the same connected component
};

////////////////////////////////////////////////////////////////////////

typedef class EliminationGraph *LPEliminationGraph;

class EliminationGraph : public Graph {
public:
  myInt *
      Eliminated; // shows which vertices were eliminated from the initial graph
  myInt nEliminated; // number of vertices we eliminated

  // methods
public:
  EliminationGraph(LPGraph InitialGraph, myInt vertex); // constructor
  ~EliminationGraph();                                  // destructor
public:
  myInt SearchVertex(); // identify a vertex to be eliminated
public:
  void EliminateVertex(myInt x); // eliminates an extra vertex
};

//////////////////////////////////////////////////////////////////////////

// constructs the minimum fill-in graph for a nondecomposable graph
void TurnFillInGraph(LPGraph graph);


////////////////////////////////////////////////////////////////////////////////
// FILE 6/9: gwish.cpp
// RELATIVE PATH: sss-cuda/gwish.cpp
////////////////////////////////////////////////////////////////////////////////

// gwish.cpp:  This is a collection of device functions that manipulate graph
// objects according to the G-Wishart distribution. Note: this depends on the
// graph.cpp library Chiranjit Mukherjee : chiranjit@soe.ucsc.edu -- based on
// Alex Lenkoski : lenkoski@stat.washington.edu

#define GWISH_CPP
#ifndef GRAPH_H
#include "graph.h"
#endif

void log_det(int p, Real *A, Real *result) {
  int i, j, k;
  Real temp;
  *result = 0;
  Real br;

  for (i = 0; i < p; i++) {
    for (j = i; j < p; j++) {
      temp = A[j * (j + 1) / 2 + i];
      for (k = i; k > 0; k--) {
        temp = temp - A[j * (j + 1) / 2 + k - 1] * A[i * (i + 1) / 2 + k - 1];
      };
      if (i == j) {
        if (temp <= 0.0) {
          *result = NEG_INF;
          return;
        } else {
          br = sqrt(temp);
        }
      }
      A[j * (j + 1) / 2 + i] = temp / br;
    }
  }

#ifdef ISFLOAT
  for (i = 0; i < p; i++) {
    *result += logf(A[i * (i + 1) / 2 + i]);
  };
  *result = 2 * (*result);
#else
  for (i = 0; i < p; i++) {
    *result += log(A[i * (i + 1) / 2 + i]);
  };
  *result = 2 * (*result);
#endif
}

// Computes the normalizing constant of a G-Wishart distribution for a full
// p-dimensional graph with parameters delta and D : br p (reusable)
Real gwish_nc_complete(myInt delta, int p, Real *D, bool flag) {
  Real d, c, a, g;
  Real dblDelta; // Recasting the inputs makes life easier below
  Real dblP;
  myInt i;
  c = 0.0;
  a = 0.0;
  g = 0.0;
  d = 0.0;
  dblDelta = delta;
  dblP = p;

  if (flag) {
    log_det(p, D, &d);
  }
  a = (dblDelta + dblP - 1) / 2.0;
  d = a * d;
  c = dblP * a * log_2;
  g = dblP * (dblP - 1) * log_pi_over_4;

  int signp;
#ifdef ISFLOAT
  for (i = 0; i < p; i++)
    g += lgammaf_r(a - (Real)i / 2.0, &signp);
#else
  for (i = 0; i < p; i++)
    g += lgamma_r(a - (Real)i / 2.0, &signp);
#endif

  return (-d + c + g);
}

// Utility function for making submatrices
void make_sub_mat_dbl(int p, int p_sub, myInt *sub, Real *A, Real *B) {
  int i, j;
  for (i = 0; i < p_sub; i++) {
    for (j = 0; j <= i; j++) {
      B[i * (i + 1) / 2 + j] =
          ((sub[i] >= sub[j]) ? A[sub[i] * (sub[i] + 1) / 2 + sub[j]]
                              : A[sub[j] * (sub[j] + 1) / 2 + sub[i]]);
    }
  }
}

// Utility function for making a mean vector and a covariance matrix over a
// subset of the dataset indicated by the vector sub.
void make_sub_means_and_cov(Real *X, myInt *sub, myInt sub_match, int p,
                            myInt n, myInt n_sub, Real *means, Real *D) {
  int i, j, k, ii;
  for (i = 0; i < p; i++) {
    means[i] = 0.0;
  };
  for (i = 0; i < p * (p + 1) / 2; i++) {
    D[i] = 0.0;
  }

  if (n_sub == 0) {
    return;
  }
  for (i = 0; i < p; i++) {
    for (k = 0; k < n; k++) {
      if (sub[k] == sub_match) {
        means[i] += (X[k * p + i] / (Real)n_sub);
      }
    }
  }
  if (n_sub < 2) {
    return;
  }

  for (i = 0; i < p; i++) {
    ii = i * (i + 1) / 2;
    for (j = 0; j <= i; j++) {
      for (k = 0; k < n; k++) {
        if (sub[k] == sub_match) {
          D[ii + j] += (X[k * p + i] - means[i]) * (X[k * p + j] - means[j]);
        }
      }
    }
  }

  return;
}

Real j_g_decomposable(LPGraph graph, Real *D_prior, Real *D_post, myInt delta,
                      myInt n, bool flag) {
  Real mypost = 0;
  int p = graph->nVertices;
  myInt i;
  myInt sub_p;
  Real *sub_D = new Real[2 * p * p];

  //----- First loop through all the prime components (cliques since we're
  //decomposable) ---
  for (i = 0; i < graph->nCliques; i++) {
    sub_p = graph->CliquesDimens[i];
    if (flag) {
      make_sub_mat_dbl(p, sub_p, graph->Cliques[i], D_prior, sub_D);
    };
    mypost -= gwish_nc_complete(delta, sub_p, sub_D, flag);
    make_sub_mat_dbl(p, sub_p, graph->Cliques[i], D_post, sub_D);
    mypost += gwish_nc_complete(delta + n, sub_p, sub_D, 1);
  }

  //------- Now subtract off the separators -----------------------------------
  for (i = 0; i < graph->nSeparators; i++) {
    sub_p = graph->SeparatorsDimens[i];
    if (flag) {
      make_sub_mat_dbl(p, sub_p, graph->Separators[i], D_prior, sub_D);
    };
    mypost += gwish_nc_complete(delta, sub_p, sub_D, flag);
    make_sub_mat_dbl(p, sub_p, graph->Separators[i], D_post, sub_D);
    mypost -= gwish_nc_complete(delta + n, sub_p, sub_D, 1);
  }

  delete[] sub_D;
  return (mypost);
}


////////////////////////////////////////////////////////////////////////////////
// FILE 7/9: kernels.cu
// RELATIVE PATH: sss-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#define KERNELS

__global__ void CanDeleteEdge(myInt *d_in_delete, myInt *isDecomposable) {
  myInt tid = threadIdx.x;
  int bid = blockIdx.x;
  myInt bdim = blockDim.x;

  int n = *d_in_delete;
  myInt nCliques = *(d_in_delete + 1);
  myInt *CliquesDimens = d_in_delete + 2;
  myInt *Cliques = CliquesDimens + nCliques;
  // myInt  nTasks = *(Cliques+nCliques*n);
  myInt *d_a = Cliques + nCliques * n + 1;
  myInt *d_b = d_a + *(Cliques + nCliques * n); // nTasks;

  myInt i, j, k;
  int ii; // myInt n = *d_n;
  myInt a = d_a[bid];
  myInt b = d_b[bid];
  __shared__ myInt count;
  if (tid == 0) {
    count = 0;
  }
  __shared__ myInt contain_a, contain_b, which_ab;

  for (i = 0; i < nCliques; i++) {
    ii = i * n;
    if (tid == 0) {
      contain_a = 0;
      contain_b = 0;
    }
    for (j = tid; j < CliquesDimens[i]; j += bdim) {
      k = Cliques[ii + j];
      if (k == a) {
        contain_a = 1;
      };
      if (k == b) {
        contain_b = 1;
      }
    }
    if (tid == 0) {
      if (contain_a && contain_b) {
        count++;
        which_ab = i;
      }
    }
    if (count > 1) {
      break;
    }
  }

  if (tid == 0) {
    if (count == 1) {
      isDecomposable[bid] = which_ab;
    } else {
      isDecomposable[bid] = -1;
    }
  }
}

// shared myInt demand: p+2*nTreeEdges+BLOCK_SIZE
__global__ void CanAddEdge(myInt *d_in_delete, myInt *d_in_add,
                           myInt *isDecomposable) {
  myInt tid = threadIdx.x;
  int bid = blockIdx.x;
  myInt bdim = blockDim.x;
  extern __shared__ myInt shmem[];
  myInt *bi = shmem;
  int i, j, k, c, t;

  int n = (int)*d_in_delete;
  myInt nCliques = *(d_in_delete + 1);
  myInt *CliquesDimens = d_in_delete + 2;
  myInt *Cliques = CliquesDimens + nCliques;

  myInt *d_Labels = d_in_add;
  myInt nSeparators = *(d_in_add + n);
  myInt *SeparatorsDimens = d_in_add + n + 1;
  myInt *Separators = SeparatorsDimens + nSeparators;
  myInt nTreeEdges = *(Separators + n * nSeparators);
  myInt *TreeEdgeA = Separators + n * nSeparators + 1;
  myInt *TreeEdgeB = TreeEdgeA + nTreeEdges;
  myInt *d_Edge = TreeEdgeB + nTreeEdges;
  // myInt  nTasks = *(d_Edge + n*n);
  myInt *d_a = d_Edge + (n * n) + 1;
  myInt *d_b = d_a + *(d_Edge + (n * n)); // nTasks;

  __shared__ myInt nS, pR, pT, contain_a, contain_b, aSi, bSi, common_parent, a,
      b;
  __shared__ myBool flag;
  myInt *R;
  myInt *T;
  myInt *S;
  myInt *contain_S;
  R = bi;
  bi += nTreeEdges;
  T = bi;
  bi += nTreeEdges;
  S = bi;
  bi += n;
  contain_S = bi; // bi += BLOCK_SIZE;

  if (tid == 0) {
    flag = 0;
    aSi = -1;
    bSi = -1;
    common_parent = 0;
    a = d_a[bid];
    b = d_b[bid];
    isDecomposable[bid] = 0;

    if (d_Labels[a] != d_Labels[b]) {
      flag = 1;
      isDecomposable[bid] = 1;
    }
  };
  SYNC;

  if (flag) {
    return;
  } // else ..

  if (tid == 0) {
    nS = 0;
    for (j = 0; j < n; j++) {
      if (d_Edge[a * n + j] && d_Edge[b * n + j]) {
        S[nS] = j;
        nS++;
      }
    };
    if (nS == 0) {
      flag = 1;
    }
  };
  SYNC;

  if (flag) {
    return;
  } // else ..

  // find higest-indexed cliques containing (a & S) and (b & S)
  for (i = 0; i < nCliques; i++) {
    if (tid == 0) {
      contain_a = 0;
      contain_b = 0;
    };
    contain_S[tid] = 0;
    t = i * n;
    for (j = tid; j < CliquesDimens[i]; j += bdim) {
      c = Cliques[t + j];
      if (c == a) {
        contain_a = 1;
      };
      if (c == b) {
        contain_b = 1;
      }
      for (k = 0; k < nS; k++) {
        if (c == S[k]) {
          contain_S[tid]++;
        }
      }
    }
    if (tid == 0) {
      k = 0;
      for (j = 0; j < BLOCK_SIZE; j++) {
        k += contain_S[j];
      }
      if (contain_a && (k == nS)) {
        aSi = i;
      };
      if (contain_b && (k == nS)) {
        bSi = i;
      }
    }
  }

  if (tid == 0) { // find the path from aSi to root
    R[0] = -1;
    pR = -1;
    for (i = 0; i < nTreeEdges; i++) {
      if (TreeEdgeA[i] == aSi) {
        R[0] = i;
        pR = 0;
        break;
      }
    }
    for (i = R[0]; i >= 0; i--) {
      if (TreeEdgeA[i] == TreeEdgeB[R[pR]]) {
        pR++;
        R[pR] = i;
      }
    }
  } else if (tid == 1) {
    // find the path from bSi to root
    T[0] = -1;
    pT = -1;
    for (i = 0; i < nTreeEdges; i++) {
      if (TreeEdgeA[i] == bSi) {
        T[0] = i;
        pT = 0;
        break;
      }
    }
    for (i = T[0]; i >= 0; i--) {
      if (TreeEdgeA[i] == TreeEdgeB[T[pT]]) {
        pT++;
        T[pT] = i;
      }
    }
  }

  if (tid == 0) {
    // find the branching point
    t = ((pR <= pT) ? pR : pT);
    for (i = 0; i <= t; i++) {
      if (TreeEdgeB[R[pR - i]] == TreeEdgeB[T[pT - i]]) {
        common_parent = i;
      } else {
        break;
      }
    }
    if (t != -1) {
      if (TreeEdgeA[R[pR - common_parent]] ==
          TreeEdgeA[T[pT - common_parent]]) {
        common_parent++;
      }
    }
  }
  SYNC;

  // check if S is in the path from R[0] to common_parent
  for (i = tid; i <= ((pR - common_parent) + (pT - common_parent) + 1);
       i += bdim) {
    if (i <= (pR - common_parent)) {
      if (SeparatorsDimens[R[i]] == nS) {
        contain_S[tid] = 0;
        t = R[i] * n;
        for (j = 0; j < nS; j++) {
          for (k = 0; k < nS; k++) {
            if (Separators[t + j] == S[k]) {
              contain_S[tid]++;
            }
          }
        }
        if (contain_S[tid] == nS) {
          flag = 1;
          isDecomposable[bid] = 1;
        }
      }
    } else {
      c = i - (pR - common_parent) - 1;
      if (SeparatorsDimens[T[c]] == nS) {
        contain_S[tid] = 0;
        t = T[c] * n;
        for (j = 0; j < nS; j++) {
          for (k = 0; k < nS; k++) {
            if (Separators[t + j] == S[k]) {
              contain_S[tid]++;
            }
          }
        }
        if (contain_S[tid] == nS) {
          flag = 1;
          isDecomposable[bid] = 1;
        }
      }
    }
  }
  SYNC;

  return;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/9: main.cu
// RELATIVE PATH: sss-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

// Chiranjit Mukherjee  (chiranjit@soe.ucsc.edu)

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define SSS     // Runs the Stochastic Shotgun Search
#define USE_GPU // If uncommented, runs kernels on GPU
#define MAXL 10 // Maximum number of mixture components that can be accommodated

#ifdef SSS
// SSS- runtime parameters
// #define maxLocalWastedIterations (n+p)  // In paper, C
#define maxLocalWastedIterations 50

#define climbDownStepSize 10               // In paper, D

// #define maxLocalJumpCount 10            // In paper, R
#define maxLocalJumpCount 3

#define MAXNGLOBALJUMP 2                   // In paper, S / (C * R)
// SSS- parameters for lists of models saved

#define sizeOfFeatureSelectionList 20      // In paper, M

#define sizeOfBestList 100 // Number of highest-score models to keep track of
// SSS-
#define LOCALMOVE_SFACTOR 0.001
#define GLOBALJUMP_SFACTOR 0.01
#define G_TO_XI int(L * p * (p - 1) / (2 * n)) // In paper, g
#define XI_TO_SM 10                            // In paper, h
#define LOOKFORWARD 5                          // In paper, f
#define RGMS_T 2                               // In paper, t
// number of chains parameters
#define N_INIT                                                                 \
  1 // Number of points of initial models provided by the user in folder DATA/

#define TRY_EACH_INIT                                                          \
  1 // Number of times to restart from each given initial point

#define N_RANDOM_RESTART                                                       \
  1 // Number of times to restart from random random initial points

#define N_MODES_LIST_RESTART 1 // Number of times to start from

// #define maxNmodes
// ((TRY_EACH_INIT*N_INIT+N_RANDOM_RESTART+N_MODES_LIST_RESTART)+1)
#define maxNmodes 2
#endif

#define PI 3.1415926
#define log_2 0.693147180559945
#define log_pi_over_4 0.286182471462350
#define log_2_pi 1.837877066409345
#define NEG_INF -999999.0
#define myBool bool
#define myInt short // Using short interger
#define myIntFactor 2
#define intFactor 4
// #define Real double
#define Real float // Using floating-point
#define ISFLOAT 10
using namespace std;

#include <gsl/gsl_integration.h>
#include <gsl/gsl_sf.h>
#define GSL_INTEGRATION_GRIDSIZE 1000
gsl_integration_workspace *w;
gsl_function F;

#include <gsl/gsl_randist.h>
#define RANDOMSEED 314159265

// Define hyperparameters for the prior distribution of (mu, K | G)
#define N0 0.01
#define DELTA0 3
#define JEFFREYS_PRIOR
gsl_rng *rnd;

#ifdef USE_GPU
#include <cuda.h>
#define BLOCK_SIZE 32
#define SYNC __syncthreads()
typedef struct {
  cudaStream_t delete_stream;
  cudaStream_t add_stream;
  myInt *d_in_delete;
  myInt *d_in_add;
  myInt *d_which_delete;
  myInt *d_which_add;
  myInt *h_in_delete;
  myInt *h_in_add;
  myInt *which_delete;
  myInt *which_add;
  int n_add, n_delete;
} MGPUstuff;
#else
typedef struct {
} MGPUstuff;
#endif
MGPUstuff device;

// Include source files
#include "utilities.cpp"
#ifndef GRAPH_CPP
#include "graph.cpp"
#endif
#ifndef GWISH_CPP
#include "gwish.cpp"
#endif
#ifndef DPMIXGGM_CPP
#include "DPmixGGM.cpp"
#endif
#ifndef LISTS_CPP
#include "DPmixGGM_Lists.cpp"
#endif
#ifndef SSSMOVES_CPP
#include "DPmixGGM_SSSmoves.cpp"
#endif

//////////////////////////////////////////////////////////////// START OF MAIN
//////////////////////////////////////////////////////////////////

int main(int argc, char *argv[]) {
  // declarations and initialisations
  int i, j, l, q, r, t;
  int L = 2;
  long int k;
  Real score;
  char initID[] = {'1', '2', '3'};
  clock_t start, now;
  double cpu_time;

  // Initializing gsl random variate generators and integration tools
  const gsl_rng_type *T;
  gsl_rng_env_setup();
  T = gsl_rng_default;
  rnd = gsl_rng_alloc(T);
  gsl_rng_set(rnd, RANDOMSEED);
#ifdef SSS
  unsigned long int seedset[maxNmodes];
  for (i = 0; i < maxNmodes; i++) {
    seedset[i] = gsl_rng_get(rnd);
    printf("seed: %zu\n", seedset[i]);
  }
#endif

  w = gsl_integration_workspace_alloc(GSL_INTEGRATION_GRIDSIZE);

  // DATA INPUT
  char datafile[50] = "";
  strcpy(datafile, "DATA/");
  strcat(datafile, argv[1]);
  strcat(datafile, ".txt");
  ifstream data(datafile);
  int n, p;
  data >> n;
  data >> p;
  printf("n=%d p=%d\n", n, p);
  Real *X = new Real[n * p];
  for (i = 0; i < n; i++) {
    for (j = 0; j < p; j++) {
      data >> X[p * i + j];
    }
  }
  data.close();

  printf("Max number of modes = %d\n", maxNmodes);

  // more declarations and initialisations
  int ee = p * (p - 1) / 2;

////////////////////////////////////////////////////////////// START OF SSS
//////////////////////////////////////////////////////////////////
#ifdef SSS

  // OUTPUT FILES
  char outfile[100] = "";
  strcpy(outfile, "RES/");
#ifndef USE_GPU
  strcat(outfile, argv[1]);
  strcat(outfile, "_modes_CPU.txt");
  ofstream outmodes(outfile);
  outmodes << n << " " << p << endl;
#ifndef USE_GPU
  strcpy(outfile, "RES/");
  strcat(outfile, argv[1]);
  strcat(outfile, "_best_CPU.txt");
  ofstream outbest(outfile);
  outbest << n << " " << p << endl;
#endif
#else
  strcat(outfile, argv[1]);
  strcat(outfile, "_modes_GPU.txt");
  ofstream outmodes(outfile);
  outmodes << n << " " << p << endl;
#ifndef USE_GPU
  strcpy(outfile, "RES/");
  strcat(outfile, argv[1]);
  strcat(outfile, "_best_GPU.txt");
  ofstream outbest(outfile);
  outbest << n << " " << p << endl;
#endif
#endif

  // Initialisations
  State initstates[N_INIT + N_RANDOM_RESTART];
  int *initstateID = new int[maxNmodes];
  for (i = 0; i < N_INIT; i++) {
    strcpy(datafile, "DATA/");
    strcat(datafile, argv[1]);
    strcat(datafile, "_init");
    strncat(datafile, &initID[i], 1);
    strcat(datafile, ".txt");
    ifstream initfile(datafile);
    initstates[i] = new DPmixGGM(X, L, n, p, 0.1, initfile);
    initfile.close();
    initstateID[i] = i;
  }

  State state = new DPmixGGM(initstates[0]);
  State localBestState = new DPmixGGM(state);
  State globalBestState = new DPmixGGM(state);
  List featureList = new DPmixGGMlist(sizeOfFeatureSelectionList, n, p);
  List modesList = new DPmixGGMlist(maxNmodes, n, p);
#ifdef USE_GPU
  List bestList = (List)NULL;
#else
  List bestList = new DPmixGGMlist(sizeOfBestList, n, p);
#endif

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
#ifdef USE_GPU
  size_t size_temp;

  cudaStreamCreate(&(device.delete_stream));
  cudaStreamCreate(&(device.add_stream));

  size_temp = sizeof(myInt) * (3 + p + p * p + 2 * ee);
  cudaMalloc((void **)&(device.d_in_delete), size_temp);

  size_temp = sizeof(myInt) * (3 + 4 * p + 2 * p * p + 2 * ee);
  cudaMalloc((void **)&(device.d_in_add), size_temp);

  size_temp = sizeof(myInt) * ee;
  cudaMalloc((void **)&(device.d_which_delete), size_temp);
  cudaMalloc((void **)&(device.d_which_add), size_temp);

  device.h_in_delete = new myInt[3 + p + p * p + 2 * ee];
  device.h_in_add = new myInt[4 + 4 * p + 2 * p * p + 2 * ee];
  device.which_delete = new myInt[ee];
  device.which_add = new myInt[ee];
#endif

  // more declarations and initialisations
  bool globalMoveFlag = 0;
  myInt nmodes = 1;
  Real localBestScore = NEG_INF, globalBestScore = NEG_INF;
  gsl_rng_set(rnd, seedset[nmodes - 1]);
  int wastedIterations = 0;
  int localJumpCount = 0, globalJumpCount = 0;
  int num_cases = 0;
  long int num_allModels = 0;

  // initial xi scan
  num_cases += updateAllXis(1, state, bestList);
  L = state->L;
  score = state->plp;
  for (l = 0; l < L; l++) {
    score += state->pll[l];
  }
  k = 0;
  printf("initial: k=%ld L=%d score=%.4f localBestScore=%.4f globalBestScore=%.4f "
         "nmodes=%d num_cases=%d num_allModels=%ld\n",
         k, state->L, score, localBestScore, globalBestScore, nmodes,
         num_cases, num_allModels);

  // start the stopwatch
  start = clock();
  while (nmodes <= maxNmodes) {
    k++;
    num_cases = 0;

    // LOCAL MOVES
    // ///////////////////////////////////////////////////////////////////////////////////////////////////////////////
    if ((k % G_TO_XI)) {
      num_cases += updateOneEdgeInEveryG(state->L, NULL, 0, state->graphlist,
                                         state->pll, NULL, state, bestList);
    } else {
      j = k / G_TO_XI;
      if (j % XI_TO_SM) {
        if (state->L > 1) {
          num_cases += updateAllXis(1, state, bestList);
          num_cases += Merge(state, bestList, LOOKFORWARD, 0);
        }
      } else {
        num_cases += splitMerge(state, featureList, bestList, LOOKFORWARD,
                                LOCALMOVE_SFACTOR, 0, 1, RGMS_T);
      }
    }
    // LOCAL MOVES
    // ///////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // MODE BREAK MOVES
    // //////////////////////////////////////////////////////////////////////////////////////////////////////////
    if ((wastedIterations > maxLocalWastedIterations) &&
        (localJumpCount < maxLocalJumpCount)) {
      wastedIterations = 0;
      localJumpCount++;
      state->CopyState(localBestState);

      // local graph jump
      for (i = 0; i < localJumpCount; i++) {
        num_cases += updateOneEdgeInEveryG(
            state->L, NULL, (i + 1) * climbDownStepSize, state->graphlist,
            state->pll, NULL, state, bestList);
      }
    }
    // MODE BREAK MOVES
    // //////////////////////////////////////////////////////////////////////////////////////////////////////////

    // GLOBAL JUMP MOVES
    // /////////////////////////////////////////////////////////////////////////////////////////////////////////
    if (wastedIterations > maxLocalJumpCount * maxLocalWastedIterations) {
      if (globalJumpCount == MAXNGLOBALJUMP) {
        globalMoveFlag = 1;
      } else {
        wastedIterations = 0;
        globalJumpCount++;
        state->CopyState(globalBestState);
        localBestScore = NEG_INF;
        num_cases +=
            globalJumpAllG(1, 1, LOOKFORWARD, GLOBALJUMP_SFACTOR, state,
                           featureList, bestList); // larger graph jump
        state->plp =
            state->partitionlogPrior(state->L, state->xi, state->alpha);
        for (l = 0; l < state->L; l++) {
          state->pll[l] =
              state->cluster_k_loglikelihood(l, state->xi, state->graphlist[l]);
        }
      }
    }
    // GLOBAL JUMP MOVES
    // /////////////////////////////////////////////////////////////////////////////////////////////////////////

    // SEARCH RESTART
    // ////////////////////////////////////////////////////////////////////////////////////////////////////////////
    if (globalMoveFlag) {
      globalMoveFlag = 0;
      modesList->UpdateList(globalBestState);
      nmodes++;
      gsl_rng_set(rnd, seedset[nmodes - 1]);
      start = clock();
      k = 0;
      localBestScore = NEG_INF;
      globalBestScore = NEG_INF;
      featureList->FlushList(state);

#ifndef USE_GPU
      if (nmodes > maxNmodes) {
        break;
      }
#else
      if (nmodes > maxNmodes - 1) {
        break;
      }
#endif

      if (nmodes <=
          TRY_EACH_INIT * N_INIT) // analyse prescribed starting points
      {
        delete state;
        delete localBestState;
        delete globalBestState;
        strcpy(datafile, "DATA/");
        strcat(datafile, argv[1]);
        strcat(datafile, "_init");
        strncat(datafile, &initID[(nmodes - 1) % N_INIT], 1);
        strcat(datafile, ".txt");
        ifstream initfile(datafile);
        state = new DPmixGGM(X, L, n, p, 0.1, initfile);
        initfile.close();
        localBestState = new DPmixGGM(state);
        globalBestState = new DPmixGGM(state);
        num_cases += updateAllXis(1, state, bestList);
        L = state->L;
        score = state->plp;
        for (l = 0; l < L; l++) {
          score += state->pll[l];
        }

      } else if (nmodes <= (TRY_EACH_INIT * N_INIT + N_RANDOM_RESTART) &&
                 (N_RANDOM_RESTART > 0)) // analyse renadom starting points
      {
        randomRestart(rand_myInt(MAXL - 1) + 2, state, 0.1);
        initstates[N_INIT - 1 + nmodes - TRY_EACH_INIT * N_INIT] =
            new DPmixGGM(state);
        initstateID[nmodes] = N_INIT - 1 + nmodes - TRY_EACH_INIT * N_INIT;
        num_cases += updateAllXis(1, state, bestList);
        L = state->L;
        score = state->plp;
        for (l = 0; l < L; l++) {
          score += state->pll[l];
        }
      } else if (nmodes <= (TRY_EACH_INIT * N_INIT + N_RANDOM_RESTART +
                            N_MODES_LIST_RESTART)) {
        int maxI;
        Real maxScore = NEG_INF;
        for (i = 0; i < (nmodes - 1); i++) {
          if (modesList->score_list[i] > maxScore) {
            maxScore = modesList->score_list[i];
            maxI = i;
          }
        }

        // state->CopyState(initstates[1]);
        state->CopyState(initstates[initstateID[maxI]]);
        localBestState->CopyState(state);
        globalBestState->CopyState(state);
        num_cases += updateAllXis(1, state, bestList);
        L = state->L;
        score = state->plp;
        for (l = 0; l < L; l++) {
          score += state->pll[l];
        }
      }
#ifndef USE_GPU
      else {
        bestList = new DPmixGGMlist(sizeOfBestList, n, p);
        int maxI;
        Real maxScore = NEG_INF;
        for (i = 0; i < (nmodes - 1); i++) {
          if (modesList->score_list[i] > maxScore) {
            maxScore = modesList->score_list[i];
            maxI = i;
          }
        }
        gsl_rng_set(rnd, seedset[maxI]);

        // state->CopyState(initstates[1]);
        state->CopyState(initstates[initstateID[maxI]]);
        localBestState->CopyState(state);
        globalBestState->CopyState(state);
        num_cases += updateAllXis(1, state, bestList);
        L = state->L;
        score = state->plp;
        for (l = 0; l < L; l++) {
          score += state->pll[l];
        }
      }
#endif
    }
    // SEARCH RESTART
    // ////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // SCORE RECORDING
    // ///////////////////////////////////////////////////////////////////////////////////////////////////////////
    L = state->L;
    score = state->plp;
    for (l = 0; l < L; l++) {
      score += state->pll[l];
    }
    now = clock();
    cpu_time = ((double)(now - start)) / CLOCKS_PER_SEC;
    num_allModels += num_cases;
    printf("k=%ld L=%d score=%.4f localBestScore=%.4f globalBestScore=%.4f "
           "nmodes=%d cpu_time=%.4f num_cases=%d num_allModels=%ld\n",
           k, state->L, score, localBestScore, globalBestScore, nmodes,
           cpu_time, num_cases, num_allModels);

    if (score > localBestScore) {
      localBestScore = score;
      wastedIterations = 0;
      localJumpCount = 0;
      localBestState->CopyState(state);
    } else {
      wastedIterations++;
    }
    if (score > globalBestScore) {
      globalBestScore = score;
      wastedIterations = 0;
      globalJumpCount = 0;
      globalBestState->CopyState(state);
      featureList->UpdateList(state);
    } else {
      wastedIterations++;
    }
    // SCORE RECORDING
    // ///////////////////////////////////////////////////////////////////////////////////////////////////////////
  }

  // writing the lists
  modesList->WriteList(outmodes);
#ifndef USE_GPU
  bestList->WriteList(outbest);
#endif

// cleanups
#ifdef USE_GPU
  cudaFree(device.d_in_add);
  cudaFree(device.d_in_delete);
  cudaFree(device.d_which_add);
  cudaFree(device.d_which_delete);
  cudaStreamDestroy(device.delete_stream);
  cudaStreamDestroy(device.add_stream);
  delete[] device.h_in_delete;
  delete[] device.h_in_add;
  delete[] device.which_delete;
  delete[] device.which_add;

#endif

  outmodes.close();
#ifndef USE_GPU
  outbest.close();
#endif
#endif

  ////////////////////////////////////////////////////////////// END OF SSS
  //////////////////////////////////////////////////////////////////

  // cleanups
  gsl_rng_free(rnd);
  delete[] X;
  gsl_integration_workspace_free(w);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/9: utilities.cpp
// RELATIVE PATH: sss-cuda/utilities.cpp
////////////////////////////////////////////////////////////////////////////////

#define UTILITIES_CPP

#ifndef GRAPH_CPP
#include "graph.cpp"
#endif

// function to return a random myInteger with probability according to a given
// (normalized!) weights
myInt rand_myInt_weighted(myInt n, Real *weights) {
  myInt i;
  Real r = gsl_ran_flat(rnd, 0.0, 1.0);
  for (i = 0; i < n; i++) {
    if (r < weights[i]) {
      break;
    };
    r -= weights[i];
  };
  return i;
}

// returns a random myInterger between 0 and n - 1
myInt rand_myInt(myInt n) {
  Real alpha = gsl_ran_flat(rnd, 0.0, 1.0);
  myInt value = (myInt)(n * alpha) / 1;
  return (value);
}

// function to return a random myInteger with probability according to a given
// (normalized!) weights
int rand_int_weighted(int n, Real *weights) {
  int i;
  Real r = gsl_ran_flat(rnd, 0.0, 1.0);
  for (i = 0; i < n; i++) {
    if (r < weights[i]) {
      break;
    };
    r -= weights[i];
  };
  return i;
}

// returns a random myInterger between 0 and n - 1
int rand_int(int n) {
  Real alpha = gsl_ran_flat(rnd, 0.0, 1.0);
  int value = (int)(n * alpha) / 1;
  return (value);
}

// This samples an object from a subset of 0 to n - 1
int sample_from(int *s, int n, int n_sub) {
  int i;
  int k = 0;
  int sample = rand_int(n_sub);
  for (i = 0; i < n; i++) {
    if (s[i]) {
      if (k == sample) {
        return (i);
      };
      k++;
    }
  }

  return (-1);
}

void shuffle(int *randomorder, int start, int end, int size) {
  int i, j, k;
  for (i = start; i < end; i++) {
    j = rand_int(size);
    k = randomorder[j];
    randomorder[j] = randomorder[i];
    randomorder[i] = k;
  }
}

