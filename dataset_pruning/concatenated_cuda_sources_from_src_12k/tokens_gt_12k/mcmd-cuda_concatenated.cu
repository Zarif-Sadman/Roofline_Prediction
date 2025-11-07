================================================================================
PROGRAM: mcmd-cuda
SOURCE FILES: 34
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/34: averages.cpp
// RELATIVE PATH: mcmd-cuda/averages.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <cmath>
#include <stdlib.h>
#include <string>
#include <string.h>

using namespace std;


/* QUANTITIES AT STARTUP */
// =======================================================
void computeInitialValues(System &system) {
  unsigned int i, c, d, j; // index ints

  // MASS OF SYSTEM
  system.stats.totalmass.value = 0.0;
  system.stats.frozenmass.value = 0.0;
  for (i=0; i<system.proto.size(); i++)
    system.stats.movablemass[i].value = 0.0;
  for (c=0; c<system.molecules.size(); c++) {
    string thismolname = system.molecules[c].name;
    for (d=0; d<system.molecules[c].atoms.size(); d++) {
      double thismass = system.molecules[c].atoms[d].mass*system.constants.amu2kg/system.constants.NA;
      system.stats.totalmass.value += thismass; // total mass in g
      if (!system.molecules[c].frozen) {
        for (i=0; i<system.proto.size(); i++) {
          if (system.proto[i].name == thismolname)
            system.stats.movablemass[i].value += thismass;
        }

      }
      else if (system.molecules[c].frozen)
        system.stats.frozenmass.value += thismass;
    }
  }

  // N_movables (sorbates, usually)
  system.constants.initial_sorbates = system.stats.count_movables;
  for (i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) continue;
    string thismolname = system.molecules[i].name;
    for (j=0; j<system.proto.size(); j++)
      if (thismolname == system.proto[j].name)
        system.stats.Nmov[j].value++;
  }

  for (i=0; i<system.proto.size(); i++)
    system.stats.Nmov[i].average = system.stats.Nmov[i].value;

  if (system.constants.dist_within_option) {
    countAtomInRadius(system, system.constants.dist_within_target, system.constants.dist_within_radius);
    system.stats.dist_within.average = system.stats.dist_within.value;
  }

  // ENERGY
  double placeholder = getTotalPotential(system); // getTotPot sends values to stat vars
  system.stats.rd.average = system.stats.rd.value;
  system.stats.lj_lrc.average = system.stats.lj_lrc.value;
  system.stats.lj_self_lrc.average = system.stats.lj_lrc.value;
  system.stats.lj.average = system.stats.lj.value;

  system.stats.es.average = system.stats.es.value;
  system.stats.es_self.average = system.stats.es_self.value;
  system.stats.es_real.average = system.stats.es_real.value;
  system.stats.es_recip.average = system.stats.es_recip.value;

  system.stats.polar.average = system.stats.polar.value;

  system.stats.potential.average = system.stats.potential.value;
  system.stats.potential_sq.average = system.stats.potential_sq.value;
  system.constants.initial_energy = system.stats.potential.value;

  // VOLUME
  system.stats.volume.average = system.pbc.volume;
  system.stats.volume.value = system.pbc.volume;

  // DENSITY
  for (i=0; i<system.proto.size(); i++) {
    system.stats.density[i].value = system.stats.movablemass[i].value/(system.stats.volume.value*1e-24)/system.constants.amu2kg; // that's mass in g /mL
    system.stats.density[i].average = system.stats.density[i].value;
  }

  // WT %
  for (i=0; i<system.proto.size(); i++) {
    system.stats.wtp[i].value = (system.stats.movablemass[i].value / system.stats.totalmass.value)*100;
    system.stats.wtpME[i].value = (system.stats.movablemass[i].value / system.stats.frozenmass.value)*100;
    system.stats.wtp[i].average = system.stats.wtp[i].value;
    system.stats.wtpME[i].average = system.stats.wtpME[i].value;

  }

  // COMPRESSIBILITY FACTOR Z = PV/nRT  =  atm*L / (mol * J/molK * K)
  // GOOD FOR HOMOGENOUS GASES ONLY!!
  double n_moles_sorb = system.stats.movablemass[0].value/(system.proto[0].get_mass()*system.constants.amu2kg*1000*system.constants.NA);
  system.stats.z.value = (system.constants.pres*(system.stats.volume.value*1e-27) * 101.325 ) // PV
    / ( (n_moles_sorb) * system.constants.R  * system.constants.temp )*system.constants.amu2kg; // over nRT
  system.stats.z.average = system.stats.z.value;
}


/* RECURRING QUANTITIES (EVERY CORRTIME) */
// ====================================================================
void computeAverages(System &system) {
  system.checkpoint("started computeAverages()");
  double t = system.stats.MCstep;
  unsigned int i,j,c,d; // indices

  // MC MOVE ACCEPT STATS
  system.stats.total_accepts = system.stats.insert_accepts + system.stats.remove_accepts + system.stats.displace_accepts + system.stats.volume_change_accepts;
  system.stats.total_attempts = system.stats.insert_attempts + system.stats.remove_attempts + system.stats.displace_attempts + system.stats.volume_attempts;
  //printf("total attempts = %i\n",system.stats.total_attempts);

  // BOLTZMANN AVERAGES
  system.stats.bf_avg = (system.stats.insert_bf_sum + system.stats.remove_bf_sum + system.stats.displace_bf_sum + system.stats.volume_change_bf_sum)/4.0/t;
  system.stats.ibf_avg = system.stats.insert_bf_sum/t;
  system.stats.rbf_avg = system.stats.remove_bf_sum/t;
  system.stats.dbf_avg = system.stats.displace_bf_sum/t;
  system.stats.vbf_avg = system.stats.volume_change_bf_sum/t;
  system.checkpoint("got BF averages");

  // ACCEPTANCE RATIO AVERAGES
  system.stats.ar_tot = (system.stats.total_attempts == 0 ) ? 0 : system.stats.total_accepts/(double)system.stats.total_attempts;
  system.stats.ar_ins = (system.stats.insert_attempts == 0 ) ? 0 : system.stats.insert_accepts/(double)system.stats.insert_attempts;
  system.stats.ar_rem = (system.stats.remove_attempts == 0 ) ? 0 :system.stats.remove_accepts/(double)system.stats.remove_attempts;
  system.stats.ar_dis = (system.stats.displace_attempts == 0) ? 0 :system.stats.displace_accepts/(double)system.stats.displace_attempts;
  system.stats.ar_vol = (system.stats.volume_attempts == 0) ? 0 : system.stats.volume_change_accepts/(double)system.stats.volume_attempts;
  system.checkpoint("got AR averages");

  // PERCENT MOVES
  system.stats.ins_perc = (system.stats.total_accepts == 0) ? 0 : system.stats.insert_accepts/(double)system.stats.total_accepts*100;
  system.stats.rem_perc = (system.stats.total_accepts == 0) ? 0 : system.stats.remove_accepts/(double)system.stats.total_accepts*100;
  system.stats.dis_perc = (system.stats.total_accepts == 0) ? 0 : system.stats.displace_accepts/(double)system.stats.total_accepts*100;
  system.stats.vol_perc = (system.stats.total_accepts == 0) ? 0 : system.stats.volume_change_accepts/(double)system.stats.total_accepts*100;

  system.checkpoint("done with boltzmann stuff.");
  // MASS OF SYSTEM
  system.stats.totalmass.value = 0.0;
  system.stats.frozenmass.value = 0.0;
  for (i=0; i<system.proto.size(); i++)
    system.stats.movablemass[i].value = 0.0;
  for (c=0; c<system.molecules.size(); c++) {
    string thismolname = system.molecules[c].name;
    for (d=0; d<system.molecules[c].atoms.size(); d++) {
      double thismass = system.molecules[c].atoms[d].mass*system.constants.amu2kg/system.constants.NA;
      system.stats.totalmass.value += thismass; // total mass in g
      if (!system.molecules[c].frozen) {
        for (i=0; i<system.proto.size(); i++) {
          if (system.proto[i].name == thismolname)
            system.stats.movablemass[i].value += thismass;
        }

      }
      else if (system.molecules[c].frozen)
        system.stats.frozenmass.value += thismass;
    }
  }

  // N_movables (sorbates, usually)
  for (i=0; i<system.proto.size(); i++) system.stats.Nmov[i].value = 0; // initialize b4 counting.
  for (i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) continue;
    string thismolname = system.molecules[i].name;
    for (j=0; j<system.proto.size(); j++)
      if (thismolname == system.proto[j].name)
        system.stats.Nmov[j].value++;
  }

  for (i=0; i<system.proto.size(); i++)
    system.stats.Nmov[i].calcNewStats();

  if (system.constants.dist_within_option) {
    countAtomInRadius(system, system.constants.dist_within_target, system.constants.dist_within_radius);
    system.stats.dist_within.calcNewStats();
  }

  // SELECTIVITY :: N / (other Ns)
  double num, denom;
  for (i=0; i<system.proto.size(); i++) {
    num = system.stats.Nmov[i].average;
    denom=0;
    for (j=0; j<system.proto.size(); j++) {
      if (i == j) continue;
      denom += system.stats.Nmov[j].average;
    }
    if (denom != 0.0) system.stats.selectivity[i].value = num/denom; // so selec. will remain unchanged if zero sorbates in system.
    system.stats.selectivity[i].calcNewStats();
  }

  // ENERGY
  system.stats.rd.calcNewStats();
  system.stats.lj.calcNewStats();
  system.stats.lj_lrc.calcNewStats();
  system.stats.lj_self_lrc.calcNewStats();
  system.stats.es.calcNewStats();
  system.stats.es_real.calcNewStats();
  system.stats.es_self.calcNewStats();
  system.stats.es_recip.calcNewStats();
  system.stats.polar.calcNewStats();
  system.stats.potential.calcNewStats();
  system.stats.potential_sq.calcNewStats();

  // Q (partition function)
  double tmp=0;
  if (system.constants.temp>0) tmp = -(system.stats.potential.value)/system.constants.temp; // K/K = unitless
  if (tmp < 10) system.stats.Q.value += exp(tmp);

  system.stats.Q.value += exp(-system.stats.potential.value / system.constants.temp); // K/K = unitless

  // QST
  if (system.constants.ensemble == ENSEMBLE_UVT && system.proto.size() == 1) { // T must be fixed for Qst

    // NU (for qst)
    system.stats.NU.value = system.stats.potential.value*system.stats.count_movables;
    system.stats.NU.calcNewStats();

    // Nsq (for qst)
    system.stats.Nsq.value = system.stats.count_movables * system.stats.count_movables;
    system.stats.Nsq.calcNewStats();

    // Qst
    if (0 != system.stats.Nsq.average - system.stats.Nmov[0].average * system.stats.Nmov[0].average) {
      double qst = -(system.stats.NU.average - system.stats.Nmov[0].average * system.stats.potential.average);
      qst /= (system.stats.Nsq.average - system.stats.Nmov[0].average * system.stats.Nmov[0].average);
      qst += system.constants.temp;
      qst *= system.constants.kb * system.constants.NA * 1e-3; // to kJ/mol
      system.stats.qst.value = qst;
      system.stats.qst.calcNewStats();

      if (0 != system.stats.Nmov[0].average) {
        double qst_nvt = -system.stats.potential.average * system.constants.NA * system.constants.kb * 1e-3 / system.stats.Nmov[0].average;
        system.stats.qst_nvt.value = qst_nvt;
        system.stats.qst_nvt.calcNewStats();
      }

    }
  }

  // VOLUME
  system.stats.volume.value = system.pbc.volume;
  system.stats.volume.calcNewStats();

  // DENSITY
  for (i=0; i<system.proto.size(); i++) {
    system.stats.density[i].value = system.stats.movablemass[i].value/(system.stats.volume.value*1e-24)/system.constants.amu2kg; // that's mass in g /mL
    system.stats.density[i].calcNewStats();
  }

  // WT % / excess adsorption
  for (i=0; i<system.proto.size(); i++) {
    system.stats.wtp[i].value = (system.stats.movablemass[i].value / system.stats.totalmass.value)*100;
    system.stats.wtpME[i].value = (system.stats.movablemass[i].value / system.stats.frozenmass.value)*100;
    system.stats.wtp[i].calcNewStats();
    system.stats.wtpME[i].calcNewStats();

    double mm = system.proto[i].mass; // molar mass
    double frozmm = system.stats.frozenmass.value * system.constants.NA;// ""
    system.stats.excess[i].value = 1e3*(mm*system.stats.Nmov[i].average - (mm * system.constants.free_volume * system.proto[i].fugacity * system.constants.ATM2REDUCED) / system.constants.temp) /frozmm * system.constants.amu2kg;  // to mg/g

    system.stats.excess[i].calcNewStats();

  }


  // COMPRESSIBILITY FACTOR Z = PV/nRT  =  atm*L / (mol * J/molK * K)
  // GOOD FOR HOMOGENOUS GASES ONLY!!
  double n_moles_sorb = system.stats.movablemass[0].value/(system.proto[0].get_mass()*system.constants.amu2kg*1000*system.constants.NA);
  system.stats.z.value = (system.constants.pres*(system.stats.volume.value*1e-27) * 101.325 ) // PV
    / ( (n_moles_sorb) * system.constants.R  * system.constants.temp )*system.constants.amu2kg; // over nRT
  system.stats.z.calcNewStats();

  system.checkpoint("finished computeAverages()");

  // HEAT CAPACITY, kJ/molK
  if (system.constants.ensemble != ENSEMBLE_NVE) {
    double kb = system.constants.kb;
    double T = system.constants.temp;
    double NA = system.constants.NA;
    double U2avg = system.stats.potential_sq.average;
    double Uavg2 = system.stats.potential.average * system.stats.potential.average;
    double N = (double)system.stats.count_movables;

    system.stats.heat_capacity.value = (U2avg - Uavg2)*kb*kb/(kb*T*T)/1000.0/(N/NA);
    system.stats.heat_capacity.calcNewStats();
  }
}


// special variation for uVT Molecular Dynamics only
void computeAveragesMDuVT(System &system) {
  system.checkpoint("started computeAveragesMDuVT()");
  unsigned int i,j,c,d;

  // MASS OF SYSTEM
  system.stats.totalmass.value = 0.0;
  system.stats.frozenmass.value = 0.0;
  for (i=0; i<system.proto.size(); i++)
    system.stats.movablemass[i].value = 0.0;
  for (c=0; c<system.molecules.size(); c++) {
    string thismolname = system.molecules[c].name;
    for (d=0; d<system.molecules[c].atoms.size(); d++) {
      double thismass = system.molecules[c].atoms[d].mass*system.constants.amu2kg/system.constants.NA;
      system.stats.totalmass.value += thismass; // total mass in g
      if (!system.molecules[c].frozen) {
        for (i=0; i<system.proto.size(); i++) {
          if (system.proto[i].name == thismolname)
            system.stats.movablemass[i].value += thismass;
        }

      }
      else if (system.molecules[c].frozen)
        system.stats.frozenmass.value += thismass;
    }
  }

  // N_movables (sorbates, usually)
  for (i=0; i<system.proto.size(); i++) system.stats.Nmov[i].value = 0; // initialize b4 counting.
  for (i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) continue;
    string thismolname = system.molecules[i].name;
    for (j=0; j<system.proto.size(); j++)
      if (thismolname == system.proto[j].name)
        system.stats.Nmov[j].value++;
  }

  for (i=0; i<system.proto.size(); i++)
    system.stats.Nmov[i].calcNewStats();

  if (system.constants.dist_within_option) {
    countAtomInRadius(system, system.constants.dist_within_target, system.constants.dist_within_radius);
    system.stats.dist_within.calcNewStats();
  }

  // SELECTIVITY :: N / (other Ns)
  double num, denom;
  for (i=0; i<system.proto.size(); i++) {
    num = system.stats.Nmov[i].average;
    denom=0;
    for (j=0; j<system.proto.size(); j++) {
      if (i == j) continue;
      denom += system.stats.Nmov[j].average;
    }
    if (denom != 0.0) system.stats.selectivity[i].value = num/denom; // so selec. will remain unchanged if zero sorbates in system.
    system.stats.selectivity[i].calcNewStats();
  }

  // QST
  if (system.constants.ensemble == ENSEMBLE_UVT && system.proto.size() == 1) { // T must be fixed for Qst

    // NU (for qst)
    system.stats.NU.value = system.stats.potential.value*system.stats.count_movables;
    system.stats.NU.calcNewStats();

    // Nsq (for qst)
    system.stats.Nsq.value = system.stats.count_movables * system.stats.count_movables;
    system.stats.Nsq.calcNewStats();

    // Qst
    if (0 != system.stats.Nsq.average - system.stats.Nmov[0].average * system.stats.Nmov[0].average) {
      double qst = -(system.stats.NU.average - system.stats.Nmov[0].average * system.stats.potential.average);
      qst /= (system.stats.Nsq.average - system.stats.Nmov[0].average * system.stats.Nmov[0].average);
      qst += system.constants.temp;
      qst *= system.constants.kb * system.constants.NA * 1e-3; // to kJ/mol
      system.stats.qst.value = qst;
      system.stats.qst.calcNewStats();

      if (0 != system.stats.Nmov[0].average) {
        double qst_nvt = -system.stats.potential.average * system.constants.NA * system.constants.kb * 1e-3 / system.stats.Nmov[0].average;
        system.stats.qst_nvt.value = qst_nvt;
        system.stats.qst_nvt.calcNewStats();
      }

    }
  }

  // VOLUME
  system.stats.volume.value = system.pbc.volume;
  system.stats.volume.calcNewStats();

  // DENSITY
  for (i=0; i<system.proto.size(); i++) {
    system.stats.density[i].value = system.stats.movablemass[i].value/(system.stats.volume.value*1e-24)/system.constants.amu2kg; // that's mass in g /mL
    system.stats.density[i].calcNewStats();
  }

  // WT % / excess adsorption
  for (i=0; i<system.proto.size(); i++) {
    system.stats.wtp[i].value = (system.stats.movablemass[i].value / system.stats.totalmass.value)*100;
    system.stats.wtpME[i].value = (system.stats.movablemass[i].value / system.stats.frozenmass.value)*100;
    system.stats.wtp[i].calcNewStats();
    system.stats.wtpME[i].calcNewStats();

    double mm = system.proto[i].mass; // molar mass
    double frozmm = system.stats.frozenmass.value * system.constants.NA;// ""
    system.stats.excess[i].value = 1e3*(mm*system.stats.Nmov[i].average - (mm * system.constants.free_volume * system.proto[i].fugacity * system.constants.ATM2REDUCED) / system.constants.temp) / frozmm * system.constants.amu2kg;  // to mg/g

    system.stats.excess[i].calcNewStats();

  }

  // COMPRESSIBILITY FACTOR Z = PV/nRT  =  atm*L / (mol * J/molK * K)
  // GOOD FOR HOMOGENOUS GASES ONLY!!
  double n_moles_sorb = system.stats.movablemass[0].value/(system.proto[0].get_mass()*system.constants.amu2kg*1000*system.constants.NA);
  system.stats.z.value = (system.constants.pres*(system.stats.volume.value*1e-27) * 101.325 ) // PV
    / ( (n_moles_sorb) * system.constants.R  * system.constants.temp )*system.constants.amu2kg; // over nRT
  system.stats.z.calcNewStats();

  system.checkpoint("finished computeAveragesMDuVT()");
}



// =================  MD statistics function to be called at corrtimes =================================
void calculateObservablesMD(System &system) { 
  double V_total = 0.0;
  double K_total = 0.0, Klin=0, Krot=0, Ek=0.0;

  double avg_v_ALL=0;
  double T=0.0;
  double vsq=0., wsq=0.;
  double energy_holder=0.;
  unsigned int i,j,n,z;

  double* v_sum = new double[(int)system.proto.size()];
  double* v2_sum = new double[(int)system.proto.size()];
  int* N_local = new int[(int)system.proto.size()];

  // grab fixed potential energy of system
  // from PBC (same as Monte Carlo potential)
  if (system.constants.md_pbc) {
    V_total = getTotalPotential(system);
    // from individual atomic contributions (no PBC)
  } else {
    for (i=0; i<system.molecules.size(); i++) {
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        V_total += system.molecules[i].atoms[j].V;
      }
    }
  }
  system.stats.potential.calcNewStats();
  system.stats.Ulin.value = system.stats.potential.value;

  // KINETIC ENERGIES, VELOCITIES, ETC. BY MOLECULE TYPE
  if(system.stats.count_movables > 0) {
    for (z = 0; z<system.proto.size(); z++) {
      v2_sum[z] = 0;
      v_sum[z] = 0;
      N_local[z] = 0;
      for (i=0; i<system.molecules.size(); i++) {
        if (system.proto[z].name == system.molecules[i].name) {
          N_local[z]++;
          if (system.constants.md_mode == MD_MOLECULAR) {
            vsq=0;
            wsq=0;
            for (n=0; n<3; n++) {
              vsq += system.molecules[i].vel[n]*system.molecules[i].vel[n];
              wsq += system.molecules[i].ang_vel[n]*system.molecules[i].ang_vel[n];
            }
            v2_sum[z] += vsq;
            v_sum[z] += sqrt(vsq);

            energy_holder = 0.5 * system.molecules[i].mass*system.constants.amu2kg * vsq;
            K_total += energy_holder; // kg A^2/fs^2
            Klin += energy_holder;

            if (system.constants.md_rotations) {
              // new tensor method.
              system.molecules[i].calc_inertia_tensor();
              double wx = system.molecules[i].ang_vel[0];
              double wy = system.molecules[i].ang_vel[1];
              double wz = system.molecules[i].ang_vel[2];

              energy_holder = 0.5 * (system.molecules[i].inertia_tensor[0]*wx*wx +
                  system.molecules[i].inertia_tensor[1]*wy*wy +  // in Kelvin*rad
                  system.molecules[i].inertia_tensor[2]*wz*wz +
                  2*system.molecules[i].inertia_tensor[3]*wx*wy +
                  2*system.molecules[i].inertia_tensor[4]*wy*wz +
                  2*system.molecules[i].inertia_tensor[5]*wx*wz);

              energy_holder *= system.constants.kb/1e10;

              K_total += energy_holder; // rotational: (rad^2)*kg A^2 / fs^2
              Krot += energy_holder;
            } // end if rotations
          } // end if molecular motion
          else if (system.constants.md_mode == MD_ATOMIC || system.constants.md_mode == MD_FLEXIBLE) {
            for (j=0; j<system.molecules[i].atoms.size(); j++) {
              vsq=0;
              for (n=0; n<3; n++)
                vsq += system.molecules[i].atoms[j].vel[n] * system.molecules[i].atoms[j].vel[n];
              v_sum[z] += sqrt(vsq); // sum velocities
              v2_sum[z] += vsq;
              energy_holder = 0.5*system.molecules[i].atoms[j].mass*system.constants.amu2kg * vsq;
              K_total += energy_holder;
              Klin += energy_holder;
            } // end for atoms j in molecule i
          } // end if atomic motion
        } // end if prototype z
      } // end molecule loop
    } // end prototype loop
  } // end if > 0 movers
  // flexible "frozen" MOF
  if (system.constants.flexible_frozen) {
    // ASSUME ONLY 1 FROZEN MOLECULE with ID 0
    double vsq_tmp = 0;
    for (j=0; j<system.molecules[0].atoms.size(); j++) {
      vsq_tmp = 0;
      for (n=0; n<3; n++) vsq_tmp += system.molecules[0].atoms[j].vel[n] * system.molecules[0].atoms[j].vel[n];
      energy_holder = 0.5*system.molecules[0].atoms[j].mass*system.constants.amu2kg * vsq_tmp;
      K_total += energy_holder;
      Klin += energy_holder;
    }
  } // end if flexible frozen.

  T = calcTemperature(system, N_local, v2_sum);
  system.stats.temperature.value = T;
  system.stats.temperature.calcNewStats();

  for (int z=0; z<system.proto.size(); z++)
    avg_v_ALL += (v_sum[z]/N_local[z])*(N_local[z]/(double)system.stats.count_movables);


  // fix units
  K_total = K_total/system.constants.kb * 1e10; // convert to K
  system.stats.kinetic.value = K_total;
  system.stats.kinetic.calcNewStats();
  system.stats.kinetic_sq.value = K_total*K_total;
  system.stats.kinetic_sq.calcNewStats();

  Klin = Klin/system.constants.kb * 1e10; // ""
  system.stats.Klin.value = Klin;

  Krot = Krot/system.constants.kb * 1e10; // convert to rad^2 K
  system.stats.Krot.value = Krot;

  system.stats.totalE.value = K_total + V_total;
  system.stats.totalE.calcNewStats();
  system.stats.totalE_sq.value = system.stats.totalE.value*system.stats.totalE.value;
  system.stats.totalE_sq.calcNewStats();

  // HEAT CAPACITY
  // NVT: Frenkel, p58
  if (system.constants.ensemble == ENSEMBLE_NVT && system.proto.size() == 1) { // kJ/molK
    double kb = system.constants.kb;
    double T = system.constants.temp;
    double NA = system.constants.NA;
    double U2avg = system.stats.potential_sq.average;
    double Uavg2 = system.stats.potential.average * system.stats.potential.average;
    double N = (double)system.stats.count_movables;

    system.stats.heat_capacity.value = (U2avg - Uavg2)*kb*kb/(kb*T*T)/1000.0/(N/NA);
    //    (system.constants.kb*system.constants.NA/1000.)*
    //    (system.stats.totalE_sq.average - system.stats.totalE.average*system.stats.totalE.average)/(system.constants.temp*system.constants.temp);
    system.stats.heat_capacity.calcNewStats();
    // NVE: Frenkel, p85
  } else if (system.constants.ensemble == ENSEMBLE_NVE && system.proto.size() == 1) {
    double kb=system.constants.kb;
    double T = system.constants.temp;
    double NA = system.constants.NA;
    double K2avg = system.stats.kinetic_sq.average;
    double Kavg2 = system.stats.kinetic.average*system.stats.kinetic.average;
    double N = (double)system.stats.count_movables;

    double bottom = -2.0/3.0*(2.0*N/(3.0*kb*kb*T*T)*((K2avg - Kavg2)*kb*kb)+1.0);
    system.stats.heat_capacity.value = kb*NA*1e-3/bottom ; // kJ/molK
    system.stats.heat_capacity.calcNewStats();
  }

  Ek = (3.0/2.0)*system.constants.temp; // 3/2 NkT, equipartition kinetic.


  // add to partition function
  double tmp=0;
  if (T>0) {
    tmp = -(K_total+V_total)/T; // K/K = unitless
    if (tmp < 10) system.stats.Q.value += exp(tmp);
  }

  // PRESSURE (my pathetic nRT/V method)
  // using this until i get a decent NVT frenkel method working.
  // PE since it's I.G. approximation.
  //double nmol = (system.proto[0].mass*system.stats.count_movables)/(system.proto[0].mass*system.constants.NA);
  //pressure = nmol*system.constants.R*T/(system.pbc.volume*system.constants.A32L) * system.constants.JL2ATM;
  if (system.constants.ensemble == ENSEMBLE_NVT) {
    double P = calcPressureNVT(system); // in atm
    system.stats.pressure.value = P;
    system.stats.pressure.calcNewStats();
  }


  //system.stats.potential.value = V_total; // this is already done in getTotalPotential()
  system.stats.avg_v.value = avg_v_ALL;
  system.stats.EquipartitionK.value = Ek;


  if (system.stats.MDtime != 0) { // don't do these on first step.
    // DIFFUSION AND MSD
    double diffusion_d[3] = {0,0,0};
    double r2_sum = 0;
    double D[(int)system.proto.size()];

    for (int sorbid=0; sorbid < system.proto.size(); sorbid++) {
      int localN = getNlocal(system, sorbid);
      if (localN < 1) continue; // skip N=0 sorbates

      // re-initialize these vars for each sorbate
      for (int h=0; h<3; h++) diffusion_d[h]=0.;
      r2_sum=0.;
      for (i=0; i<system.molecules.size(); i++) {
        // only consider molecules of this type (for multi-sorb)
        if (system.molecules[i].name == system.proto[sorbid].name) {
          system.molecules[i].calc_center_of_mass();
          for (n=0; n<3; n++) {
            // first update the "original" center of mass "r(0)"
            // as the arithmetic running average of r(1), r(2) ... r(t) in time
            //system.molecules[i].original_com[n] = ((system.stats.MDstep - 1)*system.molecules[i].original_com[n] + (system.molecules[i].com[n] + system.molecules[i].diffusion_corr[n]))/system.stats.MDstep;
            // now take normalized atom position (by periodic box and by system C.O.M.)
            // and do r(t) - "r(0)"
            diffusion_d[n] = (system.molecules[i].com[n] + system.molecules[i].diffusion_corr[n]) - system.molecules[i].original_com[n];
          }
          r2_sum += dddotprod(diffusion_d, diffusion_d); // the net R^2 from start -> now (mean square displacement)
        }
      } // end all molecules loop
      D[sorbid] = (r2_sum / (localN *6.0*system.stats.MDtime)); // 6 because 2*dimensionality = 2*3
      D[sorbid] *= 0.1; // A^2 per fs -> cm^2 per sec (CGS units).
      system.stats.diffusion[sorbid].value = D[sorbid];
      system.stats.msd[sorbid].value = r2_sum / localN;
    } // end sorbate types loop
    // we've calc'd diffusion coefficients for all sorbates now.

    // VELOCITY AUTOCORRELATION FUNCTION VACF
    if (system.constants.md_mode == MD_MOLECULAR) {
      double mag1=0,mag2=0;
      double norm1[3]= {0,0,0};
      double norm2[3]= {0,0,0};
      double D_vacf_sum=0;

      for (int sorbid=0; sorbid < system.proto.size(); sorbid++) {
        int localN = getNlocal(system, sorbid);

        if (localN<1) continue;
        system.stats.vacf[sorbid].value = 0;
        for (i=0; i<system.molecules.size(); i++) {
          if (system.molecules[i].name==system.proto[sorbid].name) {

            D_vacf_sum += dddotprod(system.molecules[i].original_vel, system.molecules[i].vel);

            mag1 = sqrt(dddotprod(system.molecules[i].original_vel,system.molecules[i].original_vel));
            mag2 = sqrt(dddotprod(system.molecules[i].vel,system.molecules[i].vel         ));

            for (n=0; n<3; n++) {
              norm1[n] = system.molecules[i].original_vel[n] / mag1;
              norm2[n] = system.molecules[i].vel[n] / mag2;
            }
            system.stats.vacf[sorbid].value += dddotprod(norm1,norm2);
          }
        }
        system.stats.vacf[sorbid].value /= (double)localN;
        system.stats.vacf[sorbid].calcNewStats();

        // not using D from VACF.
        //system.stats.diffusion_vacf[sorbid].value += dt/3.0/(double)localN * D_vacf_sum * 0.1;// convert to cm^2/s
        //printf("VACF D = %.5e cm^2/s\n", system.stats.diffusion_vacf[sorbid].value);
        /*
        // on first calc, save the normalizing t=0 VACF
        if (system.stats.vacf_init[sorbid].value == 0)
        system.stats.vacf_init[sorbid].value = system.stats.vacf[sorbid].value;

        // now normalize
        system.stats.vacf[sorbid].value /= system.stats.vacf_init[sorbid].value; // should be 1 on first step
        */
      }
    }
  } // end don't do D, MSD, and VACF on first step.


  // FIRST STEP STUFF
  if (system.constants.ensemble == ENSEMBLE_NVE) {
    if (system.stats.MDtime == 0) {
      system.constants.md_initial_energy_NVE = K_total+V_total; // in K
    }
    system.constants.md_NVE_err = fabs((K_total+V_total)-system.constants.md_initial_energy_NVE)*system.constants.K2KJMOL; // K to kJ/mol
  }

  delete[] v_sum;
  delete[] v2_sum;
  delete[] N_local;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/34: boltzmann.cpp
// RELATIVE PATH: mcmd-cuda/boltzmann.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <stdlib.h>
#include <cmath>
using namespace std;


// ==================================================================================
/* THE BOLTZMANN FACTOR FUNCTION */
// ==================================================================================
double get_boltzmann_factor(System &system, double e_i, double e_f, int_fast8_t movetype) {
  double bf, MAXVALUE=1e4; // we won't care about huge bf's for averaging
  double energy_delta = e_f - e_i;
  double fugacity;

  // determine fugacity
  if (system.proto.size() == 1 && system.constants.sorbate_name.size() == 0 && 
      system.constants.fugacity_single == 0) fugacity = system.constants.pres;
  else if (system.constants.fugacity_single == 1) fugacity = system.proto[0].fugacity;
  else fugacity = system.proto[system.constants.currentprotoid].fugacity;

  // check for N bias (loading bias)
  if (system.constants.bias_uptake_switcher) {
    if ((double)system.stats.count_movables >= system.constants.bias_uptake) {
      //fugacity *= 3; // big, but not too big, for biased insertions
      system.constants.bias_uptake_switcher=0; // done biasing if we exceed the bias-N
      printf("Loading bias deactivated! (Desired N reached).\n");
    }
  }

  if (system.constants.ensemble == ENSEMBLE_UVT) {
    if (movetype == MOVETYPE_INSERT) {
      bf = system.pbc.volume * fugacity *
        system.constants.ATM2REDUCED/(system.constants.temp *
            (double)(system.stats.count_movables)) *
        exp(-energy_delta/system.constants.temp) *
        (double)system.proto.size(); // bias for multisorbate (thus no change for single)
      if (bf < MAXVALUE) system.stats.insert_bf_sum += bf;
      else system.stats.insert_bf_sum += MAXVALUE;
    }
    else if (movetype == MOVETYPE_REMOVE) {
      bf = system.constants.temp *
        ((double)(system.stats.count_movables) + 1.0)/
        (system.pbc.volume* fugacity *system.constants.ATM2REDUCED) *
        exp(-energy_delta/system.constants.temp) /
        (double)system.proto.size(); // bias for multisorbate (thus no change for single)
      if (bf < MAXVALUE) system.stats.remove_bf_sum += bf;
      else system.stats.remove_bf_sum += MAXVALUE;
    }
    else if (movetype == MOVETYPE_DISPLACE) {
      bf = exp(-energy_delta/(system.constants.temp));
      if (bf < MAXVALUE) system.stats.displace_bf_sum += bf;
      else system.stats.displace_bf_sum += MAXVALUE;
    }
  }
  else if (system.constants.ensemble == ENSEMBLE_NVT) {
    if (movetype == MOVETYPE_DISPLACE) {
      bf = exp(-energy_delta/(system.constants.temp));
      if (bf < MAXVALUE) system.stats.displace_bf_sum += bf;
      else system.stats.displace_bf_sum += MAXVALUE;
    }
  }
  else if (system.constants.ensemble == ENSEMBLE_NPT) {
    if (movetype == MOVETYPE_VOLUME) {
      // Frenkel Smit p118
      bf= exp(-( (energy_delta)
            + system.constants.pres * system.constants.ATM2REDUCED *
            (system.pbc.volume - system.pbc.old_volume)
            - (system.stats.count_movables + 1) * system.constants.temp *
            log(system.pbc.volume/system.pbc.old_volume))/system.constants.temp);

      if (bf < MAXVALUE) system.stats.volume_change_bf_sum += bf;
      else system.stats.volume_change_bf_sum += MAXVALUE;
    }
    else if (movetype == MOVETYPE_DISPLACE) {
      bf = exp(-energy_delta/system.constants.temp);
      if (bf < MAXVALUE) system.stats.displace_bf_sum += bf;
      else system.stats.displace_bf_sum += MAXVALUE;
    }
  }
  else if (system.constants.ensemble == ENSEMBLE_NVE) {
    if (movetype == MOVETYPE_DISPLACE) {
      double exponent = 3.0*system.stats.count_movables/2.0;
      bf = pow(
          (system.constants.total_energy - e_f), exponent) /
        pow(
            (system.constants.total_energy - e_i), exponent);
      if (bf < MAXVALUE) system.stats.displace_bf_sum += bf;
      else system.stats.displace_bf_sum += MAXVALUE;
    }
  }

  if (bf > MAXVALUE) {
    bf = MAXVALUE;
  }
  else if (std::isinf(bf)) {
    printf("GOT INF! bf = %f\n", bf);
  }
  return bf;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/34: bonding.cpp
// RELATIVE PATH: mcmd-cuda/bonding.cpp
////////////////////////////////////////////////////////////////////////////////

/* Douglas M Franz
 * Space group, USF, 2017
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>

using namespace std;

string convertElement(System &system, string label) {
  string mystring = label;
  string my_sub_string;

  for(int n=0; n<10; n++) {
    string my_sub_string = to_string(n);

    std::size_t found = mystring.find(my_sub_string);

    if(found != std::string::npos) {
      mystring = mystring.substr(0,(int)found);
    }
  }
  if((int)(mystring.length()) == 2) {
    string first = mystring.substr(0,1);
    string second = mystring.substr(1,1);
    std::transform(second.begin(), second.end(), second.begin(), ::tolower);
    mystring = first + second;
  }
  return mystring;
}

string getFormulaUnit(System &system) {
  vector <map<string,int>> atomlist;
  string ele;
  for (int i =0; i < system.molecules.size(); i++) {
    if (!system.molecules[i].frozen) continue;
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      ele = convertElement(system, system.molecules[i].atoms[j].name.c_str());

      //printf("element %s\n", ele.c_str());

      bool checkinmap = false;
      for (int g=0; g < atomlist.size(); g++) {
        std::map<string,int>::iterator it = atomlist[g].find(ele.c_str());

        if (it != atomlist[g].end()) {
          checkinmap = true;
          atomlist[g].find(ele.c_str())->second++;
        }
      }
      if (!checkinmap) {
        map<string,int> tmp;
        tmp[ele] = 1;
        atomlist.push_back(tmp);
      }
    } // done with atoms j
  } // done with molecules i

  int divisor = 0;
  for (int tmpdiv=1; tmpdiv < system.stats.count_frozens; tmpdiv++) {
    bool success = true;
    for (int x=0; x < atomlist.size(); x++) {
      for (const auto &p : atomlist[x]) {
        if (p.second % tmpdiv != 0) {
          success = false;
        }
      }
    }
    if (success) divisor = tmpdiv;
  }

  system.constants.num_fu = divisor;
  // found greatest common divisor, now divide all elements.
  //printf("divisor = %i\n", divisor);
  for (int x=0; x < atomlist.size(); x++) {
    for (const auto &p : atomlist[x]) {
      string elem = p.first;
      int count = p.second;
      atomlist[x].find(elem.c_str())->second = count/divisor;
    }
  }

  // output the map element counts
  string fu = "The formula unit is";
  for (int x=0; x<atomlist.size(); x++) {
    for (const auto &p : atomlist[x]) {
      string s1 = p.first.c_str();
      //string(1,s1);
      fu = fu + " " + s1 + to_string(p.second);
    }
  }
  fu = fu+".";
  fu = fu+" There are " + to_string(divisor) + " f.u.'s in this system.";

  return fu;
}

bool find_cycle(System &system, unsigned int mol, unsigned int i) {

  unsigned int b1,b2,b3,b4,b5,b6;
  unsigned int a2,a3,a4,a5,a6,a7;

  // see if atom i on molecule mol is on a 6-membered ring
  for (b1=0; b1<system.molecules[mol].atoms[i].bonds.size(); b1++) {
    a2 = system.molecules[mol].atoms[i].bonds[b1];
    if (convertElement(system,system.molecules[mol].atoms[a2].name.c_str()) == "Zn") continue; // avoid false ring in MOF-5 type
    for (b2=0; b2<system.molecules[mol].atoms[a2].bonds.size(); b2++) {
      a3 = system.molecules[mol].atoms[a2].bonds[b2];
      if (a3 == i) continue; // don't go backwards..
      for (b3=0; b3<system.molecules[mol].atoms[a3].bonds.size(); b3++) {
        a4 = system.molecules[mol].atoms[a3].bonds[b3];
        if (a4 == a2) continue;
        for (b4=0; b4<system.molecules[mol].atoms[a4].bonds.size(); b4++) {
          a5 = system.molecules[mol].atoms[a4].bonds[b4];
          if (a5 == a3) continue;
          for (b5=0; b5<system.molecules[mol].atoms[a5].bonds.size(); b5++) {
            a6 = system.molecules[mol].atoms[a5].bonds[b5];
            if (a6 == a4) continue;
            for (b6=0; b6<system.molecules[mol].atoms[a6].bonds.size(); b6++) {
              a7 = system.molecules[mol].atoms[a6].bonds[b6];
              if (a7 == a5) continue;
              if (a7 == i)
                return true;
            }
          }
        }
      }
    }
  }
  return false;
}


void check_H_multi_bonds(System &system) {
  int i; // molecule
  int j; // atom
  int l; // bonded atom index
  int bi; // bond index
  string ul; // uff label
  int bonds;    // num bonds
  double r;
  double smallest_r; // bond length
  int smallest_l; // index for atom
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      ul = system.molecules[i].atoms[j].UFFlabel;
      bonds = (int)system.molecules[i].atoms[j].bonds.size();
      // check for unrealistic H bonds and reduce to one bond
      // based on shortest one
      if (ul == "H_" && bonds > 1) {
        smallest_r=1e40; // big number to start
        // loop through this H atom's bonds
        for (bi=0; bi<system.molecules[i].atoms[j].bonds.size(); bi++) {
          l = system.molecules[i].atoms[j].bonds[bi];
          double* distances = getDistanceXYZ(system,i,j,i,l);
          r = distances[3];
          if (r < smallest_r) {
            smallest_r = r;
            smallest_l = l;
          }
        }

        // delete this atom's other local bonds
        system.molecules[i].atoms[j].bonds.clear();
        system.molecules[i].atoms[j].bonds.push_back(smallest_l);

        // delete the other ones in master list
        l = smallest_l; // bonded atom id
        int a;
        for (a=0; a<system.constants.uniqueBonds.size(); a++) {
          if (system.constants.uniqueBonds[a].mol == i && system.constants.uniqueBonds[a].atom1 == j) {
            if (system.constants.uniqueBonds[a].atom2 != l)
              system.constants.uniqueBonds.erase( system.constants.uniqueBonds.begin()+a  );
          }
          else if (system.constants.uniqueBonds[a].mol == i && system.constants.uniqueBonds[a].atom1 == l) {
            if (system.constants.uniqueBonds[a].atom2 != j)
              system.constants.uniqueBonds.erase( system.constants.uniqueBonds.begin()+a  );
          }
        }
      } // end if H_ and bonds > 1
    } // end atom j
  } // end molecule i

}


// function to determine UFF atom-type based on
// name of element and number of bonds
string getUFFlabel(System &system, string name, int num_bonds, int mol, int i) {
  name = convertElement(system,name); // convert weird names like C12 to C
  // starting with just the organic-y atom-types.
  if (name == "H") {
    return "H_"; // assume it's never H_b (borane hydrogen)
  } else if (name == "B") {
    if (num_bonds == 3) return "B_2";
    else if (num_bonds == 4) return "B_3";
  } else if (name == "C") {
    if (find_cycle(system, mol, i) && num_bonds != 4) return "C_R";
    else if (num_bonds == 2) return "C_1";
    else if (num_bonds == 3) return "C_2";
    else if (num_bonds == 4) return "C_3";
  } else if (name == "N") {
    if (find_cycle(system,mol,i) && num_bonds != 4) return "N_R";
    else if (num_bonds == 1) return "N_1";
    else if (num_bonds == 2) return "N_3";
    else if (num_bonds == 3) return "N_2";
    else if (num_bonds == 4) return "N_3";
  } else if (name == "O") {
    int ZnCount=0;
    for (unsigned int z=0; z<system.molecules[mol].atoms[i].bonds.size(); z++) {
      if (convertElement(system,system.molecules[mol].atoms[system.molecules[mol].atoms[i].bonds[z]].name.c_str()) == "Zn") {
        ZnCount++;
      }
    }
    if (ZnCount == 1) return "O_2";
    else if (ZnCount == 4) return "O_3_f"; // MOF-5 Zn cluster center O
    else if (find_cycle(system,mol,i) && num_bonds != 4) return "O_R";
    else if (num_bonds == 1) return "O_1";
    else if (num_bonds == 2) return "O_3";
    else if (num_bonds == 3) return "O_2";
    else if (num_bonds == 4) return "O_3";
    else return "O_3";
  } else if (name == "F") {
    return "F_";
  } else if (name == "Al") {
    return "Al6+3"; // UFF4MOF
  } else if (name == "P") {
    return "P_3+3";
    // + other weird geometries
  } else if (name == "S") {
    if (find_cycle(system,mol,i)) return "S_R";
    else return "S_2";
    // + other weird geometries...
  } else if (name == "Cl") {
    return "Cl";
  } else if (name == "Ca") {
    return "Ca6+2";
  } else if (name == "Sc") {
    return "Sc6+3"; // UFF4MOF
  } else if (name == "Ti") {
    return "Ti4+2"; // UFF4MOF
  } else if (name == "V") {
    return "V_4+2"; // UFF4MOF
  } else if (name == "Cr") {
    return "Cr4+2"; // UFF4MOF
  } else if (name == "Co") {
    return "Co6+3";
  } else if (name == "Ni") {
    return "Ni4+2";
  } else if (name == "Cu") {
    return "Cu4+2"; // UFF4MOF default
  } else if (name == "Zn") {
    //return "Zn4+2"; // UFF4MOF paddlewheel type
    return "Zn3f2"; // this is the MOF-5 type of Zn
  } else if (name == "Zr") {
    return "Zr3+4";
  } else if (name == "Br") {
    return "Br";
  } else if (name == "I") {
    return "I_";
  } else if (name == "Ru") {
    return "Ru6+2";
  } else if (name == "Cd") {
    return "Cd1f1";
  } else if (name == "Si") {
    return "SiF6"; // default sifsix Si
  }
  printf("ERROR: ATOM UFF TYPE NOT FOUND FOR label '%s'.\n",name.c_str());
  printf("Number of bonds = %i\n", num_bonds);
  printf("Molecule %i atom %i\n", mol, i);
  exit(EXIT_FAILURE);
  return "NOTFOUND";

}


// return true if this should count as a bond.
bool qualify_bond(System &system, double r, unsigned int mol, unsigned int i, unsigned int j) {
  string a1 = convertElement(system,system.molecules[mol].atoms[i].name.c_str());
  string a2 = convertElement(system,system.molecules[mol].atoms[j].name.c_str());

  double bondlength = system.constants.bondlength;

  if (a1=="H" && a2=="H" && system.molecules[mol].atoms.size() != 2)
    return false;
  else if ((a1=="H" || a2=="H") && r > 1.3)
    return false;
  else if ((a1=="Zn" || a2=="Zn") && r <= 2.1) // Zn4O group
    return true;
  else if ((a1=="Cu" || a2=="Cu") && r <= 2.1) // Cu paddlewheel - O
    return true;
  else if ((a1=="Cu" && a2=="Cu") && r <= 2.9) // Cu paddlewheel
    return true;
  else if ((a1=="Ru" || a2=="Ru") && r <= 2.1) // Ru +2  complexes
    return true;
  else if ((a1=="Co" || a2=="Co") && r <= 2.25) // Co complexes
    return true;
  else if ((a1=="Ni" || a2=="Ni") && r <= 2.3) // Ni complexes, e.g. SIFSIX-Ni
    return true;
  else if (((a1=="Cd" && a2=="F") || (a1=="F" && a2=="Cd")) && r <= 2.4) // Cd SIFSIX type
    return true;
  else if (r > bondlength)
    return false;

  else return true;
}

/*
 * Essentially everything below comes from the parameters and
 * functional forms prescribed in UFF, via
 * Rappe et al.
 * J. Am. Chem. Soc. Vol. 114, No. 25, 1992
 * */

// provide rij parameter given needed information (atom IDs)
double get_rij(System &system, unsigned int i, unsigned int j, unsigned int k, unsigned int l) {
  const double ri = system.constants.UFF_bonds[system.molecules[i].atoms[j].UFFlabel.c_str()];
  const double rj = system.constants.UFF_bonds[system.molecules[k].atoms[l].UFFlabel.c_str()];
  const double Xi = system.constants.UFF_electroneg[convertElement(system,system.molecules[i].atoms[j].name.c_str())];
  const double Xj = system.constants.UFF_electroneg[convertElement(system,system.molecules[k].atoms[l].name.c_str())];
  const double BO = 1.0; // assume all single bonds for now.
  const double lambda = 0.1332; // Bond-order correction parameter

  const double rBO = -lambda*(ri + rj)*log(BO);
  const double Xij = sqrt(Xi) - sqrt(Xj);
  const double rEN = ri*rj*(Xij*Xij)/(Xi*ri + Xj*rj);
  return ri + rj + rBO + rEN; // in Angstroms
}

// get Force constant kij for a bond.
double get_kij(System &system, unsigned int i, unsigned int j, unsigned int k, unsigned int l, double rij) {
  const double Zi = system.constants.UFF_Z[system.molecules[i].atoms[j].UFFlabel.c_str()];
  const double Zj = system.constants.UFF_Z[system.molecules[k].atoms[l].UFFlabel.c_str()];
  return 664.12*Zi*Zj/(rij*rij*rij); // in kcal/molA^2, as-is
}

double get_BO(string a1, string a2) {
  if ((a1.find("_R") != std::string::npos && a2.find("_R") != std::string::npos)
      || (a1.find("_R") != std::string::npos && a2.find("_2") != std::string::npos)
      || (a1.find("_2") != std::string::npos && a2.find("_R") != std::string::npos))
    return 1.5; // resonant, carboxyl, etc.
  else if (a1.find("_2") != std::string::npos && a2.find("_2") != std::string::npos)
    return 2.0; // sp2
  else if (a1.find("_1") != std::string::npos && a2.find("_1") != std::string::npos)
    return 3.0; // sp
  else if ((a1.find("O_") != std::string::npos && a2.find("Zn") != std::string::npos)
      || (a1.find("Zn") != std::string::npos && a2.find("O_") != std::string::npos))
    return 0.5; // Zn--O cluster
  else if ((a1.find("Cu") != std::string::npos && a2.find("O_") != std::string::npos)
      ||  (a1.find("O_") != std::string::npos && a2.find("Cu") != std::string::npos))
    return 0.5; // Cu--O paddlewheel
  else if (a1.find("Cu") != std::string::npos && a2.find("Cu") != std::string::npos)
    return 0.25; // Cu paddlewheel

  else return 1.0; // sp3, other single bonds.
}

// get the total potential from bond stretches
// via the Morse potential
double stretch_energy(System &system) {
  double potential = 0;
  double alpha,Dij,rij; // kij; bond params
  double mainterm; // main chunk of potential, to be squared..
  unsigned int i,j,l; // atom indices
  double r; // actual, current distance for pair.
  /* ============================ */
  //double BO;
  /* ============================ */

  // loop through bonds of this atom.
  for (unsigned int it=0; it<system.constants.uniqueBonds.size(); it++) {
    i = system.constants.uniqueBonds[it].mol;
    j = system.constants.uniqueBonds[it].atom1;
    l = system.constants.uniqueBonds[it].atom2;

    rij = system.constants.uniqueBonds[it].rij; // in A
    //kij = system.constants.uniqueBonds[it].kij; // in kcal/molA^2
    //          printf("rij = %f; kij = %f\n", rij, kij);

    //    BO = system.constants.uniqueBonds[it].BO;
    Dij = system.constants.uniqueBonds[it].Dij;// in kcal/mol
    alpha = system.constants.uniqueBonds[it].alpha; // in 1/A

    double* distances = getDistanceXYZ(system, i,j,i,l);
    r = distances[3];
    mainterm = exp(-alpha*(r-rij)) - 1.0; // unitless
    if (mainterm==0) continue; // skip 0-energy
    potential += Dij*(mainterm*mainterm); // in kcal/mol
    //printf("bond %i %i energy = %f\n", j,l, Dij*(mainterm*mainterm));
  }

  potential /= system.constants.kbk; // kcal/mol -> K
  system.stats.Ustretch.value = potential;
  return potential; // in kcal/mol
}

// get angle-force parameter for IJK triplet
double get_Kijk(System &system, double rik, double t1, double t2, double t3) {
  return  t1/(rik*rik*rik*rik*rik)*(3.0*t3*(1-t2*t2) - rik*rik*t2);
}

// get the angle ABC where B is center atom, on molecule i
double get_angle(System &system, unsigned int i, unsigned int A, unsigned int B, unsigned int C) {
  // https://stackoverflow.com/questions/19729831/angle-between-3-points-in-3d-space
  double AB[3] = {0,0,0};
  double BC[3] = {0,0,0};

  double* ABdistances = getDistanceXYZ(system, i, A, i, B);
  for (unsigned int n=0; n<3; n++) {
    AB[n] = ABdistances[n];
  }
  double* BCdistances = getDistanceXYZ(system, i, C, i, B);
  for (unsigned int n=0; n<3; n++) {
    BC[n] = BCdistances[n];
  }

  const double dotprod = dddotprod(AB,BC);
  const double ABm = sqrt(dddotprod(AB,AB));
  const double BCm = sqrt(dddotprod(BC,BC));

  double arg = dotprod/(ABm*BCm);
  if (arg > 1.0) arg=1.0;
  else if (arg < -1.0) arg=-1.0;

  return acos(arg); // returns in radians
}

// get r_ik, a parameter for angle bends, ** different from r_ij (and r_jk) **
double get_rik(System &system, double rij, double rjk, double t3, double angle) {
  // angle is in radians
  return sqrt(rij*rij + rjk*rjk - 2*t3*cos(angle));
}

// get the total potential from angle bends
// via simple Fourier small cosine expansion
double angle_bend_energy(System &system) {
  double potential=0;
  //const double deg2rad = M_PI/180.0;
  unsigned int i,j,l,m;
  double rij, rjk, rik, K_ijk, C0, C1, C2; //theta_ijk; // angle-bend params
  double t1,t2,t3;
  double angle; // the actual angle IJK

  for (unsigned int it=0; it<system.constants.uniqueAngles.size(); it++) {
    i = system.constants.uniqueAngles[it].mol;
    j = system.constants.uniqueAngles[it].atom1;
    l = system.constants.uniqueAngles[it].atom2;
    m = system.constants.uniqueAngles[it].atom3;
    rij = system.constants.uniqueAngles[it].rij; // in Angstroms
    rjk = system.constants.uniqueAngles[it].rjk;
    //theta_ijk = system.constants.uniqueAngles[it].theta_ijk; // in rads
    C2 = system.constants.uniqueAngles[it].C2; // 1/rad^2
    C1 = system.constants.uniqueAngles[it].C1; // 1/rad
    C0 = system.constants.uniqueAngles[it].C0; // 1
    t1 = system.constants.uniqueAngles[it].t1;
    t2 = system.constants.uniqueAngles[it].t2;
    t3 = system.constants.uniqueAngles[it].t3;


    angle = get_angle(system, i, j, l, m);
    rik = get_rik(system, rij, rjk, t3, angle); // r_ik (A-C) is computed differently than r_ij (A-B) and r_jk (B-C)
    K_ijk = get_Kijk(system, rik, t1,t2,t3);
    if (K_ijk==0) continue; // skip 0-energy

    potential += K_ijk*(C0 + C1*cos(angle) + C2*cos(2.0*angle)); // in kcal/mol
    //printf("angle potential of %i %i %i = %f\n", j,l,m,K_ijk*(C0 + C1*cos(angle) + C2*cos(2.0*angle)));
  }
  potential /= system.constants.kbk; // kcal/mol -> K
  system.stats.Uangles.value = potential;
  return potential; // in kcal/mol
} // end angle bend energy


double get_dihedral_angle(System &system, unsigned int mol, unsigned int i, unsigned int j, unsigned int k, unsigned int l) {
  // current dihedral angle for i--j--k--l atoms
  /*
   *          L    <- 0/180? degree dihedral (in plane of screen)..
   *         /
   *    J---K
   *   /
   *  I
   *
   * */
  // 4 components of a plane are A,B,C,D in Ax + By + Cz + D = 0
  // The D parameter is irrelevant here so we just need a vector holding A,B,C
  double Plane1[3]; // build from atoms i,j,k
  double Plane2[3]; // build from atoms j,k,l
  double v1a[3], v1b[3]; // for plane 1
  double v2a[3], v2b[3]; // for plane 2
  double norm1[3], norm2[3];

  /*
     double xi,xj,xk,xl;
     double yi,yj,yk,yl;
     double zi,zj,zk,zl;
     */

  double* distancesJI = getDistanceXYZ(system,mol,j,mol,i);
  for (int n=0; n<3; n++)
    v1a[n] = distancesJI[n];

  double* distancesKI = getDistanceXYZ(system,mol,k,mol,i);
  for (int n=0; n<3; n++)
    v1b[n] = distancesKI[n];

  double* distancesKJ = getDistanceXYZ(system,mol,k,mol,j);
  for (int n=0; n<3; n++)
    v2a[n] = distancesKJ[n];

  double* distancesLJ = getDistanceXYZ(system,mol,l,mol,j);
  for (int n=0; n<3; n++)
    v2b[n] = distancesLJ[n];

  /*
     v1a[n] = system.molecules[mol].atoms[j].pos[n] - system.molecules[mol].atoms[i].pos[n];
     v1b[n] = system.molecules[mol].atoms[k].pos[n] - system.molecules[mol].atoms[i].pos[n];

     v2a[n] = system.molecules[mol].atoms[k].pos[n] - system.molecules[mol].atoms[j].pos[n];
     v2b[n] = system.molecules[mol].atoms[l].pos[n] - system.molecules[mol].atoms[j].pos[n];
     */

  norm1[0] = v1a[1]*v1b[2] - v1a[2]*v1b[1];
  norm1[1] = v1a[2]*v1b[0] - v1a[0]*v1b[2];
  norm1[2] = v1a[0]*v1b[1] - v1a[1]*v1b[0];

  norm2[0] = v2a[1]*v2b[2] - v2a[2]*v2b[1];
  norm2[1] = v2a[2]*v2b[0] - v2a[0]*v2b[2];
  norm2[2] = v2a[0]*v2b[1] - v2a[1]*v2b[0];

  for (int n=0; n<3; n++) {
    Plane1[n] = norm1[n];
    Plane2[n] = norm2[n];
  }

  // both planes done; now get angle
  const double dotplanes = dddotprod(Plane1,Plane2);
  const double mag1 = sqrt(dddotprod(Plane1,Plane1));
  const double mag2 = sqrt(dddotprod(Plane2,Plane2));

  double arg = dotplanes/(mag1*mag2);
  if (arg > 1.0) arg = 1.0;
  else if (arg < -1.0) arg = -1.0;

  return acos(arg);
}

double * get_torsion_params(System &system, string a1, string a2) {
  static double o[3] = {0,0,0};
  // output 0 -- equilibrium angle
  // output 1 -- V_jk (energy param)
  // output 2 -- n (periodicity)

  // based on the shared bond of the torsion
  // sp3--sp3
  if (a1.find("_3") != std::string::npos && a2.find("_3") != std::string::npos) {
    if (a1.find("O") != std::string::npos && a2.find("O") != std::string::npos) {
      o[0] = 90;
      o[1] = 2.0; //sqrt(2.*2.);
      o[2] = 2;
    }
    else if (a1.find("O") != std::string::npos &&
        (a2.find("S_") != std::string::npos ||
         a2.find("Se") != std::string::npos ||
         a2.find("Te") != std::string::npos ||
         a2.find("Po") != std::string::npos)  )
    {
      o[0] = 90;
      o[1] = sqrt(2.0 * 6.8);
      o[2] = 2;

    }
    else if (a2.find("O") != std::string::npos &&
        (a1.find("S_") != std::string::npos ||
         a1.find("Se") != std::string::npos ||
         a1.find("Te") != std::string::npos ||
         a1.find("Po") != std::string::npos)  )
    {
      o[0] = 90;
      o[1] = 6.8; // sqrt(6.8*6.8)
      o[2] = 2;
    }
    else {
      o[0] = 1; // "sp3 pair   60 or 180 case; we will handle this in setBondingParameters()"
      o[1] = sqrt(system.constants.UFF_torsions[a1] * system.constants.UFF_torsions[a2]);
      o[2] = 3;
    }
  }
  // sp3--sp2
  else if ((a1.find("_3") != std::string::npos && a2.find("_2") != std::string::npos) ||
      (a1.find("_2") != std::string::npos && a2.find("_3") != std::string::npos) ||
      (a1.find("_R") != std::string::npos && a2.find("_3") != std::string::npos) ||
      (a1.find("_3") != std::string::npos && a2.find("_R") != std::string::npos)     ) {
    o[0]=0;
    o[1]=1.0;
    o[2] = 6;
  }
  // sp2--sp2
  else if ((a1.find("_2") != std::string::npos && a2.find("_2") != std::string::npos) ||
      (a1.find("_R") != std::string::npos && a2.find("_R") != std::string::npos) ||
      (a1.find("_2") != std::string::npos && a2.find("_R") != std::string::npos) ||
      (a1.find("_R") != std::string::npos && a2.find("_2") != std::string::npos) ) {
    o[0]=180; // "or 60"
    const double BO = 1.5; // assume resonance bond order..
    double Uj=1.25,Uk=1.25; // assume second period...
    o[1] = 5.0*sqrt(Uj*Uk)*(1.0 + 4.18*log(BO));
    o[2] = 2;
  }
  // sp--sp
  else if (a1.find("_1") != std::string::npos && a2.find("_1") != std::string::npos) {
    o[0]=180;
    o[1]=0;
    o[2] = 0;
  }
  else {
    // main group garbage
    o[0] = 0;
    o[1] = 0;
    o[2] = 0;
  }

  return o;
}

// get the total potential from torsions
// via simple Fourier small cosine expansion
double torsions_energy(System &system) {
  double potential=0;
  double vjk, n, dihedral, phi_ijkl; // vj,vk; // n is periodicity (integer quantity)
  //const double deg2rad = M_PI/180.0;
  unsigned int i,j,l,m,p; // molecule i, atoms (j,l,m and p)
  for (unsigned int it=0; it<system.constants.uniqueDihedrals.size(); it++) {

    vjk = system.constants.uniqueDihedrals[it].vjk;
    if (vjk==0) continue; // skip  0-energy
    i = system.constants.uniqueDihedrals[it].mol;
    j = system.constants.uniqueDihedrals[it].atom1;
    l = system.constants.uniqueDihedrals[it].atom2;
    m = system.constants.uniqueDihedrals[it].atom3;
    p = system.constants.uniqueDihedrals[it].atom4;


    phi_ijkl = system.constants.uniqueDihedrals[it].phi_ijkl;
    n = system.constants.uniqueDihedrals[it].n;

    dihedral = get_dihedral_angle(system, i, j,l,m,p);
    potential += 0.5*vjk*(1.0 - cos(n*phi_ijkl)*cos(n*dihedral));//0.5*vjk;
    //printf("dihedral %i %i %i %i = %f; phi_goal = %f; actual_phi = %f\n", j,l,m,p, 0.5*vjk*(1.0 - cos(n*phi_ijkl)*cos(n*dihedral)), phi_ijkl, dihedral);
  }

  potential /= system.constants.kbk; // kcal/mol -> K
  system.stats.Udihedrals.value = potential;
  return potential; // in kcal/mol
}


// Morse potential gradient for all bonded atoms, to minimize energy
double morse_gradient(System &system) {
  // x,y,z is the point of interest for this gradient
  // ij tells us whether it's the 1st atom or 2nd within definition of delta x (+1 or -1)
  double alpha,Dij,rij; //kij; // bond params
  unsigned int i,j,l; // atom indices
  double r; // actual, current distance for pair.
  /* ============================ */
  //double BO;
  /* ============================ */
  double prefactor,grad,delta;
  // typical gradient elements (e.g. dE/dx_i) are ~10^2 in these units.


  for (unsigned int it=0; it<system.constants.uniqueBonds.size(); it++) {

    i = system.constants.uniqueBonds[it].mol;
    j = system.constants.uniqueBonds[it].atom1;
    l = system.constants.uniqueBonds[it].atom2;

    rij = system.constants.uniqueBonds[it].rij; // in A
    //kij = system.constants.uniqueBonds[it].kij; // in kcal/molA^2
    //          printf("rij = %f; kij = %f\n", rij, kij);

    //BO = system.constants.uniqueBonds[it].BO;
    Dij = system.constants.uniqueBonds[it].Dij;// in kcal/mol
    alpha = system.constants.uniqueBonds[it].alpha; // in 1/A


    double* distances = getDistanceXYZ(system, i,j,i,l);
    r = distances[3];

    // gradient for a single bond is 6D (3D on each atom, 1 for each D.O.F.)
    prefactor = 2*alpha*Dij*exp(alpha*(rij-r))/r;
    if (prefactor==0) continue; // skip 0-contributions
    for (int n=0; n<3; n++) {
      delta = distances[n]; //system.molecules[i].atoms[j].pos[n] - system.molecules[i].atoms[l].pos[n];
      grad = prefactor * delta;
      grad *= (1 - exp(alpha*(rij-r)));
      system.molecules[i].atoms[j].force[n] -= grad / system.constants.kbk;
      system.molecules[i].atoms[l].force[n] += grad / system.constants.kbk;
    }
    // xj, yj, zj
    // since gradient of the other atom is just minus the other, we apply a Newton-pair style thing above
    // instead of recomputing.
    /*
       for (int n=0;n<3;n++) {
       delta = system.molecules[i].atoms[l].pos[n] - system.molecules[i].atoms[j].pos[n];
       grad = prefactor * delta;
       grad *= (1 - exp(alpha*(rij-r)));
       printf("%f\n", grad);
    // move the atom position element in direction of energy minimum
    system.molecules[i].atoms[l].pos[n] += grad*move_factor;
    }
    */

  }

  return 0; //.5*potential; // in kcal/mol
}

double simple_r(double xi, double xj, double yi, double yj, double zi, double zj) {
  return sqrt((xi-xj)*(xi-xj) + (yi-yj)*(yi-yj) + (zi-zj)*(zi-zj));
}

// get the total potential from angle bends
// via simple Fourier small cosine expansion
double angle_bend_gradient(System &system) {
  //    const double deg2rad = M_PI/180.0;
  unsigned int i,j,l,m;
  double rij, rjk, rik, K_ijk, C1, C2;// theta_ijk; // C0; angle-bend params
  double angle; // the actual angle IJK
  double grad;
  double xi, yi, zi, xj, yj, zj, xk, yk, zk;
  double t1,t2,t3;
  // cos-derivative terms in the gradient, + other terms.


  for (unsigned int it=0; it<system.constants.uniqueAngles.size(); it++) {
    i = system.constants.uniqueAngles[it].mol;
    j = system.constants.uniqueAngles[it].atom1;
    l = system.constants.uniqueAngles[it].atom2;
    m = system.constants.uniqueAngles[it].atom3;
    rij = system.constants.uniqueAngles[it].rij; // in Angstroms
    rjk = system.constants.uniqueAngles[it].rjk;
    //theta_ijk = system.constants.uniqueAngles[it].theta_ijk; // in rads
    C2 = system.constants.uniqueAngles[it].C2; // 1/rad^2
    C1 = system.constants.uniqueAngles[it].C1; // 1/rad
    //C0 = system.constants.uniqueAngles[it].C0; // 1
    t1 = system.constants.uniqueAngles[it].t1;
    t2 = system.constants.uniqueAngles[it].t2;
    t3 = system.constants.uniqueAngles[it].t3;


    angle = get_angle(system, i, j, l, m);
    //printf("Angle %i %i %i = %f; real angle = %f\n", j,l,m,theta_ijk/deg2rad, angle/deg2rad);
    rik = get_rik(system, rij, rjk, t3,angle); // r_ik (A-C) is computed differently than r_ij (A-B) and r_jk (B-C)
    K_ijk = get_Kijk(system, rik, t1,t2,t3);
    if (K_ijk==0) continue; // skip 0-contrib

    // compute the gradient for all angle components (xyz for 3 atoms = 9)
    // gradient is [dE/dx_i...] which ends up as a sum of two cosine derivs (d/dx C0 term -> 0)

    // based on atom i, we need to make periodic "ghosts" j and k.
    // this is way easier than trying to deal with periodic distances
    // inside the derivative..
    xi = system.molecules[i].atoms[j].pos[0];
    yi = system.molecules[i].atoms[j].pos[1];
    zi = system.molecules[i].atoms[j].pos[2];

    double* distances_ij = getDistanceXYZ(system,i,j,i,l);
    xj = xi - distances_ij[0];
    yj = yi - distances_ij[1];
    zj = zi - distances_ij[2];

    double* distances_ik = getDistanceXYZ(system,i,j,i,m);
    xk = xi - distances_ik[0];
    yk = yi - distances_ik[1];
    zk = zi - distances_ik[2];
    // done with ghosts

    /*
     * old manual crap
     B = (yi-yj)*(yk-yj) + (zi-zj)*(zk-zj);
     C = (yi-yj)*(yi-yj) + (zi-zj)*(zi-zj);

     dij = simple_r(xi,xj,yi,yj,zi,zj);
     djk = simple_r(xj,xk,yj,yk,zj,zk);

     cos1 = ((B*(xj-xi) + C*(xk-xj))/(djk*dij*dij*dij));
     cos2 = 2*(((xk-xj)/(djk*dij)) - (( (xi-xj)*(B + (xk-xj)*(xi-xj)))/(djk*dij*dij*dij))) * sin(2*acos((B + (xk-xj)*(xi-xj))/(djk*dij))) / sqrt(1 - pow((B + (xk-xj)*(xi-xj)),2)/(djk*djk*dij*dij));

     grad = K_ijk*(C1*cos1 + C2*cos2);
     */
    // MATLAB GENERATED PARTIALS...
    // recall J,L,M are i,j,k
    double ij2sum = (xi-xj)*(xi-xj) + (yi-yj)*(yi-yj) + (zi-zj)*(zi-zj);
    double jk2sum = (xj-xk)*(xj-xk) + (yj-yk)*(yj-yk) + (zj-zk)*(zj-zk);
    double rootij = sqrt(ij2sum);
    double rootjk = sqrt(jk2sum);
    double mixer = ((xi-xj)*(xj-xk)+(yi-yj)*(yj-yk)+(zi-zj)*(zj-zk));
    double thing = -mixer*mixer/(ij2sum*jk2sum)+1.0;
    double arg = 1.0/rootij*1.0/rootjk*mixer;
    if (arg>1.0) arg=1.0;
    else if (arg<-1.0) arg=-1.0;

    if (thing > 0) {
      // x_i
      grad =
        K_ijk*(C2*sin(acos(arg)*2.0)*
            ((xj-xk)*1.0/rootij*1.0/rootjk-(xi*2.0-xj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5)*
            1.0/sqrt(thing)*2.0-
            C1*(xj-xk)*1.0/rootij*1.0/rootjk+
            C1*(xi*2.0-xj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5);
      system.molecules[i].atoms[j].force[0] -= grad / system.constants.kbk;

      // y_i
      grad =
        K_ijk*(C2*sin(acos(arg)*2.0)*
            ((yj-yk)*1.0/rootij*1.0/rootjk-(yi*2.0-yj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5)*
            1.0/sqrt(thing)*2.0-
            C1*(yj-yk)*1.0/rootij*1.0/rootjk+
            C1*(yi*2.0-yj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5);
      system.molecules[i].atoms[j].force[1] -= grad / system.constants.kbk;

      // z_i
      grad =
        K_ijk*(C2*sin(acos(arg)*2.0)*
            ((zj-zk)*1.0/rootij*1.0/rootjk-(zi*2.0-zj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5)*
            1.0/sqrt(thing)*2.0-
            C1*(zj-zk)*1.0/rootij*1.0/rootjk+
            C1*(zi*2.0-zj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5);
      system.molecules[i].atoms[j].force[2] -= grad / system.constants.kbk;

      // x_j
      grad =
        K_ijk*(C2*sin(acos(arg)*2.0)*
            1.0/sqrt(thing)*((xi-xj*2.0+xk)*1.0/rootij*
              1.0/rootjk+(xi*2.0-xj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5-(xj*2.0-xk*2.0)*
              1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5)*2.0-
            C1*(xi-xj*2.0+xk)*1.0/rootij*1.0/rootjk-
            C1*(xi*2.0-xj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5+
            C1*(xj*2.0-xk*2.0)*1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5);
      system.molecules[i].atoms[l].force[0] -= grad / system.constants.kbk;

      // y_j
      grad =
        K_ijk*(C2*sin(acos(arg)*2.0)*
            1.0/sqrt(thing)*((yi-yj*2.0+yk)*1.0/rootij*
              1.0/rootjk+(yi*2.0-yj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5-(yj*2.0-yk*2.0)*
              1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5)*2.0-
            C1*(yi-yj*2.0+yk)*1.0/rootij*1.0/rootjk-
            C1*(yi*2.0-yj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5+
            C1*(yj*2.0-yk*2.0)*1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5);
      system.molecules[i].atoms[l].force[1] -= grad / system.constants.kbk;

      // z_j
      grad =
        K_ijk*(C2*sin(acos(arg)*2.0)*
            1.0/sqrt(thing)*((zi-zj*2.0+zk)*1.0/rootij*
              1.0/rootjk+(zi*2.0-zj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5-(zj*2.0-zk*2.0)*
              1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5)*2.0-
            C1*(zi-zj*2.0+zk)*1.0/rootij*1.0/rootjk-
            C1*(zi*2.0-zj*2.0)*1.0/pow(ij2sum,3.0/2.0)*1.0/rootjk*mixer*0.5+
            C1*(zj*2.0-zk*2.0)*1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5);
      system.molecules[i].atoms[l].force[2] -= grad / system.constants.kbk;

      // x_k
      grad =
        -K_ijk*(C2*sin(acos(arg)*2.0)*
            ((xi-xj)*1.0/rootij*1.0/rootjk-(xj*2.0-xk*2.0)*1.0/rootij*
             1.0/pow(jk2sum,3.0/2.0)*mixer*0.5)*1.0/sqrt(thing)*2.0-
            C1*(xi-xj)*1.0/rootij*1.0/rootjk+
            C1*(xj*2.0-xk*2.0)*1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5);
      system.molecules[i].atoms[m].force[0] -= grad / system.constants.kbk;

      // y_k
      grad =
        -K_ijk*(C2*sin(acos(arg)*2.0)*
            ((yi-yj)*1.0/rootij*1.0/rootjk-(yj*2.0-yk*2.0)*1.0/rootij*
             1.0/pow(jk2sum,3.0/2.0)*mixer*0.5)*1.0/sqrt(thing)*2.0-
            C1*(yi-yj)*1.0/rootij*1.0/rootjk+
            C1*(yj*2.0-yk*2.0)*1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5);
      system.molecules[i].atoms[m].force[1] -= grad / system.constants.kbk;

      // z_k
      grad =
        -K_ijk*(C2*sin(acos(arg)*2.0)*
            ((zi-zj)*1.0/rootij*1.0/rootjk-(zj*2.0-zk*2.0)*1.0/rootij*
             1.0/pow(jk2sum,3.0/2.0)*mixer*0.5)*1.0/sqrt(thing)*2.0-
            C1*(zi-zj)*1.0/rootij*1.0/rootjk+
            C1*(zj*2.0-zk*2.0)*1.0/rootij*1.0/pow(jk2sum,3.0/2.0)*mixer*0.5);
      system.molecules[i].atoms[m].force[2] -= grad / system.constants.kbk;


    } // end if sqrt argument is > 0 (to avoid nan)
    //double POT=K_ijk*(C0 + C1*cos(angle) + C2*cos(2.0*angle)); // in kcal/mol

  }

  return 0.; // in kcal/mol
} // end angle bend gradient

double torsions_gradient(System &system) {
  double vjk, n, dihedral, phi_ijkl; // n is periodicity (integer quantity)
  //const double deg2rad = M_PI/180.0;
  double xi,xj,xk,xl, yi,yj,yk,yl, zi,zj,zk,zl;
  unsigned int i,j,l,m,p; // molecule i, atoms (j,l,m and p)
  double grad;
  double arg, dih_thing1, dih_thing2, dih_thing3, dih_thing4, dih_thing5;
  for (unsigned int it=0; it<system.constants.uniqueDihedrals.size(); it++) {
    vjk = system.constants.uniqueDihedrals[it].vjk;
    n = system.constants.uniqueDihedrals[it].n;
    if (vjk==0 || n==0) continue; // skip  0-gradients
    i = system.constants.uniqueDihedrals[it].mol;
    j = system.constants.uniqueDihedrals[it].atom1;
    l = system.constants.uniqueDihedrals[it].atom2;
    m = system.constants.uniqueDihedrals[it].atom3;
    p = system.constants.uniqueDihedrals[it].atom4;
    phi_ijkl = system.constants.uniqueDihedrals[it].phi_ijkl;
    dihedral = get_dihedral_angle(system, i, j,l,m,p);
    if (dihedral==0.0 || fabs(dihedral) == 180.0) continue; // this will avoid NAN/INF errors

    // there are 12 gradients for each dihedral
    // 3 for each of the 4 atoms
    // recall that i,j,k,l (conventional atoms) --> j,l,m,p here
    // based on atom i, we need to make periodic "ghosts" j, k, l.
    // this is way easier than trying to deal with periodic distances
    // inside the derivative..
    xi = system.molecules[i].atoms[j].pos[0];
    yi = system.molecules[i].atoms[j].pos[1];
    zi = system.molecules[i].atoms[j].pos[2];

    double* distances_ij = getDistanceXYZ(system,i,j,i,l);
    xj = xi - distances_ij[0];
    yj = yi - distances_ij[1];
    zj = zi - distances_ij[2];

    double* distances_ik = getDistanceXYZ(system,i,j,i,m);
    xk = xi - distances_ik[0];
    yk = yi - distances_ik[1];
    zk = zi - distances_ik[2];

    double* distances_il = getDistanceXYZ(system,i,j,i,p);
    xl = xi - distances_il[0];
    yl = yi - distances_il[1];
    zl = zi - distances_il[2];
    // done with ghosts

    // MATLAB GENERATED GRADIENTS

    dih_thing1 = -pow(((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))+((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))+((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)),2.0)/((pow((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj),2.0)+pow((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj),2.0)+pow((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj),2.0))*(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0)))+1.0;

    if (dih_thing1 > 0.0) { // prevent NAN and INF
      dih_thing2 = sqrt(pow((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj),2.0)+pow((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj),2.0)+pow((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj),2.0));
      dih_thing3 = sqrt(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0));
      dih_thing4 = pow(pow((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj),2.0)+pow((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj),2.0)+pow((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj),2.0),3.0/2.0);
      dih_thing5 = (((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))+((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))+((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)));

      arg = 1.0/dih_thing2*1.0/dih_thing3*dih_thing5;
      if (arg>1.0) arg=1.0;
      else if (arg<-1.0) arg=-1.0;

      // xi
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*
        1.0/sqrt(dih_thing1)*(((yj-yk)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))+(zj-zk)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk)))*
            1.0/dih_thing2*
            1.0/dih_thing3-((yj-yk)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*2.0+(zj-zk)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*2.0)*1.0/dih_thing4*
            1.0/dih_thing3*dih_thing5*(1.0/2.0))*(-1.0/2.0);
      system.molecules[i].atoms[j].force[0] -= grad / system.constants.kbk;

      // yi
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(((xj-xk)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))-(zj-zk)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)))*1.0/dih_thing2*1.0/dih_thing3-((xj-xk)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*2.0-(zj-zk)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0))*(1.0/2.0);
      system.molecules[i].atoms[j].force[1] -= grad / system.constants.kbk;

      // zi
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(((xj-xk)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))+(yj-yk)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)))*1.0/dih_thing2*1.0/dih_thing3-((xj-xk)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*2.0+(yj-yk)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0))*(1.0/2.0);
      system.molecules[i].atoms[j].force[2] -= grad / system.constants.kbk;

      // xj
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(1.0/dih_thing2*1.0/dih_thing3*((yk-yl)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))-(yi-yk)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))+(zk-zl)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))-(zi-zk)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk)))+((yi-yk)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*2.0+(zi-zk)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0)-((yk-yl)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))*2.0+(zk-zl)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(-1.0/2.0);
      system.molecules[i].atoms[l].force[0] -= grad / system.constants.kbk;

      // yj
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(1.0/dih_thing2*1.0/dih_thing3*((xk-xl)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))-(xi-xk)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))-(zk-zl)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))+(zi-zk)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)))+((xi-xk)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*2.0-(zi-zk)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0)-((xk-xl)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))*2.0-(zk-zl)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(1.0/2.0);
      system.molecules[i].atoms[l].force[1] -= grad / system.constants.kbk;

      // zj
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(1.0/dih_thing2*1.0/dih_thing3*((xk-xl)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))-(xi-xk)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))+(yk-yl)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))-(yi-yk)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)))+((xi-xk)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*2.0+(yi-yk)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0)-((xk-xl)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))*2.0+(yk-yl)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(1.0/2.0);
      system.molecules[i].atoms[l].force[2] -= grad / system.constants.kbk;

      // xk
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(1.0/dih_thing2*1.0/dih_thing3*((yj-yl)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))-(yi-yj)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))+(zj-zl)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))-(zi-zj)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk)))+((yi-yj)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*2.0+(zi-zj)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0)-((yj-yl)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))*2.0+(zj-zl)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(1.0/2.0);
      system.molecules[i].atoms[m].force[0] -= grad / system.constants.kbk;

      // yk
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(1.0/dih_thing2*1.0/dih_thing3*((xj-xl)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))-(xi-xj)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))-(zj-zl)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))+(zi-zj)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)))+((xi-xj)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))*2.0-(zi-zj)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0)-((xj-xl)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))*2.0-(zj-zl)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(-1.0/2.0);
      system.molecules[i].atoms[m].force[1] -= grad / system.constants.kbk;

      // zk
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(1.0/dih_thing2*1.0/dih_thing3*((xj-xl)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))-(xi-xj)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))+(yj-yl)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))-(yi-yj)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk)))+((xi-xj)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))*2.0+(yi-yj)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj))*2.0)*1.0/dih_thing4*1.0/dih_thing3*dih_thing5*(1.0/2.0)-((xj-xl)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))*2.0+(yj-yl)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(-1.0/2.0);
      system.molecules[i].atoms[m].force[2] -= grad / system.constants.kbk;

      // xl
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(((yj-yk)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))+(zj-zk)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj)))*1.0/dih_thing2*1.0/dih_thing3-((yj-yk)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))*2.0+(zj-zk)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(-1.0/2.0);
      system.molecules[i].atoms[p].force[0] -= grad / system.constants.kbk;

      // yl
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(((xj-xk)*((xi-xj)*(yi-yk)-(xi-xk)*(yi-yj))-(zj-zk)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj)))*1.0/dih_thing2*1.0/dih_thing3-((xj-xk)*((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk))*2.0-(zj-zk)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(1.0/2.0);
      system.molecules[i].atoms[p].force[1] -= grad / system.constants.kbk;

      // zl
      grad = n*vjk*cos(n*phi_ijkl)*sin(n*acos(arg))*1.0/sqrt(dih_thing1)*(((xj-xk)*((xi-xj)*(zi-zk)-(xi-xk)*(zi-zj))+(yj-yk)*((yi-yj)*(zi-zk)-(yi-yk)*(zi-zj)))*1.0/dih_thing2*1.0/dih_thing3-((xj-xk)*((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk))*2.0+(yj-yk)*((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk))*2.0)*1.0/dih_thing2*1.0/pow(pow((xj-xk)*(yj-yl)-(xj-xl)*(yj-yk),2.0)+pow((xj-xk)*(zj-zl)-(xj-xl)*(zj-zk),2.0)+pow((yj-yk)*(zj-zl)-(yj-yl)*(zj-zk),2.0),3.0/2.0)*dih_thing5*(1.0/2.0))*(1.0/2.0);
      system.molecules[i].atoms[p].force[2] -= grad / system.constants.kbk;

      //potential += 0.5*vjk*(1.0 - cos(n*phi_ijkl)*cos(n*dihedral));//0.5*vjk;
    } // end if dih_thing1 > 0 (prevent NAN/INF)
  }
  return 0;
}


double LJ_intramolec_energy(System &system) {
  // this is a non-bonding potential, but I'm including it here as a separate function
  // for optimizations, with unique units (kcal/mol) from the MC/MD lj.cpp (Kelvin)
  // the latter of which excludes all intramolecular contributions.
  double potential=0;
  unsigned int mol,i,j;
  double eps, sig, r, sr6;
  for (unsigned int it=0; it<system.constants.uniqueLJNonBonds.size(); it++) {
    mol = system.constants.uniqueLJNonBonds[it].mol;
    i = system.constants.uniqueLJNonBonds[it].atom1;
    j = system.constants.uniqueLJNonBonds[it].atom2;
    eps = system.constants.uniqueLJNonBonds[it].eps;
    sig = system.constants.uniqueLJNonBonds[it].sig;
    if (eps==0 || sig==0) continue; // skip 0-energy

    double* distances = getDistanceXYZ(system, mol,i,mol,j);
    r = distances[3];
    if (r > system.pbc.cutoff) continue;
    //printf("pair %i %i LJ\n",i,j);
    sr6 = sig/r;
    sr6 *= sr6;
    sr6 *= sr6*sr6;
    potential += 4.0*eps*(sr6*sr6 - sr6);
    //printf("LJ %i %i = %f\n", i,j, 4.0*eps*(sr6*sr6 - sr6));
  }

  system.stats.UintraLJ.value = potential;
  return potential;
} // LJ intramolecular potential function


double LJ_intramolec_gradient(System &system) {
  // this is a non-bonding potential, but I'm including it here as a separate function
  // for optimizations, with unique units (kcal/mol) from the MC/MD lj.cpp (Kelvin)
  // the latter of which excludes all intramolecular contributions.
  unsigned int mol,i,j;
  double eps, sig, r,rsq,r6,s6;
  double grad;
  for (unsigned int it=0; it<system.constants.uniqueLJNonBonds.size(); it++) {
    mol = system.constants.uniqueLJNonBonds[it].mol;
    i = system.constants.uniqueLJNonBonds[it].atom1;
    j = system.constants.uniqueLJNonBonds[it].atom2;
    eps = system.constants.uniqueLJNonBonds[it].eps;
    sig = system.constants.uniqueLJNonBonds[it].sig;
    if (eps==0 || sig==0) continue; // skip 0-contributions
    double* distances = getDistanceXYZ(system, mol,i,mol,j);
    r = distances[3];
    if (r > system.pbc.cutoff) continue;
    rsq= r*r;
    r6 = rsq*rsq*rsq;
    s6 = sig*sig;
    s6 *= s6*s6;

    // 6 gradients (xyz for 2 atoms)
    for (int n=0; n<3; n++) {
      grad = -24.0*distances[n]*eps*(2*(s6*s6)/(r6*r6*rsq) - s6/(r6*rsq));
      system.molecules[mol].atoms[i].force[n] -= grad;
      system.molecules[mol].atoms[j].force[n] += grad;


    }
  }

  return 0;
} // LJ intramolecular gradient function

double ES_intramolec_energy(System &system) {
  // this is a non-bonding potential, but I'm including it here as a separate function
  double potential=0;
  unsigned int mol,i,j;
  double qq,r;
  for (unsigned int it=0; it<system.constants.uniqueChargeNonBonds.size(); it++) {
    mol = system.constants.uniqueChargeNonBonds[it].mol;
    i = system.constants.uniqueChargeNonBonds[it].atom1;
    j = system.constants.uniqueChargeNonBonds[it].atom2;
    qq = system.constants.uniqueChargeNonBonds[it].chargeprod;

    if (qq==0) continue; // skip 0-energy

    double* distances = getDistanceXYZ(system, mol,i,mol,j);
    r = distances[3];
    if (r > system.pbc.cutoff) continue;
    potential += qq/r;
  }

  system.stats.UintraES.value = potential;
  return potential;
} // LJ intramolecular potential function

double ES_intramolec_gradient(System &system) {
  // this is a non-bonding potential, but I'm including it here as a separate function
  unsigned int mol,i,j;
  double qq,r;
  for (unsigned int it=0; it<system.constants.uniqueChargeNonBonds.size(); it++) {
    mol = system.constants.uniqueChargeNonBonds[it].mol;
    i = system.constants.uniqueChargeNonBonds[it].atom1;
    j = system.constants.uniqueChargeNonBonds[it].atom2;
    qq = system.constants.uniqueChargeNonBonds[it].chargeprod;

    if (qq==0) continue; // skip 0-force

    double* distances = getDistanceXYZ(system, mol,i,mol,j);
    r = distances[3];
    if (r > system.pbc.cutoff) continue;
    for (int n=0; n<3; n++) {
      system.molecules[mol].atoms[i].force[n] += distances[n]*qq/(r*r*r);
      system.molecules[mol].atoms[j].force[n] -= distances[n]*qq/(r*r*r);
    }
  }

  return 0; //potential*system.constants.kbk; // to kcal/mol
} // LJ intramolecular potential function


// function to find all bonds (and angles) for all atoms.
void findBonds(System &system) {
  printf("Finding bonds/angles/dihedrals... (this might take a while)\n");
  unsigned int i,j,l,m,p; // i=mol, j,l,m,p are atoms (conventionally IJKL)
  double r, ra, rh; // bond r, angle bond ra, dihedral bond rh
  unsigned int local_bonds=0;
  unsigned int duplicateFlag=0; //bond dupes
  unsigned int duplicateAngleFlag=0; // angle dupes
  unsigned int duplicateDihFlag=0; // dihedral dupes
  unsigned int molecule_limit = 1;
  if (system.constants.md_mode == MD_FLEXIBLE) molecule_limit = system.molecules.size();

  unsigned int c=1;
  for (i=0; i<molecule_limit; i++) {
    if (system.molecules[i].frozen && system.constants.mode != "opt" && !system.constants.flexible_frozen && !system.constants.write_lammps) continue;
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      local_bonds = 0;
      // for each atom, we find its bonded neighbors by a distance search
      // (by only searching atoms on this same molecule)
      for (l=0; l<system.molecules[i].atoms.size(); l++) {
        if (j==l) continue; // don't do self-atom
        double* distances = getDistanceXYZ(system, i,j,i,l);
        r = distances[3];

        if (qualify_bond(system, r, i, j, l)) {
          local_bonds++;

          system.molecules[i].atoms[j].bonds.push_back(l);

          // check for duplicate bond.
          duplicateFlag=0;
          for (unsigned int n=0; n<system.constants.uniqueBonds.size(); n++) {
            if (system.constants.uniqueBonds[n].mol == i &&
                system.constants.uniqueBonds[n].atom1 == l &&
                system.constants.uniqueBonds[n].atom2 == j) {

              duplicateFlag=1;
              break;
            }
          }
          if (!duplicateFlag) {
            // this bond is unique
            Constants::UniqueBond tmp;
            tmp.mol=i;
            tmp.atom1=j;
            tmp.atom2=l;
            tmp.value = r;
            system.constants.uniqueBonds.push_back(tmp);
          }

          // now loop for angles
          for (m=0; m<system.molecules[i].atoms.size(); m++) {
            if (j==m) continue; // don't do ABA angles (0 degrees)
            if (l==m) continue; // don't do ABB angles (0 degrees)
            double* distancesa = getDistanceXYZ(system, i,l,i,m);
            ra = distancesa[3];

            if (qualify_bond(system, ra, i, l, m)) {

              // check for duplicate angles
              duplicateAngleFlag = 0;
              for (unsigned int n=0; n<system.constants.uniqueAngles.size(); n++) {
                if (system.constants.uniqueAngles[n].mol == i &&
                    system.constants.uniqueAngles[n].atom1 == m &&
                    system.constants.uniqueAngles[n].atom2 == l &&
                    system.constants.uniqueAngles[n].atom3 == j) {

                  duplicateAngleFlag=1;
                  break;

                }
              }
              if (!duplicateAngleFlag) {
                // this angle is unique
                Constants::UniqueAngle tmp;
                tmp.mol=i;
                tmp.atom1=j;
                tmp.atom2=l;
                tmp.atom3=m;
                tmp.value = get_angle(system, i, j,l,m);
                system.constants.uniqueAngles.push_back(tmp);
              }

              // now loop for dihedrals
              for (p=0; p<system.molecules[i].atoms.size(); p++) {
                double * distancesh = getDistanceXYZ(system,i,m,i,p);
                rh = distancesh[3];
                if (j==l) continue; // don't do AABC
                if (j==p) continue; // don't do ABCA
                if (l==m) continue; // don't do ABBC
                if (m==p) continue; // don't do ABCC
                if (j==m) continue; // don't do ABAC
                if (l==p) continue; // don't do ABCB

                if (qualify_bond(system, rh, i, m, p)) {
                  // check duplicate dihedral
                  duplicateDihFlag = 0;
                  for (unsigned int n=0; n<system.constants.uniqueDihedrals.size(); n++) {
                    if ((system.constants.uniqueDihedrals[n].mol==i &&
                          system.constants.uniqueDihedrals[n].atom1==p &&
                          system.constants.uniqueDihedrals[n].atom2==m &&
                          system.constants.uniqueDihedrals[n].atom3==l &&
                          system.constants.uniqueDihedrals[n].atom4==j) ||
                        (system.constants.uniqueDihedrals[n].mol==i &&
                         system.constants.uniqueDihedrals[n].atom1==p &&
                         system.constants.uniqueDihedrals[n].atom2==m &&
                         system.constants.uniqueDihedrals[n].atom3==l &&
                         system.constants.uniqueDihedrals[n].atom4==j )) {

                      duplicateDihFlag = 1;
                      break;
                    }
                  }
                  // this dihedral is unique
                  if (!duplicateDihFlag) {
                    Constants::UniqueDihedral tmp;
                    tmp.mol=i;
                    tmp.atom1=j;
                    tmp.atom2=l;
                    tmp.atom3=m;
                    tmp.atom4=p;
                    tmp.value = get_dihedral_angle(system, i, j,l,m,p);
                    system.constants.uniqueDihedrals.push_back(tmp);
                  }
                }

              }
            }
          }

        } // end if r < bond-length
      } // end pair (i,j) -- (i,l)
      c++;
    } // end j
  } // end i
  printf("Getting UFF atom labels...\n");

  // get UFF atom labels for all atoms
  for (i=0; i<molecule_limit; i++) {
    if (system.molecules[i].frozen && system.constants.mode != "opt" && !system.constants.flexible_frozen && !system.constants.write_lammps) continue;
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      // based on the total number of bonds to this atom,
      // determine the atom-type from UFF.
      system.molecules[i].atoms[j].UFFlabel = getUFFlabel(system, system.molecules[i].atoms[j].name, system.molecules[i].atoms[j].bonds.size(), i,j);
    }
  }

  printf("Removing unphysical H-H bonds...\n");
  check_H_multi_bonds(system); // kill unrealistic H bonds

  printf("Getting unique LJ/ES non-bond interactions...\n");
  // get unique qualified LJ/ES non-bond pairs (beyond 1,3)
  unsigned int mol,qualified, y,z;
  double rlj;
  const double r_c = (system.pbc.cutoff==0) ? 12.0 : (system.pbc.cutoff); // default 12A if non-periodic

  c=0;
  for (mol=0; mol<molecule_limit; mol++) {
    if (system.constants.mode == "md" && system.constants.md_mode == MD_MOLECULAR && !system.molecules[mol].frozen) continue; // skip rigid-rotating movable molecules
    if (!system.constants.flexible_frozen && system.molecules[mol].frozen && system.constants.mode != "opt" && !system.constants.write_lammps) continue; // skip frozen molecules if flexible_frozen is not on, and not opt mode.
    // all pairs inside the molecule
    for (i=0; i<system.molecules[mol].atoms.size(); i++) {
      for (j=i+1; j<system.molecules[mol].atoms.size(); j++) {
        // need to check if beyond 2 bonds -- i.e. no 1-2 or 1-3 interactions.
        qualified = 1;
        for (y=0; y<system.constants.uniqueBonds.size(); y++) {
          if (system.constants.uniqueBonds[y].mol==mol &&
              ((
                system.constants.uniqueBonds[y].atom1==i &&
                system.constants.uniqueBonds[y].atom2==j
               ) ||
               (
                system.constants.uniqueBonds[y].atom1==j &&
                system.constants.uniqueBonds[y].atom2==i
               ))) {
            qualified=0;
            break;
          } // end if bonded therefore unqualified
        } // end bonds loop
        for (z=0; z<system.constants.uniqueAngles.size(); z++) {
          if (system.constants.uniqueAngles[z].mol==mol &&
              ((
                system.constants.uniqueAngles[z].atom1==i &&
                system.constants.uniqueAngles[z].atom3==j
               ) ||
               (
                system.constants.uniqueAngles[z].atom3==i &&
                system.constants.uniqueAngles[z].atom1==j
               ))) {
            qualified=0;
            break;
          } // end if 1--3 therefore unqualified
        }

        double* distanceslj = getDistanceXYZ(system,mol,i,mol,j);
        rlj = distanceslj[3];

        // apply cutoff..
        if (rlj > r_c) qualified=0;

        if (qualified) {
          c++;
          Constants::UniqueLJNonBond tmp;
          tmp.mol = mol;
          tmp.atom1=i;
          tmp.atom2=j;
          tmp.sig = 0.5*(system.molecules[mol].atoms[i].sig + system.molecules[mol].atoms[j].sig);
          tmp.eps = sqrt(system.molecules[mol].atoms[i].eps * system.molecules[mol].atoms[j].eps);
          system.constants.uniqueLJNonBonds.push_back(tmp);

          //also coulombic pairs
          Constants::UniqueChargeNonBond tmp2;
          tmp2.mol = mol;
          tmp2.atom1 = i;
          tmp2.atom2 = j;
          tmp2.chargeprod = system.molecules[mol].atoms[i].C * system.molecules[mol].atoms[j].C;
          system.constants.uniqueChargeNonBonds.push_back(tmp2);
        }
      } // end pair-atom j
    } // end atom loop i
  } // end molecule loop mol

  printf("Getting impropers...\n");
  for (mol=0; mol<molecule_limit; mol++) {
    if (system.constants.mode == "md" && system.constants.md_mode == MD_MOLECULAR && !system.molecules[mol].frozen) continue; // skip rigid-rotating movable molecules
    if (!system.constants.flexible_frozen && system.molecules[mol].frozen && system.constants.mode != "opt" && !system.constants.write_lammps) continue; // skip frozen molecules if flexible_frozen is not on, and not opt mode.
    for (i=0; i<system.molecules[mol].atoms.size(); i++) {
      if ((int)system.molecules[mol].atoms[i].bonds.size() == 3) {

        string ele = convertElement(system, system.molecules[mol].atoms[i].name).c_str();
        if (ele == "C" || ele == "N" || ele == "P" || ele == "As" || ele == "Sb" || ele == "Bi") {
          //if (ele == "C" && ( system.molecules[mol].atoms[i].UFFlabel.c_str() != "C_2" && system.molecules[mol].atoms[i].UFFlabel.c_str() != "C_R")) continue; // skip C if not C_R or C_2
          //printf(" %s <-- uff\n", system.molecules[mol].atoms[i].UFFlabel.c_str());
          if (ele != "C" || (system.molecules[mol].atoms[i].UFFlabel == "C_R" || system.molecules[mol].atoms[i].UFFlabel == "C_2")) {
            Constants::UniqueImproper tmp;
            tmp.mol = mol;
            tmp.atom1 = i;
            tmp.atom2 = system.molecules[mol].atoms[i].bonds[0];
            tmp.atom3 = system.molecules[mol].atoms[i].bonds[1];
            tmp.atom4 = system.molecules[mol].atoms[i].bonds[2];
            tmp.C0 = 1;
            tmp.C1 = -1;
            tmp.C2 = 0;
            tmp.k_ijkl = 6.0; // kcal/mol default for C

            tmp.value = 0;

            system.constants.uniqueImpropers.push_back(tmp);
          }
        }
      }
    }
  } // end mol

  printf("Done obtaining bond/non-bond parameters via UFF/UFF4MOF.\n\n");
}


void setBondingParameters(System &system) {


  // save all bond/angle/torsion/non-bond parameters to memory
  // (before running optimization)
  unsigned int it, mol,atom1,atom2,atom3;//,atom4;

  // 1) bonds
  for (it=0; it<system.constants.uniqueBonds.size(); it++) {
    mol = system.constants.uniqueBonds[it].mol;
    atom1 = system.constants.uniqueBonds[it].atom1;
    atom2 = system.constants.uniqueBonds[it].atom2;

    system.constants.uniqueBonds[it].BO = get_BO(system.molecules[mol].atoms[atom1].UFFlabel, system.molecules[mol].atoms[atom2].UFFlabel);
    if (system.constants.input_structure_FF)
      system.constants.uniqueBonds[it].rij = system.constants.uniqueBonds[it].value;
    else
      system.constants.uniqueBonds[it].rij = get_rij(system,mol,atom1,mol,atom2);

    system.constants.uniqueBonds[it].kij = get_kij(system,mol,atom1,mol,atom2, system.constants.uniqueBonds[it].rij);
    system.constants.uniqueBonds[it].Dij = system.constants.uniqueBonds[it].BO*70.0; // kcal/mol
    system.constants.uniqueBonds[it].alpha = sqrt(0.5*system.constants.uniqueBonds[it].kij/system.constants.uniqueBonds[it].Dij);

  }

  // 2) angles
  for (it=0; it<system.constants.uniqueAngles.size(); it++) {
    mol = system.constants.uniqueAngles[it].mol;
    atom1 = system.constants.uniqueAngles[it].atom1;
    atom2 = system.constants.uniqueAngles[it].atom2;
    atom3 = system.constants.uniqueAngles[it].atom3;

    system.constants.uniqueAngles[it].rij = get_rij(system,mol,atom1,mol,atom2);
    double rij = system.constants.uniqueAngles[it].rij;
    system.constants.uniqueAngles[it].rjk = get_rij(system,mol,atom2,mol,atom3);
    double rjk = system.constants.uniqueAngles[it].rjk;
    if (system.constants.input_structure_FF)
      system.constants.uniqueAngles[it].theta_ijk = system.constants.uniqueAngles[it].value;
    else
      system.constants.uniqueAngles[it].theta_ijk = M_PI/180.0*system.constants.UFF_angles[system.molecules[mol].atoms[atom2].UFFlabel.c_str()];

    double theta_ijk = system.constants.uniqueAngles[it].theta_ijk;
    system.constants.uniqueAngles[it].C2 = 1.0/(4.0*sin(theta_ijk)*sin(theta_ijk));
    double C2 = system.constants.uniqueAngles[it].C2;
    system.constants.uniqueAngles[it].C1 = -4.0*C2*cos(theta_ijk);
    system.constants.uniqueAngles[it].C0 = C2*(2.0*cos(theta_ijk)*cos(theta_ijk) + 1.0);

    double Zi = system.constants.UFF_Z[system.molecules[mol].atoms[atom1].UFFlabel.c_str()];
    double Zk = system.constants.UFF_Z[system.molecules[mol].atoms[atom3].UFFlabel.c_str()];

    // stuff for computing other terms (which have dihedral dependence)
    system.constants.uniqueAngles[it].t1 = 664.12/(rij*rjk)*Zi*Zk*rij*rjk;
    system.constants.uniqueAngles[it].t2 = cos(theta_ijk);
    system.constants.uniqueAngles[it].t3 = rij*rjk;
  }

  // 3) dihedrals
  for (it=0; it<system.constants.uniqueDihedrals.size(); it++) {
    mol = system.constants.uniqueDihedrals[it].mol;
    atom1 = system.constants.uniqueDihedrals[it].atom1;
    atom2 = system.constants.uniqueDihedrals[it].atom2;
    atom3 = system.constants.uniqueDihedrals[it].atom3;
    //atom4 = system.constants.uniqueDihedrals[it].atom4;

    double * params = get_torsion_params(system, system.molecules[mol].atoms[atom2].UFFlabel, system.molecules[mol].atoms[atom3].UFFlabel);
    if (system.constants.input_structure_FF) {
      system.constants.uniqueDihedrals[it].phi_ijkl = system.constants.uniqueDihedrals[it].value;
    }
    else if (params[0]==1) { // the defaulted case in get_torsion_params, need to handle dynamically
      if (fabs(system.constants.uniqueDihedrals[it].value*180./M_PI - 60.) < 10)
        params[0] = 60.0;
      else if (fabs(system.constants.uniqueDihedrals[it].value*180./M_PI - 180.)  < 10)
        params[0] = 180.0;
      else if (fabs(system.constants.uniqueDihedrals[it].value*180./M_PI - 0.) < 10)
        params[0] = 0.0;
      else
        params[0] = 180.0; // default to 180

      system.constants.uniqueDihedrals[it].phi_ijkl = params[0]*M_PI/180.0;
    } else {
      system.constants.uniqueDihedrals[it].phi_ijkl = params[0]*M_PI/180.0;
    }

    system.constants.uniqueDihedrals[it].vjk = params[1];
    system.constants.uniqueDihedrals[it].n = params[2];
  }
}

double totalBondedEnergy(System &system) {
  double total=0;
  // each function here saves the component energies to Stats class. (system.stats)
  if (system.constants.opt_bonds)
    total += stretch_energy(system);
  if (system.constants.opt_angles)
    total += angle_bend_energy(system);
  if (system.constants.opt_dihedrals)
    total += torsions_energy(system);
  if (system.constants.opt_LJ) {
    double lj = LJ_intramolec_energy(system); // dont add this to bonded energy unless opt-mode
    if (system.constants.mode=="opt") total += lj;
  }
  if (system.constants.opt_ES) {
    double es = ES_intramolec_energy(system); // dont add this to bonded energy unless opt-mode
    if (system.constants.mode=="opt") total += es;
  }
  return total; // this is in K
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/34: classes.cpp
// RELATIVE PATH: mcmd-cuda/classes.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <math.h>
#include <string>
#include <map>
#include <vector>
#include <stdint.h>
#include <time.h>
#include <chrono>
#include <sys/stat.h>

#ifdef SYCL
#include <sycl/sycl.hpp>
#endif

#define KA2AFS2 8.314471183073395e-07
#define AMU2KG 1.660539040427164e-27

using namespace std;

enum {
  POTENTIAL_LJ, // the lennard-jones potential
  POTENTIAL_LJES,
  POTENTIAL_LJPOLAR,
  POTENTIAL_LJESPOLAR,
  POTENTIAL_COMMY, // the communist potential
  POTENTIAL_COMMYES,
  POTENTIAL_COMMYESPOLAR,
  POTENTIAL_TT, // the tang-toennies potential
  POTENTIAL_TTES,
  POTENTIAL_TTESPOLAR
};
enum {
  ENSEMBLE_UVT,
  ENSEMBLE_NVT,
  ENSEMBLE_NPT,
  ENSEMBLE_NVE
};
enum {
  MOVETYPE_DISPLACE,
  MOVETYPE_INSERT,
  MOVETYPE_REMOVE,
  MOVETYPE_VOLUME
};
enum {
  MD_ATOMIC,
  MD_MOLECULAR,
  MD_FLEXIBLE
};
enum {
  THERMOSTAT_ANDERSEN,
  THERMOSTAT_NOSEHOOVER
};
enum {
  OPTIMIZE_MC,  // Monte Carlo sytle opt.
  OPTIMIZE_SD   // steepest descent opt.
};
enum {
  INTEGRATOR_RK4, // Runge Kutte 4th order
  INTEGRATOR_VV   // velocity verlet, default
};

/* the below stuff was more-or-less adopted from mpmc code */
typedef struct _histogram {
  int ***grid;
  int x_dim=0, y_dim=0, z_dim=0;
  double origin[3] = {0,0,0};
  double delta[3][3] = { {0,0,0},{0,0,0},{0,0,0} };
  int count[3];
  int n_data_points=0;
  int norm_total=0;
} histogram_t;

class FilePointer {
  public:
    FilePointer();
    FILE *fp_histogram;
};
FilePointer::FilePointer() {}

// grids (for histogram)
class Grid {
  public:
    Grid();

    histogram_t *histogram;
    histogram_t *avg_histogram;

};
Grid::Grid() {}
/* end stuff for histogram */

// Constants is sort-of a misnomer for some things in this class but you get the idea.
class Constants {
  public:
    Constants();
    const double e = 2.71828183; // ya boi Euler
    const double kb = 1.3806504e-23; // Boltzmann's in J/K (match lammps)
    const double kbk = 0.0019872067; // Boltzmann's in kcal/(mol K) (match lammps)
    const double fs = 1.0e-15; // fs -> second
    const double cC = 1.60217662e-19; //  e -> coulombs
    const double keSI = 8.9875517873681764e9; // ke, Coulomb's constant, Nm^2/C^2 or Jm/C^2.
    const double ke = keSI/kb*1e10*cC*cC; // ke in KA / e^2
    const double eV = 6.242e18; // 1J = eV electron volts
    const double cM = 1.0; // this is now one to keep default mass in amu.
    const double amu2kg = 1.660539040427164e-27; // amu times this -> kg/particle
    const double reduced2K = amu2kg*1e10/kb; // amu*A^2/fs^2 times this -> K. Energy converter
    const double cA = 1.0e-10; // 1 angstroem = cA meters
    const double cJ = 6.94786e-21; // 1 kcal/mol = cJ Joules
    const double NA = 6.022140857e23; //  particles per mol
    const double KA2Afs2 = 8.314471183073395e-07; // F (K/A) times this over mass (amu) = accel (A/fs^2)
    const double kek = keSI * cC*cC * 0.00239006 * 1e10 * NA; // ke in kcalA / mol e^2
    const double cV = 10.0e-30; // alpha * cV = alpha in m^3
    const double R = 8.3144598; // J / mol K
    const double mpmc2uff = pow(2.0,(1.0/6.0)); // mpmc sig * mpmc2uff = UFF sig
    const double uff2mpmc = 1.0/mpmc2uff; // UFF sig * uff2mpmc = mpmc sig (the RIGHT sigma for LJ)
    const double ATM2REDUCED = 0.0073389366; // atm -> K/A^3
    const double kg2em = 9.10938291e-31; // kg -> electron mass in kg
    const double E2REDUCED = 408.7816; // e -> sqrt(K*A)
    const double TORQUE2REDUCED = kb * 1e-30 * 1e20; // K -> kg A^2 / fs^2
    const double FORCE2REDUCED = kb * 1e-30 * 1e20; // K/A -> kg A/fs^2
    const double DEBYE2SKA = 85.10597636; // debye to ? MPMC reduced
    const double JL2ATM = 0.00986923297; // J/L to atm
    const double A32L = 1e-27; // A^3 to liters.
    const double KA32ATM = 136.2526912069476; // this times K/A^3 = atm
    const double K2KJMOL = kb*NA/1000; // K -> kJ/mol
    const double HBARC = 22898848.135746032; // in K*A
    const double vand2mpmc = 0.14818471127642288; // au^3 * this = A^3
    const double eA2D = 1./0.20819434; // eA * this = Debye; or eA^2 * this = Debye*A, etc.
    const double au2D = 2.5411968777103207; // au * this = Debye
    const double K2Eh = 1.0/3.1577513e5;//   0.0000032; // K * this = Hartrees
    const double bohr = 0.529177; // Bohr radius a_B in Angstroms


    string jobname="default_jobname";
    string mode; // "mc" or "md"
    int_fast8_t checkpoints_option=0; // enables checkpoints for debuggin
    int_fast8_t ensemble;
    string ensemble_str;
    //int_fast8_t movetype;
    string atom_file = "<none>"; // input atoms .pdb file
    string output_traj="traj.xyz"; // system trajectory in xyz
    string output_traj_pdb="traj.pdb"; // system trajectory in pdb
    string output_traj_movers_pdb="traj_movers.pdb"; // system traj (only movers) in pdb
    string restart_pdb="restart.pdb"; // a file to re-kick an unfinished run
    string restart_pdb_bak="restart.pdb.bak"; // backup of restart file in case job halts while writing.
    string thermo_output="thermo.dat"; // a file for all thermodynamic info
    string output_histogram="histogram.dx"; // histogram information, viewable in VMD
    string dipole_output="dipoles.dat"; // only used when polarization is on.
    string molec_dipole_output="molec_dipoles.dat"; // molecular dipole and system dipole list
    string restart_mov_pdb="restart_movables.pdb"; // a restart file with only movable molecules to save i/o
    string frozen_pdb="frozen.pdb"; // a pdb of frozen atoms that is made at startup
    string inputfile = ""; // the input file the user used.
    int_fast8_t potential_form = POTENTIAL_LJ; // "lj", "ljes", "ljespolar", "phast2" models for potential
    vector<string> sorbate_name; // e.g. h2_bssp, h2_bss, co2*, co2, co2_trappe, c2h2, etc.
    vector<double> sorbate_fugacity; // holds the fugacities for multi-sorbate gases.
    vector<int> sorbate_dof; // holds degrees of freedom for sorbates
    int_fast8_t methane_nist_fugacity=0; // option for using fitted NIST data for Methane P -> f mapping
    int_fast8_t xyz_traj_option=1; // option for xyz trajectory, default off
    int_fast8_t xyz_traj_movers_option=1; // option for smaller xyz traj (with only movers)
    int_fast8_t pdb_traj_option=0; // option to write PDB trajectory . default on
    int_fast8_t pdb_bigtraj_option=0;// option to write trajectory WITH frozen atoms (though frozen.pdb gets written at startup)
    int_fast8_t dipole_output_option=1; // for dipole output (polar only)
    int_fast8_t com_option=0; // enables computation of center-of-mass and logs in output_traj
    int_fast8_t rotate_option=1; // MC ONLY: can deactivate rotates if wanted.
    int_fast8_t draw_box_option=1; // option to draw the box for visualization in restart.pdb
    int_fast8_t rd_lrc=1; // long range corrections for LJ RD
    int_fast8_t ewald_es=1; // ewald method for electrostatic potential calculation.
    int_fast8_t pdb_long=0; // on would force long coordinate/charge output
    int_fast8_t dist_within_option=0; // a function to calculate atom distances within a certain radius of origin
    string dist_within_target; // the atom to find in above option
    double dist_within_radius; // the radius within which to search from origin
    int_fast8_t histogram_option = 0; // output histogram data which can be plotted in VMD
    int_fast8_t autocenter = 1; // center all atoms about origin automatically. can opt out of it.
    int_fast8_t ac_x = 1;
    int_fast8_t ac_y = 1;
    int_fast8_t ac_z = 1; // x,y,z optional centering
    int_fast8_t restart_mode = 0; // option to restart job automatically (by searching for restart.pdb)
    int_fast8_t no_zero_option = 0; // option to disallow zero sorbates in the simulation. default off.
    int_fast8_t simulated_annealing = 0; // sim. ann.
    int_fast8_t flexible_frozen = 0; // enable flexible frozen molecules (e.g. MOFs, porous crystals)
    double sa_target = 0.0; // target temperature for annealing.
    double sa_schedule = 0.9999; // T-change factor for annealing.
    double free_volume=0; // for excess adsorption calculation, A^3. must be user-input
    int fugacity_single=0; // set for single-sorbate fugacity calculation at startup.
    string fugacity_single_sorbate; // the sorbate molecule to get fugacity of. h2/n2/co2/ch4
    int co2_fit_fugacity = 0; // option to use Luci's fitting method for self-consistent CO2 f-fit

    int_fast8_t feynman_hibbs = 0;
    int fh_order = 4;

    // DEFAULT ELEMENT/SITE PARAMETERS
    map <string,double> masses; // mass database for defaults.
    map <string,double> sigs; // LJ sigmas database for defaults. (mostly UFF). Defined below
    map <string,double> eps; // LJ epsions database for defaults. (mostly UFF). Defined below
    map <string,double>UFF4MOFsigs; // UFF4MOF sigma params. http://pubs.acs.org.ezproxy.lib.usf.edu/doi/pdf/10.1021/acs.jctc.6b00664
    map <string,double> phast2_c6;
    map <string,double> phast2_c8;
    map <string,double> phast2_c10;
    map <string,double> phast2_sigs;
    map <string,double> phast2_eps;
    map <string,double> phast2_polar; // phast2 defaults
    map <string,double> polars; // polarizability database for defaults. Mostly vanD. Defined below
    map <string,double> elements; // H:1 ; He:2 ; etc.
    map <string,double> radii; // VDW radii of elements
    map <string,double> UFF_bonds; // UFF equilibrium bond-lengths in A
    map <string,double> UFF_angles; // UFF theta equilibrium angles, in degrees
    map <string,double> UFF_Z; // UFF Effective charge Z
    map <string,double> UFF_torsions; // UFF torsion angle barriers, kcal/mol
    map <string,double> UFF_electroneg; // UFF electronegativity, in eV
    map <string,double> OPLS_sig; // OPLS sigma for LJ
    map <string,double> OPLS_eps; // OPLS epsilons for LJ

    int lj_uff=0; // 1 would default all atoms to UFF LJ parameters (override the input)
    int polars_vand=0; // 1 would defaul all atoms to van Duijnen polarizablitiy parameters

    double total_energy=0.0; // for MC NVE, in K, user defined
    double volume; // in A^3
    double temp=0.0; //273.15; // in K
    double prevtemp = 0.0; // previous temp for NVT MD thermostat
    double pres=1.0; // in atm
    double volume_change=0.25; // a factor used in volume change BF, mpmc default 0.25
    double vcp_factor=1.0; // a factor used in probability for volume change. this / num_sorbates is good per Frenkel
    double displace_factor=1.0; // up to +- this number in A
    double insert_factor=0.5; // probability to do insert or delete (instead of displace/rotate) in uvt
    // DEPRECATED double rotate_prob=0.5; // prob to rotate instead of displace when displace/rotate is selected

    double bias_uptake =0; // to accelerate uVT MC. User-defined. This will be converted to N before running MC
    string bias_uptake_unit="n"; // units for bias. Default N_movables
    int_fast8_t bias_uptake_switcher=0;
    int scale_charges=0; // option to scale charges
    double scale_charges_factor; // multiply by this to get new charges for system.


    double rotate_angle_factor=360; // 0 -> this number to rotate if rotate selected
    int stepsize=1; // obvi
    long int finalstep=-1; // user defined for MC. Will error-out if not given in MC
    int  mc_corrtime=1000; // default 1k cuz I used that a lot for mpmc research
    int_fast8_t mc_pbc=1; // PBC in monte carlo, default on
    int currentprotoid=0; // for getting fugacity for the boltzmann factor.
    int step_offset=0; // a parameter used to change the step output in the output files (e.g. after a restart)
    int readinxyz=0; // option to read an XYZ file for input instead of PDB

    // MD STUFF
    int  md_corrtime=50; // user defined for MD
    int_fast8_t md_pbc=1; // PBC in molecular dynamics. default on.
    int_fast8_t md_rotations=1; // MD only, rotational motion (of molecules) on
    int_fast8_t md_translations=1; // MD only, translation motion on
    int_fast8_t md_manual_init_vel=0; // flag for user-defined initial velocities; default off
    double md_init_vel=0.; //  A / fs. User can set.
    int zero_init_vel_flag = 1; // for VACF calculation to be non-zero when v(0) = 0
    double md_dt=0.1, md_ft=10000; // MD timestep and final time, in fs
    int_fast8_t md_mode = MD_MOLECULAR; // default is to keep molecules rigid (bonded)
    int_fast8_t integrator = INTEGRATOR_VV; // velocity verlet is default
    double md_initial_energy_NVE = 0; // NVE first Newtonian energy, for measuring integrator error over time; in K.
    double md_NVE_err = 0; // delta(total E) in kJ/mol
    double md_thermostat_freq = 0.05; // a value used to calculate probability of a heat-bath collision with molecule i; Frenkel uses 0.01 and 0.001 as examples; but no matter what, a boltzmann distribution is generated
    double md_thermostat_probab = md_thermostat_freq * exp(-md_thermostat_freq * md_dt);
    int md_insert_attempt=20; // uVT MD. Number of timesteps to try insert/delete. Default every 20 steps.
    int md_external_force = 0; // option for constant external force in MD
    int md_external_force_freq = 1; // apply external force every N steps
    double external_force_vector[3] = {0,0,0}; // Fx,Fy,Fz stored in K/A.
    double lagrange_multiplier = 0; // used for Nose-Hoover NVT thermostat. Units 1/fs
    double NH_Q = 0; // used for Nose-Hoover also. Units K*fs^2
    double NH_Q_scale = 1.0; // multiplier for changing the default Q by user
    int thermostat_type = THERMOSTAT_NOSEHOOVER; // thermostat type for NVT temperature fixture.
    int user_Q = 0; // flag for user defined Q parameter (absolute Q, not scaled from default)
    int frame = 0; // frame for writing trajectory
    double DOF = 0; // total degrees of freedom in system


    map <string,double> charge_override;
    map <string,double> sig_override;
    map <string,double> eps_override; // feature for overriding preset LJ params (for developing LJ models). 0.0 are defaults which will be overwritten if option is used. sig=A; eps=K; charge=e

    int total_atoms=0; // actual sites, not "atoms" persay
    int initial_sorbates=0.0; // for safekeeping to calculate chemical potential in uVT
    double initial_energy=0.0; // "" ""

    // Ewald (for ES)
    double ewald_alpha; // =3.5/cutoff; Really, sqrt(alpha), by Ewald formula.
    // i have also seen 2.5 / r_c for this quantity (Rapaport, Art of M.D.)
    double ewald_kmax = 7; // suitable for most cases.
    //double** ewald_k; // holds 3D k-space vectors for Ewald summation in Force calc for MD.
    // actually its faster to make on-the-fly
    int ewald_num_k; // number of Ewald k vectors stored in ewald_k
    int kspace_option=1; // default on; option to include k-space contribution to FORCES in md

    // Wolf (for polarization)
    //int polar_iterative=1; // turn iterative on. If off, will just do one iteration of dipole calc and get polar energy
    double polar_wolf_alpha = 0.13;
    double polar_damp = 2.1304;
    double polar_gamma = 1.03;
    int polar_max_iter = 4;
    double polar_rmin = 0; // minimum polarizable distance between atoms, for ranking.
    double **B_matrix, C_matrix[3][3];
    double **A_matrix;
    double **A_matrix_full; // takes more memory but computations are faster
    int full_A_matrix_option = 1; // option to enable the full A matrix for polarization
    double polar_precision=0; // dipole precision required during iterative routine
    int iter_success=0; // flag for polarization iteration failure (importance for acceptance of moves!)
    int_fast8_t polar_rrms =0;
    double dipole_rrms = 0.0;
    int_fast8_t polar_gs_ranked = 1;
    int_fast8_t polar_gs = 0;
    int_fast8_t polar_palmo = 1;
    int_fast8_t polar_pbc = 1; // default periodic polar
    //int thole_total_atoms = 0;

    int calc_pressure_option=1; // default on for NVT (switches off if not NVT);  option in MD to calculation pressure via f.dot.r
    double fdotr_sum=0;

    int_fast8_t all_pbc=1;
    int_fast8_t auto_reject_option=1; // enables/disables
    double auto_reject_r=0.76; // Angstroms. If r < this value for any relevant pair, MC will auto-reject a move immediately
    int_fast8_t auto_reject=0; // on or off (for an individual step!). will go on if auto_reject_r is triggered
    int rejects=0; // counter

    int manual_cutoff=0; // on/off for user-defined pair-interaction cutoff in A.
    double manual_cutoff_val=0; // in A

    int gpu=0; // OPTION FOR GPU CALCULATIONS (MD only)
    int device_block_size = 256; // may play with this to see how it changes perf.

    int crystalbuild=0; // option to dynamically build a crystal box to a supercell
    int crystalbuild_x=1, crystalbuild_y=1, crystalbuild_z = 1; // duplication # in each dim.
    int crystalbuild_includemovers=0; // option to include movable molecules in the crystal builder. default off.
    int charge_sum_check = 1; // option to check the total system charge before simulation. Default on.

    int fragmaker=0; // option to create fragments at startup.
    int numfrags=0; // number of fragments to create in fragmentMaker function
    vector<int> fragsize = {250}; // num. of atoms in a frag, default
    double frag_bondlength = 2.1; // Angstroms, default.

    int write_lammps = 0; // option to write out LAMMPS input files

    /* SINGLE-POINT OPTIONS */
    int user_charge=0; // molecular charge for single point calc's

    /* OPTIMIZATION OPTIONS */
    double bondlength = 1.9; // for bonding MD, default
    double opt_error = 0.005; // error, in kcal/mol for convergence
    int input_structure_FF = 0; // option to use the input atomic structure for equilibrium bondlength, angle and dihedral parameters. Default off (i.e. UFF/UFF4MOF is used)
    int opt_step_limit = 10000; // limit for convergence steps
    int opt_mode = OPTIMIZE_SD; // steepest descent style optimization as default
    int opt_bonds = 1; // option to include bonding energy/gradients
    int opt_angles = 1; // "" angles ""
    int opt_dihedrals = 1; // "" dihedrals ""
    int opt_LJ = 1; // "" non-bond LJ ""
    int opt_ES = 1; // "" non-bond electrostatics

    struct UniqueBond {
      int mol, atom1, atom2;
      double  value; // indices of molecule + atoms of bond
      double BO, rij, kij, alpha, Dij;
    };
    vector<UniqueBond> uniqueBonds; // holds all unique bonds
    struct UniqueAngle {
      int mol, atom1, atom2, atom3;
      double value;
      double rij, rjk, theta_ijk, C2, C1, C0; // rik, K_ijk;
      double t1,t2,t3;
    };
    vector<UniqueAngle> uniqueAngles; // holds all unique 3-atom angles
    struct UniqueDihedral {
      int mol, atom1, atom2, atom3, atom4;
      double value;
      double phi_ijkl, vjk, n;
    };
    vector<UniqueDihedral> uniqueDihedrals; // holds all unique 4-atom dihedrals.
    struct UniqueImproper {
      int mol, atom1, atom2, atom3, atom4;
      double C0, C1, C2, k_ijkl, value;
    };
    vector <UniqueImproper> uniqueImpropers;

    struct UniqueLJNonBond {
      int mol, atom1, atom2;
      double sig, eps;
    };
    vector<UniqueLJNonBond> uniqueLJNonBonds; // holds all unique non-bonded pair interactions (no cutoff)
    struct UniqueChargeNonBond {
      int mol, atom1, atom2;
      double chargeprod;
    };
    vector <UniqueChargeNonBond> uniqueChargeNonBonds;

    int num_fu = 0; // number of formula units (e.g. of the MOF)

    // OpenMP omp
    int openmp_threads = 0; // parallel OpenMP feature. on if != 0.

#ifdef SYCL
    sycl::queue q {sycl::gpu_selector_v, sycl::property::queue::in_order()};
#endif

    // TIMING
    double time_elapsed=0;
    double sec_per_step=0;
    std::chrono::steady_clock::time_point begin_steps;
    std::chrono::steady_clock::time_point end;
};

class Pbc {
  public:
    Pbc();

    double x_length, y_length, z_length; // for moving molecules back into box on other side, computing in calcBoxVertices
    double x_min,x_max,y_min,y_max,z_min,z_max;
    double basis[3][3];
    double reciprocal_basis[3][3];
    double cutoff=0.; // to truncate long-range interactions
    double mincutoff=2.55; // to neglect close-range interactions (in Single-Point calc)
    double volume, inverse_volume, old_volume;
    double a=0, b=0, c=0, alpha=0, beta=0, gamma=0;
    double box_vertices[8][3];
    double A[6], B[6], C[6], D[6]; // these are coefficients for plane equations for PBC
    /* structure of box_points
0 : -x, -y, -z
1 : -x, -y, +z
2 : -x, +y, -z
3 : -x, +y, +z
4 : +x, -y, -z
5 : +x, -y, +z
6 : +x, +y, -z
7 : +x, +y, +z
*/

    double maxx=0,maxy=0,maxz=0,minx=0,miny=0,minz=0;
    double lengthx=0, lengthy=0, lengthz=0;

    void printBasis() {
      printf("\n:: --- Box (basis) information --- ::\n");
      printf(":: basis1 %.5f %.5f %.5f\n", basis[0][0], basis[0][1], basis[0][2]);
      printf(":: basis2 %.5f %.5f %.5f\n", basis[1][0], basis[1][1], basis[1][2]);
      printf(":: basis3 %.5f %.5f %.5f\n", basis[2][0], basis[2][1], basis[2][2]);
      printf(":: Basis vectors: { a = %9.5f; b = %9.5f; c = %9.5f }\n", a, b,c);
      printf(":: Basis angles:  { α = %9.5f; β = %9.5f; γ = %9.5f }\n", alpha,beta,gamma);
      printf(":: Box vertices ::\n");
      for (int n=0; n<8; n++)
        printf("   -> %i : %9.5f %9.5f %9.5f\n", n, box_vertices[n][0], box_vertices[n][1], box_vertices[n][2]);
      printf(":: PBC Cutoff = %.5f\n", cutoff);
      for (int n=0; n<6; n++) {
        printf(":: Plane %i equation :: %.5fx + %.5fy + %.5fz + %.5f = 0\n",
            n, A[n], B[n], C[n], D[n]);
      }
      printf(":: x_length = %.5f; y_length = %.5f; z_length = %.5f\n", x_length, y_length, z_length);
      if (alpha == 90 && beta == 90 && gamma == 90) { // these don't get calculated or used for weird (non 90-90-90) unit cells
        printf(":: x_max = %.5f; y_max = %.5f; z_max = %.5f\n", x_max, y_max, z_max);
        printf(":: x_min = %.5f; y_min = %.5f; z_min = %.5f\n", x_min, y_min, z_min);
      }
      printf(":: Volume = %.5f A^3\n",volume);
      printf(":: --- End box information --- ::\n\n");
    }

    void calcPlane(int p1index, int p2index, int p3index, int planeIndex) { // 3 points define a plane.
      double vector1[3], vector2[3];

      // 1) get 3 points (indexes for box vertices provided in arguments)
      // 2) make 2 planar vectors AB, AC
      for (int n=0; n<3; n++) {
        vector1[n] = box_vertices[p2index][n] - box_vertices[p1index][n];
        vector2[n] = box_vertices[p3index][n] - box_vertices[p1index][n];
      }

      // 3) calculate normal vector to the plane
      double* normal = crossprod(vector1, vector2);

      // 4) plane equation is thus defined
      A[planeIndex] = normal[0];
      B[planeIndex] = normal[1];
      C[planeIndex] = normal[2];
      D[planeIndex] = -dddotprod(normal,box_vertices[p1index]);
      // Thus the plane equation is Ax + By + Cz + D = 0
    }

    void calcPlanes() {
      /* i drew a cube :-)
         The A[6],B[6],C[6],D[6] arrays will be used to make plane equations
         2 /------------/ 6     p0 :   0123 plane (-x)
         /|   p3      /|       p1 :   4567 plane (+x)
         / |          / |       p2 :   0145 plane (-y)
         3 |------------|7 |   p1  p3 :   2367 plane (+y)
         |  |         |  |       p4 :   0246 plane (-z) (not shown)
         p0    |  |---------|--| 4     p5 :   1357 plane (+z) (not shown)
         | / 0  ___   |  /
         |/    /p2/   | /        The vertices are defined in box_vertices[8][3].
         1 |____________|/ 5       3 points define a plane, so I'll use the first 3 for the above planes


*/

      // 3 points and plane index
      // quite sure that the plane NEVER differs if a different set of 3 points is used (even for triclinic cells)
      // so it's safe to just pick the first 3 points of the plane.
      calcPlane(0,1,2,0);
      calcPlane(4,5,6,1);
      calcPlane(0,1,4,2);
      calcPlane(2,3,6,3);
      calcPlane(0,2,4,4);
      calcPlane(1,3,5,5);
    }

    void calcVolume() {
      double newvolume;
      newvolume =  basis[0][0]*(basis[1][1]*basis[2][2] - basis[1][2]*basis[2][1]);
      newvolume += basis[0][1]*(basis[1][2]*basis[2][0] - basis[1][0]*basis[2][2]);
      newvolume += basis[0][2]*(basis[1][0]*basis[2][1] - basis[1][1]*basis[2][0]);
      volume = newvolume;
      inverse_volume = 1.0/volume;
    }

    void calcCutoff() {
      if (cutoff != 0.) return; // mpmc only changes the cutoff if it's nonzero
      double MAXVALUE = 1e40;
      int MAX_VECT_COEF = 5;
      int i, j, k, p;
      double curr_mag;
      double short_mag = MAXVALUE;
      double curr_vec[3];
      if ( volume <= 0 ) cutoff = MAXVALUE;

      // smallest vector problem
      for ( i=-MAX_VECT_COEF; i<=MAX_VECT_COEF; i++ ) {
        for ( j=-MAX_VECT_COEF; j<=MAX_VECT_COEF; j++ ) {
          for ( k=-MAX_VECT_COEF; k<=MAX_VECT_COEF; k++ ) {
            if ( i == 0 && j == 0 && k == 0 ) continue;
            for ( p = 0; p < 3; p++ )
              curr_vec[p] = i*basis[0][p] + j*basis[1][p] + k*basis[2][p];
            curr_mag = sqrt(
                (curr_vec[0] * curr_vec[0]) +
                (curr_vec[1] * curr_vec[1]) +
                (curr_vec[2] * curr_vec[2])
                     );
            if ( curr_mag < short_mag ) short_mag = curr_mag;
          }
        }
      }
      cutoff = 0.5*short_mag;
    }

    void calcRecip() {
      // assumes volume and inverse_volume are already calc'd
      reciprocal_basis[0][0] = inverse_volume*(basis[1][1]*basis[2][2] - basis[1][2]*basis[2][1]);
      reciprocal_basis[0][1] = inverse_volume*(basis[0][2]*basis[2][1] - basis[0][1]*basis[2][2]);
      reciprocal_basis[0][2] = inverse_volume*(basis[0][1]*basis[1][2] - basis[0][2]*basis[1][1]);

      reciprocal_basis[1][0] = inverse_volume*(basis[1][2]*basis[2][0] - basis[1][0]*basis[2][2]);
      reciprocal_basis[1][1] = inverse_volume*(basis[0][0]*basis[2][2] - basis[0][2]*basis[2][0]);
      reciprocal_basis[1][2] = inverse_volume*(basis[0][2]*basis[1][0] - basis[0][0]*basis[1][2]);

      reciprocal_basis[2][0] = inverse_volume*(basis[1][0]*basis[2][1] - basis[1][1]*basis[2][0]);
      reciprocal_basis[2][1] = inverse_volume*(basis[0][1]*basis[2][0] - basis[0][0]*basis[2][1]);
      reciprocal_basis[2][2] = inverse_volume*(basis[0][0]*basis[1][1] - basis[0][1]*basis[1][0]);
    }


    void calcCarBasis() {
      // this function is called if normal basis is supplied by user
      a = sqrt(dddotprod(basis[0], basis[0]));
      b = sqrt(dddotprod(basis[1], basis[1]));
      c = sqrt(dddotprod(basis[2], basis[2]));
      alpha = 180.0/M_PI*acos( dddotprod(basis[1],basis[2]) / sqrt( dddotprod(basis[1], basis[1]) * dddotprod(basis[2], basis[2]) ));
      beta = 180.0/M_PI*acos( dddotprod(basis[2],basis[0]) / sqrt( dddotprod(basis[0], basis[0]) * dddotprod(basis[2], basis[2]) ) );
      gamma = 180.0/M_PI*acos( dddotprod(basis[0],basis[1]) / sqrt( dddotprod(basis[1], basis[1]) * dddotprod(basis[0], basis[0]) ) );
    }

    void calcNormalBasis() {
      // this was somewhat helpful..
      // http://lammps.sandia.gov/doc/Section_howto.html
      double b0[3] = {0,0,0};
      double b1[3] = {0,0,0};
      double b2[3] = {0,0,0};

      b0[0] = a;
      b0[1] = b*cos(M_PI/180.0 * gamma);
      b0[2] = c*cos(M_PI/180.0 * beta);

      b1[0] = 0;
      b1[1] = b*sin(M_PI/180.0 * gamma);
      b1[2] = ( (b*c*cos(M_PI/180.0*alpha) ) - (b0[1]*b0[2]) )/b1[1];

      b2[0] = 0;
      b2[1] = 0;
      b2[2] = sqrt( c*c - b0[2]*b0[2] - b1[2]*b1[2] );

      // I'm transposing it manually
      basis[0][0] = b0[0];
      basis[0][1] = b1[0];
      basis[0][2] = b2[0];

      basis[1][0] = b0[1];
      basis[1][1] = b1[1];
      basis[1][2] = b2[1];

      basis[2][0] = b0[2];
      basis[2][1] = b1[2];
      basis[2][2] = b2[2];

    }

    void calcBoxVertices() {
      // calculates the 3D points that encompass the crystalline simulation box.
      int i,j,k,p,q,count=0;
      //int box_labels[2][2][2];
      double box_occupancy[3];
      double box_pos[3];

      // draw the box points
      for(i = 0; i < 2; i++) {
        for(j = 0; j < 2; j++) {
          for(k = 0; k < 2; k++) {

            /* box coords */
            box_occupancy[0] = ((double)i) - 0.5;
            box_occupancy[1] = ((double)j) - 0.5;
            box_occupancy[2] = ((double)k) - 0.5;

            for(p = 0; p < 3; p++) {
              for(q = 0, box_pos[p] = 0; q < 3; q++) {
                box_pos[p] += basis[q][p]*box_occupancy[q];
              }
            }

            for (int n=0; n<3; n++)
              box_vertices[count][n] = box_pos[n]; // box_points[0 -> 7] will be defined.

            count++;
          } // for k
        } // for j
      } // for i

      x_length = box_vertices[5][0] - box_vertices[1][0]; // box lengths based on the front-left corner of box
      y_length = box_vertices[3][1] - box_vertices[1][1]; // kind of crude way but I think it's foolproof..
      z_length = box_vertices[1][2] - box_vertices[0][2];
    }

    void calcMaxMin() {
      // re-initialize maximums and minimums
      maxx=maxy=maxz=minx=miny=minz=0;
      for (int n=4; n<=7; n++) if (box_vertices[n][0] > maxx) maxx = box_vertices[n][0];
      for (int n=0; n<=3; n++) if (box_vertices[n][0] < minx) minx = box_vertices[n][0];

      for (int n=2; n<=3; n++) if (box_vertices[n][1] > maxy) maxy=box_vertices[n][1];
      for (int n=6; n<=7; n++) if (box_vertices[n][1] > maxy) maxy=box_vertices[n][1];
      for (int n=0; n<=1; n++) if (box_vertices[n][1] < miny) miny = box_vertices[n][1];
      for (int n=4; n<=5; n++) if (box_vertices[n][1] < miny) miny = box_vertices[n][1];

      for (int n=1; n<=7; n+=2) if (box_vertices[n][2] > maxz) maxz = box_vertices[n][2];
      for (int n=0; n<=6; n+=2) if (box_vertices[n][2] < minz) minz = box_vertices[n][2];

      lengthx = maxx-minx;
      lengthy = maxy-miny;
      lengthz = maxz-minz;

    }

};

Pbc::Pbc() {}

class Stats {
  public:
    Stats();

    int MCstep=0, MCcorrtime_iter; // keeps track of steps and coortimes for averages.
    double MDtime=0; // the time in fs of MD simulation
    int MDstep; // time step (integer) in MD
    bool MCmoveAccepted;
    double MCeffRsq; // for calculating Monte Carlo efficiency, roughly, based on successful displaces

    int_fast8_t radial_dist = 0; // default is no radial distribution
    int_fast8_t radial_exclude_molecules = 1; // option to exclude intramolecular distances from g(r). default on
    string radial_file = "radial_distribution.dat"; // default filename for output.
    double radial_bin_size = 0.1; // bin counts will be considered for this range in A
    double radial_max_dist = 10.0; // maximum r to consider in rad. dist.
    vector<vector<long unsigned int>> radial_bins; // holds the counters for each g(r)
    vector<string> radial_centroid, radial_counterpart; // the two atoms to get distance between, user def.

    double insert_bf_sum = 0; // insert boltzmanns added up in boltzmann.cpp
    double remove_bf_sum = 0; // ...
    double displace_bf_sum = 0;
    double volume_change_bf_sum = 0;

    int insert_accepts = 0;
    int insert_attempts=0;// Counters for successful moves. uVT only
    int remove_accepts = 0;
    int remove_attempts=0;// uVT only
    int displace_accepts = 0;
    int displace_attempts=0;
    int volume_change_accepts = 0;
    int volume_attempts=0;// NPT only
    int total_accepts=0;
    int total_attempts=0;

    double ar_tot=0, ar_ins=0, ar_rem=0, ar_dis=0, ar_vol=0; // BF acceptance ratios
    double ins_perc=0, rem_perc=0, dis_perc=0, vol_perc=0; // BF percentage of moves

    double bf_avg, ibf_avg, rbf_avg, dbf_avg, vbf_avg;

    int count_movables = 0; // this is the SORBATE MOLECULES, e.g. 2H2 means 2, not 4
    vector<int> movids; // holds the internal IDs of movable molecules (in system.molecules)
    int count_frozens = 0; // frozen ATOMS, not molecules (which is normally just 1)
    int count_frozen_molecules=0; // frozen MOLECULES; normally 1

    struct obs_t { // observable types
      string name;
      double counter=0.0;
      double value=0;
      double average=0;
      double sd=0;

      void calcNewStats() { // gets new stats based on new val
        // the assumption here is that the new val was already calculated and provided (in "value")
        double x = value;
        double prevavg = average;
        double prevsd = sd; //printf("counter %f\n",obs.counter);
        counter = counter+1.0; //printf("counter %f\n",obs.counter);
        average = ((counter-1.0)*average + x)/counter;
        double operand =  prevsd*prevsd + prevavg*prevavg - average*average +((x*x - prevsd*prevsd - prevavg*prevavg)/counter);
        (operand > 0) ? sd = sqrt( operand ) : sd = 0;
      }

      // these are the instances of the "observables type" obs_t.
      // i.e. all the quantities of interest which can be averaged and dealt with.
    } Nsq,NU,qst,qst_nvt,
           rd,es,polar,bonded, // all energies in K unless otherwise stated
           potential,potential_sq,
           kinetic, kinetic_sq, avg_v,
           EquipartitionK,
           totalE, totalE_sq,
           Klin, Krot, Ulin, Urot, // linear (translational) and rotational energies
           lj_lrc, lj_self_lrc, lj, // lj_self_lrc is really just "self" energy for LJ potential.
           es_self, es_real, es_recip,
           tt, tt_lrc, tt_self,
           Ustretch, Uangles, Udihedrals, UintraLJ, UintraES,  // bonded energies in K
           chempot,totalmass, frozenmass,
           pressure,temperature,fdotr_sum,
           dist_within, volume, z, // z = PV/nRT
           Q, polar_iterations, heat_capacity; // Q = partition func.

    const int max_sorbs=10;
    vector<obs_t> wtp = vector<obs_t>(max_sorbs);
    vector<obs_t> wtpME = vector<obs_t>(max_sorbs);
    vector<obs_t> Nmov = vector<obs_t>(max_sorbs);
    vector<obs_t> movablemass = vector<obs_t>(max_sorbs);
    vector<obs_t> density = vector<obs_t>(max_sorbs);
    vector<obs_t> selectivity = vector<obs_t>(max_sorbs);
    vector<obs_t> excess = vector<obs_t>(max_sorbs);
    vector<obs_t> diffusion = vector<obs_t>(max_sorbs);  // from MSD
    vector<obs_t> msd = vector<obs_t>(max_sorbs);
    vector<obs_t> vacf = vector<obs_t>(max_sorbs);
    vector<obs_t> diffusion_vacf = vector<obs_t>(max_sorbs); // from VACF
    //vector<obs_t> vacf_init = vector<obs_t>(max_sorbs); // VACF at t=0 for normalizing
};

Stats::Stats() {}

// contains information about an individual pair marked by i,j,k,l
class Pair {
  public:
    Pair();
    double r;
    double prev_r;
    double d[3];
    double prev_d[3];
    int recalculate = 1; // a flag to queue recalculation of energies
    double eps = 0; // LJ param, mixing rule'd
    double sig = 0; // LJ param, mixing rule'd
    double rd_energy=0;
    double lj=0;
    double lj_lrc=0;
    double es_energy=0;
    double pol_energy=0;
    double fdotr=0; // F.r dot prod. Needed to get emergent pressure in MD NVT

};
Pair::Pair() {}


// stores variables to return to, if move rejected, or for checkpointing.
class Last {
  public:
    Last();
    double Nsq,NU,qst,qst_nvt,rd,es,polar,potential,potential_sq,volume,z,
           lj_lrc,lj_self_lrc,lj,es_self,es_real,es_recip,chempot,totalmass,
           frozenmass,pressure,temperature, fdotrsum, dist_within, csp, diffusion;

    int total_atoms, thole_total_atoms;

    int max_sorbs = 10;
    vector<double> wtp = vector<double>(max_sorbs);
    vector<double> wtpME = vector<double>(max_sorbs);
    vector<double> Nmov = vector<double>(max_sorbs);
    vector<double> movablemass = vector<double>(max_sorbs);
    vector<double> density = vector<double>(max_sorbs);
    vector<double> selectivity = vector<double>(max_sorbs);
    vector<double> excess = vector<double>(max_sorbs);
};

Last::Last() {}

class Atom {
  public:
    Atom();
    //Atom(const Atom& rhs) { /* for cloning */ }
    //Atom& operator=(const Atom& rhs) {};
    string name; // element or label, e.g. H or H2G
    string mol_name; // molecule name that the atom belongs to
    int_fast8_t frozen; // movable/frozen (0 or 1)
    int mol_PDBID; // the molecule's PDBID that this atom belongs to
    double mass=0.0; // mass, amu
    double eps=0.0; // LJ param in K
    double sig=0.0; // LJ param in A -- the real sigma, not r_m (as in UFF)
    double polar=0.0; // polarizability in A^3
    double C=0.0; // charge stored in reduced units sqrt(KA), input as elementary charge
    double V=0.0; // potential energy in K
    //double K=0.0; // kinetic energy in K
    //double E=0.0; // total energy in K
    // Tang-Toennies params.
    double c6=0,c8=0,c10=0;

    int PDBID; // the atom's PDBID (from input)
    double rank_metric;  // for polarization sorting

    double pos[3] = {0,0,0};
    //double prevpos[3] = {0,0,0};
    double force[3] = {0,0,0};
    double vel[3] = {0,0,0};
    double ov[3] = {0,0,0};
    double original_vel[3] = {0,0,0};
    double torque[3] = {0,0,0};
    double dip[3] = {0,0,0};
    double newdip[3] = {0,0,0};
    double olddip[3] = {0,0,0};
    double efield[3] = {0,0,0};
    double efield_self[3] = {0,0,0};
    double efield_induced[3] = {0,0,0};
    double efield_induced_change[3] = {0,0,0};
    //double energy_grad[3] = {0,0,0};
    double dipole_rrms=0;
    double md_velx_goal=0;

    /*vector<double> force = vector<double>(3); // force, K / A */ // old, slower way to store 3-value vectors.

    string UFFlabel; // the UFF-style label for this atom.
    vector<int> bonds; // <IDs of bonded atoms>

    void calc_vel_verlet(double dt, int nh, double lm) {
      double a;
      for (int n=0; n<3; n++) {
        if (nh) ov[n] = vel[n]; // NH only
        a = force[n]*KA2AFS2/mass;
        if (nh) a -= lm*vel[n];
        vel[n] += 0.5*dt*a; // that's where VV comes into play. 1/2 * (a - prev_a)
      }
    }

    // normal, for RK4
    void calc_vel(double dt, int nh, double lm) {
      double a;
      for (int n=0; n<3; n++) {
        a = force[n]*KA2AFS2/mass;
        if (nh) a += lm*vel[n];
        vel[n] += a*dt;
      }
    }

    void calc_vel_VV_NH_final(double dt, double lm) {
      for (int n=0; n<3; n++) {
        vel[n] = (vel[n] + 0.5*dt*force[n]*KA2AFS2/mass)/(1.0 + 0.5*dt*lm);
      }
    }

    void calc_pos(double dt) { // by velocity verlet
      for (int n=0; n<3; n++) pos[n] +=  vel[n]*dt; // + 0.5*acc[n] * dt * dt;
    }

    void calc_pos_VV_NH(double dt, double lm) {
      double a;
      for (int n=0; n<3; n++) {
        a = force[n]*KA2AFS2/mass;
        pos[n] += vel[n]*dt + 0.5*(a - lm*vel[n])*dt*dt;
      }
    }

    /* for debugging */
    void printAll() {
      printf("atom (PDBID %i) %s on molecule %s (PBDID %i) frozen= %i \n -----> m = %f amu; eps = %f K; sig = %f A; alpha = %f A^3; q = %f e\n", PDBID, name.c_str(), mol_name.c_str(), mol_PDBID, frozen, mass, eps, sig, polar, C/408.7816);
    }
};

Atom::Atom() {}


class Molecule {
  public:
    Molecule();
    vector<Atom> atoms; // vector that holds this molecule's atoms
    int PDBID; // the molecule's PDBID (from input)
    string name; // the molecule name/label (from input), e.g. H2 or MOF
    int_fast8_t frozen; //0 or 1
    // arrays are way faster than vectors.
    double force[3] = {0,0,0};
    double torque[3] = {0,0,0};
    double com[3] = {0,0,0};
    double original_com[3] = {0,0,0}; // for diffision calc
    double diffusion_corr[3] = {0,0,0}; // for diffusion calc (accounts for PBC)
    double original_vel[3] = {0,0,0}; // for VACF
    double vel[3] = {0,0,0};
    double ov[3] = {0,0,0};
    double ang_vel[3] = {0,0,0};
    double ang_acc[3] = {0,0,0};
    double old_ang_acc[3] = {0,0,0};
    double ang_pos[3] = {0,0,0};
    double mass=0.0;
    double inertia=0.0; //moment of inertia. stored in K fs^2
    double inertia_tensor[6] = {0,0,0,0,0,0}; // xx,yy,zz,xy,yz,xz
    double fugacity=0.0;
    double md_velx_goal = 0.0; // for Andersen thermostat, unique for unique molecules.
    int dof=3; // degrees of freedom.

    void reInitialize() {
      // if there are no atoms, don't bother
      if (atoms.size() > 0) {
        while (!atoms.empty()) atoms.pop_back();
        mass=0;
        inertia=0;
        for (int n=0; n<3; n++) {
          com[n] = 0;
          force[n]=0;
          torque[n]=0;
          vel[n]=0;
          ang_vel[n]=0;
          ang_acc[n]=0;
          old_ang_acc[n]=0;
          ang_pos[n]=0;
        }
        name = "";
        PDBID=0;
        frozen = 0; // movable
        dof=0;
      }
    }

    double get_mass() {
      // ( mass is generated at input in io.cpp )
      return mass;
    }

    void calc_inertia() {
      for (int i=0; i<atoms.size(); i++) {
        double rsq = (atoms[i].pos[0] - com[0])*(atoms[i].pos[0] - com[0]) + (atoms[i].pos[1] - com[1])*(atoms[i].pos[1] - com[1]) + (atoms[i].pos[2] - com[2])*(atoms[i].pos[2] - com[2]);
        inertia += atoms[i].mass*AMU2KG * rsq; // kg * A^2
      }
      inertia = inertia/1.3806488e-23/1e20*1e30; // to K fs^2
    }

    void calc_inertia_tensor() {
      // xx,yy,zz,xy,yz,xz
      for (int n=0; n<6; n++) inertia_tensor[n]=0; // reset to 0
      for (int i=0; i<atoms.size(); i++) {
        double x = atoms[i].pos[0]-com[0];
        double y = atoms[i].pos[1]-com[1];
        double z = atoms[i].pos[2]-com[2];
        double x2 = x*x, y2=y*y, z2=z*z;
        double m = atoms[i].mass*AMU2KG;

        inertia_tensor[0] += m*(y2+z2);
        inertia_tensor[1] += m*(x2+z2);
        inertia_tensor[2] += m*(x2+y2);
        inertia_tensor[3] -= m*x*y;
        inertia_tensor[4] -= m*y*z;
        inertia_tensor[5] -= m*x*z; // all in kg*A^2
      }
      for (int n=0; n<6; n++) inertia_tensor[n] = inertia_tensor[n]/1.3806488e-23/1e20*1e30; // to K fs^2
    }

    // angular acceleration
    void calc_ang_acc() {
      for (int n=0; n<3; n++) {
        old_ang_acc[n] = ang_acc[n];
        ang_acc[n] = torque[n] / inertia; // in rad / fs^2
      }
    }

    // angular velocity
    void calc_ang_vel(double dt) {
      for (int n=0; n<3; n++) {
        ang_vel[n] = ang_vel[n] + 0.5*(ang_acc[n] + old_ang_acc[n])*dt; // in rad/fs
      }
    }

    // linear velocity
    void calc_vel_verlet(double dt, int nh, double lm) {
      double a;
      for (int n=0; n<3; n++) {
        if (nh) ov[n] = vel[n]; // only for Nose-Hoover thermostat
        a = force[n]*KA2AFS2/mass;
        if (nh) a -= lm*vel[n];
        vel[n] += 0.5*dt*a; // in A/fs. vel. verlet
      }
    }

    void calc_vel_VV_NH_final(double dt, double lm) {
      for (int n=0; n<3; n++) {
        vel[n] = (vel[n] + 0.5*dt*force[n]*KA2AFS2/mass)/(1.0 + 0.5*dt*lm);
      }
    }

    // angular position // in rad
    void calc_ang_pos(double dt) {
      for (int n=0; n<3; n++) {
        ang_pos[n] = ang_pos[n] + ang_vel[n] * dt + 0.5*ang_acc[n] * dt * dt;
      }
    }

    // linear position by velocity verlet
    void calc_pos(double dt) {
      for (int i=0; i<atoms.size(); i++) {
        for (int n=0; n<3; n++) atoms[i].pos[n] += vel[n]*dt; // + 0.5*acc[n] * dt * dt;
      }
    }

    // linear position, VV, Nose-Hoover
    void calc_pos_VV_NH(double dt, double lm) {
      double a;
      for (int i=0; i<atoms.size(); i++) {
        for (int n=0; n<3; n++) {
          a = force[n]*KA2AFS2/mass;
          atoms[i].pos[n] += vel[n]*dt + 0.5*(a - lm*vel[n])*dt*dt;
        }
      }
    }

    void calc_force() {
      // A molecule's force IS the sum of its atoms' forces
      // this is external force on the molecule.
      force[0]=0;
      force[1]=0;
      force[2]=0;
      for (int i=0; i<atoms.size(); i++) {
        for (int n=0; n<3; n++) force[n] += atoms[i].force[n]; // in K/A
      }
    }

    void calc_center_of_mass() {
      // assigns the current center of mass of the molecule based on positions of atoms
      double x_mass_sum=0.0;
      double y_mass_sum=0.0;
      double z_mass_sum=0.0;// double mass_sum=0.0;

      for (int i=0; i<atoms.size(); i++) {
        double atom_mass = atoms[i].mass;

        x_mass_sum += atoms[i].pos[0]*atom_mass;
        y_mass_sum += atoms[i].pos[1]*atom_mass;
        z_mass_sum += atoms[i].pos[2]*atom_mass;
      }

      com[0] = x_mass_sum/mass;//_sum;
      com[1] = y_mass_sum/mass;//_sum;
      com[2] = z_mass_sum/mass;//_sum;

    }

    void calc_torque() {
      for (int n=0; n<3; n++) torque[n] = 0.0;
      // torque is the cross product rxF NOT Fxr, the sum of all atoms relative to molecule's com.
      for (int i=0; i<atoms.size(); i++) {
        atoms[i].torque[0] = (atoms[i].pos[1]-com[1]) * atoms[i].force[2] - (atoms[i].pos[2]-com[2]) * atoms[i].force[1];
        atoms[i].torque[1] = (atoms[i].pos[2]-com[2]) * atoms[i].force[0] - (atoms[i].pos[0]-com[0]) * atoms[i].force[2];
        atoms[i].torque[2] = (atoms[i].pos[0]-com[0]) * atoms[i].force[1] - (atoms[i].pos[1]-com[1]) * atoms[i].force[0];
        // molecular torque = sum of atomic torques
        for (int n=0; n<3; n++) torque[n] += atoms[i].torque[n]; // in K
      } // end atomic loop
    } // end calc_torque()

    // for debugging
    void printAll() {
      printf("====================\nmolecule PDBID=%i :: mass: %.14f amu; inertia: %.14e; \nname = %s; frozen = %i; \nforce: %.14f %.14f %.14f; \nvel: %.14f %.14f %.14f; \ncom: %.14f %.14f %.14f; \ntorque: %.14f %.14f %.14f \nang_acc: %f %f %f \nold_ang_acc: %f %f %f \nang_vel: %f %f %f; \nang_pos: %f %f %f (in degrees) \n",
          PDBID,mass,inertia,name.c_str(),frozen,
          force[0], force[1], force[2],
          vel[0], vel[1], vel[2], com[0], com[1], com[2],
          torque[0], torque[1], torque[2], ang_acc[0], ang_acc[1], ang_acc[2],
          old_ang_acc[0], old_ang_acc[1], old_ang_acc[2], ang_vel[0], ang_vel[1], ang_vel[2],
          ang_pos[0]*180.0/M_PI, ang_pos[1]*180.0/M_PI, ang_pos[2]*180.0/M_PI); //com[0], com[1], com[2]);

    }
};

Molecule::Molecule() {}

Constants::Constants() {
  // ATOM DEFAULTS LIBRARY
  // MASS VALUES g/mol -> kg/particle
  masses["HB"] = 2.016*cM; // buch model  h2
  masses["H2G"] = 0.0*cM;
  masses["H2E"] = 1.008*cM;
  masses["H2N"] = 0.0*cM;
  masses["HW"] = 1.008*cM; // H in water ( my model)
  masses["HT"] = 1.008*cM; // H in TIP3P
  masses["H"] = 1.0079*cM;
  masses["HS"] = 1.0079*cM;
  masses["He"] = 4.002602*cM;
  masses["Li"] = 6.941*cM;
  masses["Be"] = 9.012182*cM;
  masses["B"] = 10.811*cM;
  masses["C"] = 12.011*cM;
  masses["C_p"] = 12.0107*cM; // C SAPT
  masses["C_s"] = 12.0107*cM;
  masses["C_t"] = 12.0107*cM;
  masses["C_a"] = 12.0107*cM;
  masses["C_en"] = 12.0107*cM;
  masses["C_yn"] = 12.0107*cM;
  masses["C_ony"] = 12.0107*cM;
  masses["N_sp3"] = 14.0067*cM; // N SAPT
  masses["N_sp2"] = 14.0067*cM;
  masses["N"] = 14.007*cM;
  masses["O_sp3"] = 15.9994*cM; // O SAPT
  masses["O_sp2"] = 15.9994*cM;
  masses["O"] = 15.9998*cM;
  masses["O2"] = 32.0*cM; // my O2 model
  masses["OW"] = 15.9998*cM; // O in water (my model)
  masses["OT"] = 15.9998*cM; // O in TIP3P
  masses["F"] = 18.998*cM;
  masses["Ne"] = 20.1797*cM;
  masses["Na"] = 22.98976928*cM;
  masses["Mg"] = 24.305*cM;
  masses["Al"] = 26.981538*cM;
  masses["Si"] = 28.085*cM;
  masses["P"] = 30.973*cM;
  masses["S"] = 32.06*cM;
  masses["SS"] = 32.065*cM; /// S SAPT
  masses["Cl"] = 35.45*cM;
  masses["Ar"] = 39.948*cM;
  masses["ArS"] = 39.948*cM; // Ar SAPT
  masses["K"] = 39.0983*cM;
  masses["Ca"] = 40.078*cM;
  masses["Sc"] = 44.955910*cM;
  masses["Ti"] = 47.867*cM;
  masses["V"] = 50.9415*cM;
  masses["Cr"] = 51.9961*cM;
  masses["Mn"] = 54.938049*cM;
  masses["Fe"] = 55.845*cM;
  masses["Co"] = 58.933200*cM;
  masses["Ni"] = 58.6934*cM;
  masses["Cu"] = 63.546*cM;
  masses["Zn"] = 65.39*cM;
  masses["Ga"] = 69.723*cM;
  masses["Ge"] = 72.61*cM;
  masses["As"] = 74.92160*cM;
  masses["Se"] = 78.96*cM;
  masses["Br"] = 79.904*cM;
  masses["Kr"] = 83.798*cM;

  masses["Rb"] = 85.4678*cM;
  masses["Sr"] = 87.62*cM;
  masses["Y"] = 88.90585*cM;
  masses["Zr"] = 91.224*cM;
  masses["Nb"] = 92.90638*cM;
  masses["Mo"] = 95.94*cM;
  masses["Tc"] = 98.0*cM;
  masses["Ru"] = 101.07*cM;
  masses["Rh"] = 102.90550*cM;
  masses["Pd"] = 106.42*cM;
  masses["Ag"] = 107.8682*cM;
  masses["Cd"] = 112.411*cM;
  masses["In"] = 114.818*cM;
  masses["Sn"] = 118.710*cM;
  masses["Sb"] = 121.760*cM;
  masses["Te"] = 127.60*cM;
  masses["I"] = 126.90447*cM;
  masses["Xe"] = 131.29*cM;

  masses["Cs"] = 132.90545*cM;
  masses["Ba"] = 137.327*cM;
  masses["La"] = 138.9055*cM;
  masses["Hf"] = 178.49*cM;
  masses["Ta"] = 180.9479*cM;
  masses["W"] = 183.84*cM;
  masses["Re"] = 186.207*cM;
  masses["Os"] = 190.23*cM;
  masses["Ir"] = 192.217*cM;
  masses["Pt"] = 195.078*cM;
  masses["Au"] = 196.96655*cM;
  masses["Hg"] = 200.59*cM;
  masses["Tl"] = 204.3833*cM;
  masses["Pb"] = 207.2*cM;
  masses["Bi"] = 208.98038*cM;
  masses["Po"] = 209.0*cM;
  masses["At"] = 210.*cM;
  masses["Rn"] = 222.0176*cM;

  masses["Fr"] = 223.*cM;
  masses["Ra"] = 226.*cM;
  masses["Ac"] = 227.*cM;
  masses["Rf"] = 261.*cM;
  masses["Db"] = 262.*cM;
  masses["Sg"] = 263.*cM;
  masses["Bh"] = 262.*cM;
  masses["Hs"] = 265.*cM;
  masses["Mt"] = 266.*cM;

  masses["Ce"] = 140.116*cM;
  masses["Pr"] = 140.90765*cM;
  masses["Nd"] = 144.24*cM;
  masses["Pm"] = 145.*cM;
  masses["Sm"] = 150.36*cM;
  masses["Eu"] = 151.964*cM;
  masses["Gd"] = 157.25*cM;
  masses["Tb"] = 158.92534*cM;
  masses["Dy"] = 162.5*cM;
  masses["Ho"] = 164.93032*cM;
  masses["Er"] = 167.26*cM;
  masses["Tm"] = 168.93421*cM;
  masses["Yb"] = 173.04*cM;
  masses["Lu"] = 174.967*cM;

  masses["Th"] = 232.0381*cM;
  masses["Pa"] = 231.03588*cM;
  masses["U"] = 238.0289*cM;
  masses["Np"] = 237.*cM;
  masses["Pu"] = 244.*cM;
  masses["Am"] = 243.*cM;
  masses["Cm"] = 247.*cM;
  masses["Bk"] = 247.*cM;
  masses["Cf"] = 251.*cM;
  masses["Es"] = 252.*cM;
  masses["Fm"] = 257.*cM;
  masses["Md"] = 258.*cM;
  masses["No"] = 259.*cM;
  masses["Lr"] = 262.*cM;

  // LJ SIGMA VALUES (A)
  sigs["HB"] = 2.96; // buch model h2 (from mpmc sig)
  sigs["H2G"] = 3.2293; // mpmc -> meters
  sigs["H2E"] = 0.0;
  sigs["H2N"] = 2.3406;
  sigs["HW"] = 0.5; // H in water, my model; old (sticky MD) 0.4
  sigs["HT"] = 0.0; // H in TIP3P
  sigs["HS"] = 3.09061; // H SAPT (Adam)
  sigs["C_s"] = 3.5786; // C SAPT
  sigs["C_p"] = 3.63956;
  sigs["C_t"] = 3.37707;
  sigs["C_a"] = 3.65947;
  sigs["C_en"] = 3.74892;
  sigs["C_yn"] = 3.79838;
  sigs["C_ony"] = 3.56023;
  sigs["N_sp3"] = 3.32588; // N SAPT
  sigs["N_sp2"] = 3.45133;
  sigs["OW"] = 1.5; // O in water (my model) -- old (sticky MD) 1.4
  sigs["OT"] = 3.15061; // O in TIP3P
  sigs["O_sp3"] = 3.15611; // O SAPT
  sigs["O_sp2"] = 3.34161;
  sigs["SS"] = 3.8899; // S SAPT
  sigs["ArS"] = 3.37191; // Ar SAPT
  // UFF
  sigs["H"] = 2.886*uff2mpmc;
  sigs["He"] = 2.362*uff2mpmc;
  sigs["Li"] = 2.451*uff2mpmc;
  sigs["Be"] = 2.745*uff2mpmc;
  sigs["B"] = 4.083*uff2mpmc;
  sigs["C"] = 3.851*uff2mpmc;
  sigs["N"] = 3.660*uff2mpmc;
  sigs["O"] = 3.50*uff2mpmc;
  sigs["F"] = 3.364*uff2mpmc;
  sigs["Ne"] = 3.243*uff2mpmc;
  sigs["Na"] = 2.983*uff2mpmc;
  sigs["Mg"] = 3.021*uff2mpmc;
  sigs["Al"] = 4.499*uff2mpmc;
  sigs["Si"] = 4.295*uff2mpmc;
  sigs["P"] = 4.147*uff2mpmc;
  sigs["S"] = 4.035*uff2mpmc;
  sigs["Cl"] = 3.947*uff2mpmc;
  sigs["Ar"] = 3.868*uff2mpmc;
  sigs["K"] = 3.812*uff2mpmc;
  sigs["Ca"] = 3.399*uff2mpmc;
  sigs["Sc"] = 3.295*uff2mpmc;
  sigs["Ti"] = 3.175*uff2mpmc;
  sigs["V"] = 3.144*uff2mpmc;
  sigs["Cr"] = 3.023*uff2mpmc;
  sigs["Mn"] = 2.961*uff2mpmc;
  sigs["Fe"] = 2.912*uff2mpmc;
  sigs["Co"] = 2.872*uff2mpmc;
  sigs["Ni"] = 2.834*uff2mpmc;
  sigs["Cu"] = 3.495*uff2mpmc;
  sigs["Zn"] = 2.763*uff2mpmc;
  sigs["Ga"] = 4.383*uff2mpmc;
  sigs["Ge"] = 4.280*uff2mpmc;
  sigs["As"] = 4.230*uff2mpmc;
  sigs["Se"] = 4.205*uff2mpmc;
  sigs["Br"] = 4.189*uff2mpmc;
  sigs["Kr"] = 4.141*uff2mpmc;
  sigs["Rb"] = 4.114*uff2mpmc;
  sigs["Sr"] = 3.641*uff2mpmc;
  sigs["Y"] = 3.345*uff2mpmc;
  sigs["Zr"] = 3.124*uff2mpmc;
  sigs["Nb"] = 3.165*uff2mpmc;
  sigs["Mo"] = 3.052*uff2mpmc;
  sigs["Tc"] = 2.998*uff2mpmc;
  sigs["Ru"] = 2.963*uff2mpmc;
  sigs["Rh"] = 2.929*uff2mpmc;
  sigs["Pd"] = 2.899*uff2mpmc;
  sigs["Ag"] = 3.148*uff2mpmc;
  sigs["Cd"] = 2.848*uff2mpmc;
  sigs["In"] = 4.463*uff2mpmc;
  sigs["Sn"] = 4.392*uff2mpmc;
  sigs["Sb"] = 4.420*uff2mpmc;
  sigs["Te"] = 4.470*uff2mpmc;
  sigs["I"] = 4.5*uff2mpmc;
  sigs["Xe"] = 4.404*uff2mpmc;
  sigs["Cs"] = 4.517*uff2mpmc;
  sigs["Ba"] = 3.703*uff2mpmc;
  sigs["La"] = 3.522*uff2mpmc;
  sigs["Ce"] = 3.556*uff2mpmc;
  sigs["Pr"] = 3.606*uff2mpmc;
  sigs["Nd"] = 3.575*uff2mpmc;
  sigs["Pm"] = 3.547*uff2mpmc;
  sigs["Sm"] = 3.52*uff2mpmc;
  sigs["Eu"] = 3.493*uff2mpmc;
  sigs["Gd"] = 3.368*uff2mpmc;
  sigs["Tb"] = 3.451*uff2mpmc;
  sigs["Dy"] = 3.428*uff2mpmc;
  sigs["Ho"] = 3.409*uff2mpmc;
  sigs["Er"] = 3.391*uff2mpmc;
  sigs["Tm"] = 3.374*uff2mpmc;
  sigs["Yb"] = 3.355*uff2mpmc;
  sigs["Lu"] = 3.64*uff2mpmc;
  sigs["Hf"] = 3.141*uff2mpmc;
  sigs["Ta"] = 3.17*uff2mpmc;
  sigs["W"] = 3.069*uff2mpmc;
  sigs["Re"] = 2.954*uff2mpmc;
  sigs["Os"] = 3.12*uff2mpmc;
  sigs["Ir"] = 2.84*uff2mpmc;
  sigs["Pt"] = 2.754*uff2mpmc;
  sigs["Au"] = 3.293*uff2mpmc;
  sigs["Hg"] = 2.705*uff2mpmc;
  sigs["Tl"] = 4.347*uff2mpmc;
  sigs["Pb"] = 4.297*uff2mpmc;
  sigs["Bi"] = 4.37*uff2mpmc;
  sigs["Po"] = 4.709*uff2mpmc;
  sigs["At"] = 4.750*uff2mpmc;
  sigs["Rn"] = 4.765*uff2mpmc;
  sigs["Fr"] = 4.90*uff2mpmc;
  sigs["Ra"] = 3.677*uff2mpmc;
  sigs["Ac"] = 3.478*uff2mpmc;
  sigs["Th"] = 3.396*uff2mpmc;
  sigs["Pa"] = 3.424*uff2mpmc;
  sigs["U"] = 3.395*uff2mpmc;
  sigs["Np"] = 3.424*uff2mpmc;
  sigs["Pu"] = 3.424*uff2mpmc;
  sigs["Am"] = 3.381*uff2mpmc;
  sigs["Cm"] = 3.326*uff2mpmc;
  sigs["Bk"] = 3.339*uff2mpmc;
  sigs["Cf"] = 3.313*uff2mpmc;
  sigs["Es"] = 3.299*uff2mpmc;
  sigs["Fm"] = 3.286*uff2mpmc;
  sigs["Md"] = 3.274*uff2mpmc;
  sigs["No"] = 3.248*uff2mpmc;
  sigs["Lr"] = 3.236*uff2mpmc;

  // UFF4MOF sigs
  // nevermind, they only give bonding parameters.

  // LJ EPSILON VALUES ( /kbk means kcal/mol -> K)
  eps["HB"] = 34.20; // buch model h2
  eps["H2G"] = 8.8516; // bss model h2
  eps["H2E"] = 0.0; // bss
  eps["H2N"] = 4.0659; // bss
  eps["HT"] = 0.0; // H in TIP3P
  eps["HS"] = 0.66563; // H SAPT
  eps["C_p"] = 36.692; // C SAPT
  eps["C_s"] = 31.35824;
  eps["C_t"] = 41.45435;
  eps["C_a"] = 22.30908;
  eps["C_en"] = 26.88878;
  eps["C_yn"] = 22.40343;
  eps["C_ony"] = 18.09254;
  eps["N_sp3"] = 36.97995; // N SAPT
  eps["N_sp2"] = 24.25732;
  eps["OT"] = 0.6364/0.0083144621; // O in TIP3P
  eps["O_sp3"] = 30.01345; // O SAPT
  eps["O_sp2"] = 21.81177;
  eps["SS"] = 53.02994; // S SAPT
  eps["ArS"] = 128.32680; // Ar SAPT

  // UFF eps
  eps["H"] = 0.044/kbk;
  eps["He"] = 0.056/kbk;
  eps["Li"] = 0.025/kbk;
  eps["Be"] = 0.085/kbk;
  eps["B"] = 0.180/kbk;
  eps["C"] = 0.105/kbk;
  eps["N"] = 0.069/kbk;
  eps["O"] = 0.06/kbk;
  eps["F"] = 0.05/kbk;
  eps["Ne"] = 0.042/kbk;
  eps["Na"] = 0.03/kbk;
  eps["Mg"] = 0.111/kbk;
  eps["Al"] = 0.505/kbk;
  eps["Si"] = 0.402/kbk;
  eps["P"] = 0.305/kbk;
  eps["S"] = 0.274/kbk;
  eps["Cl"] = 0.227/kbk;
  eps["Ar"] = 0.185/kbk;
  eps["K"] = 0.035/kbk;
  eps["Ca"] = 0.238/kbk;
  eps["Sc"] = 0.019/kbk;
  eps["Ti"] = 0.017/kbk;
  eps["V"] = 0.016/kbk;
  eps["Cr"] = 0.015/kbk;
  eps["Mn"] = 0.013/kbk;
  eps["Fe"] = 0.013/kbk;
  eps["Co"] = 0.014/kbk;
  eps["Ni"] = 0.015/kbk;
  eps["Cu"] = 0.005/kbk;
  eps["Zn"] = 0.124/kbk;
  eps["Ga"] = 0.415/kbk;
  eps["Ge"] = 0.379/kbk;
  eps["As"] = 0.309/kbk;
  eps["Se"] = 0.291/kbk;
  eps["Br"] = 0.251/kbk;
  eps["Kr"] = 0.220/kbk;
  eps["Rb"] = 0.04/kbk;
  eps["Sr"] = 0.235/kbk;
  eps["Y"] = 0.072/kbk;
  eps["Zr"] = 0.069/kbk;
  eps["Nb"] = 0.059/kbk;
  eps["Mo"] = 0.056/kbk;
  eps["Tc"] = 0.048/kbk;
  eps["Ru"] = 0.056/kbk;
  eps["Rh"] = 0.053/kbk;
  eps["Pd"] = 0.048/kbk;
  eps["Ag"] = 0.036/kbk;
  eps["Cd"] = 0.228/kbk;
  eps["In"] = 0.599/kbk;
  eps["Sn"] = 0.567/kbk;
  eps["Sb"] = 0.449/kbk;
  eps["Te"] = 0.398/kbk;
  eps["I"] = 0.339/kbk;
  eps["Xe"] = 0.332/kbk;
  eps["Cs"] = 0.045/kbk;
  eps["Ba"] = 0.364/kbk;
  eps["La"] = 0.017/kbk;
  eps["Ce"] = 0.013/kbk;
  eps["Pr"] = 0.010/kbk;
  eps["Nd"] = 0.009/kbk;
  eps["Pm"] = 0.008/kbk;
  eps["Sm"] = 0.008/kbk;
  eps["Eu"] = 0.008/kbk;
  eps["Gd"] = 0.009/kbk;
  eps["Tb"] = 0.007/kbk;
  eps["Dy"] = 0.007/kbk;
  eps["Ho"] = 0.007/kbk;
  eps["Er"] = 0.007/kbk;
  eps["Tm"] = 0.006/kbk;
  eps["Yb"] = 0.228/kbk;
  eps["Lu"] = 0.041/kbk;
  eps["Hf"] = 0.072/kbk;
  eps["Ta"] = 0.081/kbk;
  eps["W"] = 0.067/kbk;
  eps["Re"] = 0.066/kbk;
  eps["Os"] = 0.037/kbk;
  eps["Ir"] = 0.073/kbk;
  eps["Pt"] = 0.080/kbk;
  eps["Au"] = 0.039/kbk;
  eps["Hg"] = 0.385/kbk;
  eps["Tl"] = 0.680/kbk;
  eps["Pb"] = 0.663/kbk;
  eps["Bi"] = 0.518/kbk;
  eps["Po"] = 0.325/kbk;
  eps["At"] = 0.284/kbk;
  eps["Rn"] = 0.248/kbk;
  eps["Fr"] = 0.050/kbk;
  eps["Ra"] = 0.404/kbk;
  eps["Ac"] = 0.033/kbk;
  eps["Th"] = 0.026/kbk;
  eps["Pa"] = 0.022/kbk;
  eps["U"] = 0.022/kbk;
  eps["Np"] = 0.019/kbk;
  eps["Pu"] = 0.016/kbk;
  eps["Am"] = 0.014/kbk;
  eps["Cm"] = 0.013/kbk;
  eps["Bk"] = 0.013/kbk;
  eps["Cf"] = 0.013/kbk;
  eps["Es"] = 0.012/kbk;
  eps["Fm"] = 0.012/kbk;
  eps["Md"] = 0.011/kbk;
  eps["No"] = 0.011/kbk;
  eps["Lr"] = 0.011/kbk;

  // POLARIZABILITIES  // in A^3
  // these are VAN DUIJNEN EXPONENTIAL DAMPING POLARIZABILITIES
  // IT WOULD BE DIFFERENT FOR LINEAR DAMPING
  polars["H"] = 2.7927*vand2mpmc;
  polars["C"] = 8.6959*vand2mpmc;
  polars["N"] = 6.5565*vand2mpmc;
  polars["O"] = 5.7494*vand2mpmc;
  polars["F"] = 3.0013*vand2mpmc;
  polars["S"] = 16.6984*vand2mpmc;
  polars["Cl"] = 16.1979*vand2mpmc;
  polars["Si"] = 2.133; // A^3 already, from Adam for SiF6 cluster.
  polars["Br"] = 23.5714*vand2mpmc;
  polars["I"] = 36.9880*vand2mpmc;
  //polars["H"] = 0.41380;//*cV/ke;
  polars["HW"] = 0.41380;//*cV/ke; // H in water (my model)
  polars["HS"] = 0.41380; // H SAPT
  polars["B"] = 0.6634;//*cV/ke;
  //polars["C"] = 1.2866;//*cV/ke;
  polars["C_p"] = polars["C_s"] = polars["C_t"] = polars["C_a"] = polars["C_en"] = polars["C_yn"] = polars["C_ony"] = 1.2866; // C SAPT
  //polars["N"] = 0.97157;//*cV/ke;
  polars["N_sp3"] = polars["N_sp2"] = 0.97157; // N SAPT
  //polars["O"] = 0.852;//*cV/ke;
  polars["OW"] = 0.852;//*cV/ke; // O in water (my model)
  polars["O_sp3"] = polars["O_sp2"] = 0.852; // O SAPT
  polars["Na"] = 24.11;//*cV/ke; // from paper https://www.researchgate.net/publication/45896756_Absolute_and_ratio_measurements_of_the_polarizability_of_Na_K_and_Rb_with_an_atom_interferometer
  polars["P"] = 3.35;//*cV/ke;
  polars["SS"] = 2.474; // S SAPT
  polars["Cl"] = 2.40028;//*cV/ke;
  polars["ArS"] = 1.63922; // Ar SAPT
  polars["Ca"] = 3.361; // from bnn-1-Ca-beta; CP2K periodic DFT for isotropic polarizability
  polars["Co"] = 3.26440; // from Kay/Shannelle.
  polars["Ni"] = 2.94650; // from Tony, from SIFSIX Ni compounds
  polars["Cu"] = 2.19630;//*cV/ke;
  polars["Cd"] = 0.953; // from Adam, KIKDOZ MOF fragments.
  polars["Zn"] = 1.98870;//*cV/ke;
  polars["Br"] = 3.49300; // used in MPM-1-Br work
  polars["Ru"] = 5.191; // I calculated this by Adam's fitting method.
  polars["Pd"] = 5.25926;//*cV/ke;
  polars["Eu"] = 4.461; // EuCl3, orca isotropic polarizability calculation
  polars["Ho"] = 4.43760; // Pham, Forrest et al.
  polars["Pt"] = 8.56281;//*cV/ke;


  // He-PHAST2
  // NEEDS FIXIN
  phast2_c6["He"] = 1.407164;
  phast2_c8["He"] = 11.136350;
  phast2_c10["He"] = 107.964;
  phast2_sigs["He"] = 2.18205*cA; // A -> m
  phast2_eps["He"] = 4.49880*kb; // K -> J
  phast2_polar["He"] = 0.20494*cV/ke; // A^3 -> m^3 -> C^2 m^2 / J

  // ATOMIC NUMBERS Z (proton count)
  elements["H"] = 1.0;
  elements["He"] = 2.0;
  elements["Li"] = 3.0;
  elements["Be"] = 4.0;
  elements["B"] = 5.0;
  elements["C"] = 6.0;
  elements["N"] = 7.0;
  elements["O"] = 8.0;
  elements["F"] = 9.0;
  elements["Ne"] = 10.0;
  elements["Na"] = 11.0;
  elements["Mg"] = 12.0;
  elements["Al"] = 13.0;
  elements["Si"] = 14.0;
  elements["P"] = 15.0;
  elements["S"] = 16.0;
  elements["Cl"] = 17.0;
  elements["Ar"] = 18.0;
  elements["K"] = 19.0;
  elements["Ca"] = 20.0;
  elements["Sc"] = 21.0;
  elements["Ti"] = 22.0;
  elements["V"] = 23.0;
  elements["Cr"] = 24.0;
  elements["Mn"] = 25.0;
  elements["Fe"] = 26.0;
  elements["Co"] = 27.0;
  elements["Ni"] = 28.0;
  elements["Cu"] = 29.0;
  elements["Zn"] = 30.0;
  elements["Ga"] = 31.0;
  elements["Ge"] = 32.0;
  elements["As"] = 33.0;
  elements["Se"] = 34.0;
  elements["Br"] = 35.0;
  elements["Kr"] = 36.0;
  elements["Rb"] = 37.0;
  elements["Sr"] = 38.0;
  elements["Y"] = 39.0;
  elements["Zr"] = 40.0;
  elements["Nb"] = 41.0;
  elements["Mo"] = 42.0;
  elements["Tc"] = 43.0;
  elements["Ru"] = 44.0;
  elements["Rh"] = 45.0;
  elements["Pd"] = 46.0;
  elements["Ag"] = 47.0;
  elements["Cd"] = 48.0;
  elements["In"] = 49.0;
  elements["Sn"] = 50.0;
  elements["Sb"] = 51.0;
  elements["Te"] = 52.0;
  elements["I"] = 53.0;
  elements["Xe"] = 54.0;
  elements["Cs"] = 55.0;
  elements["Ba"] = 56.0;
  elements["La"] = 57.0;
  elements["Ce"] = 58.0;
  elements["Pr"] = 59.0;
  elements["Nd"] = 60.0;
  elements["Pm"] = 61.0;
  elements["Sm"] = 62.0;
  elements["Eu"] = 63.0;
  elements["Gd"] = 64.0;
  elements["Tb"] = 65.0;
  elements["Dy"] = 66.0;
  elements["Ho"] = 67.0;
  elements["Er"] = 68.0;
  elements["Tm"] = 69.0;
  elements["Yb"] = 70.0;
  elements["Lu"] = 71.0;
  elements["Hf"] = 72.0;
  elements["Ta"] = 73.0;
  elements["W"] = 74.0;
  elements["Re"] = 75.0;
  elements["Os"] = 76.0;
  elements["Ir"] = 77.0;
  elements["Pt"] = 78.0;
  elements["Au"] = 79.0;
  elements["Hg"] = 80.0;
  elements["Tl"] = 81.0;
  elements["Pb"] = 82.0;
  elements["Bi"] = 83.0;
  elements["Po"] = 84.0;
  elements["At"] = 85.0;
  elements["Rn"] = 86.0;
  elements["Fr"] = 87.0;
  elements["Ra"] = 88.0;
  elements["Ac"] = 89.0;
  elements["Th"] = 90.0;
  elements["Pa"] = 91.0;
  elements["U"] = 92.0;
  elements["Np"] = 93.0;
  elements["Pu"] = 94.0;
  elements["Am"] = 95.0;
  elements["Cm"] = 96.0;
  elements["Bk"] = 97.0;
  elements["Cf"] = 98.0;
  elements["Es"] = 99.0;
  elements["Fm"] = 100.0;
  elements["Md"] = 101.0;
  elements["No"] = 102.0;
  elements["Lr"] = 103.0;
  elements["Rf"] = 104.0;
  elements["Db"] = 105.0;
  elements["Sg"] = 106.0;
  elements["Bh"] = 107.0;
  elements["Hs"] = 108.0;
  elements["Mt"] = 109.0;

  // ATOMIC RADII (VDW RADII) in Angstroms
  // http://www.crystalmaker.com/support/tutorials/crystalmaker/atomic-radii/index.html
  // E Clementi, D L Raimondi, W P Reinhardt (1963) J Chem Phys. 38:2686.
  radii["H"] = 0.53;
  radii["He"] = 0.31;
  radii["Li"] = 1.67;
  radii["Be"] = 1.12;
  radii["B"] = 0.87;
  radii["C"] = 0.67;
  radii["N"] = 0.56;
  radii["O"] = 0.48;
  radii["F"] = 0.42;
  radii["Ne"] = 0.38;
  radii["Na"] = 1.9;
  radii["Mg"] = 1.45;
  radii["Al"] = 1.18;
  radii["Si"] = 1.11;
  radii["P"] = 0.98;
  radii["S"] = 0.88;
  radii["Cl"] = 0.79;
  radii["Ar"] = 0.71;
  radii["K"] = 2.43;
  radii["Ca"] = 1.94;
  radii["Sc"] = 1.84;
  radii["Ti"] = 1.76;
  radii["V"] = 1.71;
  radii["Cr"] = 1.66;
  radii["Mn"] = 1.61;
  radii["Fe"] = 1.56;
  radii["Co"] = 1.52;
  radii["Ni"] = 1.49;
  radii["Cu"] = 1.45;
  radii["Zn"] = 1.42;
  radii["Ga"] = 1.36;
  radii["Ge"] = 1.25;
  radii["As"] = 1.14;
  radii["Se"] = 1.03;
  radii["Br"] = 0.94;
  radii["Kr"] = 0.88;
  radii["Rb"] = 2.65;
  radii["Sr"] = 2.19;
  radii["Y"] = 2.12;
  radii["Zr"] = 2.06;
  radii["Nb"] = 1.98;
  radii["Mo"] = 1.9;
  radii["Tc"] = 1.83;
  radii["Ru"] = 1.78;
  radii["Rh"] = 1.73;
  radii["Pd"] = 1.69;
  radii["Ag"] = 1.65;
  radii["Cd"] = 1.61;
  radii["In"] = 1.56;
  radii["Sn"] = 1.45;
  radii["Sb"] = 1.33;
  radii["Te"] = 1.23;
  radii["I"] = 1.15;
  radii["Xe"] = 1.08;
  radii["Cs"] = 2.98;
  radii["Ba"] = 2.53;
  radii["La"] = 1.95;
  radii["Ce"] = 1.85;
  radii["Pr"] = 2.47;
  radii["Nd"] = 2.06;
  radii["Pm"] = 2.05;
  radii["Sm"] = 2.38;
  radii["Eu"] = 2.31;
  radii["Gd"] = 2.33;
  radii["Tb"] = 2.25;
  radii["Dy"] = 2.28;
  radii["Ho"] = 2.26;
  radii["Er"] = 2.26;
  radii["Tm"] = 2.22;
  radii["Yb"] = 2.22;
  radii["Lu"] = 2.17;
  radii["Hf"] = 2.08;
  radii["Ta"] = 2;
  radii["W"] = 1.93;
  radii["Re"] = 1.88;
  radii["Os"] = 1.85;
  radii["Ir"] = 1.8;
  radii["Pt"] = 1.77;
  radii["Au"] = 1.74;
  radii["Hg"] = 1.71;
  radii["Tl"] = 1.56;
  radii["Pb"] = 1.54;
  radii["Bi"] = 1.43;
  radii["Po"] = 1.35;
  radii["At"] = 1.27;
  radii["Rn"] = 1.2;
  radii["Ac"] = 1.95;
  radii["Th"] = 1.8;
  radii["Pa"] = 1.8;
  radii["U"] = 1.75;
  radii["Np"] = 1.75;
  radii["Pu"] = 1.75;
  radii["Am"] = 1.75;


  // =============
  // UFF BONDING PARAMETERS
  // bonds in Angstrom; Angles in degrees; Eff. Charge (Z) in e(lementary charge)
  UFF_bonds["H_"] = 0.354;
  UFF_angles["H_"] = 180;
  UFF_Z["H_"] = 0.712;
  UFF_bonds["H_b"] = 0.46;
  UFF_angles["H_b"] = 83.5;
  UFF_Z["H_b"] = 0.712;
  UFF_bonds["He4+4"] = 0.849;
  UFF_angles["He4+4"] = 90;
  UFF_Z["He4+4"] = 0.098;
  UFF_bonds["Li"] = 1.336;
  UFF_angles["Li"] = 180;
  UFF_Z["Li"] = 1.026;
  UFF_bonds["Be3+2"] = 1.074;
  UFF_angles["Be3+2"] = 109.47;
  UFF_Z["Be3+2"] = 1.565;
  UFF_bonds["B_3"] = 0.838;
  UFF_angles["B_3"] = 109.47;
  UFF_Z["B_3"] = 1.755;
  UFF_bonds["B_2"] = 0.828;
  UFF_angles["B_2"] = 120;
  UFF_Z["B_2"] = 1.755;
  UFF_bonds["C_3"] = 0.757;
  UFF_angles["C_3"] = 109.47;
  UFF_Z["C_3"] = 1.912;
  UFF_bonds["C_R"] = 0.729;
  UFF_angles["C_R"] = 120;
  UFF_Z["C_R"] = 1.912;
  UFF_bonds["C_2"] = 0.732;
  UFF_angles["C_2"] = 120;
  UFF_Z["C_2"] = 1.912;
  UFF_bonds["C_1"] = 0.706;
  UFF_angles["C_1"] = 180;
  UFF_Z["C_1"] = 1.912;
  UFF_bonds["N_3"] = 0.7;
  UFF_angles["N_3"] = 106.7;
  UFF_Z["N_3"] = 2.544;
  UFF_bonds["N_R"] = 0.699;
  UFF_angles["N_R"] = 120;
  UFF_Z["N_R"] = 2.544;
  UFF_bonds["N_2"] = 0.685;
  UFF_angles["N_2"] = 111.2;
  UFF_Z["N_2"] = 2.544;
  UFF_bonds["N_1"] = 0.656;
  UFF_angles["N_1"] = 180;
  UFF_Z["N_1"] = 2.544;
  UFF_bonds["O_3"] = 0.658;
  UFF_angles["O_3"] = 104.51;
  UFF_Z["O_3"] = 2.3;
  UFF_bonds["O_3_z"] = 0.528;
  UFF_angles["O_3_z"] = 146;
  UFF_Z["O_3_z"] = 2.3;
  UFF_bonds["O_R"] = 0.68;
  UFF_angles["O_R"] = 110;
  UFF_Z["O_R"] = 2.3;
  UFF_bonds["O_2"] = 0.634;
  UFF_angles["O_2"] = 120;
  UFF_Z["O_2"] = 2.3;
  UFF_bonds["O_1"] = 0.639;
  UFF_angles["O_1"] = 180;
  UFF_Z["O_1"] = 2.3;
  UFF_bonds["F_"] = 0.668;
  UFF_angles["F_"] = 180;
  UFF_Z["F_"] = 1.735;
  UFF_bonds["Ne4+4"] = 0.92;
  UFF_angles["Ne4+4"] = 90;
  UFF_Z["Ne4+4"] = 0.194;
  UFF_bonds["Na"] = 1.539;
  UFF_angles["Na"] = 180;
  UFF_Z["Na"] = 1.081;
  UFF_bonds["Mg3+2"] = 1.421;
  UFF_angles["Mg3+2"] = 109.47;
  UFF_Z["Mg3+2"] = 1.787;
  UFF_bonds["Al3"] = 1.244;
  UFF_angles["Al3"] = 109.47;
  UFF_Z["Al3"] = 1.792;
  UFF_bonds["Si3"] = 1.117;
  UFF_angles["Si3"] = 109.47;
  UFF_Z["Si3"] = 2.323;
  UFF_bonds["SiF6"] = 1.68;
  UFF_angles["SiF6"] = 90.0;
  UFF_Z["SiF6"] = 2.323; // I added this for sifsix
  UFF_bonds["P_3+3"] = 1.101;
  UFF_angles["P_3+3"] = 93.8;
  UFF_Z["P_3+3"] = 2.863;
  UFF_bonds["P_3+5"] = 1.056;
  UFF_angles["P_3+5"] = 109.47;
  UFF_Z["P_3+5"] = 2.863;
  UFF_bonds["P_3+q"] = 1.056;
  UFF_angles["P_3+q"] = 109.47;
  UFF_Z["P_3+q"] = 2.863;
  UFF_bonds["S_3+2"] = 1.064;
  UFF_angles["S_3+2"] = 92.1;
  UFF_Z["S_3+2"] = 2.703;
  UFF_bonds["S_3+4"] = 1.049;
  UFF_angles["S_3+4"] = 103.2;
  UFF_Z["S_3+4"] = 2.703;
  UFF_bonds["S_3+6"] = 1.027;
  UFF_angles["S_3+6"] = 109.47;
  UFF_Z["S_3+6"] = 2.703;
  UFF_bonds["S_R"] = 1.077;
  UFF_angles["S_R"] = 92.2;
  UFF_Z["S_R"] = 2.703;
  UFF_bonds["S_2"] = 0.854;
  UFF_angles["S_2"] = 120;
  UFF_Z["S_2"] = 2.703;
  UFF_bonds["Cl"] = 1.044;
  UFF_angles["Cl"] = 180;
  UFF_Z["Cl"] = 2.348;
  UFF_bonds["Ar4+4"] = 1.032;
  UFF_angles["Ar4+4"] = 90;
  UFF_Z["Ar4+4"] = 0.3;
  UFF_bonds["K_"] = 1.953;
  UFF_angles["K_"] = 180;
  UFF_Z["K_"] = 1.165;
  UFF_bonds["Ca6+2"] = 1.761;
  UFF_angles["Ca6+2"] = 90;
  UFF_Z["Ca6+2"] = 2.141;
  UFF_bonds["Sc3+3"] = 1.513;
  UFF_angles["Sc3+3"] = 109.47;
  UFF_Z["Sc3+3"] = 2.592;
  UFF_bonds["Ti3+4"] = 1.412;
  UFF_angles["Ti3+4"] = 109.47;
  UFF_Z["Ti3+4"] = 2.659;
  UFF_bonds["Ti6+4"] = 1.412;
  UFF_angles["Ti6+4"] = 90;
  UFF_Z["Ti6+4"] = 2.659;
  UFF_bonds["V_3+5"] = 1.402;
  UFF_angles["V_3+5"] = 109.47;
  UFF_Z["V_3+5"] = 2.679;
  UFF_bonds["Cr6+3"] = 1.345;
  UFF_angles["Cr6+3"] = 90;
  UFF_Z["Cr6+3"] = 2.463;
  UFF_bonds["Mn6+2"] = 1.382;
  UFF_angles["Mn6+2"] = 90;
  UFF_Z["Mn6+2"] = 2.43;
  UFF_bonds["Fe3+2"] = 1.27;
  UFF_angles["Fe3+2"] = 109.47;
  UFF_Z["Fe3+2"] = 2.43;
  UFF_bonds["Fe6+2"] = 1.335;
  UFF_angles["Fe6+2"] = 90;
  UFF_Z["Fe6+2"] = 2.43;
  UFF_bonds["Co6+3"] = 1.241;
  UFF_angles["Co6+3"] = 90;
  UFF_Z["Co6+3"] = 2.43;
  UFF_bonds["Ni4+2"] = 1.164;
  UFF_angles["Ni4+2"] = 90;
  UFF_Z["Ni4+2"] = 2.43;
  UFF_bonds["Cu3+1"] = 1.302;
  UFF_angles["Cu3+1"] = 109.47;
  UFF_Z["Cu3+1"] = 1.756;
  UFF_bonds["Zn3+2"] = 1.193;
  UFF_angles["Zn3+2"] = 109.47;
  UFF_Z["Zn3+2"] = 1.308;
  UFF_bonds["Ga3+3"] = 1.26;
  UFF_angles["Ga3+3"] = 109.47;
  UFF_Z["Ga3+3"] = 1.821;
  UFF_bonds["Ge3"] = 1.197;
  UFF_angles["Ge3"] = 109.47;
  UFF_Z["Ge3"] = 2.789;
  UFF_bonds["As3+3"] = 1.211;
  UFF_angles["As3+3"] = 92.1;
  UFF_Z["As3+3"] = 2.864;
  UFF_bonds["Se3+2"] = 1.19;
  UFF_angles["Se3+2"] = 90.6;
  UFF_Z["Se3+2"] = 2.764;
  UFF_bonds["Br"] = 1.192;
  UFF_angles["Br"] = 180;
  UFF_Z["Br"] = 2.519;
  UFF_bonds["Kr4+4"] = 1.147;
  UFF_angles["Kr4+4"] = 90;
  UFF_Z["Kr4+4"] = 0.452;
  UFF_bonds["Rb"] = 2.26;
  UFF_angles["Rb"] = 180;
  UFF_Z["Rb"] = 1.592;
  UFF_bonds["Sr6+2"] = 2.052;
  UFF_angles["Sr6+2"] = 90;
  UFF_Z["Sr6+2"] = 2.449;
  UFF_bonds["Y_3+3"] = 1.698;
  UFF_angles["Y_3+3"] = 109.47;
  UFF_Z["Y_3+3"] = 3.257;
  UFF_bonds["Zr3+4"] = 1.564;
  UFF_angles["Zr3+4"] = 109.47;
  UFF_Z["Zr3+4"] = 3.667;
  UFF_bonds["Nb3+5"] = 1.473;
  UFF_angles["Nb3+5"] = 109.47;
  UFF_Z["Nb3+5"] = 3.618;
  UFF_bonds["Mo6+6"] = 1.467;
  UFF_angles["Mo6+6"] = 90;
  UFF_Z["Mo6+6"] = 3.4;
  UFF_bonds["Mo3+6"] = 1.484;
  UFF_angles["Mo3+6"] = 109.47;
  UFF_Z["Mo3+6"] = 3.4;
  UFF_bonds["Tc6+5"] = 1.322;
  UFF_angles["Tc6+5"] = 90;
  UFF_Z["Tc6+5"] = 3.4;
  UFF_bonds["Ru6+2"] = 1.478;
  UFF_angles["Ru6+2"] = 90;
  UFF_Z["Ru6+2"] = 3.4;
  UFF_bonds["Rh6+3"] = 1.332;
  UFF_angles["Rh6+3"] = 90;
  UFF_Z["Rh6+3"] = 3.508;
  UFF_bonds["Pd4+2"] = 1.338;
  UFF_angles["Pd4+2"] = 90;
  UFF_Z["Pd4+2"] = 3.21;
  UFF_bonds["Ag1+1"] = 1.386;
  UFF_angles["Ag1+1"] = 180;
  UFF_Z["Ag1+1"] = 1.956;
  UFF_bonds["Cd3+2"] = 1.403;
  UFF_angles["Cd3+2"] = 109.47;
  UFF_Z["Cd3+2"] = 1.65;
  UFF_bonds["In3+3"] = 1.459;
  UFF_angles["In3+3"] = 109.47;
  UFF_Z["In3+3"] = 2.07;
  UFF_bonds["Sn3"] = 1.398;
  UFF_angles["Sn3"] = 109.47;
  UFF_Z["Sn3"] = 2.961;
  UFF_bonds["Sb3+3"] = 1.407;
  UFF_angles["Sb3+3"] = 91.6;
  UFF_Z["Sb3+3"] = 2.704;
  UFF_bonds["Te3+2"] = 1.386;
  UFF_angles["Te3+2"] = 90.25;
  UFF_Z["Te3+2"] = 2.882;
  UFF_bonds["I_"] = 1.382;
  UFF_angles["I_"] = 180;
  UFF_Z["I_"] = 2.65;
  UFF_bonds["Xe4+4"] = 1.267;
  UFF_angles["Xe4+4"] = 90;
  UFF_Z["Xe4+4"] = 0.556;
  UFF_bonds["Cs"] = 2.57;
  UFF_angles["Cs"] = 180;
  UFF_Z["Cs"] = 1.573;
  UFF_bonds["Ba6+2"] = 2.277;
  UFF_angles["Ba6+2"] = 90;
  UFF_Z["Ba6+2"] = 2.727;
  UFF_bonds["La3+3"] = 1.943;
  UFF_angles["La3+3"] = 109.47;
  UFF_Z["La3+3"] = 3.3;
  UFF_bonds["Ce6+3"] = 1.841;
  UFF_angles["Ce6+3"] = 90;
  UFF_Z["Ce6+3"] = 3.3;
  UFF_bonds["Pr6+3"] = 1.823;
  UFF_angles["Pr6+3"] = 90;
  UFF_Z["Pr6+3"] = 3.3;
  UFF_bonds["Nd6+3"] = 1.816;
  UFF_angles["Nd6+3"] = 90;
  UFF_Z["Nd6+3"] = 3.3;
  UFF_bonds["Pm6+3"] = 1.801;
  UFF_angles["Pm6+3"] = 90;
  UFF_Z["Pm6+3"] = 3.3;
  UFF_bonds["Sm6+3"] = 1.78;
  UFF_angles["Sm6+3"] = 90;
  UFF_Z["Sm6+3"] = 3.3;
  UFF_bonds["Eu6+3"] = 1.771;
  UFF_angles["Eu6+3"] = 90;
  UFF_Z["Eu6+3"] = 3.3;
  UFF_bonds["Gd6+3"] = 1.735;
  UFF_angles["Gd6+3"] = 90;
  UFF_Z["Gd6+3"] = 3.3;
  UFF_bonds["Tb6+3"] = 1.732;
  UFF_angles["Tb6+3"] = 90;
  UFF_Z["Tb6+3"] = 3.3;
  UFF_bonds["Dy6+3"] = 1.71;
  UFF_angles["Dy6+3"] = 90;
  UFF_Z["Dy6+3"] = 3.3;
  UFF_bonds["Ho6+3"] = 1.696;
  UFF_angles["Ho6+3"] = 90;
  UFF_Z["Ho6+3"] = 3.416;
  UFF_bonds["Er6+3"] = 1.673;
  UFF_angles["Er6+3"] = 90;
  UFF_Z["Er6+3"] = 3.3;
  UFF_bonds["Tm6+3"] = 1.66;
  UFF_angles["Tm6+3"] = 90;
  UFF_Z["Tm6+3"] = 3.3;
  UFF_bonds["Yb6+3"] = 1.637;
  UFF_angles["Yb6+3"] = 90;
  UFF_Z["Yb6+3"] = 2.618;
  UFF_bonds["Lu6+3"] = 1.671;
  UFF_angles["Lu6+3"] = 90;
  UFF_Z["Lu6+3"] = 3.271;
  UFF_bonds["Hf3+4"] = 1.611;
  UFF_angles["Hf3+4"] = 109.47;
  UFF_Z["Hf3+4"] = 3.921;
  UFF_bonds["Ta3+5"] = 1.511;
  UFF_angles["Ta3+5"] = 109.47;
  UFF_Z["Ta3+5"] = 4.075;
  UFF_bonds["W_6+6"] = 1.392;
  UFF_angles["W_6+6"] = 90;
  UFF_Z["W_6+6"] = 3.7;
  UFF_bonds["W_3+4"] = 1.526;
  UFF_angles["W_3+4"] = 109.47;
  UFF_Z["W_3+4"] = 3.7;
  UFF_bonds["W_3+6"] = 1.38;
  UFF_angles["W_3+6"] = 109.47;
  UFF_Z["W_3+6"] = 3.7;
  UFF_bonds["Re6+5"] = 1.372;
  UFF_angles["Re6+5"] = 90;
  UFF_Z["Re6+5"] = 3.7;
  UFF_bonds["Re3+7"] = 1.314;
  UFF_angles["Re3+7"] = 109.47;
  UFF_Z["Re3+7"] = 3.7;
  UFF_bonds["Os6+6"] = 1.372;
  UFF_angles["Os6+6"] = 90;
  UFF_Z["Os6+6"] = 3.7;
  UFF_bonds["Ir6+3"] = 1.371;
  UFF_angles["Ir6+3"] = 90;
  UFF_Z["Ir6+3"] = 3.731;
  UFF_bonds["Pt4+2"] = 1.364;
  UFF_angles["Pt4+2"] = 90;
  UFF_Z["Pt4+2"] = 3.382;
  UFF_bonds["Au4+3"] = 1.262;
  UFF_angles["Au4+3"] = 90;
  UFF_Z["Au4+3"] = 2.625;
  UFF_bonds["Hg1+2"] = 1.34;
  UFF_angles["Hg1+2"] = 180;
  UFF_Z["Hg1+2"] = 1.75;
  UFF_bonds["Tl3+3"] = 1.518;
  UFF_angles["Tl3+3"] = 120;
  UFF_Z["Tl3+3"] = 2.068;
  UFF_bonds["Pb3"] = 1.459;
  UFF_angles["Pb3"] = 109.47;
  UFF_Z["Pb3"] = 2.846;
  UFF_bonds["Bi3+3"] = 1.512;
  UFF_angles["Bi3+3"] = 90;
  UFF_Z["Bi3+3"] = 2.47;
  UFF_bonds["Po3+2"] = 1.5;
  UFF_angles["Po3+2"] = 90;
  UFF_Z["Po3+2"] = 2.33;
  UFF_bonds["At"] = 1.545;
  UFF_angles["At"] = 180;
  UFF_Z["At"] = 2.24;
  UFF_bonds["Rn4+4"] = 1.42;
  UFF_angles["Rn4+4"] = 90;
  UFF_Z["Rn4+4"] = 0.583;
  UFF_bonds["Fr"] = 2.88;
  UFF_angles["Fr"] = 180;
  UFF_Z["Fr"] = 1.847;
  UFF_bonds["Ra6+2"] = 2.512;
  UFF_angles["Ra6+2"] = 90;
  UFF_Z["Ra6+2"] = 2.92;
  UFF_bonds["Ac6+3"] = 1.983;
  UFF_angles["Ac6+3"] = 90;
  UFF_Z["Ac6+3"] = 3.9;
  UFF_bonds["Th6+4"] = 1.721;
  UFF_angles["Th6+4"] = 90;
  UFF_Z["Th6+4"] = 4.202;
  UFF_bonds["Pa6+4"] = 1.711;
  UFF_angles["Pa6+4"] = 90;
  UFF_Z["Pa6+4"] = 3.9;
  UFF_bonds["U_6+4"] = 1.684;
  UFF_angles["U_6+4"] = 90;
  UFF_Z["U_6+4"] = 3.9;
  UFF_bonds["Np6+4"] = 1.666;
  UFF_angles["Np6+4"] = 90;
  UFF_Z["Np6+4"] = 3.9;
  UFF_bonds["Pu6+4"] = 1.657;
  UFF_angles["Pu6+4"] = 90;
  UFF_Z["Pu6+4"] = 3.9;
  UFF_bonds["Am6+4"] = 1.66;
  UFF_angles["Am6+4"] = 90;
  UFF_Z["Am6+4"] = 3.9;
  UFF_bonds["Cm6+3"] = 1.801;
  UFF_angles["Cm6+3"] = 90;
  UFF_Z["Cm6+3"] = 3.9;
  UFF_bonds["Bk6+3"] = 1.761;
  UFF_angles["Bk6+3"] = 90;
  UFF_Z["Bk6+3"] = 3.9;
  UFF_bonds["Cf6+3"] = 1.75;
  UFF_angles["Cf6+3"] = 90;
  UFF_Z["Cf6+3"] = 3.9;
  UFF_bonds["Es6+3"] = 1.724;
  UFF_angles["Es6+3"] = 90;
  UFF_Z["Es6+3"] = 3.9;
  UFF_bonds["Fm6+3"] = 1.712;
  UFF_angles["Fm6+3"] = 90;
  UFF_Z["Fm6+3"] = 3.9;
  UFF_bonds["Md6+3"] = 1.689;
  UFF_angles["Md6+3"] = 90;
  UFF_Z["Md6+3"] = 3.9;
  UFF_bonds["No6+3"] = 1.679;
  UFF_angles["No6+3"] = 90;
  UFF_Z["No6+3"] = 3.9;
  UFF_bonds["Lw6+3"] = 1.698;
  UFF_angles["Lw6+3"] = 90;
  UFF_Z["Lw6+3"] = 3.9;

  UFF_torsions["C_3"] = 2.119;
  UFF_torsions["N_3"] = 0.45;
  UFF_torsions["O_3"] = 0.018;
  UFF_torsions["Si3"] = 1.225;
  UFF_torsions["P_3"] = 2.4;
  UFF_torsions["S_3"] = 0.484;
  UFF_torsions["Ge3"] = 0.701;
  UFF_torsions["As3"] = 1.5;
  UFF_torsions["Se3"] = 0.335;
  UFF_torsions["Sn3"] = 0.199;
  UFF_torsions["Sb3"] = 1.1;
  UFF_torsions["Te3"] = 0.3;
  UFF_torsions["Pb3"] = 0.1;
  UFF_torsions["Bi3"] = 1;
  UFF_torsions["Po3"] = 0.3;

  // separate paper
  // http://pubs.acs.org/doi/pdf/10.1021/j100161a070
  // Rappe et al. The Journal of Physical Chemistry, Vol. 95, No. 8, 1991
  UFF_electroneg["Li"] = 3.006;
  UFF_electroneg["C"] = 5.343;
  UFF_electroneg["N"] = 6.899;
  UFF_electroneg["O"] = 8.741;
  UFF_electroneg["F"] = 10.874;
  UFF_electroneg["Na"] = 2.843;
  UFF_electroneg["Si"] = 4.168;
  UFF_electroneg["P"] = 5.463;
  UFF_electroneg["S"] = 6.928;
  UFF_electroneg["Cl"] = 8.564;
  UFF_electroneg["K"] = 2.421;
  UFF_electroneg["Br"] = 7.79;
  UFF_electroneg["Rb"] = 2.331;
  UFF_electroneg["I"] = 6.822;
  UFF_electroneg["Cs"] = 2.183;
  UFF_electroneg["H"] = 4.528;
  // extrapolated from ptable.com ratio with (F electroneg=3.98)
  // for MOFs and such.
  UFF_electroneg["Zn"] = 4.508065;
  UFF_electroneg["Co"] = 5.136462;
  UFF_electroneg["Fe"] = 4.999854;
  UFF_electroneg["Cu"] = 5.191106;
  UFF_electroneg["Ni"] = 5.218427;
  UFF_electroneg["Mg"] = 3.579131;
  UFF_electroneg["Mn"] = 4.234849;
  UFF_electroneg["Cr"] = 4.535387;
  UFF_electroneg["Ti"] = 4.207528;
  UFF_electroneg["Ca"] = 2.732161;
  UFF_electroneg["V"] = 4.453422;
  UFF_electroneg["Al"] = 4.398779;
  UFF_electroneg["In"] = 4.863246;
  UFF_electroneg["Ru"] = 6.010754;
  UFF_electroneg["Cd"] = 4.617352;


  // UFF4MOF additions
  // Heine et al. J. Chem. Theory Comput. 2014, 10, 880−891
  UFF_bonds["O_3_f"] = 0.634;
  UFF_bonds["O_2_z"] = 0.528;
  UFF_bonds["Al6+3"] = 1.22;
  UFF_bonds["Sc6+3"] = 1.44;
  UFF_bonds["Ti4+2"] = 1.38;
  UFF_bonds["V_4+2"] = 1.18;
  UFF_bonds["V_6+3"] = 1.3;
  UFF_bonds["Cr4+2"] = 1.1;
  UFF_bonds["Cr6f3"] = 1.28;
  UFF_bonds["Mn6+3"] = 1.34;
  UFF_bonds["Mn4+2"] = 1.26;
  UFF_bonds["Fe6+3"] = 1.32;
  UFF_bonds["Fe4+2"] = 1.1;
  UFF_bonds["Co3+2"] = 1.24;
  UFF_bonds["Co4+2"] = 1.16;
  UFF_bonds["Cu4+2"] = 1.28;
  UFF_bonds["Zn4+2"] = 1.34;
  UFF_bonds["Zn3f2"] = 1.24;
  UFF_bonds["Cd1f1"] = 1.40;

  UFF_angles["O_3_f"] = 109.47;
  UFF_angles["O_2_z"] = 120;
  UFF_angles["Al6+3"] = 90;
  UFF_angles["Sc6+3"] = 90;
  UFF_angles["Ti4+2"] = 90;
  UFF_angles["V_4+2"] = 90;
  UFF_angles["V_6+3"] = 90;
  UFF_angles["Cr4+2"] = 90;
  UFF_angles["Cr6f3"] = 90;
  UFF_angles["Mn6+3"] = 90;
  UFF_angles["Mn4+2"] = 90;
  UFF_angles["Fe6+3"] = 90;
  UFF_angles["Fe4+2"] = 90;
  UFF_angles["Co3+2"] = 109.47;
  UFF_angles["Co4+2"] = 90;
  UFF_angles["Cu4+2"] = 90;
  UFF_angles["Zn4+2"] = 90;
  UFF_angles["Zn3f2"] = 109.47;
  UFF_angles["Cd1f1"] = 180.0;


  UFF_Z["O_3_f"] = 2.3;
  UFF_Z["O_2_z"] = 2.3;
  UFF_Z["Al6+3"] = 1.792;
  UFF_Z["Sc6+3"] = 2.595;
  UFF_Z["Ti4+2"] = 2.659;
  UFF_Z["V_4+2"] = 2.679;
  UFF_Z["V_6+3"] = 2.679;
  UFF_Z["Cr4+2"] = 2.463;
  UFF_Z["Cr6f3"] = 2.463;
  UFF_Z["Mn6+3"] = 2.43;
  UFF_Z["Mn4+2"] = 2.43;
  UFF_Z["Fe6+3"] = 2.43;
  UFF_Z["Fe4+2"] = 2.43;
  UFF_Z["Co3+2"] = 1.308;
  UFF_Z["Co4+2"] = 1.308;
  UFF_Z["Cu4+2"] = 2.43;
  UFF_Z["Zn4+2"] = 1.308;
  UFF_Z["Zn3f2"] = 1.308;
  //UFF_Z["Cd1f1"] =

  OPLS_sig["C_aro"] = 3.55;
  OPLS_sig["C_coo"] = 3.75;
  OPLS_sig["H_aro"] = 2.42;
  OPLS_eps["C_aro"] = 35.25;
  OPLS_eps["C_coo"] = 52.84;
  OPLS_eps["H_aro"] = 15.11;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/34: commy.cpp
// RELATIVE PATH: mcmd-cuda/commy.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

/*
note: this should not be used for publishable research.
It's just a toy-potential for testing different
mathematical forms
*/

double commy(System &system) {
  // the communist potential from 1961 van der Waals paper
  // http://iopscience.iop.org/article/10.1070/PU1961v004n02ABEH003330/meta;jsessionid=F9941A012802331F1E4FF488A0F004A9.c4.iopscience.cld.iop.org
  double total_pot=0;
  const double cutoff = system.pbc.cutoff;
  int i,j,k,l;
  double r,sr6,r7;
  const double numerator= system.constants.HBARC * -23.0;
  const double FourPi = 12.566370614359172;
  double polar1, polar2;
  double attractive, repulsive; // energies
  double eps,sig;

  for (i = 0; i < system.molecules.size(); i++) {
    for (j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (k = i+1; k < system.molecules.size(); k++) { // so if one frozen molecule, frozen-frozen is ignored.
        for (l =0; l < system.molecules[k].atoms.size(); l++) {

          attractive=0;
          repulsive=0;

          // do mixing rules
          eps = system.molecules[i].atoms[j].eps,sig=system.molecules[i].atoms[j].sig;
          if (eps != system.molecules[k].atoms[l].eps)
            eps = sqrt(eps * system.molecules[k].atoms[l].eps);
          if (sig != system.molecules[k].atoms[l].sig)
            sig = 0.5 * (sig + system.molecules[k].atoms[l].sig);

          polar1 = system.molecules[i].atoms[j].polar;
          polar2 = system.molecules[k].atoms[l].polar;

          // calculate distance between atoms
          double* distances = getDistanceXYZ(system, i, j, k, l);
          r = distances[3]; //printf("r %f\n", r);
          if (sig != 0 && eps != 0) {
            sr6 = sig/r;
            sr6 *= sr6;
            sr6 *= sr6*sr6;
            repulsive = 4.0*eps*(sr6*sr6);
          }

          if (polar1 != 0 && polar2 != 0) {
            r7= r*r; // r2
            r7 *= r7 * r7; // r6
            r7 *= r; // r7
            attractive = ((numerator/(FourPi*r7)) * polar1 * polar2) / 50; // I'm doing the division here to scale down
          }

          if ((r <= cutoff)) {
            // communist potential is attractive contribution; using normal LJ repulsion contribution
            total_pot += attractive + repulsive;
          }

        }  // loop l
      } // loop k
    } //loop j
  } // loop i

  return total_pot;
}






////////////////////////////////////////////////////////////////////////////////
// FILE 6/34: coulombic.cpp
// RELATIVE PATH: mcmd-cuda/coulombic.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>

using namespace std;

/*
   using EWALD method for computation
   of electrostatic energy and force.
   */

#define SQRTPI 1.77245385091
#define HBAR2 1.11211999e-68
#define HBAR4 1.23681087e-136
#define KB2 1.90619525e-46
#define KB 1.3806503e-23

double es_fh_corr(System &system, int i, int k, double r, double gaussian_term, double erfc_term) {
  double dE, d2E, d3E, d4E;
  double corr;
  double rr = r*r;
  double ir = 1.0/r;
  double ir2 = ir*ir;
  double ir3 = ir*ir2;
  double ir4 = ir2*ir2;
  const double order = system.constants.fh_order;
  const double alpha = system.constants.ewald_alpha;
  const double a2 = alpha*alpha;
  const double a3 = a2*alpha;
  const double a4 = a3*alpha;
  double reduced_mass = system.constants.amu2kg*(system.molecules[i].mass * system.molecules[k].mass)/(system.molecules[i].mass + system.molecules[k].mass);

  if (order != 2 && order != 4) return NAN;

  dE = -2.0*alpha*gaussian_term/(r*SQRTPI) - erfc_term*ir2;
  d2E = (4.0/SQRTPI)*gaussian_term*(a3 + 1.0*ir2) + 2.0*erfc_term*ir3;

  corr = 1.0e20 * (HBAR2/(24.0*KB*system.constants.temp*reduced_mass)) * (d2E + 2.0*dE/r);

  if (order == 4) {
    d3E = (gaussian_term/SQRTPI) * (-8.0*(a3*a2)*r - 8.0*(a3)/r - 12.0*alpha*ir3)
      - 6.0*erfc(alpha*r)*ir4;
    d4E = (gaussian_term/SQRTPI) * (-8.0*a3*a2 + 16.0*a3*a4*rr + 32.0*a3
        *ir2 + 48.0*ir4 ) + 24.0*erfc_term*(ir4*ir);

    corr += 1.0e40*(HBAR4/(1152.0*(KB2*system.constants.temp*system.constants.temp * reduced_mass*reduced_mass))) * (15.0*dE*ir3 + 4.0*d3E/r + d4E);
  }

  return corr;

}


/* entire system self potential sum */
// only changes when N changes.
double coulombic_self(System &system) {

  double potential=0.0, charge;
  const double alpha=system.constants.ewald_alpha;
  const double sqrtPI = sqrt(M_PI);

  // loop all atoms but skip frozen atoms
  if (system.stats.MCstep == 0 || system.constants.ensemble == ENSEMBLE_UVT) { // only changes if N changes
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {

        if ((!system.molecules[i].atoms[j].frozen) &&
            system.molecules[i].atoms[j].C != 0) {
          charge = system.molecules[i].atoms[j].C;
          potential -= alpha* charge * charge / sqrtPI;
        }
      } // end for atom i in molecule j
    } // end for molecule j

  } // end if re-calculate
  else {
    potential = system.stats.es_self.value;
  }
  return potential;
}

/* coloumbic_real Ewald result */
double coulombic_real(System &system) {

  double potential=0.0, pair_potential=0.0;
  const double alpha=system.constants.ewald_alpha;
  double erfc_term; // = erfc(alpha*r);
  double r;  //  int count =0;
  double gaussian_term;

  for (int i = 0; i < system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (int k = i; k < system.molecules.size(); k++) {
        for (int l = 0; l < system.molecules[k].atoms.size(); l++) {
          if ((system.molecules[i].frozen && system.molecules[k].frozen)) continue; // skip frozens
          if (system.molecules[i].atoms[j].C == 0 || system.molecules[k].atoms[l].C == 0) continue; // skip 0-energy

          pair_potential = 0;

          // calculate distance between atoms
          double* distances = getDistanceXYZ(system,i,j,k,l);
          r = distances[3];
          //r = system.pairs[i][j][k][l].r;

          if (r < system.pbc.cutoff && (i < k)) { // only pairs and not beyond cutoff
            erfc_term = erfc(alpha*r);
            pair_potential += system.molecules[i].atoms[j].C * system.molecules[k].atoms[l].C * erfc_term / r;  // positive (inter)

            if (system.constants.feynman_hibbs) {
              gaussian_term = exp(-alpha*alpha*r*r);
              pair_potential += es_fh_corr(system, i, k, r, gaussian_term, erfc_term);
            }

          } else if (i == k && j < l) { // self molecule interaction
            pair_potential -= (system.molecules[i].atoms[j].C * system.molecules[k].atoms[l].C * erf(alpha*r) / r); // negative (intra)
          }
          if (std::isnan(potential) == 0) { // CHECK FOR NaN
            potential += pair_potential;
          }

        } // end l
      } // end k
    } // end j
  } // end i
  //    printf("alpha = %f; es_real = %f; count = %i\n", alpha, potential, count);
  return potential;
}

// no pbc force
void coulombic_force_nopbc(System &system) {

  double charge1, charge2, r,rsq;
  double u[3];
  double holder;

  for (int i = 0; i < system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (int k = i+1; k < system.molecules.size(); k++) {
        for (int l = 0; l < system.molecules[k].atoms.size(); l++) {
          if ((!(system.molecules[i].frozen && system.molecules[k].frozen)) &&
              !(system.molecules[i].atoms[j].C == 0 || system.molecules[i].atoms[j].C == 0) ) { // don't do frozen-frozen or zero charge

            charge1 = system.molecules[i].atoms[j].C;
            charge2 = system.molecules[k].atoms[l].C;

            // calculate distance between atoms
            double* distances = getDistanceXYZ(system,i,j,k,l);
            r = distances[3];
            if (r<=10.0) { // 10 A cutoff

              rsq = r*r;
              for (int n=0; n<3; n++) u[n] = distances[n]/r;

              for (int n=0; n<3; n++) {
                holder = charge1*charge2/rsq * u[n];
                system.molecules[i].atoms[j].force[n] += holder;
                system.molecules[k].atoms[l].force[n] -= holder;

              }
              system.molecules[i].atoms[j].V += charge1*charge2/r;
            } // end cutoff
          } // end if not frozen
        } // end l
      } // end k
    } // end j
  } // end i
}

#ifdef OMP
// pbc force via ewald -dU/dx, -dU/dy, -dU/dz
void coulombic_real_force_omp(System &system) {  // units of K/A

  double invV = 1./system.pbc.volume;

  if (system.constants.ensemble == ENSEMBLE_NPT) {
    system.pbc.calcVolume();
    system.pbc.calcRecip();
    invV = 1./system.pbc.volume;
  }

  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

  double start = omp_get_wtime();
#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();

    const double alpha=system.constants.ewald_alpha;
    double erfc_term; // = erfc(alpha*r);
    double charge1, charge2, chargeprod, r,rsq;
    double u[3];
    double localf[3];
    const double sqrtPI = sqrt(M_PI);
    const double fourPI = M_PI*4;
    int l[3];
    int p,q;
    double k_sq;
    const int kmax = system.constants.ewald_kmax;
    const int numk = system.constants.ewald_num_k;
    const int ko = system.constants.kspace_option;
    double b[3][3], rb[3][3];
    for (p=0; p<3; p++) {
      for (q=0; q<3; q++) {
        b[p][q] = system.pbc.basis[p][q];
        rb[p][q] = system.pbc.reciprocal_basis[p][q];
      }
    }
    double rimg;
    double d[3],di[3],img[3],dimg[3];
    double r2,ri,ri2,xtmp[3];
    double tmpf;


    double** kvecs;
    kvecs = (double **) calloc(numk, sizeof(double*));
    for (int i=0; i<numk; i++) {
      kvecs[i] = (double *) malloc(3*sizeof(double));
      for (int n=0; n<3; n++)
        kvecs[i][n] = 0; // copy the system array to local array.
    }

    // now define the k-vectors
    int count_ks=0;
    for (l[0] = 0; l[0] <= kmax; l[0]++) {
      for (l[1] = (!l[0] ? 0 : -kmax); l[1] <= kmax; l[1]++) {
        for (l[2] = ((!l[0] && !l[1]) ? 1 : -kmax); l[2] <= kmax; l[2]++) {
          // skip if norm is out of sphere
          if (l[0]*l[0] + l[1]*l[1] + l[2]*l[2] > kmax*kmax) continue;
          /* get reciprocal lattice vectors */
          for (p=0; p<3; p++) {
            for (q=0, kvecs[count_ks][p] = 0; q < 3; q++) {
              kvecs[count_ks][p] += 2.0*M_PI*rb[p][q] * l[q];
            }
          }
          count_ks++;
        } // end for l[2], n
      } // end for l[1], m
    } // end for l[0], l
    // done defining k-space vectors

    int counter=-1;
    for (int i = 0; i < system.molecules.size(); i++) {
      for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
        counter++;
        if ((counter + thread_id) % nthreads_local != 0) continue;
        for (int n=0; n<3; n++) localf[n]=0;
        for (int n=0; n<3; n++) xtmp[n] = system.molecules[i].atoms[j].pos[n];
        for (int ka = 0; ka < system.molecules.size(); ka++) {
          if (i==ka) continue;
          for (int la = 0; la < system.molecules[ka].atoms.size(); la++) {
            if ((!(system.molecules[i].frozen && system.molecules[ka].frozen)) &&
                !(system.molecules[i].atoms[j].C == 0 || system.molecules[ka].atoms[la].C == 0) ) { // don't do frozen-frozen or zero charge

              charge1 = system.molecules[i].atoms[j].C;
              charge2 = system.molecules[ka].atoms[la].C;
              chargeprod=charge1*charge2;

              // calculate distance between atoms
              for (int n=0; n<3; n++) d[n] = xtmp[n] - system.molecules[ka].atoms[la].pos[n];
              // images from reciprocal basis.
              for (p=0; p<3; p++) {
                img[p] = 0;
                for (q=0; q<3; q++) {
                  img[p] += rb[q][p]*d[q];
                }
                img[p] = rint(img[p]);
              }
              // get d_image
              for (p=0; p<3; p++) {
                di[p]=0;
                for (q=0; q<3; q++) {
                  di[p] += b[q][p]*img[q];
                }
              }
              // correct displacement
              for (p=0; p<3; p++)
                di[p] = d[p] - di[p];
              // pythagorean terms
              r2=0;
              ri2=0;
              for (p=0; p<3; p++) {
                r2 += d[p]*d[p];
                ri2 += di[p]*di[p];
              }
              r = sqrt(r2);
              ri = sqrt(ri2);
              if (ri != ri) {
                rimg = r;
                for (p=0; p<3; p++)
                  dimg[p] = d[p];
              } else {
                rimg = ri;
                for (p=0; p<3; p++)
                  dimg[p] = di[p];
              }
              r = rimg;
              rsq = r*r;
              for (int n=0; n<3; n++) d[n] = dimg[n];
              for (int n=0; n<3; n++) u[n] = d[n]/r;
              if (r <= system.pbc.cutoff) { // non-duplicated pairs only, not intramolecular and not beyond cutoff
                // real space. units are K/A. alpha is 1/A, charge is sqrt(KA)
                erfc_term = erfc(alpha*r);
                for (int n=0; n<3; n++) {
                  localf[n] += -((-2.0*chargeprod*alpha*exp(-alpha*alpha*rsq))/(sqrtPI*r) - (chargeprod*erfc_term/rsq))*u[n];
                  //system.molecules[i].atoms[j].force[n] += holder;
                  //system.molecules[ka].atoms[la].force[n] -= holder;

                }
              }
              if (ko) { // k-space terms can be outside cutoff. Skip duplicates though.
                const double ifouralpha2 = 1./(4.*alpha*alpha);
                // k-space. units are K/A,
                for (int n=0; n<3; n++) { //x,y,z
                  tmpf=0;
                  // loop k vectors
                  for (int ki=0; ki < numk; ki++) {
                    k_sq = kvecs[ki][0]*kvecs[ki][0] +
                      kvecs[ki][1]*kvecs[ki][1] +
                      kvecs[ki][2]*kvecs[ki][2];

                    tmpf += kvecs[ki][n]*
                      exp(-k_sq*(ifouralpha2))*
                      sin(kvecs[ki][0]*d[0]+
                          kvecs[ki][1]*d[1]+
                          kvecs[ki][2]*d[2])/k_sq;
                    //system.molecules[i].atoms[j].force[n] += holder;
                    //system.molecules[ka].atoms[la].force[n] -= holder;
                  } // end k-vector loop
                  localf[n] += tmpf*chargeprod*invV*fourPI*2.; // times 2 because it's a half-Ewald sphere;
                } // end 3D
              } // end if condition k-space
            } // end if not frozen and not zero-charge
          } // end l
        } // end k
        for (int n=0; n<3; n++) system.molecules[i].atoms[j].force[n] += localf[n];
      } // end j
    } // end i

    if (ko) {
      for (int i=0; i<numk; i++) free(kvecs[i]);
      free(kvecs);
    }
  } // end OMP block
  double end = omp_get_wtime();
  //printf("esopenmp loop time = %f\n", end-start);
}
#endif

// pbc force via ewald -dU/dx, -dU/dy, -dU/dz
void coulombic_real_force(System &system) {  // units of K/A
  const double alpha=system.constants.ewald_alpha;
  double erfc_term; // = erfc(alpha*r);
  double charge1, charge2, chargeprod, r,rsq;
  double u[3];
  double holder;
  const double sqrtPI = sqrt(M_PI);
  const double fourPI = M_PI*4;
  int l[3];
  int p,q;
  double k_sq;
  double invV = 1./system.pbc.volume;
  int kmax = system.constants.ewald_kmax;

  if (system.constants.ensemble == ENSEMBLE_NPT) {
    system.pbc.calcVolume();
    system.pbc.calcRecip();
    invV = 1./system.pbc.volume;
  }

#ifdef OMP
  double start = omp_get_wtime();
#endif
  double** kvecs;
  kvecs = (double **) calloc(system.constants.ewald_num_k, sizeof(double*));
  for (int i=0; i<system.constants.ewald_num_k; i++) {
    kvecs[i] = (double *) malloc(3*sizeof(double));
    for (int n=0; n<3; n++)
      kvecs[i][n] = 0; // copy the system array to local array.
  }

  // now define the k-vectors
  int count_ks=0;
  for (l[0] = 0; l[0] <= kmax; l[0]++) {
    for (l[1] = (!l[0] ? 0 : -kmax); l[1] <= kmax; l[1]++) {
      for (l[2] = ((!l[0] && !l[1]) ? 1 : -kmax); l[2] <= kmax; l[2]++) {
        // skip if norm is out of sphere
        if (l[0]*l[0] + l[1]*l[1] + l[2]*l[2] > kmax*kmax) continue;
        /* get reciprocal lattice vectors */
        for (p=0; p<3; p++) {
          for (q=0, kvecs[count_ks][p] = 0; q < 3; q++) {
            kvecs[count_ks][p] += 2.0*M_PI*system.pbc.reciprocal_basis[p][q] * l[q];
          }
        }
        count_ks++;
      } // end for l[2], n
    } // end for l[1], m
  } // end for l[0], l
  // done defining k-space vectors

  for (int i = 0; i < system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (int ka = 0; ka < system.molecules.size(); ka++) {
        for (int la = 0; la < system.molecules[ka].atoms.size(); la++) {
          if ((!(system.molecules[i].frozen && system.molecules[ka].frozen)) &&
              !(system.molecules[i].atoms[j].C == 0 || system.molecules[ka].atoms[la].C == 0) ) { // don't do frozen-frozen or zero charge

            charge1 = system.molecules[i].atoms[j].C;
            charge2 = system.molecules[ka].atoms[la].C;
            chargeprod=charge1*charge2;

            // calculate distance between atoms
            double* distances = getDistanceXYZ(system,i,j,ka,la);
            r = distances[3];

            rsq = r*r;
            for (int n=0; n<3; n++) u[n] = distances[n]/r;
            if (r <= system.pbc.cutoff && (i < ka)) { // non-duplicated pairs only, not intramolecular and not beyond cutoff
              // real space. units are K/A. alpha is 1/A, charge is sqrt(KA)
              erfc_term = erfc(alpha*r);
              for (int n=0; n<3; n++) {
                holder = -((-2.0*chargeprod*alpha*exp(-alpha*alpha*rsq))/(sqrtPI*r) - (chargeprod*erfc_term/rsq))*u[n];
                system.molecules[i].atoms[j].force[n] += holder;
                system.molecules[ka].atoms[la].force[n] -= holder;

                if (system.constants.calc_pressure_option)
                  system.constants.fdotr_sum += holder*u[n];

              }
            }
            if (system.constants.kspace_option && i < ka) { // k-space terms can be outside cutoff. Skip duplicates though.
              // k-space. units are K/A,
              for (int n=0; n<3; n++) { //x,y,z
                // loop k vectors
                for (int ki=0; ki < system.constants.ewald_num_k; ki++) {
                  k_sq = kvecs[ki][0]*kvecs[ki][0] +
                    kvecs[ki][1]*kvecs[ki][1] +
                    kvecs[ki][2]*kvecs[ki][2];

                  holder = chargeprod*invV*fourPI*kvecs[ki][n]*
                    exp(-k_sq/(4*alpha*alpha))*
                    sin(kvecs[ki][0]*distances[0]+
                        kvecs[ki][1]*distances[1]+
                        kvecs[ki][2]*distances[2])/k_sq   * 2; // times 2 because it's a half-Ewald sphere
                  system.molecules[i].atoms[j].force[n] += holder;
                  system.molecules[ka].atoms[la].force[n] -= holder;

                  if (system.constants.calc_pressure_option)
                    system.constants.fdotr_sum += holder*u[n];

                } // end k-vector loop
              } // end 3D
            } // end if condition k-space
          } // end if not frozen and not zero-charge
        } // end l
      } // end k
    } // end j
  } // end i

  if (system.constants.kspace_option) {
    for (int i=0; i<system.constants.ewald_num_k; i++) free(kvecs[i]);
    free(kvecs);
  }
#ifdef OMP
  double end = omp_get_wtime();
  //printf("esopenmp loop time = %f\n", end-start);
#endif
}

// Coulombic reciprocal electrostatic energy from Ewald //
double coulombic_reciprocal(System &system) {
  int p, q, l[3], i, j;
  double k[3], k_sq, position_product;
  double SF_re=0, SF_im=0;
  double potential = 0.0;

  const double alpha = system.constants.ewald_alpha;
  const int kmax = system.constants.ewald_kmax;

  // get recip (re-calc only needed for NPT)
  if (system.constants.ensemble == ENSEMBLE_NPT) {
    system.pbc.calcVolume();
    system.pbc.calcRecip();
  }

  // fourier sum over a hemisphere (skipping certain points to avoid overcounting the face //
  for (l[0] = 0; l[0] <= kmax; l[0]++) {
    for (l[1] = (!l[0] ? 0 : -kmax); l[1] <= kmax; l[1]++) {
      for (l[2] = ((!l[0] && !l[1]) ? 1 : -kmax); l[2] <= kmax; l[2]++) {

        // skip if norm is out of sphere
        if (l[0]*l[0] + l[1]*l[1] + l[2]*l[2] > kmax*kmax) continue;

        // get reciprocal lattice vectors
        for (p=0; p<3; p++) {
          for (q=0, k[p] = 0; q < 3; q++) {
            k[p] += 2.0*M_PI*system.pbc.reciprocal_basis[p][q] * l[q];
          }
        }
        k_sq = k[0]*k[0] + k[1]*k[1] + k[2]*k[2];

        // Structure factor. Loop all atoms.
        SF_re =0.0;
        SF_im = 0;
        for (i=0; i<system.molecules.size(); i++) {
          for (j=0; j<system.molecules[i].atoms.size(); j++) {
            if (system.molecules[i].atoms[j].frozen) continue;
            if (system.molecules[i].atoms[j].C == 0) continue;

            // inner product of position vector and k vector
            position_product = (k[0]*system.molecules[i].atoms[j].pos[0] + k[1]*system.molecules[i].atoms[j].pos[1] + k[2]*system.molecules[i].atoms[j].pos[2]);

            SF_re += system.molecules[i].atoms[j].C * cos(position_product);
            SF_im += system.molecules[i].atoms[j].C * sin(position_product);

          } // end for atom j in molecule i
        } // end for molecule i

        potential += exp(-k_sq/(4.0*alpha*alpha)) / k_sq * (SF_re*SF_re + SF_im*SF_im);

      } // end for l[2], n
    } // end for l[1], m
  } // end for l[0], l

  potential *= 4.0 * M_PI / system.pbc.volume; // note, this is double the conventional potential because we only summed a half-ewald-sphere

  return potential;
}

#ifdef OMP
// Coulombic reciprocal electrostatic energy from Ewald //
double coulombic_reciprocal_omp(System &system) {

  // get recip (re-calc only needed for NPT)
  if (system.constants.ensemble == ENSEMBLE_NPT) {
    system.pbc.calcVolume();
    system.pbc.calcRecip();
  }

  double potential = 0.0;
  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();
  double pot_chunk[(int)system.constants.openmp_threads];

#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    if (thread_id==0) nthreads = nthreads_local;

    int p, q, l[3], i, j;
    double k[3], k_sq, position_product;
    double SF_re=0, SF_im=0;
    double tmpsum=0;

    const double alpha = system.constants.ewald_alpha;
    const int kmax = system.constants.ewald_kmax;

    // fourier sum over a hemisphere (skipping certain points to avoid overcounting the face //
    int counter=-1;
    for (l[0] = 0; l[0] <= kmax; l[0]++) {
      for (l[1] = (!l[0] ? 0 : -kmax); l[1] <= kmax; l[1]++) {
        for (l[2] = ((!l[0] && !l[1]) ? 1 : -kmax); l[2] <= kmax; l[2]++) {
          counter++;
          if ((counter + thread_id) % nthreads_local != 0) continue;

          // skip if norm is out of sphere
          if (l[0]*l[0] + l[1]*l[1] + l[2]*l[2] > kmax*kmax) continue;

          // get reciprocal lattice vectors
          for (p=0; p<3; p++) {
            for (q=0, k[p] = 0; q < 3; q++) {
              k[p] += 2.0*M_PI*system.pbc.reciprocal_basis[p][q] * l[q];
            }
          }
          k_sq = k[0]*k[0] + k[1]*k[1] + k[2]*k[2];

          // Structure factor. Loop all atoms.
          SF_re =0.0;
          SF_im = 0;
          for (i=0; i<system.molecules.size(); i++) {
            for (j=0; j<system.molecules[i].atoms.size(); j++) {
              if (system.molecules[i].atoms[j].frozen) continue;
              if (system.molecules[i].atoms[j].C == 0) continue;

              // inner product of position vector and k vector
              position_product = (k[0]*system.molecules[i].atoms[j].pos[0] + k[1]*system.molecules[i].atoms[j].pos[1] + k[2]*system.molecules[i].atoms[j].pos[2]);

              SF_re += system.molecules[i].atoms[j].C * cos(position_product);
              SF_im += system.molecules[i].atoms[j].C * sin(position_product);

            } // end for atom j in molecule i
          } // end for molecule i

          tmpsum += exp(-k_sq/(4.0*alpha*alpha)) / k_sq * (SF_re*SF_re + SF_im*SF_im);

        } // end for l[2], n
      } // end for l[1], m
    } // end for l[0], l
    pot_chunk[thread_id] = tmpsum;
  } // end OMP block
  for (int i=0; i<nthreads; i++) potential += pot_chunk[i];
  potential *= 4.0 * M_PI / system.pbc.volume; // note, this is double the conventional potential because we only summed a half-ewald-sphere

  return potential;
}

/* coloumbic_real Ewald result */
double coulombic_real_omp(System &system) {

  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();
  double potential=0.0;
  double pot_chunk[(int)system.constants.openmp_threads];

#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    if (thread_id==0) nthreads = nthreads_local;

    double pair_potential=0.0;
    const double alpha=system.constants.ewald_alpha;
    double erfc_term; // = erfc(alpha*r);
    double r,r2;  //  int count =0;
    double gaussian_term;
    double tmpsum=0;
    double rimg;
    double d[3],di[3],img[3],dimg[3];
    double ri,ri2;
    double tmpx[3];
    double b[3][3], rb[3][3];
    int p,q;
    for (p=0; p<3; p++) {
      for (q=0; q<3; q++) {
        b[p][q] = system.pbc.basis[p][q];
        rb[p][q] = system.pbc.reciprocal_basis[p][q];
      }
    }

    int counter=-1;
    for (int i = 0; i < system.molecules.size(); i++) {
      for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
        counter++;
        if ((counter + thread_id) % nthreads_local != 0) continue;
        for (int n=0; n<3; n++) tmpx[n] = system.molecules[i].atoms[j].pos[n];
        for (int k = i; k < system.molecules.size(); k++) {
          for (int l = 0; l < system.molecules[k].atoms.size(); l++) {
            if ((system.molecules[i].frozen && system.molecules[k].frozen)) continue; // skip frozens
            if (system.molecules[i].atoms[j].C == 0 || system.molecules[k].atoms[l].C == 0) continue; // skip 0-energy

            pair_potential = 0;

            // calculate distance between atoms
            for (int n=0; n<3; n++) d[n] = tmpx[n] - system.molecules[k].atoms[l].pos[n];
            // images from reciprocal basis.
            for (p=0; p<3; p++) {
              img[p] = 0;
              for (q=0; q<3; q++) {
                img[p] += rb[q][p]*d[q];
              }
              img[p] = rint(img[p]);
            }
            // get d_image
            for (p=0; p<3; p++) {
              di[p]=0;
              for (q=0; q<3; q++) {
                di[p] += b[q][p]*img[q];
              }
            }
            // correct displacement
            for (p=0; p<3; p++)
              di[p] = d[p] - di[p];
            // pythagorean terms
            r2=0;
            ri2=0;
            for (p=0; p<3; p++) {
              r2 += d[p]*d[p];
              ri2 += di[p]*di[p];
            }
            r = sqrt(r2);
            ri = sqrt(ri2);
            if (ri != ri) {
              rimg = r;
              for (p=0; p<3; p++)
                dimg[p] = d[p];
            } else {
              rimg = ri;
              for (p=0; p<3; p++)
                dimg[p] = di[p];
            }
            //r = system.pairs[i][j][k][l].r;
            r=rimg;

            if (r < system.pbc.cutoff && (i < k)) { // only pairs and not beyond cutoff
              erfc_term = erfc(alpha*r);
              pair_potential += system.molecules[i].atoms[j].C * system.molecules[k].atoms[l].C * erfc_term / r;  // positive (inter)

              if (system.constants.feynman_hibbs) {
                gaussian_term = exp(-alpha*alpha*r*r);
                pair_potential += es_fh_corr(system, i, k, r, gaussian_term, erfc_term);
              }

            } else if (i == k && j < l) { // self molecule interaction
              pair_potential -= (system.molecules[i].atoms[j].C * system.molecules[k].atoms[l].C * erf(alpha*r) / r); // negative (intra)
            }
            if (std::isnan(potential) == 0) { // CHECK FOR NaN
              tmpsum += pair_potential;
            }

          } // end l
        } // end k
      } // end j
    } // end i
    pot_chunk[thread_id] = tmpsum;
  } // end OMP block
  for (int i=0; i<nthreads; i++) potential += pot_chunk[i];
  //    printf("alpha = %f; es_real = %f; count = %i\n", alpha, potential, count);
  return potential;
}

/* entire system self potential sum */
// only changes when N changes.
double coulombic_self_omp(System &system) {

  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

  double potential=0.0;
  double pot_chunk[(int)system.constants.openmp_threads];

  // loop all atoms but skip frozen atoms
  if (system.stats.MCstep == 0 || system.constants.ensemble == ENSEMBLE_UVT) { // only changes if N changes
#pragma omp parallel
    {
      int thread_id = omp_get_thread_num();
      int nthreads_local = omp_get_num_threads();
      if (thread_id==0) nthreads = nthreads_local;

      const double alpha=system.constants.ewald_alpha;
      const double sqrtPI = sqrt(M_PI);
      double charge, localsum=0;

      int counter=-1;
      for (int i=0; i<system.molecules.size(); i++) {
        for (int j=0; j<system.molecules[i].atoms.size(); j++) {
          counter++;
          if ((counter + thread_id) % nthreads_local != 0) continue;
          if ((!system.molecules[i].atoms[j].frozen) &&
              system.molecules[i].atoms[j].C != 0) {
            charge = system.molecules[i].atoms[j].C;
            localsum -= alpha* charge * charge / sqrtPI;
          }
        } // end for atom i in molecule j
      } // end for molecule j
      pot_chunk[thread_id] = localsum;
    } // end OMP block
    for (int i=0; i<nthreads; i++) potential += pot_chunk[i];
  } // end if re-calculate
  else {
    potential = system.stats.es_self.value;
  }
  return potential;
}
#endif


double coulombic_ewald(System &system) {
  // Ewald method for coulombic
  double potential;


  double self, real, recip;
#ifdef OMP
  double start=omp_get_wtime();
  if (system.constants.openmp_threads > 0) {
    self = coulombic_self_omp(system);
    real = coulombic_real_omp(system);
    recip = coulombic_reciprocal_omp(system);
  } else {
    self = coulombic_self(system);
    real = coulombic_real(system);
    recip = coulombic_reciprocal(system);
  }
  double end=omp_get_wtime();
  //printf("es energy time = %f\n",end-start);
#else
  self = coulombic_self(system);
  real = coulombic_real(system);
  recip = coulombic_reciprocal(system);
#endif


  system.stats.es_self.value = self;
  system.stats.es_real.value = real;
  system.stats.es_recip.value = recip;

  potential = self + real + recip;

  return potential;
}

double coulombic(System &system) { // old super basic coulombic
  double potential = 0;
  double r, q1, q2;

  for (int i = 0; i < system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (int k = i+1; k < system.molecules.size(); k++) {
        for (int l =0; l < system.molecules[k].atoms.size(); l++) {
          if (!(system.molecules[i].atoms[j].C == 0 || system.molecules[k].atoms[l].C ==0)) {

            double* distances = getDistanceXYZ(system,i,j,k,l);
            r = distances[3];

            q1 = system.molecules[i].atoms[j].C;
            q2 = system.molecules[k].atoms[l].C;

            potential += q1*q2/r;
          } // end if nonzero charges
        } // end l
      } // end k
    } // end j
  } // end i
  return potential;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/34: distance.cpp
// RELATIVE PATH: mcmd-cuda/distance.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <vector>

// by giving molecule/atom IDs
double * getDistanceXYZ(System &system, int i, int j, int k, int l) {
  if (system.constants.all_pbc) {
    // calculate distance between atoms
    double rimg;
    double d[3],di[3],img[3],dimg[3];
    int p,q;
    double r,r2,ri,ri2;

    // get dx dy dz
    for (int n=0; n<3; n++) d[n] = system.molecules[i].atoms[j].pos[n] - system.molecules[k].atoms[l].pos[n];

    // images from reciprocal basis.
    for (p=0; p<3; p++) {
      img[p] = 0;
      for (q=0; q<3; q++) {
        img[p] += system.pbc.reciprocal_basis[q][p]*d[q];
      }
      img[p] = rint(img[p]);
    }

    // get d_image
    for (p=0; p<3; p++) {
      di[p]=0;
      for (q=0; q<3; q++) {
        di[p] += system.pbc.basis[q][p]*img[q];
      }
    }

    // correct displacement
    for (p=0; p<3; p++)
      di[p] = d[p] - di[p];

    // pythagorean terms
    r2=0;
    ri2=0;
    for (p=0; p<3; p++) {
      r2 += d[p]*d[p];
      ri2 += di[p]*di[p];
    }
    r = sqrt(r2);
    ri = sqrt(ri2);

    if (ri != ri) {
      rimg = r;
      for (p=0; p<3; p++)
        dimg[p] = d[p];
    } else {
      rimg = ri;
      for (p=0; p<3; p++)
        dimg[p] = di[p];
    }

    static double output[4];
    for (p=0; p<3; p++) output[p] = dimg[p];
    output[3] = rimg;
    return output;
  }
  else // NO PBC calculation.
  {
    // no PBC r
    double d[3];
    for (int n=0; n<3; n++) d[n] = system.molecules[i].atoms[j].pos[n] - system.molecules[k].atoms[l].pos[n];
    static double output[4];
    for (int p=0; p<3; p++) output[p] = d[p];
    output[3] = sqrt(dddotprod(d, d));
    return output;
  }
}

// by giving two r vectors.
double * getR(System &system, double * com1, double * com2, int pbcflag) {
  if (pbcflag) {
    double rimg;
    double d[3],di[3],img[3],dimg[3];
    int p,q;
    double r,r2,ri,ri2;

    // get dx dy dz
    for (int n=0; n<3; n++) d[n] = com1[n] - com2[n];

    // images from reciprocal basis.
    for (p=0; p<3; p++) {
      img[p] = 0;
      for (q=0; q<3; q++) {
        img[p] += system.pbc.reciprocal_basis[q][p]*d[q];
      }
      img[p] = rint(img[p]);
    }

    // get d_image
    for (p=0; p<3; p++) {
      di[p]=0;
      for (q=0; q<3; q++) {
        di[p] += system.pbc.basis[q][p]*img[q];
      }
    }

    // correct displacement
    for (p=0; p<3; p++)
      di[p] = d[p] - di[p];

    // pythagorean terms
    r2=0;
    ri2=0;
    for (p=0; p<3; p++) {
      r2 += d[p]*d[p];
      ri2 += di[p]*di[p];
    }
    r = sqrt(r2);
    ri = sqrt(ri2);

    if (ri != ri) {
      rimg = r;
      for (p=0; p<3; p++)
        dimg[p] = d[p];
    } else {
      rimg = ri;
      for (p=0; p<3; p++)
        dimg[p] = di[p];
    }

    static double output[4];
    for (p=0; p<3; p++) output[p] = dimg[p];
    output[3] = rimg;
    return output;

  } else {
    // no pbc
    double d[3];
    for (int n=0; n<3; n++) d[n] = com1[n] - com2[n];
    static double output[4];
    for (int p=0; p<3; p++) output[p] = d[p];
    output[3] = sqrt(dddotprod(d, d));
    return output;
  }
}






////////////////////////////////////////////////////////////////////////////////
// FILE 8/34: force_kernel.cu
// RELATIVE PATH: mcmd-cuda/force_kernel.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdio.h>
#include <cuda.h>

// minimal data needed to compute forces on a device
typedef struct atom_t {
  double pos[3] = {0,0,0};
  double eps=0; // lj
  double sig=0; // lj
  double charge=0;
  double f[3] = {0,0,0}; // force
  int molid=0;
  int frozen=0;
  double u[3] = {0,0,0}; // dipole
  double polar=0; // polarizability
} d_atom;

__global__
void calculateForceKernel(
  d_atom *__restrict__ atom_list, 
  const int N,
  const double cutoffD,
  const double *__restrict__ basis,
  const double *__restrict__ reciprocal_basis,
  const int pformD,
  const double ewald_alpha,
  const int kmax,
  const int kspace,
  const double polar_damp)
{
  // only run for real atoms (no ghost threads)
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  if(i < N) {
    const d_atom anchoratom = atom_list[i];
    const int pform = pformD;
    const double damp = polar_damp;
    const double alpha = ewald_alpha;
    const double cutoff = cutoffD;
    double rimg, rsq;
    const double sqrtPI=sqrt(M_PI);
    double d[3], di[3], img[3], dimg[3],r,r2,ri,ri2;
    int q,j,n;
    double sig,eps,r6,s6,u[3]= {0,0,0};
    double af[3] = {0,0,0}; // accumulated forces for anchoratom
    double holder,chargeprod; // for ES force

    // if LJ
    if (pform == 0 || pform == 1 || pform == 2) {
      for (j=i+1; j<N; j++) {

        if (anchoratom.molid == atom_list[j].molid) continue; // skip same molecule
        if (anchoratom.frozen && atom_list[j].frozen) continue; // skip frozens

        // LB mixing
        sig = anchoratom.sig;
        if (sig != atom_list[j].sig) sig = 0.5*(sig+atom_list[j].sig);
        eps = anchoratom.eps;
        if (eps != atom_list[j].eps) eps = sqrt(eps * atom_list[j].eps);
        if (sig == 0 || eps == 0) continue;

        // get R (nearest image)
        for (n=0; n<3; n++) d[n] = anchoratom.pos[n] - atom_list[j].pos[n];
        for (n=0; n<3; n++) {
          img[n]=0;
          for (q=0; q<3; q++) {
            img[n] += reciprocal_basis[n*3+q]*d[q];
          }
          img[n] = rint(img[n]);
        }
        for (n=0; n<3; n++) {
          di[n] = 0;
          for (q=0; q<3; q++) {
            di[n] += basis[n*3+q]*img[q];
          }
          di[n] = d[n] - di[n];
        }

        r2=0;
        ri2=0;
        for (n=0; n<3; n++) {
          r2 += d[n]*d[n];
          ri2 += di[n]*di[n];
        }
        r = sqrt(r2);
        ri = sqrt(ri2);
        if (ri != ri) {
          rimg=r;
          rsq=r2;
          for (n=0; n<3; n++) dimg[n] = d[n];
        } else {
          rimg=ri;
          rsq=ri2;
          for (n=0; n<3; n++) dimg[n] = di[n];
        }
        // distance is now rimg

        if (rimg <= cutoff) {
          r6 = rsq*rsq*rsq;
          s6 = sig*sig;
          s6 *= s6 * s6;

          for (n=0; n<3; n++) {
            holder = 24.0*dimg[n]*eps*(2*(s6*s6)/(r6*r6*rsq) - s6/(r6*rsq));
            atomicAdd(&(atom_list[j].f[n]), -holder);
            af[n] += holder;
          }
        }
      } // end pair j

      // finally add the accumulated forces (stored on register) to the anchor atom
      for (n=0; n<3; n++)
        atomicAdd(&(atom_list[i].f[n]), af[n]);

    } // end if LJ

    // ==============================================================================
    // Now handle electrostatics
    // ==============================================================================
    if (pform == 1 || pform == 2) {
      for (n=0; n<3; n++) af[n]=0; // reset register-stored force for anchoratom.
      double invV;
      int l[3], p, q;
      double k[3], k_sq, fourPI = 4.0*M_PI;
      invV =  basis[0] * (basis[4]*basis[8] - basis[7]*basis[5] );
      invV += basis[3] * (basis[7]*basis[2] - basis[1]*basis[8] );
      invV += basis[6] * (basis[1]*basis[5] - basis[5]*basis[2] );
      invV = 1.0/invV;

      for (j=0; j<N; j++) {
        if (anchoratom.frozen && atom_list[j].frozen) continue; // don't do frozen pairs
        if (anchoratom.charge == 0 || atom_list[j].charge == 0) continue; // skip 0-force
        if (i==j) continue; // don't do atom with itself

        // get R (nearest image)
        for (n=0; n<3; n++) d[n] = anchoratom.pos[n] - atom_list[j].pos[n];
        for (n=0; n<3; n++) {
          img[n]=0;
          for (q=0; q<3; q++) {
            img[n] += reciprocal_basis[n*3+q]*d[q];
          }
          img[n] = rint(img[n]);
        }
        for (n=0; n<3; n++) {
          di[n] = 0;
          for (q=0; q<3; q++) {
            di[n] += basis[n*3+q]*img[q];
          }
        }
        for (n=0; n<3; n++) di[n] = d[n] - di[n];
        r2=0;
        ri2=0;
        for (n=0; n<3; n++) {
          r2 += d[n]*d[n];
          ri2 += di[n]*di[n];
        }
        r = sqrt(r2);
        ri = sqrt(ri2);
        if (ri != ri) {
          rimg=r;
          rsq=r2;
          for (n=0; n<3; n++) dimg[n] = d[n];
        } else {
          rimg=ri;
          rsq=ri2;
          for (n=0; n<3; n++) dimg[n] = di[n];
        }

        // real-space
        if (rimg <= cutoff && (anchoratom.molid < atom_list[j].molid)) { // non-duplicated pairs, not intramolecular, not beyond cutoff
          chargeprod = anchoratom.charge * atom_list[j].charge;
          for (n=0; n<3; n++) u[n] = dimg[n]/rimg;
          for (n=0; n<3; n++) {
            holder = -((-2.0*chargeprod*alpha*exp(-alpha*alpha*rsq))/(sqrtPI*rimg) - (chargeprod*erfc(alpha*rimg)/rsq))*u[n];
            af[n] += holder;
            atomicAdd(&(atom_list[j].f[n]), -holder);
          }
        }
        // k-space
        if (kspace && (anchoratom.molid < atom_list[j].molid)) {
          chargeprod = anchoratom.charge * atom_list[j].charge;

          for (n=0; n<3; n++) {
            for (l[0] = 0; l[0] <= kmax; l[0]++) {
              for (l[1] = (!l[0] ? 0 : -kmax); l[1] <= kmax; l[1]++) {
                for (l[2] = ((!l[0] && !l[1]) ? 1 : -kmax); l[2] <= kmax; l[2]++) {
                  // skip if norm is out of sphere
                  if (l[0]*l[0] + l[1]*l[1] + l[2]*l[2] > kmax*kmax) continue;
                  /* get reciprocal lattice vectors */
                  for (p=0; p<3; p++) {
                    for (q=0, k[p] = 0; q < 3; q++) {
                      k[p] += 2.0*M_PI*reciprocal_basis[3*q+p] * l[q];
                    }
                  }
                  k_sq = k[0]*k[0] + k[1]*k[1] + k[2]*k[2];

                  holder = chargeprod * invV * fourPI * k[n] *
                    exp(-k_sq/(4*alpha*alpha))*
                    sin(k[0]*dimg[0] + k[1]*dimg[1] + k[2]*dimg[2])/k_sq * 2; // times 2 b/c half-Ewald sphere

                  af[n] += holder;
                  atomicAdd(&(atom_list[j].f[n]), -holder);

                } // end for l[2], n
              } // end for l[1], m
            } // end for l[0], l
          } // end 3d
        }

      } // end pair loop j

      // finally add ES contribution to anchor-atom
      for (n=0; n<3; n++) atomicAdd(&(atom_list[i].f[n]), af[n]);
    } // end ES component

    // ============================================================
    // Polarization
    // ============================================================
    if (pform == 2) {
      double common_factor, r, rinv, r2, r2inv, r3, r3inv, r5inv, r7inv;
      double x2,y2,z2,x,y,z;
      double udotu, ujdotr, uidotr;
      const double cc2inv = 1.0/(cutoff*cutoff);
      double t1,t2,t3,p1,p2,p3,p4,p5;
      const double u_i[3] = {anchoratom.u[0], anchoratom.u[1], anchoratom.u[2]};
      double u_j[3];
      // loop all pair atoms
      for (int j=i+1; j<N; j++) {
        for (n=0; n<3; n++) af[n] = 0; // reset local force for this pair.
        if (anchoratom.molid == atom_list[j].molid) continue; // no same-molecule
        // get R (nearest image)
        
        for (n=0; n<3; n++) d[n] = anchoratom.pos[n] - atom_list[j].pos[n];
        for (n=0; n<3; n++) {
          img[n]=0;
          for (q=0; q<3; q++) {
            img[n] += reciprocal_basis[n*3+q]*d[q];
          }
          img[n] = rint(img[n]);
        }
        for (n=0; n<3; n++) {
          di[n] = 0;
          for (q=0; q<3; q++) {
            di[n] += basis[n*3+q]*img[q];
          }
        }
        for (n=0; n<3; n++) di[n] = d[n] - di[n];
        r2=0;
        ri2=0;
        for (n=0; n<3; n++) {
          r2 += d[n]*d[n];
          ri2 += di[n]*di[n];
        }
        r = sqrt(r2);
        ri = sqrt(ri2);
        if (ri != ri) {
          rimg=r;
          rsq=r2;
          for (n=0; n<3; n++) dimg[n] = d[n];
        } else {
          rimg=ri;
          rsq=ri2;
          for (n=0; n<3; n++) dimg[n] = di[n];
        }
        // got pair displacements

        if (rimg > cutoff) continue; // skip outside cutoff
        r = rimg;
        x = dimg[0];
        y = dimg[1];
        z = dimg[2];
        x2 = x*x;
        y2 = y*y;
        z2 = z*z;
        r2 = r*r;
        r3 = r2*r;
        rinv = 1./r;
        r2inv = rinv*rinv;
        r3inv = r2inv*rinv;
        for (n=0; n<3; n++) u_j[n] = atom_list[j].u[n];

        // (1) u_i -- q_j
        if (atom_list[j].charge != 0 && anchoratom.polar != 0) {
          common_factor = atom_list[j].charge * r3inv;

          af[0] += common_factor*((u_i[0]*(r2inv*(-2*x2 + y2 + z2) - cc2inv*(y2 + z2))) + (u_i[1]*(r2inv*(-3*x*y) + cc2inv*x*y)) + (u_i[2]*(r2inv*(-3*x*z) + cc2inv*x*z)));

          af[1] += common_factor*(u_i[0]*(r2inv*(-3*x*y) + cc2inv*x*y) + u_i[1]*(r2inv*(-2*y2 + x2 + z2) - cc2inv*(x2 + z2)) + u_i[2]*(r2inv*(-3*y*z) + cc2inv*y*z));

          af[2] += common_factor*(u_i[0]*(r2inv*(-3*x*z) + cc2inv*x*z) + u_i[1]*(r2inv*(-3*y*z) + cc2inv*y*z) + u_i[2]*(r2inv*(-2*z2 + x2 + y2) - cc2inv*(x2 + y2)));

        }

        // (2) u_j -- q_i
        if (anchoratom.charge != 0 && atom_list[j].polar != 0) {
          common_factor = anchoratom.charge * r3inv;

          af[0] -= common_factor*((u_j[0]*(r2inv*(-2*x2 + y2 + z2) - cc2inv*(y2 + z2))) + (u_j[1]*(r2inv*(-3*x*y) + cc2inv*x*y)) + (u_j[2]*(r2inv*(-3*x*z) + cc2inv*x*z)));

          af[1] -= common_factor*(u_j[0]*(r2inv*(-3*x*y) + cc2inv*x*y) + u_j[1]*(r2inv*(-2*y2 + x2 + z2) - cc2inv*(x2 + z2)) + u_j[2]*(r2inv*(-3*y*z) + cc2inv*y*z));

          af[2] -= common_factor*(u_j[0]*(r2inv*(-3*x*z) + cc2inv*x*z) + u_j[1]*(r2inv*(-3*y*z) + cc2inv*y*z) + u_j[2]*(r2inv*(-2*z2 + x2 + y2) - cc2inv*(x2 + y2)));
        }

        // (3) u_i -- u_j
        if (anchoratom.polar != 0 && atom_list[j].polar != 0) {
          r5inv = r2inv*r3inv;
          r7inv = r5inv*r2inv;
          udotu = u_i[0]*u_j[0] + u_i[1]*u_j[1] + u_i[2]*u_j[2];
          uidotr = u_i[0]*dimg[0] + u_i[1]*dimg[1] + u_i[2]*dimg[2];
          ujdotr = u_j[0]*dimg[0] + u_j[1]*dimg[1] + u_j[2]*dimg[2];

          t1 = exp(-damp*r);
          t2 = 1. + damp*r + 0.5*damp*damp*r2;
          t3 = t2 + damp*damp*damp*r3/6.;
          p1 = 3*r5inv*udotu*(1. - t1*t2) - r7inv*15.*uidotr*ujdotr*(1. - t1*t3);
          p2 = 3*r5inv*ujdotr*(1. - t1*t3);
          p3 = 3*r5inv*uidotr*(1. - t1*t3);
          p4 = -udotu*r3inv*(-t1*(damp*rinv + damp*damp) + rinv*t1*damp*t2);
          p5 = 3*r5inv*uidotr*ujdotr*(-t1*(rinv*damp + damp*damp + 0.5*r*damp*damp*damp) + rinv*t1*damp*t3);

          af[0] += p1*x + p2*u_i[0] + p3*u_j[0] + p4*x + p5*x;
          af[1] += p1*y + p2*u_i[1] + p3*u_j[1] + p4*y + p5*y;
          af[2] += p1*z + p2*u_i[2] + p3*u_j[2] + p4*z + p5*z;
        }

        // apply Newton for pair.
        for (n=0; n<3; n++) {
          atomicAdd(&(atom_list[i].f[n]), af[n]);
          atomicAdd(&(atom_list[j].f[n]), -af[n]);
        }
      } // end pair loop with atoms j
    } // end polarization forces
  } // end if i<n (all threads)
}

void force_kernel(
    const int total_atoms, 
    const int block_size,
    const int pform,
    const double cutoff,
    const double ewald_alpha,
    const int ewald_kmax,
    const int kspace_option,
    const double polar_damp,
    const double *h_basis,
    const double *h_rbasis,
    d_atom *h_atom_list)
{
  // allocate memory on device
  double *d_basis;
  double *d_rbasis;
  d_atom *d_atom_list;

  const int basis_size = sizeof(double) * 9;
  const int atoms_size = sizeof(d_atom) * total_atoms;

  cudaMalloc((void**) &d_basis, basis_size);
  cudaMemcpy(d_basis, h_basis, basis_size, cudaMemcpyHostToDevice);
  cudaMalloc((void**) &d_rbasis, basis_size);
  cudaMemcpy(d_rbasis, h_rbasis, basis_size, cudaMemcpyHostToDevice);
  cudaMalloc((void**) &d_atom_list, atoms_size);
  cudaMemcpy(d_atom_list, h_atom_list, atoms_size, cudaMemcpyHostToDevice);

  // grid elements
  int dimGrid = ceil((float)total_atoms / block_size);
  int dimBlock = block_size;

  calculateForceKernel <<< dim3(dimGrid), dim3(dimBlock) >>> (
      d_atom_list, total_atoms, cutoff, d_basis, d_rbasis, pform, 
      ewald_alpha, ewald_kmax, kspace_option, polar_damp);

  cudaMemcpy(h_atom_list, d_atom_list, atoms_size, cudaMemcpyDeviceToHost);

  cudaFree(d_atom_list);
  cudaFree(d_basis);
  cudaFree(d_rbasis);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/34: fugacity.cpp
// RELATIVE PATH: mcmd-cuda/fugacity.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <string>

#define MAXLINE 512
#define NA_MPMC 6.0221415e23
#define KB_MPMC 1.3806503e-23
#define ATM2PASCALS 101325.0
#define ATM2PSI 14.6959488

void output(string msg) {
  printf("%s", msg.c_str());
  fflush(stdout);
}


#define BACK_H2_ALPHA  1.033
#define BACK_H2_U0  38.488
#define BACK_H2_V00  9.746
#define BACK_H2_N  0.00
#define BACK_C    0.12

#define BACK_MAX_M  9
#define BACK_MAX_N  4


//custom fugacity functions for fugacity paper
//experimental data
// Luciano Laratelli
double phast_q_star(double pressure)
{
  double square= 8.2e-05 * pressure * pressure;
  double linear= 0.003089 * pressure;
  double constant = 1.005018;
  return(pressure * (square + linear + constant));
}

double phast_star(double pressure)
{
  double square= 8.6e-05 * pressure * pressure;
  double linear= .000735 * pressure;
  double constant = 1.012135;
  return(pressure * (square + linear + constant));
}

double trappe(double pressure)
{
  double square= .000129 * pressure * pressure;
  double linear= .002365 * pressure;
  double constant = 1.010909;
  std::cout << "******************************************" << std::endl;
  std::cout << (pressure * (square + linear + constant)) << std::endl;
  std::cout << "******************************************" << std::endl;
  return(pressure * (square + linear + constant));
}

double h2_comp_back(double temperature, double pressure) {

  double alpha, y;        /* repulsive part of the compressibility factor */
  double V, V0, u, D[BACK_MAX_M][BACK_MAX_N];  /* attractive part */
  int n, m;          /* indices for double sum of attractive part */
  double comp_factor;
  double comp_factor_repulsive;
  double comp_factor_attractive;

  /* setup the BACK universal D constants */
  D[0][0] = -8.8043;
  D[0][1] = 2.9396;
  D[0][2] = -2.8225;
  D[0][3] = 0.34;
  D[1][0] = 4.164627;
  D[1][1] = -6.0865383;
  D[1][2] = 4.7600148;
  D[1][3] = -3.1875014;
  D[2][0] = -48.203555;
  D[2][1] = 40.137956;
  D[2][2] = 11.257177;
  D[2][3] = 12.231796;
  D[3][0] = 140.4362;
  D[3][1] = -76.230797;
  D[3][2] = -66.382743;
  D[3][3] = -12.110681;
  D[4][0] = -195.23339;
  D[4][1] = -133.70055;
  D[4][2] = 69.248785;
  D[4][3] = 0.0;
  D[5][0] = 113.515;
  D[5][1] = 860.25349;
  D[5][2] = 0.0;
  D[5][3] = 0.0;
  D[6][0] = 0.0;
  D[6][1] = -1535.3224;
  D[6][2] = 0.0;
  D[6][3] = 0.0;
  D[7][0] = 0.0;
  D[7][1] = 1221.4261;
  D[7][2] = 0.0;
  D[7][3] = 0.0;
  D[8][0] = 0.0;
  D[8][1] = -409.10539;
  D[8][2] = 0.0;
  D[8][3] = 0.0;

  /* calculate attractive part */
  V0 = BACK_H2_V00*(1.0 - BACK_C*exp(-3.0*BACK_H2_U0/temperature));
  V = NA_MPMC*KB_MPMC*temperature/(pressure*ATM2PASCALS*1.0e-6);
  u = BACK_H2_U0*(1.0 + BACK_H2_N/temperature);

  comp_factor_attractive = 0;
  for(n = 0; n < BACK_MAX_N; n++)
    for(m = 0; m < BACK_MAX_M; m++)
      comp_factor_attractive += ((double)(m+1))*D[m][n]*pow(u/temperature, ((double)(n+1)))*pow(V0/V, ((double)(m+1)));

  /* calculate repulsive part */
  alpha = BACK_H2_ALPHA;
  y = (M_PI*sqrt(2.0)/6.0)*(pressure*ATM2PASCALS*1.0e-6)/(NA_MPMC*KB_MPMC*temperature)*V0;
  comp_factor_repulsive = 1.0 + (3.0*alpha - 2.0)*y;
  comp_factor_repulsive += (3.0*pow(alpha, 2) - 3.0*alpha + 1.0)*pow(y, 2);
  comp_factor_repulsive -= pow(alpha, 2)*pow(y, 3);
  comp_factor_repulsive /= pow((1.0 - y), 3);

  comp_factor = comp_factor_repulsive + comp_factor_attractive;
  return(comp_factor);

}



/* use the semi-empirical BACK equation of state */
/* Tomas Boublik, "The BACK equation of state for hydrogen and related compounds", Fluid Phase Equilibria, 240, 96-100 (2005) */

double h2_fugacity_back(double temperature, double pressure) {

  double fugacity_coefficient, fugacity;
  double comp_factor;
  double P, dP;
  char linebuf[MAXLINE];

  /* integrate (z-1)/P from 0 to P */
  fugacity_coefficient = 0;
  for(P = 0.001, dP = 0.001; P <= pressure; P += dP) {

    comp_factor = h2_comp_back(temperature, P);
    fugacity_coefficient += dP*(comp_factor - 1.0)/P;

  }
  fugacity_coefficient = exp(fugacity_coefficient);

  comp_factor = h2_comp_back(temperature, pressure);
  sprintf(linebuf, "INPUT: BACK compressibility factor at %.3f atm is %.3f\n", pressure, comp_factor);
  output(linebuf);

  fugacity = pressure*fugacity_coefficient;
  return(fugacity);

}



/* calculate the fugacity correction for H2 for 0 C and higher */
/* this empirical relation follows from: */
/* H.R. Shaw, D.F. Wones, American Journal of Science, 262, 918-929 (1964) */
double h2_fugacity_shaw(double temperature, double pressure) {

  double C1, C2, C3;
  double fugacity, fugacity_coefficient;

  C1 = -3.8402*pow(temperature, 1.0/8.0) + 0.5410;
  C1 = exp(C1);

  C2 = -0.1263*pow(temperature, 1.0/2.0) - 15.980;
  C2 = exp(C2);

  C3 = -0.11901*temperature - 5.941;
  C3 = exp(C3);
  C3 *= 300.0;

  fugacity_coefficient = C1*pressure - C2*pow(pressure, 2) + C3*exp(-pressure/300.0 - 1.0);
  fugacity_coefficient = exp(fugacity_coefficient);
  fugacity = fugacity_coefficient*pressure;

  return(fugacity);

}

/* fugacity for low temperature and up to 200 atm */
/* Zhou, Zhou, Int. J. Hydrogen Energy, 26, 597-601 (2001) */
double h2_fugacity_zhou(double temperature, double pressure) {

  double fugacity, fugacity_coefficient;

  pressure *= ATM2PSI;

  fugacity_coefficient = -1.38130e-4*pressure;
  fugacity_coefficient += 4.67096e-8*pow(pressure, 2)/2;
  fugacity_coefficient += 5.93690e-12*pow(pressure, 3)/3;
  fugacity_coefficient += -3.24527e-15*pow(pressure, 4)/4;
  fugacity_coefficient += 3.54211e-19*pow(pressure, 5)/5;

  pressure /= ATM2PSI;

  fugacity_coefficient = exp(fugacity_coefficient);
  fugacity = pressure*fugacity_coefficient;

  return(fugacity);

}



double h2_fugacity(double temperature, double pressure) {

  if((temperature == 77.0) && (pressure <= 200.0)) {

    output("INPUT: fugacity calculation using Zhou function\n");
    return(h2_fugacity_zhou(temperature, pressure));

  }  else if(temperature >= 273.15) {

    output("INPUT: fugacity calculation using Shaw function\n");
    return(h2_fugacity_shaw(temperature, pressure));

  } else {

    output("INPUT: fugacity calculation using BACK EoS\n");
    return(h2_fugacity_back(temperature, pressure));

  }

  //return(0); /* NOT REACHED */

}


#define MWCH4 16.043
#define BACK_CH4_ALPHA  1.000
#define BACK_CH4_U0     188.047
#define BACK_CH4_V00    21.532
#define BACK_CH4_N      2.40
#define BACK_C          0.12

#define BACK_MAX_M      9
#define BACK_MAX_N      4

double ch4_comp_back(double temperature, double pressure) {

  double alpha, y;                                /* repulsive part of the compressibility factor */
  double V, V0, u, D[BACK_MAX_M][BACK_MAX_N];     /* attractive part */
  int n, m;                                       /* indices for double sum of attractive part */
  double comp_factor;
  double comp_factor_repulsive;
  double comp_factor_attractive;
  // double fugacity;  (unused variable)

  /* setup the BACK universal D constants */
  D[0][0] = -8.8043;
  D[0][1] = 2.9396;
  D[0][2] = -2.8225;
  D[0][3] = 0.34;
  D[1][0] = 4.164627;
  D[1][1] = -6.0865383;
  D[1][2] = 4.7600148;
  D[1][3] = -3.1875014;
  D[2][0] = -48.203555;
  D[2][1] = 40.137956;
  D[2][2] = 11.257177;
  D[2][3] = 12.231796;
  D[3][0] = 140.4362;
  D[3][1] = -76.230797;
  D[3][2] = -66.382743;
  D[3][3] = -12.110681;
  D[4][0] = -195.23339;
  D[4][1] = -133.70055;
  D[4][2] = 69.248785;
  D[4][3] = 0.0;
  D[5][0] = 113.515;
  D[5][1] = 860.25349;
  D[5][2] = 0.0;
  D[5][3] = 0.0;
  D[6][0] = 0.0;
  D[6][1] = -1535.3224;
  D[6][2] = 0.0;
  D[6][3] = 0.0;
  D[7][0] = 0.0;
  D[7][1] = 1221.4261;
  D[7][2] = 0.0;
  D[7][3] = 0.0;
  D[8][0] = 0.0;
  D[8][1] = -409.10539;
  D[8][2] = 0.0;
  D[8][3] = 0.0;

  /* calculate attractive part */
  V0 = BACK_CH4_V00*(1.0 - BACK_C*exp(-3.0*BACK_CH4_U0/temperature));
  V = NA_MPMC*KB_MPMC*temperature/(pressure*ATM2PASCALS*1.0e-6);
  u = BACK_CH4_U0*(1.0 + BACK_CH4_N/temperature);

  comp_factor_attractive = 0;
  for(n = 0; n < BACK_MAX_N; n++)
    for(m = 0; m < BACK_MAX_M; m++)
      comp_factor_attractive += ((double)(m+1))*D[m][n]*pow(u/temperature, ((double)(n+1)))*pow(V0/V, ((double)(m+1)));

  /* calculate repulsive part */
  alpha = BACK_CH4_ALPHA;
  y = (M_PI*sqrt(2.0)/6.0)*(pressure*ATM2PASCALS*1.0e-6)/(NA_MPMC*KB_MPMC*temperature)*V0;
  comp_factor_repulsive = 1.0 + (3.0*alpha - 2.0)*y;
  comp_factor_repulsive += (3.0*pow(alpha, 2) - 3.0*alpha + 1.0)*pow(y, 2);
  comp_factor_repulsive -= pow(alpha, 2)*pow(y, 3);
  comp_factor_repulsive /= pow((1.0 - y), 3);

  comp_factor = comp_factor_repulsive + comp_factor_attractive;
  return(comp_factor);

}


double ch4_fugacity_NIST(double temperature, double pressure) {

  // doug
  // a fitted polynomial 5th-order (in x and y) function from NIST
  // data scraped by Luci's thing
  // the actual paper
  double p00 = 86.68 ;
  double p10 = -1.994 ;
  double p01 = -2.599 ;
  double p20 = 0.01733 ;
  double p11 = 0.0334 ;
  double p02 = -6.624e-05 ;
  double p30 = -7.144e-05 ;
  double p21 = -0.0001066 ;
  double p12 = 1.329e-06 ;
  double p03 = -4.921e-06 ;
  double p40 = 1.405e-07 ;
  double p31 = 1.24e-07 ;
  double p22 = -4.097e-09 ;
  double p13 = -1.381e-08 ;
  double p04 = 2.854e-07 ;
  double p50 = -1.06e-10 ;
  double p41 = -2.587e-11 ;
  double p32 = 4.766e-12 ;
  double p23 = 4.47e-12 ;
  double p14 = 1.695e-10 ;
  double p05 = -4.594e-09 ;
  double x = temperature;
  double y = pressure;
  double fug = p00 + p10*x + p01*y + p20*x*x + p11*x*y + p02*y*y + p30*x*x*x
    + p21*x*x*y + p12*x*y*y + p03*y*y*y + p40*x*x*x*x + p31*x*x*x*y
    + p22*x*x*y*y + p13*x*y*y*y + p04*y*y*y*y + p50*x*x*x*x*x + p41*x*x*x*x*y
    + p32*x*x*x*y*y + p23*x*x*y*y*y + p14*x*y*y*y*y + p05*y*y*y*y*y;

  return fug;
}


/* Incorporate BACK EOS */
double ch4_fugacity_back(double temperature, double pressure) {

  double fugacity_coefficient, fugacity;
  double comp_factor;
  double P, dP;
  char linebuf[MAXLINE];

  /* integrate (z-1)/P from 0 to P */
  fugacity_coefficient = 0;
  for(P = 0.001, dP = 0.001; P <= pressure; P += dP) {

    comp_factor = ch4_comp_back(temperature, P);
    fugacity_coefficient += dP*(comp_factor - 1.0)/P;

  }
  fugacity_coefficient = exp(fugacity_coefficient);

  comp_factor = ch4_comp_back(temperature, pressure);
  sprintf(linebuf, "INPUT: CH4 BACK compressibility factor at %.3f atm is %.3f\n", pressure, comp_factor);
  output(linebuf);

  fugacity = pressure*fugacity_coefficient;
  return(fugacity);
}
/* Apply the Peng-Robinson EoS to methane */
double ch4_fugacity_PR(double temperature, double pressure) {

  double Z, A, B, aa, bb, TcCH4, PcCH4, Tr;
  double alpha, alpha2, wCH4, R, Q, X, j, k, l;
  double theta, Q3;
  double uu, U, V, root1, root2, root3, stuff1, stuff2, stuff3; //, answer; (unused variable)
  double f1, f2, f3, f4, fugacity, lnfoverp;
  double pi=acos(-1.0);

  /*Peng Robinson variables and equations for CH4 units K,atm, L, mole*/
  TcCH4 = 190.564;    /* K */
  PcCH4 = 45.391;    /* atm */
  wCH4  = 0.01142;
  R     = 0.08206;   /* gas constant atmL/moleK */

  aa = (0.45724*R*R*TcCH4*TcCH4) / PcCH4;
  bb = (0.07780*R*TcCH4) / PcCH4;
  Tr = temperature / TcCH4;
  stuff1 = 0.37464 + 1.54226*wCH4 - 0.26992*wCH4*wCH4;
  stuff2=1.0-sqrt(Tr);
  alpha=1.0+stuff1*stuff2;
  alpha2=alpha*alpha;
  A=alpha2*aa*pressure/(R*R*temperature*temperature);
  B=bb*pressure/(R*temperature);

  /* solving a cubic equation part */
  j=-1.0*(1-B);
  k=A-3.0*B*B-2.0*B;
  l= -1*(A*B- B*B -B*B*B);
  Q=(j*j-3.0*k)/9.0;
  X=(2.0*j*j*j -9.0*j*k+27.0*l)/54.0;
  Q3=Q*Q*Q;

  /* Need to check X^2 < Q^3 */
  if((X*X)<(Q*Q*Q)) {   /* THREE REAL ROOTS  */
    theta=acos((X/sqrt(Q3)));
    root1=-2.0*sqrt(Q)*cos(theta/3.0)-j/3.0;
    root2=-2.0*sqrt(Q)*cos((theta+2.0*pi)/3.0)-j/3.0;
    root3=-2.0*sqrt(Q)*cos((theta-2.0*pi)/3.0)-j/3.0;

    /*Choose the root closest to 1, which is "ideal gas law" */
    if((1.0-root1)<(1.0-root2) && (1.0-root1)<(1.0-root3))
      Z=root1;
    else if((1.0-root2)<(1.0-root3) && (1.0-root2)<(1.0-root1))
      Z=root2;
    else
      Z=root3;
  }
  else {   /* ONLY ONE real root */
    stuff3= X*X-Q*Q*Q;
    uu=X-sqrt(stuff3);
    /*Power function must have uu a positive number*/
    if(uu<0.0)
      uu=-1.0*uu;
    U=pow(uu,(1.0/3.0));
    V=Q/U;
    root1=U+V-j/3.0;
    Z=root1;
  }

  /* using Z calculate the fugacity */
  f1=(Z-1.0)-log(Z-B);
  f2=A/(2.0*sqrt(2.0)*B);
  f3=Z+(1.0+sqrt(2.0))*B;
  f4=Z+(1.0-sqrt(2.0))*B;
  lnfoverp=f1-f2*log(f3/f4);
  fugacity=exp(lnfoverp)*pressure;

  return(fugacity);
}


/* ***************************** CH4 EQUATION OF STATE *************************************** */
double ch4_fugacity(System &system, double temperature, double pressure) {

  if (system.constants.methane_nist_fugacity) {
    output("INPUT: CH4 fugacity calculation using NIST fitted function\n");
    return(ch4_fugacity_NIST(temperature,pressure));

  } else if((temperature >= 298.0) && (temperature <= 300.0) && (pressure <= 500.0)) {

    output("INPUT: CH4 fugacity calculation using BACK EoS\n");
    return(ch4_fugacity_back(temperature, pressure));

  } else if((temperature == 150.0) && (pressure <= 200.0)) {

    output("INPUT: CH4 fugacity calculation using Peng-Robinson EoS\n");
    return(ch4_fugacity_PR(temperature, pressure));

  } else {

    output("INPUT: Unknown if CH4 fugacity will be correct at the requested temperature & pressure...defaulting to use the BACK EoS.\n");
    return(ch4_fugacity_back(temperature, pressure));

  }

  //return(0); /* NOT REACHED */

}



/* ******************************* END CH4 FUGACITY ****************************************** */





/* *************************** N2 BACK EQUATION OF STATE ************************************* */



#define BACK_N2_ALPHA   1.048
#define BACK_N2_U0      120.489
#define BACK_N2_V00     18.955
#define BACK_N2_N       10.81
#define BACK_C          0.12

#define BACK_MAX_M      9
#define BACK_MAX_N      4

double n2_comp_back(double temperature, double pressure) {

  double alpha, y;                                /* repulsive part of the compressibility factor */
  double V, V0, u, D[BACK_MAX_M][BACK_MAX_N];     /* attractive part */
  int n, m;                                       /* indices for double sum of attractive part */
  double comp_factor;
  double comp_factor_repulsive;
  double comp_factor_attractive;
  // double fugacity;  (unused variable)


  /* setup the BACK universal D constants */
  D[0][0] = -8.8043;
  D[0][1] = 2.9396;
  D[0][2] = -2.8225;
  D[0][3] = 0.34;
  D[1][0] = 4.164627;
  D[1][1] = -6.0865383;
  D[1][2] = 4.7600148;
  D[1][3] = -3.1875014;
  D[2][0] = -48.203555;
  D[2][1] = 40.137956;
  D[2][2] = 11.257177;
  D[2][3] = 12.231796;
  D[3][0] = 140.4362;
  D[3][1] = -76.230797;
  D[3][2] = -66.382743;
  D[3][3] = -12.110681;
  D[4][0] = -195.23339;
  D[4][1] = -133.70055;
  D[4][2] = 69.248785;
  D[4][3] = 0.0;
  D[5][0] = 113.515;
  D[5][1] = 860.25349;
  D[5][2] = 0.0;
  D[5][3] = 0.0;
  D[6][0] = 0.0;
  D[6][1] = -1535.3224;
  D[6][2] = 0.0;
  D[6][3] = 0.0;
  D[7][0] = 0.0;
  D[7][1] = 1221.4261;
  D[7][2] = 0.0;
  D[7][3] = 0.0;
  D[8][0] = 0.0;
  D[8][1] = -409.10539;
  D[8][2] = 0.0;
  D[8][3] = 0.0;

  /* calculate attractive part */
  V0 = BACK_N2_V00*(1.0 - BACK_C*exp(-3.0*BACK_N2_U0/temperature));
  V = NA_MPMC*KB_MPMC*temperature/(pressure*ATM2PASCALS*1.0e-6);
  u = BACK_N2_U0*(1.0 + BACK_N2_N/temperature);

  comp_factor_attractive = 0;
  for(n = 0; n < BACK_MAX_N; n++)
    for(m = 0; m < BACK_MAX_M; m++)
      comp_factor_attractive += ((double)(m+1))*D[m][n]*pow(u/temperature, ((double)(n+1)))*pow(V0/V, ((double)(m+1)));

  /* calculate repulsive part */
  alpha = BACK_N2_ALPHA;
  y = (M_PI*sqrt(2.0)/6.0)*(pressure*ATM2PASCALS*1.0e-6)/(NA_MPMC*KB_MPMC*temperature)*V0;
  comp_factor_repulsive = 1.0 + (3.0*alpha - 2.0)*y;
  comp_factor_repulsive += (3.0*pow(alpha, 2) - 3.0*alpha + 1.0)*pow(y, 2);
  comp_factor_repulsive -= pow(alpha, 2)*pow(y, 3);
  comp_factor_repulsive /= pow((1.0 - y), 3);

  comp_factor = comp_factor_repulsive + comp_factor_attractive;
  return(comp_factor);
}




/* Incorporate BACK EOS */
double n2_fugacity_back(double temperature, double pressure) {

  double fugacity_coefficient, fugacity;
  double comp_factor;
  double P, dP;
  char linebuf[MAXLINE];

  /* integrate (z-1)/P from 0 to P */
  fugacity_coefficient = 0;
  for(P = 0.001, dP = 0.001; P <= pressure; P += dP) {

    comp_factor = n2_comp_back(temperature, P);
    fugacity_coefficient += dP*(comp_factor - 1.0)/P;

  }
  fugacity_coefficient = exp(fugacity_coefficient);

  comp_factor = n2_comp_back(temperature, pressure);
  sprintf(linebuf, "INPUT: BACK compressibility factor at %.3f atm is %.3f\n", pressure, comp_factor);
  output(linebuf);

  fugacity = pressure*fugacity_coefficient;
  return(fugacity);

}
/* Apply the Peng-Robinson EoS to N2 */
double n2_fugacity_PR(double temperature, double pressure) {

  double Z, A, B, aa, bb, TcN2, PcN2, Tr;
  double alpha, alpha2, wN2, R, Q, X, j, k, l;
  double theta, Q3;
  double uu, U, V, root1, root2, root3, stuff1, stuff2, stuff3; //, answer;  (unused variable)
  double f1, f2, f3, f4, fugacity, lnfoverp;
  double pi=acos(-1.0);

  /*Peng Robinson variables and equations for N2 units K,atm, L, mole*/
  TcN2 = 126.192;   /* K */
  PcN2 = 33.514;    /* atm */
  wN2  = 0.037;
  R    = 0.08206;   /* gas constant atmL/moleK */

  aa = (0.45724*R*R*TcN2*TcN2) / PcN2;
  bb = (0.07780*R*TcN2) / PcN2;
  Tr = temperature / TcN2;
  stuff1 = 0.37464 + 1.54226*wN2 - 0.26992*wN2*wN2;
  stuff2=1.0-sqrt(Tr);
  alpha=1.0+stuff1*stuff2;
  alpha2=alpha*alpha;
  A=alpha2*aa*pressure/(R*R*temperature*temperature);
  B=bb*pressure/(R*temperature);

  /* solving a cubic equation part */
  j=-1.0*(1-B);
  k=A-3.0*B*B-2.0*B;
  l= -1*(A*B- B*B -B*B*B);
  Q=(j*j-3.0*k)/9.0;
  X=(2.0*j*j*j -9.0*j*k+27.0*l)/54.0;
  Q3=Q*Q*Q;

  /* Need to check X^2 < Q^3 */
  if((X*X)<(Q*Q*Q)) {   /* THREE REAL ROOTS  */
    theta=acos((X/sqrt(Q3)));
    root1=-2.0*sqrt(Q)*cos(theta/3.0)-j/3.0;
    root2=-2.0*sqrt(Q)*cos((theta+2.0*pi)/3.0)-j/3.0;
    root3=-2.0*sqrt(Q)*cos((theta-2.0*pi)/3.0)-j/3.0;

    /*Choose the root closest to 1, which is "ideal gas law" */
    if((1.0-root1)<(1.0-root2) && (1.0-root1)<(1.0-root3))
      Z=root1;
    else if((1.0-root2)<(1.0-root3) && (1.0-root2)<(1.0-root1))
      Z=root2;
    else
      Z=root3;

  } else {   /* ONLY ONE real root */

    stuff3= X*X-Q*Q*Q;
    uu=X-sqrt(stuff3);
    /*Power function must have uu a positive number*/
    if(uu<0.0)
      uu=-1.0*uu;
    U=pow(uu,(1.0/3.0));
    V=Q/U;
    root1=U+V-j/3.0;
    Z=root1;
  }

  /* using Z calculate the fugacity */
  f1=(Z-1.0)-log(Z-B);
  f2=A/(2.0*sqrt(2.0)*B);
  f3=Z+(1.0+sqrt(2.0))*B;
  f4=Z+(1.0-sqrt(2.0))*B;
  lnfoverp=f1-f2*log(f3/f4);
  fugacity=exp(lnfoverp)*pressure;

  return(fugacity);
}

/* Apply the Zhou function to N2 */
double n2_fugacity_zhou(double temperature, double pressure) {

  double fugacity_coefficient, fugacity;

  output("INPUT: N2 fugacity calculation using Zhou function\n");

  pressure *= ATM2PSI;

  fugacity_coefficient = -1.38130e-4*pressure;
  fugacity_coefficient += 4.67096e-8*pow(pressure, 2)/2;
  fugacity_coefficient += 5.93690e-12*pow(pressure, 3)/3;
  fugacity_coefficient += -3.24527e-15*pow(pressure, 4)/4;
  fugacity_coefficient += 3.54211e-19*pow(pressure, 5)/5;

  pressure /= ATM2PSI;

  fugacity_coefficient = exp(fugacity_coefficient);
  fugacity = pressure*fugacity_coefficient;

  return(fugacity);
}


double n2_fugacity(double temperature, double pressure) {

  if((temperature == 78.0) && (pressure <= 1.0)) {

    output("INPUT: N2 fugacity calculation using Zhou\n");
    return(n2_fugacity_zhou(temperature, pressure));

  } else if((temperature == 78.0) && (pressure >= 10.0) && (pressure <= 300.0)) {

    output("INPUT: N2 fugacity calculation using Peng-Robinson EoS\n");
    return(n2_fugacity_PR(temperature, pressure));

  } else if((temperature == 150.0) && (pressure < 175.0)) {

    output("INPUT: N2 fugacity calculation using Peng-Robinson EoS\n");
    return(n2_fugacity_PR(temperature, pressure));

  } else if((temperature == 150.0) && (pressure >= 175.0) && (pressure <= 325.0)) {

    output("INPUT: N2 fugacity calculation using BACK EoS\n");
    return(n2_fugacity_back(temperature, pressure));

  } else if((temperature >= 298.0) && (temperature <= 300.0) && (pressure <= 350.0)) {

    output("INPUT: N2 fugacity calculation using Peng-Robinson EoS\n");
    return(n2_fugacity_PR(temperature, pressure));

  } else {
    output("INPUT: Unknown if N2 fugacity will be correct at the requested temperature & pressure...defaulting to use the PR EoS.\n");
    return(n2_fugacity_PR(temperature, pressure));

  }

  //return(0); /* NOT REACHED */

}



/* ********************************** END N2 ****************************************************** */


/* reads in temperature in K, and pressure (of the ideal gas in the resevoir) in atm */
/* return the CO2 fugacity via the Peng-Robinson equation of state */
/* else return 0.0 on error - I don't have an error statement*/
/* units are  atm, K,  */

double co2_fugacity(double temperature, double pressure) {

  double Z, A, B, aa, bb, Tc, Pc, Tr;
  double alpha,alpha2, w, R, Q, X, j,k,l;
  double theta,  Q3;
  double uu,U,V,root1,root2,root3, stuff1, stuff2, stuff3; //, answer;  (unused variable)
  double f1, f2, f3, f4, fugacity, lnfoverp;
  double pi=acos(-1.0);

  /*Peng Robinson variables and equations for CO2 units K,atm, L, mole*/
  Tc=304.12;   /*K  */
  Pc=73.74/1.01325;    /*bar to atm*/
  w=0.225;
  R=0.08206;   /* gas constant atmL/moleK */

  aa=0.45724*R*R*Tc*Tc/Pc;
  bb=0.07780*R*Tc/Pc;
  Tr=temperature/Tc;
  stuff1=0.37464+1.54226*w -0.26992*w*w;
  stuff2=1.0-sqrt(Tr);
  alpha=1.0+stuff1*stuff2;
  alpha2=alpha*alpha;
  A=alpha2*aa*pressure/(R*R*temperature*temperature);
  B=bb*pressure/(R*temperature);

  /* solving a cubic equation part */
  j=-1.0*(1-B);
  k=A-3.0*B*B-2.0*B;
  l= -1*(A*B- B*B -B*B*B);
  Q=(j*j-3.0*k)/9.0;
  X=(2.0*j*j*j -9.0*j*k+27.0*l)/54.0;
  Q3=Q*Q*Q;

  /* Need to check X^2 < Q^3 */
  if((X*X)<(Q*Q*Q)) {   /* THREE REAL ROOTS  */
    theta=acos((X/sqrt(Q3)));
    root1=-2.0*sqrt(Q)*cos(theta/3.0)-j/3.0;
    root2=-2.0*sqrt(Q)*cos((theta+2.0*pi)/3.0)-j/3.0;
    root3=-2.0*sqrt(Q)*cos((theta-2.0*pi)/3.0)-j/3.0;

    /*Choose the root closest to 1, which is "ideal gas law" */
    if((1.0-root1)<(1.0-root2) && (1.0-root1)<(1.0-root3))
      Z=root1;
    else if((1.0-root2)<(1.0-root3) && (1.0-root2)<(1.0-root1))
      Z=root2;
    else
      Z=root3;

  } else {   /* ONLY ONE real root */

    stuff3= X*X-Q*Q*Q;
    uu=X-sqrt(stuff3);
    /*Power function must have uu a positive number*/
    if(uu<0.0)
      uu=-1.0*uu;
    U=pow(uu,(1.0/3.0));
    V=Q/U;
    root1=U+V-j/3.0;
    Z=root1;
  }

  /* using Z calculate the fugacity */
  f1=(Z-1.0)-log(Z-B);
  f2=A/(2.0*sqrt(2.0)*B);
  f3=Z+(1.0+sqrt(2.0))*B;
  f4=Z+(1.0-sqrt(2.0))*B;
  lnfoverp=f1-f2*log(f3/f4);
  fugacity=exp(lnfoverp)*pressure;

  return(fugacity);
}




////////////////////////////////////////////////////////////////////////////////
// FILE 10/34: histogram.cpp
// RELATIVE PATH: mcmd-cuda/histogram.cpp
////////////////////////////////////////////////////////////////////////////////

#include <sys/types.h>
#ifdef WINDOWS
#include <io.h>
#else
#include <unistd.h>
#endif


void output(char *msg) {
  printf("%s", msg);
  fflush(stdout);
}

/* Take a vector in cartesian coordinates (cart[]) and
 * convert it to fractional coordinates.
 * store the answer in anwer[]     */
int cart2frac(double *answer, double *cart, System &system) {

  int i,j;

  for(i=0; i<3; i++) answer[i]=0.0;

  for(i=0; i<3; i++) {
    for(j=0; j<3; j++) {
      //we use transpose(recip_basis), because transpose(recip_basis).basis_vector = <1,0,0> , <0,1,0> or <0,0,1>
      answer[i]+=system.pbc.reciprocal_basis[j][i]*cart[j];
    }
  }

  return 1;
}


/* Take a vector in fractional coordinates (frac[]) and
 * convert it to cartesian coordinates.
 * store the answer in answer[]     */
int frac2cart(double *answer, double *frac, System &system)
{

  int i,j;

  for(i=0; i<3; i++) answer[i]=0.0;

  for(i=0; i<3; i++) {
    for(j=0; j<3; j++) {
      answer[i]+=system.pbc.basis[j][i]*frac[j];
    }
  }


  return 1;
}



/* update the avg_histogram stored on root */
void update_root_histogram(System &system)
{
  int i,j,k;
  int xdim=system.grids.histogram->x_dim;
  int ydim=system.grids.histogram->y_dim;
  int zdim=system.grids.histogram->z_dim;

  for(k=0; k < zdim; k++) {
    for(j=0; j < ydim; j++) {
      for(i=0; i < xdim; i++) {
        system.grids.avg_histogram->grid[i][j][k]+=system.grids.histogram->grid[i][j][k];
        /* norm_total is updated here to normalize upon write out */
        system.grids.avg_histogram->norm_total+=system.grids.histogram->grid[i][j][k];
      }
    }
  }
}


/* zero out the histogram grid */
void zero_grid(int ***grid, System &system)
{
  int i,j,k;
  int xdim=system.grids.histogram->x_dim;
  int ydim=system.grids.histogram->y_dim;
  int zdim=system.grids.histogram->z_dim;

  for(k=0; k < zdim; k++) {
    for(j=0; j < ydim; j++) {
      for(i=0; i < xdim; i++) {
        grid[i][j][k]=0;
      }
    }
  }
}
/* compute the histogram bin number to place this molecule in */
void compute_bin(double *cart_coords, System &system, int *bin_vector)
{
  double frac_coords[3];
  int Abin,Bbin,Cbin;
  /* we need the fractional coords to simplify the bin calculation */
  cart2frac(frac_coords,cart_coords,system);

  /* the coordinate system in the simulation is from -0.5 to 0.5 */
  /* so we need to correct for this: add 0.5 to each dimension */
  frac_coords[0]+=0.5;
  frac_coords[1]+=0.5;
  frac_coords[2]+=0.5;

  /* compute bin in each dimension */
  Abin=(int)floor(frac_coords[0]*system.grids.histogram->x_dim);
  Bbin=(int)floor(frac_coords[1]*system.grids.histogram->y_dim);
  Cbin=(int)floor(frac_coords[2]*system.grids.histogram->z_dim);

  /* return result to the bin_vector passed in */
  bin_vector[0]=Abin;
  bin_vector[1]=Bbin;
  bin_vector[2]=Cbin;
}

void wrap1coord(double *unwrapped, double *wrapped, System &system)
{
  double unit[3],offset[3],frac[3];
  int i,j;

  /* zero the vectors */
  for(i=0; i<3; i++) {
    offset[i]=0;
    unit[i]=0;
    frac[i]=0;
  }

  /* put coords in fractional representation */
  for(i=0; i<3; i++)
    for(j=0; j<3; j++)
      //we use transpose(recip_basis), because transpose(recip_basis).basis_vector = <1,0,0> , <0,1,0> or <0,0,1>
      frac[i]+=system.pbc.reciprocal_basis[j][i]*unwrapped[j];

  /* any fractional coord > .5 or < -.5 round to 1,-1 etc. */
  for(i=0; i<3; i++) unit[i] = rint(frac[i]);

  /* multiply this rounded fractional unit vector by basis */
  for(i=0; i<3; i++)
    for(j=0; j<3; j++)
      offset[i]+=system.pbc.basis[j][i]*unit[j];

  /* subtract this distance from the incoming vector */
  for(i=0; i<3; i++) wrapped[i] = unwrapped[i] - offset[i];

}

/* population histogram should be performed only every corr time
 * only root will compile the sum into grids.avg_histogram
 * the node only grid.histogram will be rezeroed at every corr time
 * to prevent overflow.
 * NOTE: The histogram is normalized to 1.
 * e.g. if there are a total of 328 bin counts . every bin is
 * divided by 328. */
void population_histogram(System &system)
{
  int i;
  int bin[3];
  double wrappedcoords[3];
  for(i=0; i<system.molecules.size(); i++) {
    if(!system.molecules[i].frozen) {
      /* wrap the coordinates of mol_p */
      wrap1coord(system.molecules[i].com,wrappedcoords,system);
      /* compute what bin to increment. store answer in bin[] */
      compute_bin(wrappedcoords,system,bin);
      /* increment the bin returned in bin[] */
      (system.grids.histogram->grid[(bin[0])][(bin[1])][(bin[2])])++;
    }
  }

}
/* This writes out the grid with the Cbin (last index) varying
 * the fastest.  Line break between dimensions, double line
 * break between ZY sheets, ####'s between complete sets
 * Remember, for this to work, we had to offset the origin
 * by 1/2 a bin width */
void write_histogram(FILE *fp_out, int ***grid, System &system)
{
  int i,j,k;
  int xdim,ydim,zdim;
  int count=0;

  xdim=system.grids.histogram->x_dim;
  ydim=system.grids.histogram->y_dim;
  zdim=system.grids.histogram->z_dim;

  rewind(fp_out);
  fprintf(fp_out,"# OpenDX format population histogram\n");
  fprintf(fp_out,"object 1 class gridpositions counts %d %d %d\n",xdim,ydim,zdim);
  fprintf(fp_out,"origin\t%f\t%f\t%f\n",system.grids.histogram->origin[0],system.grids.histogram->origin[1],system.grids.histogram->origin[2]);
  fprintf(fp_out,"delta \t%f\t%f\t%f\n",system.grids.histogram->delta[0][0],system.grids.histogram->delta[0][1],system.grids.histogram->delta[0][2]);
  fprintf(fp_out,"delta \t%f\t%f\t%f\n",system.grids.histogram->delta[1][0],system.grids.histogram->delta[1][1],system.grids.histogram->delta[1][2]);
  fprintf(fp_out,"delta \t%f\t%f\t%f\n",system.grids.histogram->delta[2][0],system.grids.histogram->delta[2][1],system.grids.histogram->delta[2][2]);
  fprintf(fp_out,"\n");
  fprintf(fp_out,"object 2 class gridconnections counts %d %d %d\n",xdim,ydim,zdim);
  fprintf(fp_out,"\n");

  for(i=0; i < xdim; i++) {
    for(j=0; j < ydim; j++) {
      for(k=0; k < zdim; k++) {
        fprintf(fp_out,"%f ",(float)(grid[i][j][k]) / (float)(system.grids.avg_histogram->norm_total));
        count+=grid[i][j][k];
      }
      fprintf(fp_out,"\n");
    }
    fprintf(fp_out,"\n");
  }

  fprintf(fp_out,"# count=%d\n",count);
  fprintf(fp_out,"attribute \"dep\" string \"positions\"\n");
  fprintf(fp_out,"object \"regular positions regular connections\" class field\n");
  fprintf(fp_out,"component \"positions\" value 1\n");
  fprintf(fp_out,"component \"connections\" value 2\n");
  fprintf(fp_out,"component \"data\" value 3\n");
  fprintf(fp_out,"\nend\n");
  fflush(fp_out);
}

/* Returns the magnitude of a 3-vector */
double magnitude(double *vector) {
  int i;
  double mag=0;
  for(i=0; i<3; i++) mag+=vector[i]*vector[i];
  return sqrt(mag);
}

void allocate_histogram_grid(System &system)
{
  int i,j;
  int x_dim=system.grids.histogram->x_dim;
  int y_dim=system.grids.histogram->y_dim;
  int z_dim=system.grids.histogram->z_dim;

  /* allocate a 3D grid for the histogram */
  system.grids.histogram->grid = (int ***) calloc(x_dim, sizeof(int **));
  for(i=0; i<x_dim; i++) {
    system.grids.histogram->grid[i] = (int **) calloc(y_dim, sizeof(int *));
  }


  for(i=0; i<x_dim; i++) {
    for(j=0; j<y_dim; j++) {
      system.grids.histogram->grid[i][j] = (int *) calloc(z_dim, sizeof(int));
    }
  }

  /* allocate an avg_histogram grid */
  system.grids.avg_histogram->grid = (int ***) calloc(x_dim, sizeof(int **));
  for(i=0; i<x_dim; i++) {
    system.grids.avg_histogram->grid[i] = (int **) calloc(y_dim, sizeof(int *));
  }
  for(i=0; i<x_dim; i++) {
    for(j=0; j<y_dim; j++) {
      system.grids.avg_histogram->grid[i][j] = (int *) calloc(z_dim, sizeof(int));
    }
  }


}

/* These are needed by dxwrite routines.
 * delta is a transformation matrix that defines the
 * step size for setting up a grid in OpenDX
 * see the DX userguide.pdf appendix B for
 * more details. */
void setup_deltas(histogram_t *hist, System &system)
{
  int i,j;
  for(i=0; i<3; i++)
    for(j=0; j<3; j++)
      hist->delta[i][j]=system.pbc.basis[j][i]/hist->count[i];
  /* we divide by the count to get our actual step size in each dimension */

  /* dfranz: IMPORTANT: CORRECTIONS FOR NON-ORTHORHOMBIC SYSTEMS */
  // that is to say, the above is fine for cubic systems but results
  // are a weird and rotated DX cell for non 90/90/90
  hist->delta[1][0] = hist->delta[0][1];
  hist->delta[0][1] = 0.0;
  hist->delta[2][0] = hist->delta[0][2];
  hist->delta[0][2] = 0.0;

}

/* Because OpenDX puts our data values at the points of the grid,
 * we need to offset them by half a bin width to reflect the fact that
 * we have a histogram. Our data really lies between each point. */
void offset_dx_origin(double *real_origin_cartesian, histogram_t *hist, System &system)
{
  double fractional_binwidth[3];
  double cart_halfbin[3];

  /* figure out how wide each bin is in each dimension */
  fractional_binwidth[0] = 1.0 / hist->x_dim;
  fractional_binwidth[1] = 1.0 / hist->y_dim;
  fractional_binwidth[2] = 1.0 / hist->z_dim;

  /* figure out how wide half a binwidth is in cartesians */
  fractional_binwidth[0]/=2.0;
  fractional_binwidth[1]/=2.0;
  fractional_binwidth[2]/=2.0;
  frac2cart(cart_halfbin, fractional_binwidth, system);

  /* add this value to the origin */
  real_origin_cartesian[0]+=cart_halfbin[0];
  real_origin_cartesian[1]+=cart_halfbin[1];
  real_origin_cartesian[2]+=cart_halfbin[2];

}

/* Variables needed upon printing in openDX native format.
 * see DX userguide.pdf appendix B for details. */
void setup_dx_variables(histogram_t *hist, System &system)
{
  double vec[3],origin[3];

  /* setup counts */
  hist->count[0]=hist->x_dim;
  hist->count[1]=hist->y_dim;
  hist->count[2]=hist->z_dim;

  /* setup origin */
  vec[0]=-0.5;
  vec[1]=-0.5;
  vec[2]=-0.5;
  frac2cart(origin, vec, system);

  /* IMPORTANT!!! I am offsetting the origin by 1/2 a bin in each dimension */
  /* the result of origin is not the true origin!!! */
  offset_dx_origin(origin,hist,system);

  hist->origin[0]=origin[0];
  hist->origin[1]=origin[1];
  hist->origin[2]=origin[2];

  /* setup deltas */
  setup_deltas(system.grids.histogram,system);

  /* setup N data points */
  hist->n_data_points = hist->x_dim * hist->y_dim * hist->z_dim;
}

/* Setup the various quantities that define the histogram grid */
void setup_histogram(System &system) {

  char linebuf[256];
  double trial_vec1[3];
  double trial_vec2[3];
  double magA,magB,magC;
  int Nbins,x_dim,y_dim,z_dim;

  /* get the magnitudes of all the basis vectors and test the frac2cart routine.
   * define a fractional vector (1,0,0) and transform it with our basis.
   * then calculate its magnitude.  Do this in all 3 dimensions         */
  trial_vec1[0]=1.0;
  trial_vec1[1]=0.0;
  trial_vec1[2]=0.0;
  frac2cart(trial_vec2,trial_vec1,system);
  magA = magnitude(trial_vec2);

  trial_vec1[0]=0.0;
  trial_vec1[1]=1.0;
  trial_vec1[2]=0.0;
  frac2cart(trial_vec2,trial_vec1,system);
  magB = magnitude(trial_vec2);

  trial_vec1[0]=0.0;
  trial_vec1[1]=0.0;
  trial_vec1[2]=1.0;
  frac2cart(trial_vec2,trial_vec1,system);
  magC = magnitude(trial_vec2);

  /* calculate the number of bins in each fractional coordinate */
  x_dim=rint(magA/system.hist_resolution);
  y_dim=rint(magB/system.hist_resolution);
  z_dim=rint(magC/system.hist_resolution);
  sprintf(linebuf,"HISTOGRAM: %f A; resolution -> %d bins(A) * %d bins(B) * %d bins(C)\n",system.hist_resolution,x_dim,y_dim,z_dim);
  output(linebuf);

  Nbins=x_dim * y_dim * z_dim;
  sprintf(linebuf,"HISTOGRAM: Total Bins = %d\n",Nbins);
  output(linebuf);


  system.grids.histogram->x_dim = x_dim;
  system.grids.histogram->y_dim = y_dim;
  system.grids.histogram->z_dim = z_dim;
  system.grids.avg_histogram->x_dim = x_dim;
  system.grids.avg_histogram->y_dim = y_dim;
  system.grids.avg_histogram->z_dim = z_dim;
  system.grids.histogram->n_data_points = Nbins;
  system.n_histogram_bins = Nbins;
  system.grids.avg_histogram->norm_total=0;
  system.grids.histogram->norm_total=0;

  setup_dx_variables(system.grids.histogram,system);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/34: io.cpp
// RELATIVE PATH: mcmd-cuda/io.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <string>
#include <strings.h>
#include <sstream>
#include <algorithm>
#include <iterator>
#include <fstream>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <string>
#include <vector>
#include <stdlib.h>
#include <time.h>
#include <chrono>
#include <math.h>
#include <iomanip>
using namespace std;

/* xyz read-in of atoms */
void readInAtomsXYZ(System &system, string filename) {
  // FOR THIS WE ASSUME ALL ATOMS BELONG TO THE MOF (FROZEN ONLY).
  // check if it exists
  struct stat buffer;
  if (stat (filename.c_str(), &buffer) != 0) {
    std::cout << "ERROR: The input_atoms_xyz file " << filename.c_str() << " doesn't exist.";
    printf("\n");
    exit(EXIT_FAILURE);
  }

  string line;
  ifstream myfile (filename);
  if (myfile.is_open())
  {
    Molecule whatev;
    system.proto.push_back(whatev); // the first prototype (movable molecule type).
    Molecule current_molecule;
    system.molecules.push_back(whatev);
    int line_count=0;
    // loop through each line
    while ( getline (myfile,line) )
    {
      vector<string> myvector;
      istringstream iss(line);
      copy(
          istream_iterator<string>(iss),
          istream_iterator<string>(),
          back_inserter(myvector)
          );

      line_count++;
      if (line_count == 1 && myvector.size() > 1) {
        std::cout << "ERROR: The input_atoms_xyz file (" << filename.c_str() << ") is not a properly formatted .xyz file. The first line should be the total atom count only. Did you mean to use `input_atoms [.pdb file]`?";
        printf("\n");
        exit(EXIT_FAILURE);
      }
      if (line_count < 3) continue; // for .xyz, skip first 2 lines
      // skip blank lines
      if (myvector.size() != 0) {
        if (myvector[2] == "X" && myvector[3] == "BOX") continue; // skip box vertices

        //temporary class instance current_atom
        Atom current_atom;
        current_atom.name = myvector[0];
        // I have a database of defaults in classes.cpp
        current_atom.mass = system.constants.masses[convertElement(system,current_atom.name)];
        current_atom.eps = system.constants.eps[convertElement(system,current_atom.name)];
        current_atom.sig = system.constants.sigs[convertElement(system,current_atom.name)];
        current_atom.polar = system.constants.polars[convertElement(system,current_atom.name)];
        //==============================================================
        current_atom.V = 0.0;
        current_atom.PDBID = line_count - 2; // skipping first 2 lines
        current_atom.mol_name = "MOF";
        current_atom.frozen = 1;
        current_atom.mol_PDBID = 1;
        current_atom.pos[0] = stod(myvector[1]);
        current_atom.pos[1] = stod(myvector[2]);
        current_atom.pos[2] = stod(myvector[3]);
        if (myvector.size() > 4) current_atom.C = stod(myvector[4]) * system.constants.E2REDUCED;
        else current_atom.C = 0.; // default to zero charge unless the column is there
        system.molecules[0].atoms.push_back(current_atom);
        system.molecules[0].mass += current_atom.mass;
        system.constants.total_atoms++;  // add +1 to master atoms count
        system.stats.count_frozens++; // add +1 to frozen atoms count
      } // end if vector size nonzero
    }
    myfile.close();
    system.stats.count_frozen_molecules=1; // add +1 frozen molecule
    system.molecules[0].frozen = 1;
    system.molecules[0].PDBID = 1;
  }
  else {
    if (system.constants.sorbate_name.size() > 0) return;

    printf("ERROR: Unable to open %s. Exiting.\n",filename.c_str());
    std::exit(0);
  }

}

/* READ IN THE STARTING COORDINATES, CHARGES, MOLECULE ID'S FROM PDB */
void readInAtoms(System &system, string filename) {

  if (system.constants.readinxyz) {
    readInAtomsXYZ(system, filename);
  }
  else {

    // check if it exists
    struct stat buffer;
    if (stat (filename.c_str(), &buffer) != 0) {
      std::cout << "ERROR: The input_atoms file " << filename.c_str() << " doesn't exist.";
      printf("\n");
      exit(EXIT_FAILURE);
    }

    string line;
    ifstream myfile (filename);
    if (myfile.is_open())
    {
      int current_mol_id=-1; // Initializer. Will be changed.
      int mol_counter=-1;
      bool first_mover_passed = false;
      int first_mover_id = -1;
      int line_count=0;
      Molecule whatev;
      system.proto.push_back(whatev); // the first prototype.
      Molecule current_molecule; // initializer. Will be overwritten
      // loop through each line
      while ( getline (myfile,line) )
      {
        vector<string> myvector;
        istringstream iss(line);
        copy(
            istream_iterator<string>(iss),
            istream_iterator<string>(),
            back_inserter(myvector)
            );

        line_count++;
        if (line_count == 1 && myvector.size() < 2) {
          std::cout << "ERROR: The input_atoms file (" << filename.c_str() << ") is not a properly formatted .pdb file. All atom lines should contain ATOM in the first column. Did you mean to use `input_atoms_xyz [.xyz file]`?";
          printf("\n");
          exit(EXIT_FAILURE);

        }

        // skip blank lines
        if (myvector.size() != 0) {
          if (myvector[0] != "ATOM") continue; // skip anything in file that isn't an atom
          if (myvector[2] == "X" && myvector[3] == "BOX") continue; // skip box vertices

          //temporary class instance current_atom
          Atom current_atom;
          current_atom.name = myvector[2];
          // I have a database of defaults in classes.cpp
          // Those defaults will load unless the input column is there
          if (9 < myvector.size() && myvector[9] != "default") current_atom.mass = stod(myvector[9]);
          else current_atom.mass = system.constants.masses[convertElement(system,current_atom.name)];

          if (12 < myvector.size() && myvector[12] != "default") current_atom.eps = stod(myvector[12]);
          else current_atom.eps = system.constants.eps[convertElement(system,current_atom.name)];

          if (13 < myvector.size() && myvector[13] != "default") current_atom.sig = stod(myvector[13]);
          else current_atom.sig = system.constants.sigs[convertElement(system,current_atom.name)];

          if (11 < myvector.size() && myvector[11] != "default") current_atom.polar = stod(myvector[11]);
          else current_atom.polar = system.constants.polars[convertElement(system,current_atom.name)];

          // Tang Toennies params. If TT is active, LJ epsilon is used for B; LJ sigma for A...
          if (14 < myvector.size()) current_atom.c6 = stod(myvector[14]);
          if (15 < myvector.size()) current_atom.c8 = stod(myvector[15]);
          if (16 < myvector.size()) current_atom.c10 = stod(myvector[16]);


          current_atom.V = 0.0;
          current_atom.PDBID = stoi(myvector[1]); // pulled from input pdb column 2
          current_atom.mol_name = myvector[3];
          if (myvector[4] == "F")
            current_atom.frozen = 1;
          else
            current_atom.frozen = 0;
          // flag the first moving molecule as prototype sorbate
          // this will only return true once.
          if (myvector[4] == "M" && first_mover_passed == false) {
            first_mover_passed = true;
            first_mover_id = stoi(myvector[5]);
            system.proto[0].name = myvector[3];
            system.proto[0].frozen = 0;
            system.proto[0].PDBID = stoi(myvector[5]);
            system.proto[0].fugacity = system.constants.pres;
          }
          current_atom.mol_PDBID = stoi(myvector[5]);
          current_atom.pos[0] = stod(myvector[6]);
          current_atom.pos[1] = stod(myvector[7]);
          current_atom.pos[2] = stod(myvector[8]);
          current_atom.C = stod(myvector[10]) * system.constants.E2REDUCED;

          // create new molecule if needed.
          if (current_mol_id != stoi(myvector[5])) {
            // make a new molecule.
            mol_counter++;
            current_mol_id = stoi(myvector[5]);
            Molecule current_molecule;
            current_molecule.PDBID = current_mol_id;
            current_molecule.name = myvector[3];
            if (myvector[4] == "M")
              current_molecule.frozen = 0;
            else if (myvector[4] == "F")
              current_molecule.frozen = 1;
            system.molecules.push_back(current_molecule); // make the molecule

            if (myvector[4] == "M")
              system.stats.count_movables++;
            else if (myvector[4] == "F") {
              system.stats.count_frozen_molecules++; // add +1 frozen molecule
            }

          }

          // add atom to current molecule by default
          system.molecules[mol_counter].atoms.push_back(current_atom);
          system.molecules[mol_counter].mass += current_atom.mass;

          // and add current atom to prototype only if its in the first mover
          if (current_mol_id == first_mover_id) {
            system.proto[0].atoms.push_back(current_atom);
            system.proto[0].mass += current_atom.mass;
          }
          system.constants.total_atoms++;  // add +1 to master atoms count

          if (myvector[4] == "F")
            system.stats.count_frozens++; // add +1 to frozen atoms count
        } // end if vector size nonzero
      }
      myfile.close();


    }
    else {
      if (system.constants.sorbate_name.size() > 0) return;

      printf("ERROR: Unable to open %s. Exiting.\n",filename.c_str());
      std::exit(0);
    }
  } // end PDB readin
}


/* WRITE FRAME COORDINATE FOR TRAJECTORY FILE */
void writeXYZ(System &system, string filename, int frame, int step, double realtime, int mover_only_flag) {

  ofstream myfile;
  myfile.open (filename, ios_base::app);
  int totalatoms;

  if (mover_only_flag) totalatoms = system.constants.total_atoms - system.stats.count_frozens;
  else totalatoms = system.constants.total_atoms;

  if (system.constants.com_option) totalatoms++;

  myfile << to_string(totalatoms) + "\nFrame " + to_string(frame) + "; Step count: " + to_string(step) + "; Realtime (MD) = " + to_string(realtime) + "fs\n";

  for (int j = 0; j < system.molecules.size(); j++) {
    for (int i = 0; i < system.molecules[j].atoms.size(); i++) {
      if ((mover_only_flag && !system.molecules[j].atoms[i].frozen) || mover_only_flag==0) {
        myfile << system.molecules[j].atoms[i].name;
        myfile <<  "   ";
        // each coordinate has 9 decimal places, fill with zeros where needed.
        myfile << std::fixed << std::setprecision(9) << system.molecules[j].atoms[i].pos[0];
        myfile <<  "   ";
        myfile << std::setprecision(9) << system.molecules[j].atoms[i].pos[1];
        myfile <<  "   ";
        myfile << std::setprecision(9) << system.molecules[j].atoms[i].pos[2];
        myfile <<  "   ";
        myfile << std::setprecision(9) << system.molecules[j].atoms[i].C / system.constants.E2REDUCED; // write charge too
        myfile << "\n";
      }
    }
  }

  if (system.constants.com_option) {
    // get center of mass
    if (system.stats.count_movables > 0) {
      double* comfinal = centerOfMass(system);
      myfile << "COM   " << to_string(comfinal[0]) << "   " << to_string(comfinal[1]) << "   " << to_string(comfinal[2]) << "\n";
      delete[] comfinal;
    } else {
      myfile << "COM   " << "0.0" << "   " << "0.0" << "   " << "0.0" << "\n";
    }
  }

  if (!myfile.is_open()) {
    printf("Error opening XYZ restart file!\n");
    exit(1);
  }

  myfile.close();
}

/* WRITE PDB TRAJECTORY (TAKES restart.pdb and appends to trajectory file */
void writePDBtraj(System &system, string restartfile, string trajfile, int step) {
  std::ifstream ifile(restartfile.c_str(), std::ios::in);
  std::ofstream ofile(trajfile.c_str(), std::ios::out | std::ios::app);

  if (system.stats.count_movables < 1) return; // don't write empty trajectory
  ofile << "REMARK step=" << step << "\n";
  ofile << "REMARK total_molecules=" << system.molecules.size() << ", total_atoms=" << system.constants.total_atoms << "\n";
  ofile << "REMARK frozen_molecules=" << system.stats.count_frozen_molecules << ", movable_molecules=" << system.stats.count_movables << "\n";
  ofile << "REMARK frozen_atoms=" << system.stats.count_frozens << ", movable_atoms=" << (system.constants.total_atoms - system.stats.count_frozens) << "\n";

  if (!ifile.is_open()) {
    printf("Error opening PDB restart file! (in trajectory-writing function).\n");
    exit(1);
  } else {
    ofile << ifile.rdbuf(); // append contents of restartfile into trajfile
  }

  ofile << "ENDMDL\n";
}

/* WRITE PDB RESTART BACKUP FILE */
void writePDBrestartBak(System &system, string restartfile, string restartBakFile) {
  std::ifstream ifile(restartfile.c_str(), std::ios::in);
  std::ofstream ofile(restartBakFile.c_str(), std::ios::out);
  if (system.stats.count_movables < 1) return; // don't write empty trajectory

  if (!ifile.is_open()) {
    printf("Error opening PDB restart file! (in restart.pdb.bak-writing function).\n");
    exit(1);
  } else {
    ofile << ifile.rdbuf(); // append contents of restartfile into trajfile
  }

  ofile << "ENDMDL\n";
}


/* WRITE PDB RESTART FILE EVERY CORRTIME -- ONLY MOVABLES */
void writePDBmovables(System &system, string filename) {
  remove ( filename.c_str() );
  string frozenstring;
  FILE *f = fopen(filename.c_str(), "w");
  if (f == NULL)
  {
    printf("Error opening PDB movables restart file! (in movables restart-writing function).\n");
    exit(1);
  }
  for (int j=0; j<system.molecules.size(); j++) {
    for (int i=0; i<system.molecules[j].atoms.size(); i++) {
      if (system.molecules[j].atoms[i].frozen)
        continue; // skip frozens!
      else frozenstring = "M";
      if (!system.constants.pdb_long) {
        // this is default. VMD requires the "true" %8.3f
        fprintf(f, "ATOM  %5i %4s %3s %1s %3i    %8.3f%8.3f%8.3f %3.5f %3.5f %f %f %f\n",
            system.molecules[j].atoms[i].PDBID, // col 2
            system.molecules[j].atoms[i].name.c_str(), // 3
            system.molecules[j].atoms[i].mol_name.c_str(), // 4
            frozenstring.c_str(), // 5
            system.molecules[j].atoms[i].mol_PDBID, // 6
            system.molecules[j].atoms[i].pos[0], // 7
            system.molecules[j].atoms[i].pos[1],  // 8
            system.molecules[j].atoms[i].pos[2], //9
            system.molecules[j].atoms[i].mass, // 10
            system.molecules[j].atoms[i].C/system.constants.E2REDUCED,  // 11
            system.molecules[j].atoms[i].polar, // 12
            system.molecules[j].atoms[i].eps,  //13
            system.molecules[j].atoms[i].sig); //14
      }
      else if (system.constants.pdb_long) {
        fprintf(f, "ATOM  %5i %4s %3s %1s %3i %8.6f %8.6f %8.6f %3.6f %3.6f %f %f %f\n",
            system.molecules[j].atoms[i].PDBID, // col 2
            system.molecules[j].atoms[i].name.c_str(), // 3
            system.molecules[j].atoms[i].mol_name.c_str(), // 4
            frozenstring.c_str(), // 5
            system.molecules[j].atoms[i].mol_PDBID, // 6
            system.molecules[j].atoms[i].pos[0], // 7
            system.molecules[j].atoms[i].pos[1],  // 8
            system.molecules[j].atoms[i].pos[2], //9
            system.molecules[j].atoms[i].mass, // 10
            system.molecules[j].atoms[i].C/system.constants.E2REDUCED,  // 11
            system.molecules[j].atoms[i].polar, // 12
            system.molecules[j].atoms[i].eps,  //13
            system.molecules[j].atoms[i].sig); //14
      }
    } // end for atoms
  } // end for molecules

  // we don't need a box for this file 'cuz it should be in the MOF (frozen) file

  fclose(f);
}

/* WRITE PDB RESTART FILE AT STARTUP -- ONLY FROZENS */
void writePDBfrozens(System &system, string filename) {
  remove ( filename.c_str() );
  string frozenstring;
  FILE *f = fopen(filename.c_str(), "w");
  if (f == NULL)
  {
    printf("Error opening frozen PDB file.\n");
    exit(1);
  }
  for (int j=0; j<system.molecules.size(); j++) {
    for (int i=0; i<system.molecules[j].atoms.size(); i++) {
      if (!system.molecules[j].atoms[i].frozen)
        continue; // skip movables!
      else frozenstring = "F";
      if (!system.constants.pdb_long) {
        // this is default. VMD requires the "true" %8.3f
        fprintf(f, "ATOM  %5i %4s %3s %1s %3i    %8.3f%8.3f%8.3f %3.5f %3.5f %f %f %f\n",
            system.molecules[j].atoms[i].PDBID, // col 2
            system.molecules[j].atoms[i].name.c_str(), // 3
            system.molecules[j].atoms[i].mol_name.c_str(), // 4
            frozenstring.c_str(), // 5
            system.molecules[j].atoms[i].mol_PDBID, // 6
            system.molecules[j].atoms[i].pos[0], // 7
            system.molecules[j].atoms[i].pos[1],  // 8
            system.molecules[j].atoms[i].pos[2], //9
            system.molecules[j].atoms[i].mass, // 10
            system.molecules[j].atoms[i].C/system.constants.E2REDUCED,  // 11
            system.molecules[j].atoms[i].polar, // 12
            system.molecules[j].atoms[i].eps,  //13
            system.molecules[j].atoms[i].sig); //14
      }
      else if (system.constants.pdb_long) {
        fprintf(f, "ATOM  %5i %4s %3s %1s %3i %8.6f %8.6f %8.6f %3.6f %3.6f %f %f %f\n",
            system.molecules[j].atoms[i].PDBID, // col 2
            system.molecules[j].atoms[i].name.c_str(), // 3
            system.molecules[j].atoms[i].mol_name.c_str(), // 4
            frozenstring.c_str(), // 5
            system.molecules[j].atoms[i].mol_PDBID, // 6
            system.molecules[j].atoms[i].pos[0], // 7
            system.molecules[j].atoms[i].pos[1],  // 8
            system.molecules[j].atoms[i].pos[2], //9
            system.molecules[j].atoms[i].mass, // 10
            system.molecules[j].atoms[i].C/system.constants.E2REDUCED,  // 11
            system.molecules[j].atoms[i].polar, // 12
            system.molecules[j].atoms[i].eps,  //13
            system.molecules[j].atoms[i].sig); //14
      }
    } // end for atoms
  } // end for molecules

  // and draw the box if user desires
  if (system.constants.draw_box_option) {

    int i,j,k,p,q,diff,l,m,n;
    int box_labels[2][2][2];
    double box_occupancy[3];
    double box_pos[3];
    int last_mol_index = system.molecules.size() - 1;
    int last_mol_pdbid = system.molecules[last_mol_index].PDBID;
    int last_atom_pdbid = system.molecules[last_mol_index].atoms[system.molecules[last_mol_index].atoms.size() - 1].PDBID;
    int atom_box = last_atom_pdbid + 1;
    int molecule_box = last_mol_pdbid + 1;

    // draw the box points
    for(i = 0; i < 2; i++) {
      for(j = 0; j < 2; j++) {
        for(k = 0; k < 2; k++) {

          // make this frozen
          fprintf(f, "ATOM  ");
          fprintf(f, "%5d", atom_box);
          fprintf(f, " %-4.45s", "X");
          fprintf(f, " %-3.3s ", "BOX");
          fprintf(f, "%-1.1s", "F");
          fprintf(f, " %4d   ", molecule_box);

          // box coords
          box_occupancy[0] = ((double)i) - 0.5;
          box_occupancy[1] = ((double)j) - 0.5;
          box_occupancy[2] = ((double)k) - 0.5;


          for(p = 0; p < 3; p++)
            for(q = 0, box_pos[p] = 0; q < 3; q++)
              box_pos[p] += system.pbc.basis[q][p]*box_occupancy[q];

          for(p = 0; p < 3; p++)
            if(!system.constants.pdb_long)
              fprintf(f, "%8.3f", box_pos[p]);
            else
              fprintf(f, "%11.6f ", box_pos[p]);

          // null interactions
          fprintf(f, " %8.4f", 0.0);
          fprintf(f, " %8.4f", 0.0);
          fprintf(f, " %8.5f", 0.0);
          fprintf(f, " %8.5f", 0.0);
          fprintf(f, " %8.5f", 0.0);
          fprintf(f, "\n");

          box_labels[i][j][k] = atom_box;
          ++atom_box;

        } // for k
      } // for j
    } // for i

    // and draw the connecting lines
    for(i = 0; i < 2; i++) {
      for(j = 0; j < 2; j++) {
        for(k = 0; k < 2; k++) {

          for(l = 0; l < 2; l++) {
            for(m = 0; m < 2; m++) {
              for(n = 0; n < 2; n++) {

                diff = fabs(i - l) + fabs(j - m) + fabs(k - n);
                if(diff == 1)
                  fprintf(f, "CONECT %4d %4d\n", box_labels[i][j][k], box_labels[l][m][n]);

              } // n
            } // m
          } // l
        } // k
      } // j
    } // i

  } // if draw box is on
  // (end drawing the box)

  fclose(f);
}


/* WRITE PDB RESTART FILE EVERY CORRTIME */
void writePDB(System &system, string filename) {
  remove ( filename.c_str() );
  string frozenstring;
  FILE *f = fopen(filename.c_str(), "w");
  if (f == NULL)
  {
    printf("Error opening PDB restart file! (in restart-writing function).\n");
    exit(1);
  }
  for (int j=0; j<system.molecules.size(); j++) {
    for (int i=0; i<system.molecules[j].atoms.size(); i++) {
      if (system.molecules[j].atoms[i].frozen)
        frozenstring = "F";
      else if (!system.molecules[j].atoms[i].frozen)
        frozenstring = "M";
      if (!system.constants.pdb_long) {
        // this is default. VMD requires the "true" %8.3f
        fprintf(f, "ATOM  %5i %4s %3s %1s %3i    %8.3f%8.3f%8.3f %3.5f %3.5f %f %f %f\n",
            system.molecules[j].atoms[i].PDBID, // col 2
            system.molecules[j].atoms[i].name.c_str(), // 3
            system.molecules[j].atoms[i].mol_name.c_str(), // 4
            frozenstring.c_str(), // 5
            system.molecules[j].atoms[i].mol_PDBID, // 6
            system.molecules[j].atoms[i].pos[0], // 7
            system.molecules[j].atoms[i].pos[1],  // 8
            system.molecules[j].atoms[i].pos[2], //9
            system.molecules[j].atoms[i].mass, // 10
            system.molecules[j].atoms[i].C/system.constants.E2REDUCED,  // 11
            system.molecules[j].atoms[i].polar, // 12
            system.molecules[j].atoms[i].eps,  //13
            system.molecules[j].atoms[i].sig); //14
      }
      else if (system.constants.pdb_long) {
        fprintf(f, "ATOM  %5i %4s %3s %1s %3i %8.6f %8.6f %8.6f %3.6f %3.6f %f %f %f\n",
            system.molecules[j].atoms[i].PDBID, // col 2
            system.molecules[j].atoms[i].name.c_str(), // 3
            system.molecules[j].atoms[i].mol_name.c_str(), // 4
            frozenstring.c_str(), // 5
            system.molecules[j].atoms[i].mol_PDBID, // 6
            system.molecules[j].atoms[i].pos[0], // 7
            system.molecules[j].atoms[i].pos[1],  // 8
            system.molecules[j].atoms[i].pos[2], //9
            system.molecules[j].atoms[i].mass, // 10
            system.molecules[j].atoms[i].C/system.constants.E2REDUCED,  // 11
            system.molecules[j].atoms[i].polar, // 12
            system.molecules[j].atoms[i].eps,  //13
            system.molecules[j].atoms[i].sig); //14
      }
    } // end for atoms
  } // end for molecules



  // and draw the box if user desires
  if (system.constants.draw_box_option) {

    int i,j,k,p,q,diff,l,m,n;
    int box_labels[2][2][2];
    double box_occupancy[3];
    double box_pos[3];
    int last_mol_index = system.molecules.size() - 1;
    int last_mol_pdbid = system.molecules[last_mol_index].PDBID;
    int last_atom_pdbid = system.molecules[last_mol_index].atoms[system.molecules[last_mol_index].atoms.size() - 1].PDBID;
    int atom_box = last_atom_pdbid + 1;
    int molecule_box = last_mol_pdbid + 1;

    // draw the box points
    for(i = 0; i < 2; i++) {
      for(j = 0; j < 2; j++) {
        for(k = 0; k < 2; k++) {

          // make this frozen
          fprintf(f, "ATOM  ");
          fprintf(f, "%5d", atom_box);
          fprintf(f, " %-4.45s", "X");
          fprintf(f, " %-3.3s ", "BOX");
          fprintf(f, "%-1.1s", "F");
          fprintf(f, " %4d   ", molecule_box);

          // box coords
          box_occupancy[0] = ((double)i) - 0.5;
          box_occupancy[1] = ((double)j) - 0.5;
          box_occupancy[2] = ((double)k) - 0.5;


          for(p = 0; p < 3; p++)
            for(q = 0, box_pos[p] = 0; q < 3; q++)
              box_pos[p] += system.pbc.basis[q][p]*box_occupancy[q];

          for(p = 0; p < 3; p++)
            if(!system.constants.pdb_long)
              fprintf(f, "%8.3f", box_pos[p]);
            else
              fprintf(f, "%11.6f ", box_pos[p]);

          // null interactions
          fprintf(f, " %8.4f", 0.0);
          fprintf(f, " %8.4f", 0.0);
          fprintf(f, " %8.5f", 0.0);
          fprintf(f, " %8.5f", 0.0);
          fprintf(f, " %8.5f", 0.0);
          fprintf(f, "\n");

          box_labels[i][j][k] = atom_box;
          ++atom_box;

        } // for k
      } // for j
    } // for i

    // and draw the connecting lines
    for(i = 0; i < 2; i++) {
      for(j = 0; j < 2; j++) {
        for(k = 0; k < 2; k++) {

          for(l = 0; l < 2; l++) {
            for(m = 0; m < 2; m++) {
              for(n = 0; n < 2; n++) {

                diff = fabs(i - l) + fabs(j - m) + fabs(k - n);
                if(diff == 1)
                  fprintf(f, "CONECT %4d %4d\n", box_labels[i][j][k], box_labels[l][m][n]);

              } // n
            } // m
          } // l
        } // k
      } // j
    } // i

  } // if draw box is on
  // (end drawing the box in .pbd restart)

  fclose(f);
}

/* WRITE RUNNING ENERGY AVERAGE EVERY CORRTIME */
void writeThermo(System &system, double TE, double LKE, double RKE, double PE, double RD, double ES, double POL, double density, double temp, double pressure, int step, int N) {
  FILE *f = fopen(system.constants.thermo_output.c_str(), "a");
  if (f == NULL) {
    printf("Error opening thermo data file!\n");
    exit(1);
  }

  fprintf(f, "%i  %f  %f  %f  %f  %f  %f  %f %f %f %f %i\n",
      step, TE, LKE, RKE, PE, RD, ES, POL, density, temp, pressure, N);

  fclose(f);
}

void writeLAMMPSfiles(System &system) {

  printf("\n\nWriting LAMMPS input files...\n");

  // first write the input file
  FILE *f = fopen("lammps.in", "w");
  time_t rawtime;
  struct tm * timeinfo;
  char buffer[80];
  time (&rawtime);
  timeinfo = localtime(&rawtime);
  strftime(buffer,sizeof(buffer),"%m-%d-%Y at %H:%M:%S",timeinfo);
  std::string str(buffer);
  fprintf(f, "# LAMMPS input generated by MCMD on %s\n\n", str.c_str());

  fprintf(f, "# some variables for easy scripting later.\n");
  fprintf(f, "variable temperature equal %f\n", system.constants.temp);
  fprintf(f, "variable freq equal %i\n", (system.constants.mode == "mc")?system.constants.mc_corrtime : system.constants.md_corrtime);
  fprintf(f, "variable nstep equal %li\n", (system.constants.mode == "mc")?system.constants.finalstep : (int)ceil(system.constants.md_ft/system.constants.md_dt));

  fprintf(f, "\n# some global params\nunits real\nboundary p p p\natom_style full\n\n# the atoms file\nread_data lammps.data\n\n");
  // we need unique atoms list.
  vector<string> atomlabels;
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      string theatom = system.molecules[i].atoms[j].name;
      if (std::find(atomlabels.begin(), atomlabels.end(), theatom) != atomlabels.end()) {
        // the atom is already in our unique set "atomlabels"
        continue;
      } else {
        atomlabels.push_back(theatom);
      }
    }
  }
  fprintf(f, "# site (pseudo-atom) masses\n");
  for (int x=0; x<atomlabels.size(); x++) {
    // find example of  atom type (for mass)
    double mass=0;
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        if (system.molecules[i].atoms[j].name == atomlabels[x]) {
          mass = system.molecules[i].atoms[j].mass;// / system.constants.cM; // in amu
          // LAMMPS doesn't accept 0-mass atoms so we need to contrive this
          if (mass == 0) mass = 0.00001;
          break;
        }
      }
    }
    fprintf(f, "mass %i %.5f #%s\n", x+1, mass, atomlabels[x].c_str());
  }
  fprintf(f,"\n");

  fprintf(f,"timestep %f # femptoseconds (1e-15 s)\n", (system.constants.mode=="mc") ? 1.0 : system.constants.md_dt);


  fprintf(f, "\n# methods for potential/force calculations\n");
  fprintf(f, "kspace_style ewald/disp 1.0e-6\n");
  fprintf(f, "pair_style lj/cut/coul/long 2.5 %f # this gets overwritten by pair param's below\n\n# Atomic parameters (used for mixing)\n", system.pbc.cutoff);
  for (int x=0; x<atomlabels.size(); x++) {
    // find example of atom type (for params)
    double eps=0, sig=0, sigcut=0;
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        if (system.molecules[i].atoms[j].name == atomlabels[x]) {
          eps = system.molecules[i].atoms[j].eps * system.constants.kbk; // to kcal/mol
          sig = system.molecules[i].atoms[j].sig; // * system.constants.mpmc2uff; // to A for LJ
          sigcut = sig * 2.5;
          break;
        }
      }
    }
    // write mixing rule parameters
    fprintf(f, "pair_coeff %i %i %.6f %.6f %.6f\n", x+1, x+1, eps, sig, sigcut);
  } // end unique atom (atom type) loop

  fprintf(f, "\nbond_style morse");
  fprintf(f, "\nangle_style fourier");
  fprintf(f, "\ndihedral_style fourier");
  fprintf(f, "\n#improper_style cvff\n");
  for (int i=0; i < (int)system.constants.uniqueBonds.size(); i++) {
    fprintf(f, "bond_coeff %i %f %f %f\n", i+1, system.constants.uniqueBonds[i].Dij, system.constants.uniqueBonds[i].alpha, system.constants.uniqueBonds[i].rij );
  }
  for (int it=0; it< (int)system.constants.uniqueAngles.size(); it++) {
    int i = system.constants.uniqueAngles[it].mol;
    int j = system.constants.uniqueAngles[it].atom1;
    int l = system.constants.uniqueAngles[it].atom2;
    int m = system.constants.uniqueAngles[it].atom3;
    double rij = system.constants.uniqueAngles[it].rij; // in Angstroms
    double rjk = system.constants.uniqueAngles[it].rjk;
    double t1 = system.constants.uniqueAngles[it].t1;
    double t2 = system.constants.uniqueAngles[it].t2;
    double t3 = system.constants.uniqueAngles[it].t3;
    double C2 = system.constants.uniqueAngles[it].C2; // 1/rad^2
    double C1 = system.constants.uniqueAngles[it].C1; // 1/rad
    double C0 = system.constants.uniqueAngles[it].C0; // 1
    double angle = get_angle(system, i, j, l, m);
    double rik = get_rik(system, rij, rjk, t3, angle);
    fprintf(f, "angle_coeff %i %f %f %f %f\n", it+1, get_Kijk(system, rik, t1, t2, t3), C0, C1, C2);
  }
  for (int it=0; it<(int)system.constants.uniqueDihedrals.size(); it++) {
    fprintf(f, "dihedral_coeff %i %i %f %f %f\n", it+1, 1, 0.5*system.constants.uniqueDihedrals[it].vjk, system.constants.uniqueDihedrals[it].n, system.constants.uniqueDihedrals[it].phi_ijkl);
  }


  fprintf(f, "\n# Apply LB mixing rules.\n");
  fprintf(f, "pair_modify mix arithmetic\n");

  fprintf(f, "\n# groups\n");
  fprintf(f, "group moving molecule > 1  # for a MOF simulation, the MOF is molecule 1\n");
  fprintf(f, "group frozen molecule 1\n");
  string showAtoms = "";
  string hideAtoms = "";
  for (int x=0; x<atomlabels.size(); x++) {
    bool found = false;
    // find example of  atom type (for mass)
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        if (system.molecules[i].atoms[j].name == atomlabels[x]) {
          if (system.molecules[i].atoms[j].mass != 0) {
            showAtoms = showAtoms + " " + to_string(x+1);
            found = true;
            break;
          } else {
            hideAtoms = hideAtoms + " " + to_string(x+1);
            found = true;
            break;
          }
        }
      }
      if (found) break;
    } // end molecule i loop
  } // end unique atom names loop
  fprintf(f, "group show type %s\n", showAtoms.c_str());
  fprintf(f, "group hide type %s\n", hideAtoms.c_str());

  fprintf(f, "\n# exclusions\n");
  fprintf(f, "neigh_modify exclude molecule/intra frozen\n");
  fprintf(f, "neigh_modify exclude molecule/intra moving\n");

  fprintf(f, "# radial distribution");
  fprintf(f, "\n#compute rdf all rdf 50 [pairs... e.g. 8 1 8 8...]\n");

  fprintf(f, "\n# more variables etc. useful for MD");
  fprintf(f, "\nvariable step equal step\nvariable time equal step*2\nvariable timeNS equal time/1000000\nvariable diffusion_coeff equal c_themsd[4]/(6*time)*0.1 # cm^2/s\n");
  fprintf(f, "variable te equal c_pe+c_ke\n");
  fprintf(f, "compute pe all pe\ncompute ke all ke\ncompute themsd moving msd com yes average yes\ncompute movingtemp moving temp\nthermo_style custom step etotal ke pe evdwl ecoul\nthermo ${freq}\n");
  fprintf(f, "# dipoles computes\n");
  fprintf(f, "compute cc1 all chunk/atom molecule\n");
  fprintf(f, "compute dipoles all dipole/chunk cc1\n\n");

  string idSort = "";
  for (int x=0; x<atomlabels.size(); x++) {
    idSort = idSort + " " + atomlabels[x].c_str();
  }
  fprintf(f, "# write files (dumps)\ndump Dump all xyz ${freq} lammps_traj.xyz\ndump_modify Dump sort id\ndump_modify Dump element %s\n\n", idSort.c_str());

  fprintf(f, "# set NVT\n");
  fprintf(f, "velocity all create ${temperature} 12345 rot yes mom yes dist gaussian\n");
  fprintf(f, "fix rigid_nvt moving rigid/nvt molecule temp ${temperature} ${temperature} 100\n");
  fprintf(f, "fix 1 all ave/time 100 1 100 c_dipoles[*] file dipoles.out mode vector # to write the dipoles to file\n\n");
  fprintf(f, "\n# run\nrun ${nstep}");
  fclose(f);
  // DONE WITH LAMMPS INPUT FILE FOR MD SIMULATION. NOW WRITE THE .data FILE which contains
  // atoms, coords, box details, molecule assignment and charges

  FILE *f2 = fopen("lammps.data", "w");  //FILE*
  fprintf(f2, "%s\n\n", system.constants.jobname.c_str());
  fprintf(f2, "%i atoms\n", system.constants.total_atoms);
  fprintf(f2, "%i bonds\n", (int)system.constants.uniqueBonds.size());
  fprintf(f2, "%i angles\n", (int)system.constants.uniqueAngles.size());
  fprintf(f2, "%i dihedrals\n", (int)system.constants.uniqueDihedrals.size());
  fprintf(f2, "%i impropers\n\n", (int)system.constants.uniqueImpropers.size());

  fprintf(f2, "%i atom types\n", (int)atomlabels.size());
  fprintf(f2, "%i bond types\n", (int)system.constants.uniqueBonds.size());
  fprintf(f2, "%i angle types\n", (int)system.constants.uniqueAngles.size());
  fprintf(f2, "%i dihedral types\n", (int)system.constants.uniqueDihedrals.size());
  fprintf(f2, "%i improper types\n\n", (int)system.constants.uniqueImpropers.size());

  // we'll use the box vertices calculed in MCMD to get hi and lo params for the LAMMPS box.
  //double xlo=1e40, xhi=-1e40, ylo=1e40, yhi=-1e40, zlo=1e40, zhi=-1e40; // big numbers to start
  /*
     for (int v=0; v<8; v++) {
     if (system.pbc.box_vertices[v][0] < xlo) xlo = system.pbc.box_vertices[v][0];
     if (system.pbc.box_vertices[v][0] > xhi) xhi = system.pbc.box_vertices[v][0];
     if (system.pbc.box_vertices[v][1] < ylo) ylo = system.pbc.box_vertices[v][1];
     if (system.pbc.box_vertices[v][1] > yhi) yhi = system.pbc.box_vertices[v][1];
     if (system.pbc.box_vertices[v][2] < zlo) zlo = system.pbc.box_vertices[v][2];
     if (system.pbc.box_vertices[v][2] > zhi) zhi = system.pbc.box_vertices[v][2];
     }*/
  double xlo = -system.pbc.x_length/2.;
  double xhi = system.pbc.x_length/2.;
  double ylo = -system.pbc.y_length/2.;
  double yhi = system.pbc.y_length/2.;
  double zlo = -system.pbc.z_length/2.;
  double zhi = system.pbc.z_length/2.;

  //double a=system.pbc.a;
  double b=system.pbc.b;
  double c=system.pbc.c;
  double alpha=system.pbc.alpha*M_PI/180.;
  double beta=system.pbc.beta*M_PI/180.;
  double gamma=system.pbc.gamma*M_PI/180.;

  double xy = b*cos(gamma);
  double xz = c*cos(beta);
  double ly = sqrt(b*b - xy*xy);
  double yz = (b*c*cos(alpha) - xy*xz)/ly;
  double lz = sqrt(c*c - xz*xz - yz*yz);

  if (fabs(xy) < 1e-6) xy=0;
  if (fabs(xz) < 1e-6) xz=0;
  if (fabs(yz) < 1e-6) yz=0;

  fprintf(f2, "%.6f %.6f xlo xhi\n",xlo,xhi);
  fprintf(f2, "%.6f %.6f ylo yhi\n",ylo,yhi);
  fprintf(f2, "%.6f %.6f zlo zhi\n",zlo,zhi);
  fprintf(f2, "%.6f %.6f %.6f xy xz yz\n\n", xy, xz, yz);

  fprintf(f2, "Atoms\n\n");
  // now the atom list in LAMMPS style input
  int counter=1;
  int atomtype;
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      for (int x=0; x<atomlabels.size(); x++) {
        if (atomlabels[x] == system.molecules[i].atoms[j].name) {
          atomtype = x+1;
          fprintf(f2, "%i %i %i %.5f %.5f %.5f %.5f #%s\n",
              counter, system.molecules[i].PDBID, atomtype,
              system.molecules[i].atoms[j].C / system.constants.E2REDUCED,
              system.molecules[i].atoms[j].pos[0],
              system.molecules[i].atoms[j].pos[1],
              system.molecules[i].atoms[j].pos[2],
              atomlabels[x].c_str());
          counter++;
          break;
        }
      } // end atom labels
    } // end j atoms in mol
  } // end i molecules loop

  if (system.constants.uniqueBonds.size() > 0) {
    fprintf(f2, "\nBonds\n\n");
    for (int z=0; z< system.constants.uniqueBonds.size(); z++) {
      int i = system.constants.uniqueBonds[z].atom1 + 1;
      int j = system.constants.uniqueBonds[z].atom2 + 1;
      fprintf(f2, "%i %i %i %i\n", z+1, z+1, i, j);
    }
  }

  if (system.constants.uniqueAngles.size() > 0) {
    fprintf(f2, "\nAngles\n\n");
    for (int z=0; z<system.constants.uniqueAngles.size(); z++) {
      int i = system.constants.uniqueAngles[z].atom1 + 1;
      int j = system.constants.uniqueAngles[z].atom2 + 1;
      int k = system.constants.uniqueAngles[z].atom3 + 1;
      fprintf(f2, "%i %i %i %i %i\n", z+1, z+1, i, j, k );
    }
  }

  if (system.constants.uniqueDihedrals.size() > 0) {
    fprintf(f2, "\nDihedrals\n\n");
    for (int z=0; z<system.constants.uniqueDihedrals.size(); z++) {
      int i = system.constants.uniqueDihedrals[z].atom1 + 1;
      int j = system.constants.uniqueDihedrals[z].atom2 + 1;
      int k = system.constants.uniqueDihedrals[z].atom3 + 1;
      int l = system.constants.uniqueDihedrals[z].atom4 + 1;
      fprintf(f2, "%i %i %i %i %i %i\n", z+1, z+1, i,j,k,l);
    }
  }

  if (system.constants.uniqueImpropers.size() > 0) {
    fprintf(f2, "\nImpropers\n\n");
    for (int z=0; z<system.constants.uniqueImpropers.size(); z++) {
      int i = system.constants.uniqueImpropers[z].atom1 + 1;
      int j = system.constants.uniqueImpropers[z].atom2 + 1;
      int k = system.constants.uniqueImpropers[z].atom3 + 1;
      int l = system.constants.uniqueImpropers[z].atom4 + 1;
      fprintf(f2, "%i %i %i %i %i %i\n", z+1, z+1, i,j,k,l);
    }
  }

  fclose(f2);

  printf("Done generating LAMMPS inputs from loaded data in MCMD.\n");
  printf(" --> Written to [[ lammps.in ]] and [[ lammps.data ]]\n\n");
}

/* READ INPUT FILE PARAMETERS AND OPTIONS */
void readInput(System &system, char* filename) {
  // check if it exists
  struct stat buffer;
  if (stat (filename, &buffer) != 0) {
    std::cout << "ERROR: The MCMD input file " << filename << " doesn't exist.";
    printf("\n");
    exit(EXIT_FAILURE);
  }

  printf("Reading input parameters from %s.\n",filename);

  string line;
  ifstream myfile (filename);
  if (!myfile.is_open()) {
    std::cout << "ERROR: failed to open input file " << filename << ".";
    printf("\n");
    exit(EXIT_FAILURE);
  }

  while ( getline (myfile,line) )
  {
    vector<string> lc;
    istringstream iss(line);
    copy(
        istream_iterator<string>(iss),
        istream_iterator<string>(),
        back_inserter(lc)
        );

    if (lc.empty()) continue;  // ignore blank lines

    if (!strncasecmp(lc[0].c_str(), "!", 1) || (!strncasecmp(lc[0].c_str(), "#", 1)))
      continue; // treat ! and # as comments

    if (!strcasecmp(lc[0].c_str(),"name")) {
      system.constants.jobname = lc[1].c_str();
      std::cout << "Got job name = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(),"restart")) {
      system.constants.restart_mode = 1;
      std::cout << "Got restart option. Restarting previous job from this directory.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "mode")) {
      std::transform(lc[1].begin(), lc[1].end(), lc[1].begin(), ::tolower);
      system.constants.mode = lc[1].c_str();
      std::cout << "Got mode = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "gpu")) {
      if (!strcasecmp(lc[1].c_str(),"on"))
        system.constants.gpu = 1;
      std::cout << "Got GPU option = " << lc[1].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "device_block_size")) {
      system.constants.device_block_size = atoi(lc[1].c_str());
      std::cout << "Got device block size (threads per block) = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "charge")) {
      system.constants.user_charge = atoi(lc[1].c_str());
      std::cout << "Got user-input charge = " << lc[1].c_str() << " e";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "ensemble")) {
      if (!strcasecmp(lc[1].c_str(),"nvt")) {
        system.constants.ensemble = ENSEMBLE_NVT;
        system.constants.ensemble_str = "NVT";
      }
      else if (!strcasecmp(lc[1].c_str(),"nve")) {
        system.constants.ensemble = ENSEMBLE_NVE;
        system.constants.ensemble_str = "NVE";
      }
      else if (!strcasecmp(lc[1].c_str(),"uvt")) {
        system.constants.ensemble = ENSEMBLE_UVT;
        system.constants.ensemble_str = "uVT";
      }
      else if (!strcasecmp(lc[1].c_str(),"npt")) {
        system.constants.ensemble = ENSEMBLE_NPT;
        system.constants.ensemble_str = "NPT";
      }
      std::cout << "Got ensemble = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "bias_uptake") || !strcasecmp(lc[0].c_str(), "uptake_bias")) {
      system.constants.bias_uptake = atof(lc[1].c_str());
      if (lc.size() > 2) {
        std::transform(lc[2].begin(), lc[2].end(), lc[2].begin(), ::tolower);
        system.constants.bias_uptake_unit = lc[2];
        system.constants.bias_uptake_switcher=1;
        std::cout << "Got uptake bias = " << lc[1].c_str() << " " << lc[2].c_str();
        printf("\n");
      } else {
        std::cout << "ERROR: You used the bias_uptake option but did not specify a unit. Use, e.g. `bias_uptake 2.5 wt%`.";
        printf("\n");
        exit(EXIT_FAILURE);
      }
    } else if (!strcasecmp(lc[0].c_str(), "sorbate_name")) {
      std::transform(lc[1].begin(), lc[1].end(), lc[1].begin(), ::tolower);
      system.constants.sorbate_name.push_back(lc[1].c_str());
      std::cout << "Got sorbate model name 1 = " << lc[1].c_str();
      printf("\n");

      for (int i=2; i<=10; i++) { // so max sorbates is 10.
        if (lc.size() >= (i+1)) {
          std::transform(lc[i].begin(), lc[i].end(), lc[i].begin(), ::tolower);
          system.constants.sorbate_name.push_back(lc[i].c_str());
          std::cout << "Got sorbate model name " << i << " = " << lc[i].c_str();
          printf("\n");
        }
      }

    } else if (!strcasecmp(lc[0].c_str(), "sorbate_fugacities") || (!strcasecmp(lc[0].c_str(), "user_fugacities")) ) {
      system.constants.sorbate_fugacity.push_back(atof(lc[1].c_str()));
      std::cout << "Got fugacity for sorbate 1 = " << lc[1].c_str();
      printf("\n");

      for (int i=2; i<=10; i++) {
        if (lc.size() >= (i+1)) {
          system.constants.sorbate_fugacity.push_back(atof(lc[i].c_str()));
          std::cout << "Got fugacity for sorbate " << i << " = " << lc[i].c_str();
          printf("\n");
        }
      }

    } else if (!strcasecmp(lc[0].c_str(), "sorbate_dofs")) {
      system.constants.sorbate_dof.push_back(atof(lc[1].c_str()));
      std::cout << "Got degrees of freedom for sorbate 1 = " << lc[1].c_str();
      printf("\n");

      for (int i=2; i<=10; i++) {
        if (lc.size() >= (i+1)) {
          system.constants.sorbate_dof.push_back(atof(lc[i].c_str()));
          std::cout << "Got degrees of freedom for sorbate " << i << " = " << lc[i].c_str();
          printf("\n");
        }
      }

    } else if (!strcasecmp(lc[0].c_str(), "fugacity_single") || !strcasecmp(lc[0].c_str(), "fugacity")) {
      system.constants.fugacity_single = 1;
      std::transform(lc[1].begin(), lc[1].end(), lc[1].begin(), ::tolower);
      if (lc[1] == "none") lc[1] = "off"; // allow "none" for "off"
      system.constants.fugacity_single_sorbate = lc[1];
      if (lc[1] != "h2" && lc[1] != "co2" && lc[1] != "ch4" && lc[1] != "n2" && lc[1] != "off") {
        std::cout << "ERROR: fugacity_single input not recognized. Available options are h2, co2, ch4, and n2.";
        std::exit(0);
      } else {
        std::cout << "Got fugacity_single sorbate selection = " << lc[1].c_str();
        printf("\n");
      }
    } else if (!strcasecmp(lc[0].c_str(), "co2_fit_fugacity")) {
      if (!strcasecmp(lc[1].c_str(), "on")) {
        system.constants.co2_fit_fugacity = 1;
      }
      std::cout << "Got co2_fit_fugacity = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "input_atoms_xyz")) {
      if (lc.size() > 1) {
        system.constants.readinxyz = 1;
        system.constants.atom_file = lc[1].c_str();
      }

      if (system.constants.readinxyz == 1)
        std::cout << "Got xyz input file = " << lc[1].c_str();
      printf("\n");

      // BASIS STUFF.
      // If user inputs x_length, y_length, z_length, assume 90deg. angles
    } else if (!strcasecmp(lc[0].c_str(), "x_length")) {
      system.pbc.x_length = atof(lc[1].c_str());
      system.pbc.basis[0][0] = atof(lc[1].c_str());
      system.pbc.basis[0][1] = 0;
      system.pbc.basis[0][2] = 0;
      std::cout << "Got x_length = " << lc[1].c_str() << " A";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "y_length")) {
      system.pbc.y_length = atof(lc[1].c_str());
      system.pbc.basis[1][1] = atof(lc[1].c_str());
      system.pbc.basis[1][0] = 0;
      system.pbc.basis[1][2] = 0;
      std::cout << "Got y_length = " << lc[1].c_str() << " A";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "z_length")) {
      system.pbc.z_length = atof(lc[1].c_str());
      system.pbc.basis[2][2] = atof(lc[1].c_str());
      system.pbc.basis[2][0] = 0;
      system.pbc.basis[2][1] = 0;
      std::cout << "Got z_length = " << lc[1].c_str() << " A";
      printf("\n");

      system.pbc.calcCarBasis();

      // OR EXACT BASIS INPUT (by vectors)
    } else if (!strcasecmp(lc[0].c_str(), "basis1") || !strcasecmp(lc[0].c_str(), "a")) {
      for (int n=0; n<3; n++)
        system.pbc.basis[0][n] = atof(lc[n+1].c_str());
      system.pbc.x_length = system.pbc.basis[0][0];

      std::cout << "Got basis1 = " << lc[1].c_str() << " " << lc[2].c_str() << " " << lc[3].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "basis2") || !strcasecmp(lc[0].c_str(), "b")) {
      for (int n=0; n<3; n++)
        system.pbc.basis[1][n] = atof(lc[n+1].c_str());
      system.pbc.y_length = system.pbc.basis[1][1];

      std:: cout << "Got basis2 = " << lc[1].c_str() << " " << lc[2].c_str() << " " << lc[3].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "basis3") || !strcasecmp(lc[0].c_str(), "c")) {
      for (int n=0; n<3; n++)
        system.pbc.basis[2][n] = atof(lc[n+1].c_str());
      system.pbc.z_length = system.pbc.basis[2][2];

      std:: cout << "Got basis3 = " << lc[1].c_str() << " " << lc[2].c_str() << " " << lc[3].c_str();
      printf("\n");

      system.pbc.calcCarBasis();

    } else if (!strcasecmp(lc[0].c_str(), "carbasis")) {
      double a = atof(lc[1].c_str());
      double b = atof(lc[2].c_str());
      double c = atof(lc[3].c_str());
      double alpha = atof(lc[4].c_str());
      double beta = atof(lc[5].c_str());
      double gamma = atof(lc[6].c_str());

      system.pbc.a = a;
      system.pbc.b = b;
      system.pbc.c = c;
      system.pbc.alpha = alpha;
      system.pbc.beta = beta;
      system.pbc.gamma = gamma;
      system.pbc.x_length = a;
      system.pbc.y_length = b;
      system.pbc.z_length = c;

      system.pbc.calcNormalBasis();

      std::cout << "Got .car basis: a,b,c = " << lc[1].c_str() << ", " << lc[2].c_str() << ", " << lc[3].c_str();
      printf("\n");
      std::cout << "Got .car basis alpha,beta,gamma = " << lc[4].c_str() << ", " << lc[5].c_str() << ", " << lc[6].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "integrator")) {
      if (!strcasecmp(lc[1].c_str(), "rk4"))
        system.constants.integrator = INTEGRATOR_RK4;
      else if (!strcasecmp(lc[1].c_str(), "vv"))
        system.constants.integrator = INTEGRATOR_VV;

      std::cout << "Got integrator (for MD simulation) = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "feynman_hibbs") || !strcasecmp(lc[0].c_str(), "fh") || !strcasecmp(lc[0].c_str(), "feynmann_hibbs")) {  // allow for typo of R.F.'s name
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.feynman_hibbs = 1;
      std::cout << "Got Feynman-Hibbs correction option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "feynman_hibbs_order") || !strcasecmp(lc[0].c_str(), "fh_order") || !strcasecmp(lc[0].c_str(), "feynmann_hibbs_order")) { // allow typo,lol
      system.constants.fh_order = atoi(lc[1].c_str());
      std::cout << "Got Feynman-Hibbs order = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "input_atoms")) {
      system.constants.atom_file = lc[1].c_str();
      std::cout << "Got input atoms file name = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "restart_pdb")) {
      system.constants.restart_pdb = lc[1].c_str();
      std::cout << "Got restart output file = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "thermo_output")) {
      system.constants.thermo_output = lc[1].c_str();
      std::cout << "Got thermo output file = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "stepsize")) {
      system.constants.stepsize = atoi(lc[1].c_str());
      std::cout << "Got step size = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "finalstep") || !strcasecmp(lc[0].c_str(), "steps") || !strcasecmp(lc[0].c_str(), "numsteps")) {
      system.constants.finalstep = atol(lc[1].c_str());
      std::cout << "Got total steps = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "dist_within")) {
      if (!strcasecmp(lc[1].c_str(),"on"))
        system.constants.dist_within_option = 1;
      else system.constants.dist_within_option = 0;
      std::cout << "Got dist_within option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "dist_within_target")) {
      system.constants.dist_within_target = lc[1].c_str();
      std::cout << "Got dist_within_target atom = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "dist_within_radius")) {
      system.constants.dist_within_radius = atof(lc[1].c_str());
      std::cout << "Got dist_within_radius = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "full_A_matrix_option") || !strcasecmp(lc[0].c_str(), "full_A_matrix")) {
      if (!strcasecmp(lc[1].c_str(),"on")) {
        system.constants.full_A_matrix_option=1;
      }
      else if (!strcasecmp(lc[1].c_str(),"off")) {
        system.constants.full_A_matrix_option=0;
      }
      std::cout << "Got full polarization A matrix option = " << lc[1].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "auto_reject_option") || !strcasecmp(lc[0].c_str(), "auto_reject")) {
      if (!strcasecmp(lc[1].c_str(),"off")) system.constants.auto_reject_option=0;
      std::cout << "Got auto_reject_option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "auto_reject_r")) {
      system.constants.auto_reject_r = atof(lc[1].c_str());
      std::cout << "Got auto-reject distance = " << lc[1].c_str() << " Angstroms.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "auto_center")) {
      if (!strcasecmp(lc[1].c_str(),"on"))
        system.constants.autocenter = 1;
      else {
        system.constants.ac_x = 0;
        system.constants.ac_y = 0;
        system.constants.ac_z = 0;
        if (!strcasecmp(lc[1].c_str(),"x")) {
          system.constants.ac_x = 1;
        } else if (!strcasecmp(lc[1].c_str(), "y")) {
          system.constants.ac_y = 1;
        } else if (!strcasecmp(lc[1].c_str(), "z")) {
          system.constants.ac_z = 1;
        } else if (!strcasecmp(lc[1].c_str(), "xy")) {
          system.constants.ac_x=1;
          system.constants.ac_y=1;
        } else if (!strcasecmp(lc[1].c_str(), "xz")) {
          system.constants.ac_x=1;
          system.constants.ac_z=1;
        } else if (!strcasecmp(lc[1].c_str(), "yz")) {
          system.constants.ac_y=1;
          system.constants.ac_z=1;
        } else if (!strcasecmp(lc[1].c_str(), "xyz")) {
          system.constants.ac_x=1;
          system.constants.ac_y=1;
          system.constants.ac_z=1;
        } else {
          system.constants.autocenter = 0;
        }
      }
      std::cout << "Got auto-center-atoms-to-origin option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "no_zero_option")) {
      if (!strcasecmp(lc[1].c_str(),"on"))
        system.constants.no_zero_option = 1;
      std::cout << "Got no-zero-molecules-option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_corrtime")) {
      system.constants.md_corrtime = atoi(lc[1].c_str());
      std::cout << "Got MD corrtime = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_init_vel")) {
      system.constants.md_manual_init_vel = 1;
      system.constants.md_init_vel = atof(lc[1].c_str());
      std::cout << "Got MD initial velocity for all molecules = " << lc[1].c_str() << " A/fs.";
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "md_mode")) {
      if (lc[1] == "atomic")
        system.constants.md_mode = MD_ATOMIC;
      else if (lc[1] == "molecular" || lc[1] == "rigid")
        system.constants.md_mode = MD_MOLECULAR;
      else if (lc[1] == "flexible") {
        system.constants.md_mode = MD_FLEXIBLE;
      }
      std::cout << "Got MD mode = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_pbc")) {
      if (!strcasecmp(lc[1].c_str(),"on")) {
        system.constants.md_pbc = 1;
        system.constants.all_pbc =1;
      }
      else {
        system.constants.md_pbc = 0;
        system.constants.all_pbc = 0;
      }
      std::cout << "Got MD PBC option = " << lc[1].c_str();
      printf("\n");
      if (system.constants.md_pbc == 0) {
        printf("ERROR: GPU kernel is not available when MD PBC is off\n"); 
        exit(EXIT_FAILURE);
      }

    } else if (!strcasecmp(lc[0].c_str(), "mc_pbc")) {
      if (!strcasecmp(lc[1].c_str(),"on")) {
        system.constants.mc_pbc = 1;
        system.constants.all_pbc = 1;
      }
      else {
        system.constants.mc_pbc = 0;
        system.constants.all_pbc = 0;
      }
      std::cout << "Got MC PBC option = " << lc[1].c_str();
      printf("\n");
      if (system.constants.mc_pbc == 0) {
        system.constants.ewald_es = 0;
        system.constants.rd_lrc = 0;
        system.constants.polar_pbc = 0;
        system.constants.all_pbc = 0;
      }
    } else if (!strcasecmp(lc[0].c_str(), "omp") || !strcasecmp(lc[0].c_str(), "openmp")) {
      system.constants.openmp_threads = atoi(lc[1].c_str());
      std::cout << "OpenMP activated. Threads requested = " << lc[1].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "external_force")) {
      if ((int)lc.size() < 5) {
        printf("ERROR: The external_force command needs the following syntax:\nexternal_force [x] [y] [z] [step_count] e.g.   0.2 0 0 5.\n");
        exit(EXIT_FAILURE);
      }
      system.constants.md_external_force = 1;
      for (int n=0; n<3; n++)
        system.constants.external_force_vector[n] = atof(lc[n+1].c_str())/system.constants.kb/1e10/1e9; // convert from nN (semi-intuitive force)   to   K/A (MCMD force)
      system.constants.md_external_force_freq = atoi(lc[4].c_str()); // apply ext. force every x steps
      std::cout << "Got external force vector = [ " << lc[1].c_str() << ", " << lc[2].c_str() << ", " << lc[3].c_str() << " ] nanoNewtons every " << lc[4].c_str() << " steps.";
      printf("\n");
      printf("So the ext. force in K/A is [ %.3f %.3f %.3f ].\n",
          system.constants.external_force_vector[0],
          system.constants.external_force_vector[1],
          system.constants.external_force_vector[2]);

      if (!(system.constants.md_external_force_freq > 0)) {
        printf("ERROR: The input value for external force step-frequency ( %s ) is not valid input. Must be an integer.\n",lc[4].c_str());
        exit(EXIT_FAILURE);
      }

    } else if (!strcasecmp(lc[0].c_str(), "simulated_annealing")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.simulated_annealing = 1;
      else system.constants.simulated_annealing = 0;
      std::cout << "Got simulated annealing option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "simulated_annealing_target")) {
      system.constants.sa_target = atof(lc[1].c_str());
      std::cout << "Got simulated annealing target temperature = " << lc[1].c_str() << " K";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "simulated_annealing_schedule")) {
      system.constants.sa_schedule = atof(lc[1].c_str());
      std::cout << "Got simulated annealing schedule = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_insert_frequency")) {
      system.constants.md_insert_attempt = atoi(lc[1].c_str());
      std::cout << "Got MD uVT insert/delete attempt frequency = every " << lc[1].c_str() << " timesteps.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "step_offset")) {
      system.constants.step_offset = atoi(lc[1].c_str());
      std::cout << "Got step offset = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "draw_box_option")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.draw_box_option = 1;
      else system.constants.draw_box_option = 0;
      std::cout << "Got draw-box-option for PDB output = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "histogram")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.histogram_option = 1;
      else system.constants.histogram_option = 0;
      std::cout << "Got histogram option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "histogram_output")) {
      system.constants.output_histogram = lc[1].c_str();
      std::cout << "Got histogram output file = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "histogram_resolution")) {
      system.hist_resolution = atof(lc[1].c_str());
      std::cout << "Got histogram resolution = " << lc[1].c_str() << " A";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "mc_corrtime")) {
      system.constants.mc_corrtime = atoi(lc[1].c_str());
      std::cout << "Got MC corrtime = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "temperature")) {
      system.constants.temp = atof(lc[1].c_str());
      std::cout << "Got temperature = " << lc[1].c_str() << " K";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "pressure")) {
      system.constants.pres = atof(lc[1].c_str());
      std::cout << "Got pressure = " << lc[1].c_str() << " atm";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "insert_factor") || !strcasecmp(lc[0].c_str(), "insert_probability")) {
      system.constants.insert_factor = atof(lc[1].c_str());
      std::cout << "Got insert/delete factor = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "volume_change")) {
      system.constants.volume_change = atof(lc[1].c_str());
      std::cout << "Got volume change factor = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "rotate_option")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.rotate_option = 1;
      else system.constants.rotate_option = 0;
      std::cout << "Got rotate option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "rotate_angle_factor")) {
      system.constants.rotate_angle_factor = atof(lc[1].c_str());
      std::cout << "Got rotate angle factor = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "output_traj_xyz")) {
      system.constants.output_traj = lc[1].c_str();
      std::cout << "Got output trajectory XYZ filename = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "output_traj_pdb")) {
      system.constants.output_traj_pdb = lc[1].c_str();
      std::cout << "Got output trajectory PDB filename = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "xyz_traj_option")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.xyz_traj_option = 1;
      else system.constants.xyz_traj_option = 0;
      std::cout << "Got XYZ trajectory output option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "pdb_traj_option")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.pdb_traj_option = 1;
      std::cout << "Got PDB trajectory output option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "vcp_factor")) {
      system.constants.vcp_factor = atof(lc[1].c_str());
      std::cout << "Got volume change probability factor = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "displace_factor")) {
      system.constants.displace_factor = atof(lc[1].c_str());
      std::cout << "Got displace factor = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "big_pdb_traj")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.pdb_bigtraj_option = 1;
      std::cout << "Got Big PDB trajectory option (includes frozens every step) = " << lc[1].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "big_xyz_traj")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.xyz_traj_movers_option=0;
      std::cout << "Got Big XYZ trajectory option (includes frozens every step) = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "potential_form")) {
      std::transform(lc[1].begin(), lc[1].end(), lc[1].begin(), ::tolower);
      if (!strcasecmp(lc[1].c_str(),"lj"))
        system.constants.potential_form = POTENTIAL_LJ;
      else if (!strcasecmp(lc[1].c_str(),"ljes"))
        system.constants.potential_form = POTENTIAL_LJES;
      else if (!strcasecmp(lc[1].c_str(),"ljpolar"))
        system.constants.potential_form = POTENTIAL_LJPOLAR;
      else if (!strcasecmp(lc[1].c_str(),"ljespolar"))
        system.constants.potential_form = POTENTIAL_LJESPOLAR;
      else if (!strcasecmp(lc[1].c_str(),"commy"))
        system.constants.potential_form = POTENTIAL_COMMY;
      else if (!strcasecmp(lc[1].c_str(),"commyes"))
        system.constants.potential_form = POTENTIAL_COMMYES;
      else if (!strcasecmp(lc[1].c_str(),"commyespolar"))
        system.constants.potential_form = POTENTIAL_COMMYESPOLAR;
      else if (!strcasecmp(lc[1].c_str(),"tt"))
        system.constants.potential_form = POTENTIAL_TT;
      else if (!strcasecmp(lc[1].c_str(),"ttes"))
        system.constants.potential_form = POTENTIAL_TTES;
      else if (!strcasecmp(lc[1].c_str(),"ttespolar"))
        system.constants.potential_form = POTENTIAL_TTESPOLAR;

      std::cout << "Got potential form = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "polar_max_iter")) {
      system.constants.polar_max_iter = atoi(lc[1].c_str());
      std::cout << "Got polarization iterations = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "polar_palmo")) {
      if (!strcasecmp(lc[1].c_str(),"off")) system.constants.polar_palmo = 0;
      std::cout << "Got Palmo Polarization = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "polar_precision") || !strcasecmp(lc[0].c_str(), "dipole_precision")) {
      system.constants.polar_precision = atof(lc[1].c_str());
      std::cout << "Got required dipole precision (for iterative routine) = " << lc[1].c_str() << " Debye.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "com_option")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.com_option = 1;
      else system.constants.com_option = 0;
      std::cout << "Got center-of-mass option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "free_volume")) {
      system.constants.free_volume = atof(lc[1].c_str());
      std::cout << "Got free volume = " << lc[1].c_str() << " A^3.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "write_lammps") || !strcasecmp(lc[0].c_str(), "lammps_write")) {
      if (!strcasecmp(lc[1].c_str(),"on")) {
        system.constants.write_lammps = 1;
      }
      std::cout << "Got LAMMPS input file write option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_dt")) {

      system.constants.md_dt = atof(lc[1].c_str());
      std::cout << "Got MD timestep = " << system.constants.md_dt << " fs";
      printf("\n");

      system.constants.md_thermostat_probab = system.constants.md_thermostat_freq *
        exp(-system.constants.md_thermostat_freq * system.constants.md_dt);
      std::cout << "The MD thermostat heat-bath collision probability = " << system.constants.md_thermostat_probab;
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_ft")) {

      // default fs

      if (lc.size() < 3 || lc[2] == "!") system.constants.md_ft = atof(lc[1].c_str());
      else {
        std::transform(lc[2].begin(), lc[2].end(), lc[2].begin(), ::tolower);
        if (lc[2] == "s") system.constants.md_ft = atof(lc[1].c_str())*1e15;
        else if (lc[2] == "ms") system.constants.md_ft = atof(lc[1].c_str())*1e12;
        else if (lc[2] == "us") system.constants.md_ft = atof(lc[1].c_str())*1e9;
        else if (lc[2] == "ns") system.constants.md_ft = atof(lc[1].c_str())*1e6;
        else if (lc[2] == "ps") system.constants.md_ft = atof(lc[1].c_str())*1e3;
        else if (lc[2] == "fs") system.constants.md_ft = atof(lc[1].c_str());
        else system.constants.md_ft = atof(lc[1].c_str());
      }
      std::cout << "Got MD final step = " << system.constants.md_ft << " fs";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_rotations")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.md_rotations = 1;
      else system.constants.md_rotations = 0;
      std::cout << "Got MD rotations option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "md_translations")) {
      if (!strcasecmp(lc[1].c_str(),"off")) system.constants.md_translations = 0;
      std::cout << "Got MD translations option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "thermostat")) {
      std::transform(lc[1].begin(), lc[1].end(), lc[1].begin(), ::tolower);
      if (lc[1] == "andersen")
        system.constants.thermostat_type = THERMOSTAT_ANDERSEN;
      else if (lc[1] == "nose-hoover")
        system.constants.thermostat_type = THERMOSTAT_NOSEHOOVER;
      std::cout << "Got Thermostat type = " << lc[1].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "nh_q")) {
      system.constants.NH_Q = atof(lc[1].c_str());
      system.constants.user_Q = 1; // flag so we don't calculate a default Q later
      std::cout << "Got Nose Hoover Q parameter = " << lc[1].c_str() << " K fs^2";
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "nh_q_scale")) {
      system.constants.NH_Q_scale = atof(lc[1].c_str());
      std::cout << "Got Nose Hoover Q scale parameter = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "sig_override")) {
      system.constants.sig_override[lc[1]] = atof(lc[2].c_str());
      std::cout << "Got LJ sigma override for " << lc[1].c_str() << " = " << lc[2].c_str() << " A.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "eps_override")) {
      system.constants.eps_override[lc[1]] = atof(lc[2].c_str());
      std::cout << "Got LJ epsilon override for " << lc[1].c_str() << " = " << lc[2].c_str() << " K.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "charge_override")) {
      system.constants.charge_override[lc[1]] = atof(lc[2].c_str());
      std::cout << "Got charge override for " << lc[1].c_str() << " = " << lc[2].c_str() << " e.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "lj_uff")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.lj_uff = 1;
      std::cout << "Got LJ UFF option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "vand_polar")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.polars_vand = 1;
      std::cout << "Got van Duijnen polarizability option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "methane_nist_fugacity")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.methane_nist_fugacity = 1;
      std::cout << "Got CH4 NIST Fugacity calculation option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "radial_dist") || !strcasecmp(lc[0].c_str(), "radial_distribution")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.stats.radial_dist = 1;
      else system.stats.radial_dist = 0;
      std::cout << "Got radial distribution option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "radial_bin_size")) {
      system.stats.radial_bin_size = atof(lc[1].c_str());
      std::cout << "Got radial bin size = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "radial_max_dist")) {
      system.stats.radial_max_dist = atof(lc[1].c_str());
      std::cout << "Got radial maximum distance = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "radial_centroid")) {
      for (int i=0; i<((int)lc.size()-1); i++) {
        if (lc[i+1] == "!") break;
        system.stats.radial_centroid.push_back( lc[i+1].c_str() );
        std::cout << "Got radial centroid[" << i << "] = " << lc[i+1].c_str();
        printf("\n");
      }

    } else if (!strcasecmp(lc[0].c_str(), "radial_counterpart")) {
      for (int i=0; i<((int)lc.size()-1); i++) {
        if (lc[i+1] == "!") break;
        system.stats.radial_counterpart.push_back( lc[i+1].c_str() );
        std::cout << "Got radial counterpart[" << i << "] = " << lc[i+1].c_str();
        printf("\n");
      }

    } else if (!strcasecmp(lc[0].c_str(), "radial_file")) {
      system.stats.radial_file = lc[1].c_str();
      std::cout << "Got radial dist. file = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "radial_exclude_molecules")) {
      if (!strcasecmp(lc[1].c_str(),"off")) system.stats.radial_exclude_molecules = 0;
      std::cout << "Got radial distribution exclusion of intramolecular pairs = " << lc[1].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "checkpoints_option") || !strcasecmp(lc[0].c_str(), "checkpoints")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.checkpoints_option = 1;
      else system.constants.checkpoints_option = 0;
      std::cout << "Got checkpoints option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "total_energy")) {
      system.constants.total_energy = atof(lc[1].c_str());
      std::cout << "Got NVE total energy constant = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "rd_lrc")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.rd_lrc = 1;
      else system.constants.rd_lrc = 0;
      std::cout << "Got RD long range correction option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "ewald_es")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.ewald_es = 1;
      else system.constants.ewald_es = 0;
      std::cout << "Got Ewald electrostatics option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "kspace_option")) {
      if (!strcasecmp(lc[1].c_str(),"off")) system.constants.kspace_option = 0;
      std::cout << "Got Ewald Force k-space option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "ewald_kmax")) {
      system.constants.ewald_kmax = atof(lc[1].c_str());
      std::cout << "Got Ewald kmax = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "pdb_long")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.pdb_long =1;
      else system.constants.pdb_long = 0;
      std::cout << "Got option for PDB long float output = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "manual_cutoff")) {
      system.constants.manual_cutoff = 1;
      system.constants.manual_cutoff_val = atof(lc[1].c_str());
      std::cout << "Got manual pair-interaction spherical cutoff = " << lc[1].c_str() << " A.";
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "crystalbuild")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.crystalbuild = 1;
      std::cout << "Got crystal-builder option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "crystalbuild_includemovers")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.crystalbuild_includemovers = 1;
      std::cout << "Got crystal-builder include movable molecules option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "crystalbuild_x")) {
      system.constants.crystalbuild_x = atoi(lc[1].c_str());
      std::cout << "Got crystal-builder in x = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "crystalbuild_y")) {
      system.constants.crystalbuild_y = atoi(lc[1].c_str());
      std::cout << "Got crystal-builder in y = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "crystalbuild_z")) {
      system.constants.crystalbuild_z = atoi(lc[1].c_str());
      std::cout << "Got crystal-builder in z = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "scale_charges")) {
      system.constants.scale_charges = 1;
      system.constants.scale_charges_factor = atof(lc[1].c_str());
      std::cout << "Got scale-charges option = on; factor = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "makefrags")) {
      system.constants.fragmaker = 1;
      system.constants.numfrags = atoi(lc[1].c_str());
      std::cout << "Got fragment-maker = on. Going to make " << lc[1] << " base fragments.";
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "atoms_per_frag")) {
      system.constants.fragsize.clear(); // empty the default (250)
      for (int x=0; x<(int)lc.size()-1; x++) {
        if (lc[x+1] == "!") break; // avoid tailing comments
        system.constants.fragsize.push_back(atoi(lc[x+1].c_str()));
        std::cout << "Got atoms-per-fragment[" << x+1 << "] = " << lc[x+1].c_str();
        printf("\n");
      }

    } else if (!strcasecmp(lc[0].c_str(), "frag_bondlength")) {
      system.constants.frag_bondlength = atof(lc[1].c_str());
      std::cout << "Got fragment (initial/default) bond-length = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "calc_pressure_option")) {
      if (!strcasecmp(lc[1].c_str(),"off")) system.constants.calc_pressure_option = 0;
      std::cout << "Got calculate pressure option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "charge_sum_check")) {
      if (!strcasecmp(lc[1].c_str(),"off")) system.constants.charge_sum_check = 0;
      std::cout << "Got charge sum check option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "bondlength")) {
      system.constants.bondlength = atof(lc[1].c_str());
      std::cout << "Got max-bondlength parameter (for dynamic bond detection) = " << lc[1].c_str() << " A.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "input_structure_ff")) {
      if (!strcasecmp(lc[1].c_str(),"on")) system.constants.input_structure_FF = 1;
      std::cout << "Got crystal-based forcefield option = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "opt_convergence") || !strcasecmp(lc[0].c_str(), "opt_error")) {
      system.constants.opt_error = atof(lc[1].c_str());
      std::cout << "Got optimization convergence = " << lc[1].c_str() << " kcal/mol.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "opt_step_limit")) {
      system.constants.opt_step_limit = atoi(lc[1].c_str());
      std::cout << "Got optimization step limit = " << lc[1].c_str() << " steps.";
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "opt_mode")) {
      std::transform(lc[1].begin(), lc[1].end(), lc[1].begin(), ::tolower);
      if (lc[1] == "mc")
        system.constants.opt_mode = OPTIMIZE_MC;
      else if (lc[1] == "sd")
        system.constants.opt_mode = OPTIMIZE_SD;
      std::cout << "Got optimization mode = " << lc[1].c_str();
      printf("\n");
    } else if (!strcasecmp(lc[0].c_str(), "opt_bonds")) {
      if (!strcasecmp(lc[1].c_str(),"off"))
        system.constants.opt_bonds = 0;
      std::cout << "Got optimization bond contributions = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "opt_angles")) {
      if (!strcasecmp(lc[1].c_str(),"off"))
        system.constants.opt_angles = 0;
      std::cout << "Got optimization angle contributions = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "opt_dihedrals")) {
      if (!strcasecmp(lc[1].c_str(),"off"))
        system.constants.opt_dihedrals = 0;
      std::cout << "Got optimization dihedral angle contributions = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "opt_LJ")) {
      if (!strcasecmp(lc[1].c_str(),"off"))
        system.constants.opt_LJ = 0;
      std::cout << "Got optimization LJ non-bonding contributions = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "opt_ES")) {
      if (!strcasecmp(lc[1].c_str(),"off"))
        system.constants.opt_ES = 0;
      std::cout << "Got optimization ES non-bonding contributions = " << lc[1].c_str();
      printf("\n");

    } else if (!strcasecmp(lc[0].c_str(), "flexible_frozen")) {
      if (!strcasecmp(lc[1].c_str(),"on")) {
        system.constants.flexible_frozen = 1;
        system.constants.xyz_traj_movers_option=0; // we have to do this so the trajectory (including MOF) gets written fully
        system.constants.pdb_bigtraj_option = 1;   // and this
      }
      std::cout << "Got flexible frozen molecule option = " << lc[1].c_str();
      printf("\n");

    } else {
      std::cout << "ERROR: INPUT COMMAND'" << lc[0].c_str() << "' UNRECOGNIZED.";
      printf("\n");
      exit(EXIT_FAILURE);
    }
  } // end while reading lines
  printf("Done reading input parameters.\n\n");
} // end read input function

void paramOverrideCheck(System &system) {
  // LJ sigma/eps override if needed.
  if ((int)system.constants.sig_override.size() > 0) {
    map<string, double>::iterator it;
    for ( it = system.constants.sig_override.begin(); it != system.constants.sig_override.end(); it++ ) {
      for (int i=0; i<system.molecules.size(); i++) {
        for (int j=0; j<system.molecules[i].atoms.size(); j++) {
          if (system.molecules[i].atoms[j].name == it->first)
            system.molecules[i].atoms[j].sig = it->second;
        }
      }
    } // end map loop
  } // end if sigma overrides

  if ((int)system.constants.eps_override.size() > 0) {
    map<string, double>::iterator it;
    for (it = system.constants.eps_override.begin(); it != system.constants.eps_override.end(); it++) {
      for (int i=0; i<system.molecules.size(); i++) {
        for (int j=0; j<system.molecules[i].atoms.size(); j++) {
          if (system.molecules[i].atoms[j].name == it->first)
            system.molecules[i].atoms[j].eps = it->second;
        }
      }
    } // end map loop
  } // end if epsilon override

  if ((int)system.constants.charge_override.size() > 0) {
    map<string, double>::iterator it;
    for (it = system.constants.charge_override.begin(); it != system.constants.charge_override.end(); it++) {
      for (int i=0; i<system.molecules.size(); i++) {
        for (int j=0; j<system.molecules[i].atoms.size(); j++) {
          if (system.molecules[i].atoms[j].name == it->first)
            system.molecules[i].atoms[j].C = it->second*system.constants.E2REDUCED;
        }
      }
    } // end map loop
  } // end if charge override

  // universal UFF LJ parameters override
  if (system.constants.lj_uff == 1) {
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        system.molecules[i].atoms[j].sig = system.constants.sigs[system.molecules[i].atoms[j].name.c_str()];
        system.molecules[i].atoms[j].eps = system.constants.eps[system.molecules[i].atoms[j].name.c_str()];
      }
    }

  }

  // universal van Duijnen polarizability parameters
  if (system.constants.polars_vand == 1) {
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        system.molecules[i].atoms[j].polar = system.constants.polars[system.molecules[i].atoms[j].name.c_str()];
      }
    }

  }
}

void write_dipole(System &system, int step) {

  int p,i,j;
  FILE * fp;
  double DEBYE2SKA = system.constants.DEBYE2SKA;

  double dipole[3];
  double mag;

  fp = fopen(system.constants.dipole_output.c_str(), "a");

  fprintf(fp, "Step %i : Molecular induced dipoles (in Debye) as sum of atomic dipoles from Thole-Applequist Polarization\n",step);
  fprintf(fp, "#id #name #ux #uy #uz #u_mag\n");
  for(i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) continue;
    for(p = 0; p < 3; p++) dipole[p] = 0;
    for(j=0; j<system.molecules[i].atoms.size(); j++) {
      for(p = 0; p < 3; p++)
        dipole[p] += system.molecules[i].atoms[j].dip[p];
    }
    mag = sqrt(dipole[0]*dipole[0] + dipole[1]*dipole[1] + dipole[2]*dipole[2])/DEBYE2SKA;
    fprintf(fp, "%i %s %f %f %f %f\n", i, system.molecules[i].name.c_str(), dipole[0]/DEBYE2SKA, dipole[1]/DEBYE2SKA, dipole[2]/DEBYE2SKA, mag);
  }
  fflush(fp);
  fclose(fp);
  return;
}

void write_molec_dipole(System &system, int step) {
  int p,i,j;
  FILE * fp;
  //double DEBYE2SKA = system.constants.DEBYE2SKA;
  double E2REDUCED = system.constants.E2REDUCED;
  double eA2D = system.constants.eA2D;
  double dipole[3];
  double mag;

  fp = fopen(system.constants.molec_dipole_output.c_str(), "a");
  fprintf(fp,"Step %i : Molecular instananeous dipoles (in Debye) by sum[(r-r_com)*q]\n",step);
  fprintf(fp, "#id #name #ux #uy #uz #u_mag\n");

  for (i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) continue;
    for (p=0; p<3; p++) dipole[p] = 0;
    system.molecules[i].calc_center_of_mass();
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      for (p=0; p<3; p++)
        dipole[p] += (system.molecules[i].atoms[j].C/E2REDUCED)*(system.molecules[i].atoms[j].pos[p] - system.molecules[i].com[p])*eA2D; // converted to D
    }
    mag = sqrt(dipole[0]*dipole[0] + dipole[1]*dipole[1] + dipole[2]*dipole[2]);
    fprintf(fp, "%i %s %f %f %f %f\n", i, system.molecules[i].name.c_str(), dipole[0], dipole[1], dipole[2], mag);
  }
  fflush(fp);
  fclose(fp);
  return;

}

void inputValidation(System &system) {
  // check all the input and atoms and stuff to make sure we don't
  // get errors because the user is a noob

  int e = system.constants.ensemble;
  int mcmd_flag;
  if (system.constants.mode == "sp" || system.constants.mode == "opt") mcmd_flag=0;
  else mcmd_flag=1;

  if (system.constants.mode != "mc" && system.constants.mode != "md" && system.constants.mode != "sp" && system.constants.mode != "opt") {
    std::cout << "ERROR: No valid mode specified. Use mode [mc, md, sp, opt]. e.g. `mode mc` for Monte Carlo simulation." << std::endl;
    exit(EXIT_FAILURE);
  }
  if (!mcmd_flag && system.molecules.size() != 1) {
    if (system.proto.size() != 1) {
      std::cout << "ERROR: You asked for a single-point energy (or optimization) but the input does not have 1 molecule. Make sure only 1 molecule is in your input atoms file, or use `sorbate_name h2o_tip4p`, for example. If you want energy for multiple molecules just use `mode mc` with `steps 0` and `mc_corrtime 0`.";
      printf("\n");
      exit(EXIT_FAILURE);
    }
  }
  if (mcmd_flag && (e != ENSEMBLE_NPT && e != ENSEMBLE_NVT && e != ENSEMBLE_UVT && e != ENSEMBLE_NVE)) {
    std::cout << "ERROR: No ensemble specified. Use   ensemble uvt   , for example." << std::endl;
    exit(EXIT_FAILURE);
  }
  if (system.constants.mode == "mc" && !(system.constants.finalstep >= 0)) {
    std::cout << "ERROR: Monte carlo was activated but you need to specify finalstep, e.g.  finalstep 100000" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (mcmd_flag && ((e == ENSEMBLE_UVT || e == ENSEMBLE_NPT || e == ENSEMBLE_NVT ) && system.constants.temp == 0)) {
    std::cout << "ERROR: You specified an ensemble with constant T but didn't supply T (or you set T=0)." << std::endl;
    exit(EXIT_FAILURE);
  }
  if (system.constants.mode == "md" && (e == ENSEMBLE_NPT)) {
    std::cout << "ERROR: You specified MD mode but selected an incompatible ensemble. MD supports uVT, NVT and NVE only." << std::endl;
    exit(EXIT_FAILURE);
  }
  if (mcmd_flag && (system.pbc.a == 0 && system.pbc.b == 0 && system.pbc.c == 0 && system.pbc.alpha == 0 && system.pbc.beta ==0 && system.pbc.gamma == 0)) {
    std::cout << "ERROR: You didn't supply a basis to build the box. Even simulations with no PBC need a box." << std::endl;
    exit(EXIT_FAILURE);
  }
  if (system.constants.mode != "md" && system.constants.gpu) {
    std::cout << "ERROR: GPU was enabled but simulation mode is not MD. GPU can only be enabled with MD.";
    exit(EXIT_FAILURE);
  }
  if (system.constants.bias_uptake != 0 && (system.constants.ensemble != ENSEMBLE_UVT || system.constants.mode != "mc" || system.proto.size() > 1)) {
    std::cout << "ERROR: Uptake bias option was used but single-sorbate uVT MC is not set.";
    exit(EXIT_FAILURE);
  }
  if (system.constants.mode == "md" && !system.constants.md_pbc) {
    std::cout << "ERROR: MD mode is on but MD PBC was set off. This feature is not available. (You must have a periodic box for MD). For example, use a huge box with 'manual_cutoff 10`, to get the effect of free space.";
    exit(EXIT_FAILURE);
  }
  if (system.constants.mode == "md" && system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER && system.constants.md_manual_init_vel == 1) {
    std::cout << "ERROR: You cannot use the Nose-Hoover (default) thermostat in NVT MD with a user-defined initial velocity (initial velocities must be determined automatically for this thermostat). Try deleting the line `md_init_vel XXXXX` in the input.";
    exit(EXIT_FAILURE);
  }
#ifndef GPU  // if no gpu compilation, error out if user is asking for GPU features
  if (system.constants.gpu) {
    std::cout << "ERROR: You set GPU feature on but did not compile with GPU macro enabled";
    exit(EXIT_FAILURE);
  }
#endif
  if (system.stats.radial_dist && (system.stats.radial_centroid.size() != system.stats.radial_counterpart.size())) {
    std::cout << "ERROR: The number of radial_centroid parameters is not equal to the number of radial_counterpart parameters.";
    exit(EXIT_FAILURE);
  }
  // charge sum check
  if (system.constants.charge_sum_check && mcmd_flag) {
    double qsum=0;
    for (int i=0; i<system.molecules.size(); i++)
      for (int j=0; j<system.molecules[i].atoms.size(); j++)
        qsum += system.molecules[i].atoms[j].C;

    if (fabs(qsum/system.constants.E2REDUCED) > 0.005 && // a little bit of lee-way for charge sum.
        (system.constants.mode == "md" || system.constants.mc_pbc) &&
        (system.constants.potential_form != POTENTIAL_LJ && system.constants.potential_form != POTENTIAL_COMMY)
       )
    {
      std::cout << "ERROR: The sum of charges (" << qsum/system.constants.E2REDUCED 
                << " e) on atoms is not zero. The system must be neutral for ewald summation to be correct.";
      exit(EXIT_FAILURE);
    }
  } // end q-check

  if (system.constants.mode == "md" && system.constants.ensemble != ENSEMBLE_UVT && 
      system.stats.count_movables <= 0 && !(system.constants.flexible_frozen && system.stats.count_frozens > 0)) {
    std::cout << "ERROR: MD is turned on but there are no movable molecules in the input "
              << "(and ensemble is not uVT). (Use 'M' as opposed to 'F' to distinguish movers from frozens)";
    exit(EXIT_FAILURE);
  }
  // single-atom movers-only check for MD rotation
  int flag=0;
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      if (!system.molecules[i].atoms[j].frozen && system.molecules[i].atoms.size() > 1) flag=1;
    }
  }
  if (system.constants.mode == "md" && system.constants.md_rotations && !flag && e != ENSEMBLE_UVT) {
    std::cout << "ERROR: MD rotations were turned on but there are no movable molecules with >1 atom in input. "
              << "Turn md_rotations off.";
    exit(EXIT_FAILURE);
  }
  if (system.constants.crystalbuild && (
        (system.constants.crystalbuild_x == 1 && system.constants.crystalbuild_y ==1 && system.constants.crystalbuild_z == 1) || (
          fabs(system.constants.crystalbuild_x) < 1 || fabs(system.constants.crystalbuild_y) < 1 || fabs(system.constants.crystalbuild_z) < 1)
        )
     ) {
    std::cout << "ERROR: You turned the crystal-builder on but did not specify a (correct) dimension to duplicate. e.g., `crystalbuild_y 2` is acceptable but `crystalbuild_y 0` is not. Leave the option off if you don't want to use it. (i.e. x y z are set to 1 by default).";
    exit(EXIT_FAILURE);
  }
  if (mcmd_flag && e == ENSEMBLE_UVT && system.stats.count_movables <= 0 && system.constants.sorbate_name.size() ==0) {
    std::cout << "ERROR: You specified uVT with a system containing no movable molecules and did not specify a desired sorbate. Try `sorbate_name h2_bssp`, for example.";
    exit(EXIT_FAILURE);
  }
  // check 0 value for all c6,c8 params for Tang-Toennies.
  flag = 0;
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      if (system.molecules[i].atoms[j].c6 != 0 || system.molecules[i].atoms[j].c8 != 0) flag=1;
    }
  }
  if ( (system.constants.potential_form == POTENTIAL_TT || system.constants.potential_form == POTENTIAL_TTES || system.constants.potential_form == POTENTIAL_TTESPOLAR) && !flag) {
    std::cout << "ERROR: Tang-Toennies potential was requested but the C6/C8 terms for all atoms are zero. In an input .pdb, column 16 = C6, column 17 = C8, and column 18 = C10 (optional). All expressed in atomic units.";
    exit(EXIT_FAILURE);
  }
  // check for a box
  int nobox = 1;
  for (int p=0; p<3; p++)
    for (int q=0; q<3; q++)
      if (system.pbc.basis[p][q] != 0.0) nobox = 0;
  if (nobox && mcmd_flag) {
    std::cout << "ERROR: No box information was supplied. Use `carbasis [a] [b] [c] [alpha] [beta] [gamma]`, for example.";
    exit(EXIT_FAILURE);
  }
  if (system.constants.histogram_option==1 && (int)system.proto.size() > 1) {
    std::cout << "ERROR: Histogram is currently only available for single-sorbate systems. Use `histogram off` to fix this error.";
    exit(EXIT_FAILURE);
  }
  if (system.constants.flexible_frozen && system.constants.mode != "md") {
    std::cout << "ERROR: flexible frozen option is only available for MD simulations.";
    exit(EXIT_FAILURE);
  }
  if (system.constants.mode=="md" && system.stats.count_movables == 0 && system.constants.md_mode == MD_MOLECULAR && system.constants.ensemble != ENSEMBLE_UVT) {
    std::cout << "ERROR: `md_mode` is set to `molecular` but there are no movable molecules in the input atoms file. Did you mean to use `md_mode flexible` (e.g. to simulate a flexible MOF by itself), or `ensemble uvt` (e.g. to allow addition of movable molecules)?";
    exit(EXIT_FAILURE);
  }
#ifndef OMP
  if (system.constants.openmp_threads > 0) {
    std::cout << "ERROR: You used the `omp` command but did not compile with OpenMP resources. Compile with, e.g. `bash compile.sh omp linux`.";
    exit(EXIT_FAILURE);
  }
#endif
  if (system.constants.mode=="md" && system.constants.ensemble != ENSEMBLE_NVT && system.constants.calc_pressure_option) {
    system.constants.calc_pressure_option=0;
    std::cout << "Turned off calculate-pressure option (only valid for NVT MD).";
    printf("\n");
  }
  if (system.constants.integrator == INTEGRATOR_RK4) {
    std::cout << "ERROR: RK4 integration is disabled (under development). Use the default velocity verlet by `integrator vv`.";
    printf("\n");
    exit(EXIT_FAILURE);
  }
  if (system.constants.md_rotations && system.constants.md_mode==MD_FLEXIBLE) {
    std::cout << "WARNING: Can't use `md_rotations on` with `md_mode flexible`. Disabling MD rotations now.";
    printf("\n");
    system.constants.md_rotations=0;
  }
}
// end input validation function



////////////////////////////////////////////////////////////////////////////////
// FILE 12/34: kernels.cpp
// RELATIVE PATH: mcmd-cuda/kernels.cpp
////////////////////////////////////////////////////////////////////////////////

#include <chrono>

typedef struct atom_t {
  double pos[3] = {0,0,0};
  double eps=0; // lj
  double sig=0; // lj
  double charge=0;
  double f[3] = {0,0,0}; // force
  int molid=0;
  int frozen=0;
  double u[3] = {0,0,0}; // dipole
  double polar=0; // polarizability
} d_atom;

// function declaration
void force_kernel(
    #ifdef SYCL
    sycl::queue &q,
    #endif
    const int total_atoms,
    const int block_size,
    const int pform,
    const double cutoff,
    const double ea,
    const int kmax,
    const int kspace,
    const double pd,
    const double *h_basis,
    const double *h_rbasis,
    d_atom *h_atom_list);

void GPU_force(System &system) {

  const int N = (int)system.constants.total_atoms;
  const int block_size = system.constants.device_block_size;
  const int atoms_array_size=sizeof(d_atom)*N;
  int index=0;

  // if polarization force needed, get dipoles on CPU first
  if (system.constants.potential_form == POTENTIAL_LJESPOLAR) {
    if (system.constants.ensemble == ENSEMBLE_UVT) {
      thole_resize_matrices(system); // only if N can change
    }
    thole_amatrix(system); // populate A matrix
    thole_field(system); // calculate electric field
    int num_iterations = thole_iterative(system); // calculate dipoles
    system.stats.polar_iterations.value = (double)num_iterations;
    system.stats.polar_iterations.calcNewStats();
    system.constants.dipole_rrms = get_dipole_rrms(system);
  }

  d_atom H[N]; // host atoms
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      H[index].molid = i;
      H[index].sig = system.molecules[i].atoms[j].sig;
      H[index].eps = system.molecules[i].atoms[j].eps;
      H[index].charge = system.molecules[i].atoms[j].C;
      if (system.constants.potential_form == POTENTIAL_LJESPOLAR)
        H[index].polar = system.molecules[i].atoms[j].polar;
      for (int n=0; n<3; n++) {
        H[index].pos[n] = system.molecules[i].atoms[j].pos[n];
        H[index].f[n] = 0; // initialize to zero
        if (system.constants.potential_form == POTENTIAL_LJESPOLAR) {
          H[index].u[n] = system.molecules[i].atoms[j].dip[n];
        }
      }
      H[index].frozen = system.molecules[i].atoms[j].frozen;
      index++;
    }
  }

  int bs = sizeof(double)*9;
  double *basis = (double*)malloc(bs);
  double *reciprocal_basis = (double*)malloc(bs);

  for (int p=0; p<3; p++) {
    for (int q=0; q<3; q++) {
      basis[3*q+p] = system.pbc.basis[p][q];
      reciprocal_basis[3*q+p] = system.pbc.reciprocal_basis[p][q];
    }
  }

  // assign potential form for force calculator
  int pform,theval=system.constants.potential_form;
  if (theval == POTENTIAL_LJ || theval == POTENTIAL_LJES || theval == POTENTIAL_LJESPOLAR)
    pform=0;
  if (theval == POTENTIAL_LJES || theval == POTENTIAL_LJESPOLAR)
    pform=1;
  if (theval == POTENTIAL_LJESPOLAR)
    pform=2;

  auto start = std::chrono::steady_clock::now();

  // compute forces on a device
  force_kernel (
                #ifdef SYCL
                system.constants.q, 
                #endif
                N, 
                block_size, 
                pform, 
                system.pbc.cutoff,
                system.constants.ewald_alpha, 
                system.constants.ewald_kmax, 
                system.constants.kspace_option,
                system.constants.polar_damp,
                basis, 
                reciprocal_basis,
                H); 

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Device offload time: %f (s)\n", time * 1e-9f);

  index=0;
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      for (int n=0; n<3; n++) {
        system.molecules[i].atoms[j].force[n] = H[index].f[n];
      }
      index++;
    }
  }

  free(basis);
  free(reciprocal_basis);
}




////////////////////////////////////////////////////////////////////////////////
// FILE 13/34: lj.cpp
// RELATIVE PATH: mcmd-cuda/lj.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>
#ifdef OMP
#include <omp.h>
#endif

#define HBAR2 1.11211999e-68
#define HBAR4 1.23681087e-136
#define KB2 1.90619525e-46
#define KB 1.3806503e-23

// get the Feynman-Hibbs correction for a pair of atoms
double lj_fh_corr(System &system, int i,int k, double r, double term12, double term6, double sig, double eps) {
  double reduced_mass;
  double dE, d2E, d3E, d4E; //energy derivatives
  double corr;
  double ir = 1.0/r;
  double ir2 = ir*ir;
  double ir3 = ir2*ir;
  double ir4 = ir3*ir;
  const int order = system.constants.fh_order;

  if (order != 2 && order != 4) return NAN;

  reduced_mass = system.molecules[i].mass*system.molecules[k].mass / (system.molecules[i].mass + system.molecules[k].mass);
  dE = -24.0*eps*(2.0*term12 - term6)*ir;
  d2E = 24.0*eps*(26.0*term12 - 7.0*term6)*ir2;

  // 2nd order corr
  corr = 1.0e20 *
    (HBAR2/(24.0*KB*system.constants.temp * reduced_mass)) *
    (d2E + 2.0*dE/r);

  if (order == 4) {
    d3E = -1344.0*eps*(6.0*term12 - term6) * ir3;
    d4E = 12096.0*eps*(10.0*term12 - term6) * ir4;

    // 4th order corr
    corr += 1.0e40 *
      (HBAR4/(1152.0*KB2*system.constants.temp*system.constants.temp*reduced_mass*reduced_mass)) *
      ( 15.0*dE*ir3 + 4.0*d3E*ir + d4E);
  }

  return corr;
}

double self_lj_lrc(System &system) {
  double potential=0;
  const double cutoff = system.pbc.cutoff;
  const double volume = system.pbc.volume;
  double sig, eps, sig3,sigcut,sigcut3,sigcut9;
  double this_self_lrc;

  if (system.stats.MCstep == 0 || system.constants.ensemble == ENSEMBLE_UVT || system.constants.ensemble == ENSEMBLE_NPT) { // only changes if N or V changes
    for (int i = 0; i < system.molecules.size(); i++) {
      for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
        if (!system.molecules[i].frozen) {
          sig = system.molecules[i].atoms[j].sig;
          eps = system.molecules[i].atoms[j].eps;

          if (!(sig == 0 || eps == 0)) {
            sig3 = fabs(sig);
            sig3 *= sig3*sig3;
            sigcut = fabs(sig)/cutoff;
            sigcut3 = sigcut*sigcut*sigcut;
            sigcut9 = sigcut3 * sigcut3 * sigcut3;


            this_self_lrc = (16.0/3.0)*M_PI*eps*sig3*((1.0/3.0)*sigcut9 - sigcut3)/volume;
            potential += this_self_lrc;
          } // if nonzero sig/eps
        }
      } // end for j atom
    } // end for i molecule
  } // end if self LRC changes
  else {
    potential = system.stats.lj_self_lrc.value;
  }
  return potential;
}



double lj(System &system) {
  double total_pot=0, total_lj=0, total_rd_lrc=0, total_rd_self_lrc = 0;
  const double cutoff = system.pbc.cutoff;
  const double volume = system.pbc.volume;
  int i,j,k,l; //index;
  double this_lj;
  double r,sr6;
  const double auto_reject_r = system.constants.auto_reject_r;
  const int auto_reject_option = system.constants.auto_reject_option;

  for (i = 0; i < system.molecules.size(); i++) {
    for (j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (k = i+1; k < system.molecules.size(); k++) {
        for (l =0; l < system.molecules[k].atoms.size(); l++) {

          // calculate distance between atoms
          double* distances = getDistanceXYZ(system, i, j, k, l);
          r = distances[3];

          if (auto_reject_option && r <= auto_reject_r) { // auto-reject feature for bad contacts
            system.constants.auto_reject = 1;
            system.constants.rejects++;
            return 1e40; // a really big energy
          }

          // do mixing rules
          double eps = system.molecules[i].atoms[j].eps,sig=system.molecules[i].atoms[j].sig;
          eps = lj_lb_eps(eps, system.molecules[k].atoms[l].eps);
          sig = lj_lb_sig(sig, system.molecules[k].atoms[l].sig);

          if (sig == 0 || eps == 0) continue; // skip 0 energy interactions

          sr6 = sig/r; //printf("r=%f\n",r);
          sr6 *= sr6;
          sr6 *= sr6*sr6; //;

          // ============================ LJ potential =============================

          // 1) Normal LJ: only apply if long range corrections are off, or if on and r<cutoff
          if ((!system.constants.rd_lrc || r <= cutoff)) {
            this_lj = 4.0*eps*(sr6*sr6 - sr6);
            total_lj += this_lj;    //;
            total_pot += this_lj;

            if (system.constants.feynman_hibbs)
              total_pot += lj_fh_corr(system, i,k, r, sr6*sr6, sr6, sig, eps);
          }

        }  // loop l
      } // loop k
    } //loop j
  } // loop i


  // 2) Long range corr.: apply RD long range correction if needed
  // http://www.seas.upenn.edu/~amyers/MolPhys.pdf
  if (system.constants.rd_lrc) {
    if (system.stats.MCstep == 0 || system.constants.ensemble == ENSEMBLE_NPT || system.constants.ensemble == ENSEMBLE_UVT) { // lrc only changes if volume or N changes.
      for (i=0; i < system.molecules.size(); i++) {
        for (j=0; j< system.molecules[i].atoms.size(); j++) {
          for (k=0; k <system.molecules.size(); k++) {
            for (l=0; l <system.molecules[k].atoms.size(); l++) {

              if ((system.molecules[i].frozen && system.molecules[k].frozen)) continue; // skip frozens
              if (i<k || (i==k && j<l)) {

                // do mixing rules
                double eps = system.molecules[i].atoms[j].eps,sig=system.molecules[i].atoms[j].sig;
                eps = lj_lb_eps(eps, system.molecules[k].atoms[l].eps);
                sig = lj_lb_sig(sig, system.molecules[k].atoms[l].sig);
                if (sig == 0 || eps == 0) continue; // skip 0 energy interactions

                double sig3 = fabs(sig);
                sig3 *= sig3*sig3;
                double sigcut = fabs(sig)/cutoff;
                double sigcut3 = sigcut * sigcut * sigcut;
                double sigcut9 = sigcut3 * sigcut3 * sigcut3;

                double this_rd_lrc = (16.0/3.0)*M_PI*eps*sig3*((1.0/3.0)*sigcut9 - sigcut3)/volume;
                total_rd_lrc += this_rd_lrc;
                total_pot += this_rd_lrc;
              } // pair condition
            }
          }
        }
      } // end 4 atom loops.
    } // end if recalculate lrc
    else {
      total_rd_lrc = system.stats.lj_lrc.value;
      total_pot += total_rd_lrc;
    }
  } // end if RD LRC is on
  // DONE WITH PAIR INTERACTIONS

  // 3) LJ LRC self energy
  // only do for individual non-frozen atoms
  if (system.constants.rd_lrc) {
    total_rd_self_lrc = self_lj_lrc(system);
    total_pot += total_rd_self_lrc;
  } // end LRC self contribution.

  system.stats.lj_lrc.value = total_rd_lrc;
  system.stats.lj_self_lrc.value = total_rd_self_lrc;
  system.stats.lj.value = total_lj;

  return total_pot;

}


void lj_force(System &system) {   // units of K/A

  const double cutoff = system.pbc.cutoff;
  double d[3], eps, sig, r,rsq,r6,s2,s6, f[3]; //, sr, sr2, sr6;
#ifdef OMP
  double start = omp_get_wtime();
#endif
  for (int i = 0; i < system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (int k = i+1; k < system.molecules.size(); k++) {
        for (int l =0; l < system.molecules[k].atoms.size(); l++) {

          // do mixing rules
          eps = system.molecules[i].atoms[j].eps;
          sig = system.molecules[i].atoms[j].sig;
          eps = lj_lb_eps(eps, system.molecules[k].atoms[l].eps);
          sig = lj_lb_sig(sig, system.molecules[k].atoms[l].sig);

          if (!(sig == 0 || eps == 0)) {
            // calculate distance between atoms
            double* distances = getDistanceXYZ(system, i, j, k, l);
            r = distances[3];
            rsq=r*r;
            for (int n=0; n<3; n++) d[n] = distances[n];

            r6 = rsq*rsq*rsq;
            s2 = sig*sig;
            s6 = s2*s2*s2;

            if ((!system.constants.rd_lrc || r <= cutoff)) {
              for (int n=0; n<3; n++) {
                f[n] = 24.0*d[n]*eps*(2*(s6*s6)/(r6*r6*rsq) - s6/(r6*rsq));
                system.molecules[i].atoms[j].force[n] += f[n];
                system.molecules[k].atoms[l].force[n] -= f[n];

                if (system.constants.calc_pressure_option)
                  system.constants.fdotr_sum += f[n]*d[n];
              }
            }

          } // if nonzero sig/eps
          //index++;
        }  // loop l
      } // loop k
    } //loop j
  } // loop i
#ifdef OMP
  double end=omp_get_wtime();
  //printf("ljopenmp loop time = %f\n",end-start);
#endif
  // DONE WITH PAIR INTERACTIONS
}

#ifdef OMP
void lj_force_omp(System &system) {   // units of K/A

  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

  double start = omp_get_wtime();
#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    const double cutoff = system.pbc.cutoff;
    const int rd_lrc = system.constants.rd_lrc;
    double d[3], eps, sig, r,rsq,r6,s2,s6, localf[3]; //, sr, sr2, sr6;
    int i,j,k,l;
    double xtmp[3];
    double rimg;
    double di[3],img[3],dimg[3];
    int p,q;
    double r2,ri,ri2;
    double b[3][3], rb[3][3];
    for (p=0; p<3; p++) {
      for (q=0; q<3; q++) {
        b[p][q] = system.pbc.basis[p][q];
        rb[p][q] = system.pbc.reciprocal_basis[p][q];
      }
    }

    int counter=-1;
    for (i = 0; i < system.molecules.size(); i++) {
      for (j = 0; j < system.molecules[i].atoms.size(); j++) {
        for (int n=0; n<3; n++) localf[n] = 0;
        for (int n=0; n<3; n++) xtmp[n] = system.molecules[i].atoms[j].pos[n];
        counter++;
        if ((counter + thread_id) % nthreads_local != 0) continue;
        for (k = 0; k < system.molecules.size(); k++) {
          if (i==k) continue; // skip same-molecule
          for (l = 0; l < system.molecules[k].atoms.size(); l++) {

            // do mixing rules
            eps = system.molecules[i].atoms[j].eps;
            sig = system.molecules[i].atoms[j].sig;
            eps = sqrt(eps*system.molecules[k].atoms[l].eps);
            sig = 0.5*(sig + system.molecules[k].atoms[l].sig);

            if ((sig == 0 || eps == 0)) continue;
            // calculate distance between atoms
            for (int n=0; n<3; n++) d[n] = xtmp[n] - system.molecules[k].atoms[l].pos[n];
            // images from reciprocal basis.
            for (p=0; p<3; p++) {
              img[p] = 0;
              for (q=0; q<3; q++) {
                img[p] += system.pbc.reciprocal_basis[q][p]*d[q];
              }
              img[p] = rint(img[p]);
            }
            // get d_image
            for (p=0; p<3; p++) {
              di[p]=0;
              for (q=0; q<3; q++) {
                di[p] += system.pbc.basis[q][p]*img[q];
              }
            }
            // correct displacement
            for (p=0; p<3; p++)
              di[p] = d[p] - di[p];
            // pythagorean terms
            r2=0;
            ri2=0;
            for (p=0; p<3; p++) {
              r2 += d[p]*d[p];
              ri2 += di[p]*di[p];
            }
            r = sqrt(r2);
            ri = sqrt(ri2);
            if (ri != ri) {
              rimg = r;
              for (p=0; p<3; p++)
                dimg[p] = d[p];
            } else {
              rimg = ri;
              for (p=0; p<3; p++)
                dimg[p] = di[p];
            }
            r = rimg;
            rsq=r*r;
            for (int n=0; n<3; n++) d[n] = dimg[n];

            r6 = rsq*rsq*rsq;
            s2 = sig*sig;
            s6 = s2*s2*s2;

            if ((!rd_lrc || r <= cutoff)) {
              for (int n=0; n<3; n++) {
                //printf("thread %i adding force on counter = %i\n", thread_id,counter);
                localf[n] += 24.0*d[n]*eps*(2*(s6*s6)/(r6*r6*rsq) - s6/(r6*rsq));
              }
            }

          } // end atom l
        } // end mol k
        for (int n=0; n<3; n++)
          system.molecules[i].atoms[j].force[n] += localf[n];
      } // end atom j
    } // end atom pairs mol i
  } // end omp block
  double end  = omp_get_wtime();
  //printf("ljopenmp loop time = %f\n",end-start);

}
#endif



void lj_force_nopbc(System &system) {

  double d[3], sr, eps, sig, sr2, sr6, r,rsq,r6,s2,s6, f[3];

  for (int i = 0; i < system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      for (int k = i+1; k < system.molecules.size(); k++) {
        for (int l =0; l < system.molecules[k].atoms.size(); l++) {


          // do mixing rules
          eps = system.molecules[i].atoms[j].eps;
          sig = system.molecules[i].atoms[j].sig;
          eps = lj_lb_eps(eps, system.molecules[k].atoms[l].eps);
          sig = lj_lb_sig(sig, system.molecules[k].atoms[l].sig);

          if (!(sig == 0 || eps == 0)) {
            // calculate distance between atoms
            double* distances = getDistanceXYZ(system, i, j, k, l);
            r = distances[3];

            if (r <= 10.0) { // 10 A cutoff
              rsq=r*r;
              for (int n=0; n<3; n++) d[n] = distances[n];

              r6 = rsq*rsq*rsq;
              s2 = sig*sig;
              s6 = s2*s2*s2;

              if (i != k) { // don't do self-interaction for potential.
                sr = sig/r;
                sr2 = sr*sr;
                sr6 = sr2*sr2*sr2;
              }

              for (int n=0; n<3; n++) {
                f[n] = 24.0*d[n]*eps*(2*(s6*s6)/(r6*r6*rsq) - s6/(r6*rsq));
                system.molecules[i].atoms[j].force[n] += f[n];
                system.molecules[k].atoms[l].force[n] -= f[n];
              }

              system.molecules[i].atoms[j].V += 4.0*eps*(sr6*sr6 - sr6);
            } // end r cutoff
          } // if nonzero sig/eps
        }  // loop l
      } // loop k
    } //loop j
  } // loop i
  // DONE WITH PAIR INTERACTIONS
}




void singleAtomForceLJ(System &system, int mol, int atom) {   // units of K/A

  // initialize
  for (int n=0; n<3; n++)
    system.molecules[mol].atoms[atom].force[n] = 0.0;

  const double cutoff = system.pbc.cutoff;
  double d[3], eps, sig, r,rsq,r6,s2,s6, f[3]; //, sr, sr2, sr6;
  for (int i = 0; i < system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {

      if (i==mol && j==atom) continue; // don't do self
      // do mixing rules
      eps = system.molecules[mol].atoms[atom].eps;
      sig = system.molecules[mol].atoms[atom].sig;
      eps = lj_lb_eps(eps, system.molecules[i].atoms[j].eps);
      sig = lj_lb_sig(sig, system.molecules[i].atoms[j].sig);

      if (!(sig == 0 || eps == 0)) {
        // calculate distance between atoms
        double* distances = getDistanceXYZ(system, mol, atom, i, j);
        r = distances[3];
        rsq=r*r;
        for (int n=0; n<3; n++) d[n] = distances[n];

        r6 = rsq*rsq*rsq;
        s2 = sig*sig;
        s6 = s2*s2*s2;

        if ((!system.constants.rd_lrc || r <= cutoff)) {
          for (int n=0; n<3; n++) {
            f[n] = 24.0*d[n]*eps*(2*(s6*s6)/(r6*r6*rsq) - s6/(r6*rsq));
            system.molecules[mol].atoms[atom].force[n] += f[n];
            //system.molecules[k].atoms[l].force[n] -= f[n];
          }
        }

      } // if nonzero sig/eps
      //index++;
    } //loop j
  } // loop i
  // DONE WITH PAIR INTERACTIONS
}



////////////////////////////////////////////////////////////////////////////////
// FILE 14/34: main.cpp
// RELATIVE PATH: mcmd-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

/*
   Douglas M. Franz
   University of South Florida
   Space group research
   2017
*/

// needed c/c++ libraries
#include <cmath>
#include <iostream>
#include <ctime>
#include <string>
#include <strings.h>
#include <sstream>
#include <algorithm>
#include <iterator>
#include <fstream>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <vector>
#include <stdlib.h>
#include <time.h>
#include <chrono>
#include <sys/stat.h>

// ORDER MATTERS HERE !
#ifdef MPI
#include <mpi.h>
#endif

#ifdef OMP
#include <omp.h>
#endif

#include "usefulmath.cpp"
#include "classes.cpp"
#include "system.cpp"
#include "fugacity.cpp"
#include "distance.cpp"
#include "system_functions.cpp"
#include "bonding.cpp"
#include "mc.cpp" // this will include potential.cpp, which includes lj, coulombic, polar

#ifdef GPU
#include "kernels.cpp"
#endif

#include "md_functions.cpp"
#include "md.cpp"
#include "sp.cpp"
#include "io.cpp"
#include "optimize.cpp"
#include "radial_dist.cpp"
#include "observables.cpp"
#include "averages.cpp"
#include "histogram.cpp"
#include "main_out.cpp"

using namespace std;

int main(int argc, char **argv) {

  //output current date/time
  time_t rawtime;
  struct tm * timeinfo;
  char buffer[80];
  time (&rawtime);
  timeinfo = localtime(&rawtime);
  strftime(buffer,sizeof(buffer),"%m-%d-%Y at %H:%M:%S",timeinfo);
  std::string str(buffer);
  std::cout << "MCMD started on " << str << std::endl;

  // print system info.
  string hostcom="hostname";
  int zzz=std::system(hostcom.c_str());
  string linuxcheck="/proc/cpuinfo";

  //linux
  if (std::ifstream(linuxcheck.c_str())) {
    string cpucom="cat /proc/cpuinfo  | tail -25 | grep -i 'model name'";
    zzz=std::system(cpucom.c_str());
    zzz=std::system("echo $(mem=$(grep MemTotal /proc/meminfo | awk '{print $2}'); echo $mem | awk {'print $1/1024/1024'})' GB memory available on this node (Linux).'");
    // mac
  } else {
    string cpumac="sysctl -n machdep.cpu.brand_string";
    zzz=std::system(cpumac.c_str());
    zzz=std::system("echo $(mem=$(sysctl hw.memsize | awk {'print $2'}); echo $mem | awk {'print $1/1024/1024/1024.0'})' GB memory available on this node (Mac).'");
  }
  // start timing for checkpoints
  auto begin = std::chrono::steady_clock::now();

  srand48(123); // initiate drand48 48-bit integer random seed.

  // disable output buffering (print everything immediately to output)
  setbuf(stdout, NULL); // makes sure runlog output is fluid on SLURM etc.

  // SET UP THE SYSTEM
  System system;
  system.checkpoint("setting up system with main functions...");
  readInput(system, argv[1]); // executable takes the input file as only argument.
  system.constants.inputfile = argv[1];
  if (system.constants.restart_mode) {
    // restarting an old job. Make a new saved_data folder e.g. "saved_data4" then overwrite the input file.
    int save_folder_number=1;
    struct stat sb;
    string folder_name = "saved_data"+to_string(save_folder_number);
    while (stat(folder_name.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode)) {
      save_folder_number++;
      folder_name = "saved_data"+to_string(save_folder_number);
    }
    string command = "mkdir "+folder_name+"; cp * "+folder_name+"; cp restart.pdb "+system.constants.atom_file.c_str();
    int whatever=std::system(command.c_str());
    printf("RESTARTING previous job from input atoms contained in %s/restart.pdb\n",folder_name.c_str());
  }
  if (system.constants.mode == "md") system.constants.auto_reject_option = 0; // FORCE auto-reject off for MD b/c it will give wrong potential energies
  if (system.constants.atom_file != "<none>") {
    readInAtoms(system, system.constants.atom_file);
    consolidatePDBIDs(system);
    // collect movable molecule IDs
    for (int i=0; i<system.molecules.size(); i++)
      if (!system.molecules[i].frozen)
        system.stats.movids.push_back(i);
  }
  paramOverrideCheck(system);
  if (system.constants.autocenter)
    centerCoordinates(system);
  setupBox(system);
  if (system.constants.manual_cutoff) system.pbc.cutoff = system.constants.manual_cutoff_val; // override the cutoff if user-defined.
  if (system.stats.radial_dist) {
    string command = "rm " + system.stats.radial_file + "*";
    int whatever=std::system(command.c_str()); //remove( system.stats.radial_file.c_str() );
    setupRadialDist(system);
  }
  if (system.constants.scale_charges)
    scaleCharges(system);

  moleculePrintout(system); // this will confirm the sorbate to the user in the output. Also checks for system.constants.model_name and overrides the prototype sorbate accordingly.
  if (system.constants.write_lammps) {
    findBonds(system);
    setBondingParameters(system);
    printBondParameters(system);
    writeLAMMPSfiles(system);
  }

  if (system.constants.crystalbuild) {
    setupCrystalBuild(system);
    // write an XYZ of the built system by default
    string delit = "rm crystalbuild.xyz";
    int whatever = std::system(delit.c_str());
    writeXYZ(system, "crystalbuild.xyz", 0, 0, 0, 0);
  }

  if (system.constants.histogram_option) {
    if (system.pbc.volume > 100.*100.*100.) {
      std::cout << "ERROR: Histogram cannot be enabled for a box with volume > 10^6 cubic angstroms. Current volume is " << to_string(system.pbc.volume) << " A^3. Use `histogram off`, or use a different box size, e.g. `carbasis 99 99 99 90 90 90`." << std::endl;
      exit(EXIT_FAILURE);
    }

    system.grids.histogram = (histogram_t *) calloc(1,sizeof(histogram_t));
    system.grids.avg_histogram = (histogram_t *) calloc(1,sizeof(histogram_t));
    setup_histogram(system);
    allocate_histogram_grid(system);
  }
  setupFugacity(system);
  if (system.constants.bias_uptake != 0 && system.constants.ensemble == ENSEMBLE_UVT)
    setupNBias(system);
  if (system.constants.fragmaker) {
    string del = "rm fragment-*.xyz";
    int whatev = std::system(del.c_str());
    fragmentMaker(system);
  }

  system.pbc.printBasis();
  if (system.stats.count_frozens > 0) printf("%s\n",getFormulaUnit(system).c_str());
  initialize(system); // these are just system name sets, nothing more
  printf("SORBATE COUNT: %i\n", (int)system.proto.size());
  printf("VERSION NUMBER: %i\n", 1152); // i.e. github commit
  inputValidation(system);
  printf("...input options validated.\n");
  system.checkpoint("...input options validated. Done with system setup functions.");

  // compute inital COM for all molecules, and moment of inertia
  // (io.cpp handles molecular masses //
  for (int i=0; i<system.molecules.size(); i++) {
    system.molecules[i].calc_center_of_mass();
    if (system.molecules[i].atoms.size() > 1) system.molecules[i].calc_inertia();
    for (int n=0; n<3; n++) system.molecules[i].original_com[n] = system.molecules[i].com[n]; // save original molecule COMs for diffusion calculation in MD.
  }


  // *** clobber files
  remove( system.constants.output_traj.c_str() );
  remove( system.constants.thermo_output.c_str() );
  remove( system.constants.restart_pdb.c_str() );
  remove ( system.constants.output_traj_pdb.c_str() );
  remove( system.constants.output_histogram.c_str() );
  remove( system.constants.dipole_output.c_str() );
  remove( system.constants.frozen_pdb.c_str() );
  remove( system.constants.molec_dipole_output.c_str() );
  remove( system.constants.restart_mov_pdb.c_str() );
  remove( system.constants.output_traj_movers_pdb.c_str() );
  // *** done clobbering files.

  // INITIAL WRITEOUTS
  // Prep thermo output file
  FILE *f = fopen(system.constants.thermo_output.c_str(), "w");
  fprintf(f, "#step #TotalE(K) #LinKE(K)  #RotKE(K)  #PE(K) #RD(K) #ES(K) #POL(K) #density(g/L) #temp(K) #pres(atm) #N\n");
  fclose(f);
  // Prep pdb trajectory if needed
  if (system.constants.pdb_traj_option) {
    if (system.constants.pdb_bigtraj_option) {
      FILE *f = fopen(system.constants.output_traj_pdb.c_str(), "w");
      fclose(f);
    } else {
      // also the movables traj (going to phase-out the old trajectory
      // which writes frozen atoms every time
      FILE *g = fopen(system.constants.restart_mov_pdb.c_str(), "w");
      fclose(g);
    }
  }
  // Prep histogram if needed
  if (system.constants.histogram_option)
    system.file_pointers.fp_histogram = fopen(system.constants.output_histogram.c_str(), "w");
  // frozen .pdb (just the MOF, usually)
  if (system.stats.count_frozens > 0) {
    writePDBfrozens(system, system.constants.frozen_pdb.c_str());
  }
  // END INTIAL WRITEOUTS

  system.checkpoint("Initial protocols complete. Starting MC or MD.");

  // RESIZE A MATRIX IF POLAR IS ACTIVE (and initialize the dipole file)
  if (system.constants.potential_form == POTENTIAL_LJESPOLAR || system.constants.potential_form == POTENTIAL_LJPOLAR || system.constants.potential_form == POTENTIAL_COMMYESPOLAR) {
    FILE * fp = fopen(system.constants.dipole_output.c_str(), "w");
    fclose(fp);

    FILE * fp2 = fopen(system.constants.molec_dipole_output.c_str(), "w");
    fclose(fp2);

    double memreqA;
    system.last.total_atoms = system.constants.total_atoms;
    int N = 3 * system.constants.total_atoms;
    system.last.thole_total_atoms = system.constants.total_atoms;
    makeAtomMap(system); // writes the atom indices
    // 1/2 matrix
    if (!system.constants.full_A_matrix_option) {
      system.constants.A_matrix = (double **) calloc(N, sizeof(double*));
      int inc=0, blocksize=3;
      for (int i=0; i<N; i++) {
        system.constants.A_matrix[i] = (double *) malloc(blocksize*sizeof(double));
        inc++;
        if (inc%3==0) blocksize+=3;
      }
      memreqA = (double)sizeof(double)*((N*N - N)/2.0)/(double)1e6;
      // full matrix
    } else {
      system.constants.A_matrix_full = (double **) calloc(N, sizeof(double*));
      for (int i=0; i<N; i++) {
        system.constants.A_matrix_full[i] = (double *) malloc(N * sizeof(double));
      }
      memreqA = (double)sizeof(double)* ( N*N )/(double)1e6;
    }
    printf("The polarization Thole A-Matrix will require %.2f MB = %.4f GB.\n", memreqA, memreqA/1000.);

  }

  // SET UP Ewald k-space if needed
  if (system.constants.mode == "md" && (system.constants.potential_form == POTENTIAL_LJESPOLAR || system.constants.potential_form == POTENTIAL_LJES || system.constants.potential_form == POTENTIAL_COMMYES || system.constants.potential_form == POTENTIAL_COMMYESPOLAR)) {
    // based on k-max, find the number of k-vectors to use in Ewald force.
    int count_ks = 0;
    double kmax = system.constants.ewald_kmax;
    int l[3];
    // define k-space
    for (l[0] = 0; l[0] <= kmax; l[0]++) {
      for (l[1] = (!l[0] ? 0 : -kmax); l[1] <= kmax; l[1]++) {
        for (l[2] = ((!l[0] && !l[1]) ? 1 : -kmax); l[2] <= kmax; l[2]++) {
          // skip if norm is out of sphere
          if (l[0]*l[0] + l[1]*l[1] + l[2]*l[2] > kmax*kmax) continue;
          count_ks++;
        } // end for l[2], n
      } // end for l[1], m
    } // end for l[0], l

    system.constants.ewald_num_k = count_ks;
  } // end MD Ewald k-space setup.

  updateMolecularDOFs(system); // input molecules are defaulted to DOF=3 but may need update
  calcDOF(system); // used only for NVT Nose-Hoover thermostat (other functions calculate it on-the-fly)

#ifdef OMP
  if (system.constants.openmp_threads > 0)
    printf("Running MCMD with OpenMP using %i threads.\n", system.constants.openmp_threads);
#endif


  // BEGIN MC OR MD ===========================================================
  // =========================== MONTE CARLO ===================================
  if (system.constants.mode == "mc") {
    printf("\n| ================================== |\n");
    printf("|  BEGINNING MONTE CARLO SIMULATION  |\n");
    printf("| ================================== |\n\n");

    //outputCorrtime(system, 0); // do initial output before starting mc
    system.constants.frame = 1;
    int stepsize = system.constants.stepsize;
    long int finalstep = system.constants.finalstep;
    int corrtime = system.constants.mc_corrtime; // print output every corrtime steps

    // begin timing for steps "begin_steps"
    system.constants.begin_steps = std::chrono::steady_clock::now();

    // MAIN MC STEP LOOP
    int corrtime_iter=1;
    for (int t=0; t <= (finalstep-system.constants.step_offset); t+=stepsize) { // 0 is initial step
      system.checkpoint("New MC step starting."); //printf("Step %i\n",t);
      system.stats.MCstep = t;
      system.stats.MCcorrtime_iter = corrtime_iter;

      // DO MC STEP
      if (t!=0) {
        setCheckpoint(system); // save all the relevant values in case we need to revert something.
        //make_pairs(system); // establish pair quantities
        //computeDistances(system);
        runMonteCarloStep(system);
        system.checkpoint("...finished runMonteCarloStep");

        if (system.stats.MCmoveAccepted == false)
          revertToCheckpoint(system);
        else if (system.constants.simulated_annealing) { // S.A. only goes when move is accepted.
          system.constants.temp =
            system.constants.sa_target +
            (system.constants.temp - system.constants.sa_target) *
            system.constants.sa_schedule;
        }

        //computeAverages(system);
      } else {
        computeInitialValues(system);
      }

      // CHECK FOR CORRTIME
      if (t==0 || t % corrtime == 0 || t == finalstep) { /// output every x steps

        // get all observable averages
        if (t>0 || (t==0 && system.stats.count_movables>0)) computeAverages(system);

        // prep histogram for writing.
        if (system.constants.histogram_option) {
          zero_grid(system.grids.histogram->grid,system);
          population_histogram(system);
          if (t != 0) update_root_histogram(system);
        }
        /* -------------------------------- */
        // [[[[ PRINT OUTPUT VALUES ]]]]
        /* -------------------------------- */
        mc_main_output(system);

        // count the corrtime occurences.
        corrtime_iter++;

      } // END IF CORRTIME
    } // END MC STEPS LOOP.

    // FINAL EXIT OUTPUT
    if (system.constants.ensemble == ENSEMBLE_NPT) {
      printf("Final basis parameters: \n");
      system.pbc.printBasis();
    }
    printf("Insert accepts:        %i\n", system.stats.insert_accepts);
    printf("Remove accepts:        %i\n", system.stats.remove_accepts);
    printf("Displace accepts:      %i\n", system.stats.displace_accepts);
    printf("Volume change accepts: %i\n", system.stats.volume_change_accepts);
    printf("Auto-rejects (r <= %.5f A): %i\n", system.constants.auto_reject_r, system.constants.rejects);
    if (system.constants.potential_form == POTENTIAL_LJESPOLAR || system.constants.potential_form == POTENTIAL_LJPOLAR) {
      printf("Freeing data structures... ");
      // 1/2 matrix
      if (!system.constants.full_A_matrix_option) {
        for (int i=0; i< 3* system.constants.total_atoms; i++) {
          free(system.constants.A_matrix[i]);
        }
        free(system.constants.A_matrix);
        system.constants.A_matrix = NULL;
        // full matrix
      } else {
        for (int i=0; i<3*system.constants.total_atoms; i++) {
          free(system.constants.A_matrix_full[i]);
        }
        free(system.constants.A_matrix_full);
        system.constants.A_matrix_full = NULL;
      }
    }
    printf("done.\n");
    printf("MC steps completed. Exiting program.\n");
    std::exit(0);
  }
  // ===================== END MONTE CARLO ================================================



  // ===================== MOLECULAR DYNAMICS ==============================================
  else if (system.constants.mode == "md") {

    system.constants.frame = 1;
    initialVelMD(system, 1);
    if (system.constants.ensemble==ENSEMBLE_NVT && system.constants.thermostat_type==THERMOSTAT_NOSEHOOVER && system.constants.user_Q==0)
      calculateNH_Q(system); // Q param for Nose Hoover thermostat

    if (system.constants.flexible_frozen || system.constants.md_mode == MD_FLEXIBLE) {
      if (!system.constants.write_lammps) {
        findBonds(system);
        setBondingParameters(system);
        printBondParameters(system);
      }
    }

    double dt = system.constants.md_dt; // * 1e-15; //0.1e-15; // 1e-15 is one femptosecond.
    double tf = system.constants.md_ft; // * 1e-15; //100e-15; // 100,000e-15 would be 1e-9 seconds, or 1 nanosecond.
    double thing = floor(tf/dt);
    long int total_steps = (long int)thing;
    int count_md_steps = 0;
    int i,j,n;
    printf("\n| ========================================= |\n");
    printf("|  BEGINNING MOLECULAR DYNAMICS SIMULATION  |\n");
    printf("| ========================================= |\n\n");

    // begin timing for steps
    system.constants.begin_steps = std::chrono::steady_clock::now();

    system.checkpoint("Computing initial values for MD.");
    computeInitialValues(system);
    // Main MD time loop
    for (double t=0; t <= tf; t=t+dt) {
      system.checkpoint("Started timestep.");
      system.stats.MDtime = t;
      system.stats.MDstep = count_md_steps;

      // MD integration. the workload is here. First step is unique. Just get F
      if (t==0) {
        system.checkpoint("t=0; calculating forces.");
        calculateForces(system);
        if (system.constants.ensemble==ENSEMBLE_NVT && system.constants.thermostat_type==THERMOSTAT_NOSEHOOVER) {
          calculateNHLM_now(system); // get Lagrange multiplier for initial state
        }
      } else if (system.stats.count_movables > 0 || system.constants.flexible_frozen) {
        integrate(system);
      }

      // first step: update VACF original velocities according to step 1 if the orig's were all 0
      if (t==dt && system.constants.zero_init_vel_flag) {
        for (i=0; i<system.molecules.size(); i++) {
          for (n=0; n<3; n++) system.molecules[i].original_vel[n] = system.molecules[i].vel[n];
          for (j=0; j<system.molecules[i].atoms.size(); j++) {
            for (n=0; n<3; n++) system.molecules[i].atoms[j].original_vel[n] = system.molecules[i].atoms[j].vel[n];
          }
        }
      }

      system.checkpoint("check uVT MD.");
      if (system.constants.ensemble == ENSEMBLE_UVT && count_md_steps % system.constants.md_insert_attempt == 0) {
        // try a MC uVT insert/delete
        getTotalPotential(system); // this is needed on-the-spot because of
        // time-evolution of the system. Otherwise,
        // potential is only re-calculated at corrtime.
        double ranf2 = getrand(); // 0->1
        // ADD A MOLECULE
        if (ranf2 < 0.5 || system.constants.bias_uptake_switcher) { // this will force insertions and never removes if the bias loading is activated.
          system.checkpoint("doing molecule add move.");
          addMolecule(system);
          system.checkpoint("done with molecule add move.");
        } // end add
        else { // REMOVE MOLECULE
          system.checkpoint("doing molecule delete move.");
          removeMolecule(system);
          system.checkpoint("done with molecule delete move.");
        } // end add vs. remove
      }

      if (count_md_steps % system.constants.md_corrtime == 0 || t==0 || t==tf) {  // print every x steps and first and last.

        if (system.constants.ensemble == ENSEMBLE_UVT) computeAveragesMDuVT(system); // get averages (uptake etc.) every corrtime. (for uVT MD only)
        if (system.constants.histogram_option) {
          zero_grid(system.grids.histogram->grid,system);
          population_histogram(system);
          if (t != dt) update_root_histogram(system);
        }

        if (system.stats.count_movables > 0 || system.constants.flexible_frozen) {

          if (system.constants.simulated_annealing) { // S.A. only goes when move is accepted.
            system.constants.temp =
              system.constants.sa_target +
              (system.constants.temp - system.constants.sa_target) *
              system.constants.sa_schedule;

            initialVelMD(system, 0); // reset system temperature by velocities
          }

          /* ========================== */
          calculateObservablesMD(system);
          /* ========================== */

        } // end if N>0 (stats calculation)

        // MAIN OUTPUT
        md_main_output(system);
      } // end if corrtime
      count_md_steps++;
    } // end MD timestep loop
  } // end if MD
  // ============================= END MOLECULAR DYNAMICS =======================================


  // ============================= SINGLE POINT ENERGY ==========================================
  else if (system.constants.mode == "sp") {
    printf("\n| ==================================== |\n");
    printf("|  BEGINNING SINGLE POINT CALCULATION  |\n");
    printf("| ==================================== |\n\n");

    if (system.pbc.a==0 && system.pbc.b==0 && system.pbc.c==0 && system.pbc.alpha==0 && system.pbc.beta==0 && system.pbc.gamma==0)
      system.constants.all_pbc=0; // force no PBC if no box given

    singlePointEnergy(system);


  } // end if Single-Point mode (not md or mc)
  // ============================ END SINGLE POINT ENERGY =======================================


  // ============================ OPTIMIZATION ==================================================
  else if (system.constants.mode == "opt") {
    printf("\n| ==================================== |\n");
    printf("|   BEGINNING STRUCTURE OPTIMIZATION   |\n");
    printf("| ==================================== |\n\n");

    if (system.pbc.a==0 && system.pbc.b==0 && system.pbc.c==0 && system.pbc.alpha==0 && system.pbc.beta==0 && system.pbc.gamma==0) {
      system.constants.all_pbc=0; // force no PBC if no box given
      system.pbc.cutoff = 25.0; // default cutoff
    }
    if (!system.constants.write_lammps) {
      findBonds(system);
      setBondingParameters(system);
    }
    optimize(system);
  } // end optimization mode

  // Final timing stats.
  auto end = std::chrono::steady_clock::now();
  system.constants.time_elapsed = (std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count()) /1000000.0;
  printf("Total wall time = %f s\n",system.constants.time_elapsed);

  return 0;
} // end main()



////////////////////////////////////////////////////////////////////////////////
// FILE 15/34: main_out.cpp
// RELATIVE PATH: mcmd-cuda/main_out.cpp
////////////////////////////////////////////////////////////////////////////////

#include <time.h>
#include <chrono>
#include <sys/stat.h>

using namespace std;

void md_main_output(System &system) {
// PRINT OUTPUT
    double t = system.stats.MDtime;
    int count_md_steps = system.stats.MDstep;
    double dt = system.constants.md_dt;
    double thing = floor(system.constants.md_ft / system.constants.md_dt);
    long int total_steps = (long int)thing;
    system.constants.end= std::chrono::steady_clock::now();
    system.constants.time_elapsed = (std::chrono::duration_cast<std::chrono::microseconds>(system.constants.end - system.constants.begin_steps).count()) /1000000.0;
    system.constants.sec_per_step = system.constants.time_elapsed/(double)count_md_steps;
    double progress = (((float)count_md_steps)/(float)total_steps*100);
    double ETA = ((system.constants.time_elapsed*(float)total_steps/(float)count_md_steps) - system.constants.time_elapsed)/60.0;
    double ETA_hrs = ETA/60.0;
    double outputTime;
    string timeunit;
    if (t > 1e9) {
        outputTime = t/1e9;
        timeunit="us";
    } else if (t > 1e6) {
        outputTime = t/1e6;
        timeunit="ns";
    } else if (t > 1e3) {
        outputTime = t/1e3;
        timeunit="ps";
    } else {
        outputTime = t;
        timeunit="fs";
    }

    if (system.constants.gpu) printf("MCMD (GPU) Molecular Dynamics: %s (%s)\n", system.constants.jobname.c_str(), system.constants.inputfile.c_str());
    else printf("MCMD Molecular Dynamics: %s (%s)\n", system.constants.jobname.c_str(), system.constants.inputfile.c_str());
    printf("Input atoms: %s\n",system.constants.atom_file.c_str());
    printf("Ensemble: %s; N_movables = %i N_atoms = %i\n",system.constants.ensemble_str.c_str(), system.stats.count_movables, system.constants.total_atoms);
    printf("Time elapsed = %.2f s = %.4f sec/step; ETA = %.3f min = %.3f hrs\n",system.constants.time_elapsed,system.constants.sec_per_step,ETA,ETA_hrs);
    printf("Step: %i / %li; Progress = %.3f%%; Realtime = %.5f %s\n",count_md_steps,total_steps,progress,outputTime, timeunit.c_str());
    if (system.constants.ensemble == ENSEMBLE_NVT || system.constants.ensemble == ENSEMBLE_UVT) {
        if (system.constants.simulated_annealing)
            printf("        Input T = %.4f K | simulated annealing (on)\n", system.constants.temp);
        else
            printf("        Input T = %.4f K | simulated annealing (off)\n", system.constants.temp);
    }
    printf("      Average T = %.4f +- %.4f K\n", system.stats.temperature.average, system.stats.temperature.sd);
    printf("Instantaneous T = %.4f K\n", system.stats.temperature.value);
    if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.calc_pressure_option && system.constants.openmp_threads == 0) {
        printf("      Average P = %.4f +- %.4f atm\n", system.stats.pressure.average, system.stats.pressure.sd);
        printf("Instantaneous P = %.4f atm\n", system.stats.pressure.value);
    }
    printf("     KE = %.3f kJ/mol (lin: %.3f , rot: %.3f )\n",
           system.stats.kinetic.value*system.constants.K2KJMOL, system.stats.Klin.value*system.constants.K2KJMOL, system.stats.Krot.value*system.constants.K2KJMOL );
    printf("     PE = %.3f kJ/mol\n",
           system.stats.potential.value*system.constants.K2KJMOL
          );
    printf("          RD = %.3f kJ/mol\n", system.stats.rd.value*system.constants.K2KJMOL);
    printf("          ES = %.3f kJ/mol\n", system.stats.es.value*system.constants.K2KJMOL);
    printf("         Pol = %.3f kJ/mol\n", system.stats.polar.value*system.constants.K2KJMOL);
    printf("      Bonded = %.3f kJ/mol\n", system.stats.bonded.value*system.constants.K2KJMOL);

    if (system.constants.ensemble == ENSEMBLE_NVE)
        printf("Total E = %.3f :: error = %.3f kJ/mol ( %.3f %% )\n", system.stats.totalE.value*system.constants.K2KJMOL, system.constants.md_NVE_err, system.constants.md_NVE_err/(fabs(system.constants.md_initial_energy_NVE)*system.constants.K2KJMOL)*100.);
    else
        printf("Total E = %.3f kJ/mol\n", system.stats.totalE.value*system.constants.K2KJMOL);
    printf("Average v = %.2f m/s; v_init = %.2f m/s\n",
           system.stats.avg_v.value*1e5, system.constants.md_init_vel*1e5);
    if (system.constants.md_pbc || system.constants.ensemble != ENSEMBLE_UVT) { // for now, don't do diffusion unless PBC is on. (checkInTheBox assumes it)
        for (int sorbid=0; sorbid < system.proto.size(); sorbid++) {
            printf("    %s D_s  = %.5e cm^2/s\n", system.proto[sorbid].name.c_str(), system.stats.diffusion[sorbid].value);
            printf("    %s MSD  = %.5e A^2\n", system.proto[sorbid].name.c_str(), system.stats.msd[sorbid].value);
            printf("    %s VACF = %.5e\n", system.proto[sorbid].name.c_str(), system.stats.vacf[sorbid].average);
        }
    }
    //if (system.stats.Q.value > 0) printf("Q (partition function) = %.5e\n", system.stats.Q.value);
    // uptake data if uVT
    if (system.constants.ensemble == ENSEMBLE_UVT) {
        for (int i=0; i<system.proto.size(); i++) {
            double mmolg = system.stats.wtpME[i].average * 10 / (system.proto[i].mass*system.constants.amu2kg*1000*system.constants.NA);
            double cm3gSTP = mmolg*22.4;
            double mgg = mmolg * (system.proto[i].mass*system.constants.amu2kg*1000*system.constants.NA);
            double cm3cm3 = cm3gSTP*system.stats.frozenmass.value*1000*system.constants.NA/(system.stats.volume.value*1e-24);
            string flspacing = "";
            if (system.proto[i].name.length() == 3) flspacing="           ";// e.g. CO2
            else flspacing="            "; // stuff like H2, O2 (2 chars)
            if (system.stats.count_frozens > 0) {
                printf("-> %s wt %% =%s   %.5f +- %.5f %%; %.5f cm^3/g (STP)\n", system.proto[i].name.c_str(),flspacing.c_str(), system.stats.wtp[i].average, system.stats.wtp[i].sd, cm3gSTP);
                printf("      wt %% ME =            %.5f +- %.5f %%; %.5f mmol/g\n",system.stats.wtpME[i].average, system.stats.wtpME[i].sd, mmolg);
            }
            if (system.stats.count_frozens > 0) {
                printf("      N_movables =         %.5f +- %.5f;   %.5f mg/g\n",
                       system.stats.Nmov[i].average, system.stats.Nmov[i].sd, mgg);
                printf("      avg N/f.u. =         %.5f +- %.5f;   %.5f cm^3/cm^3 (STP)\n", system.stats.Nmov[i].average / (double)system.constants.num_fu, system.stats.Nmov[i].sd / (double)system.constants.num_fu, cm3cm3);
            } else {
                printf("-> %s N_movables = %.5f +- %.5f;   %.5f mg/g\n",
                       system.proto[i].name.c_str(),system.stats.Nmov[i].average, system.stats.Nmov[i].sd, mgg);
            }
            if (system.stats.excess[i].average > 0 && system.constants.free_volume > 0)
                printf("      Excess ads. ratio =  %.5f +- %.5f mg/g\n", system.stats.excess[i].average, system.stats.excess[i].sd);
            printf("      Density avg = %.6f +- %.3f g/mL = %6f g/L = kg/m^3\n",system.stats.density[i].average, system.stats.density[i].sd, system.stats.density[i].average*1000.0);
            if (system.proto.size() > 1)
                printf("      Selectivity = %.3f +- %.3f\n",system.stats.selectivity[i].average, system.stats.selectivity[i].sd);
        } // end prototype molecules loop for uptake data

        if (system.proto.size() == 1) {
            if (system.stats.qst.average > 0)
                printf("Qst = %.5f kJ/mol\n", system.stats.qst.value); //, system.stats.qst.sd);
            if (system.stats.qst_nvt.average > 0)
                printf("U/N avg = %.5f kJ/mol\n", system.stats.qst_nvt.value); //, system.stats.qst_nvt.sd);
        }
    } // end if uVT
    if ((system.constants.ensemble == ENSEMBLE_NVT || system.constants.ensemble == ENSEMBLE_NVE) && system.proto.size() == 1) {
        printf("Heat capacity = %.5f +- %.5f kJ/molK\n", system.stats.heat_capacity.value, system.stats.heat_capacity.sd);
    }
    if (system.constants.potential_form == POTENTIAL_LJESPOLAR || system.constants.potential_form == POTENTIAL_LJPOLAR)
        printf("Polarization dipole iterations = %.3f +- %.3f\n",
               system.stats.polar_iterations.average, system.stats.polar_iterations.sd);

    printf("--------------------\n\n");

    if (system.molecules.size() > 0) {
        consolidatePDBIDs(system);
    } // end if  N>0

    // WRITE OUTPUT FILES
    if (system.molecules.size() > 0) {
        writeThermo(system, system.stats.totalE.value, system.stats.Klin.value, system.stats.Krot.value, system.stats.potential.value, system.stats.rd.value, system.stats.es.value, system.stats.polar.value, 0.0, system.stats.temperature.value, system.stats.pressure.value, count_md_steps, system.stats.Nmov[0].value);
        // restart file.
        writePDB(system, system.constants.restart_pdb); // containing all atoms
        writePDBrestartBak(system, system.constants.restart_pdb, system.constants.restart_pdb_bak);
        // trajectory file
        if (system.constants.xyz_traj_option)
            writeXYZ(system,system.constants.output_traj,system.constants.frame,count_md_steps,t, system.constants.xyz_traj_movers_option);

        if (!system.constants.pdb_bigtraj_option) writePDBmovables(system, system.constants.restart_mov_pdb); // only movers restart frame
        if (system.constants.pdb_traj_option) {
            if (system.constants.pdb_bigtraj_option)
                writePDBtraj(system, system.constants.restart_pdb, system.constants.output_traj_pdb, t); // copy all-atoms-restart-PDB to PDB trajectory
            else writePDBtraj(system, system.constants.restart_mov_pdb, system.constants.output_traj_movers_pdb,t); // just movers to PDB trajectory
        }
        system.constants.frame++;
        if (system.stats.radial_dist) {
            radialDist(system);
            writeRadialDist(system);
        }
        if (t != dt && system.constants.histogram_option)
            write_histogram(system.file_pointers.fp_histogram, system.grids.avg_histogram->grid, system);
        if ((system.constants.potential_form == POTENTIAL_LJPOLAR || system.constants.potential_form == POTENTIAL_LJESPOLAR) && system.constants.dipole_output_option) {
            write_dipole(system, count_md_steps);
            write_molec_dipole(system, count_md_steps);
        }
    } // end if N>0, write output files.
}
// end MD main output


void mc_main_output(System &system) {
    // TIMING
    system.constants.end= std::chrono::steady_clock::now();
    system.constants.time_elapsed = (std::chrono::duration_cast<std::chrono::microseconds>(system.constants.end - system.constants.begin_steps).count()) /1000000.0;
    int t = system.stats.MCstep;
    system.constants.sec_per_step = system.constants.time_elapsed/t;
    double progress = (((float)t)/system.constants.finalstep*100);
    double ETA = ((system.constants.time_elapsed*system.constants.finalstep/t) - system.constants.time_elapsed)/60.0;
    double ETA_hrs = ETA/60.0;
    double efficiency = system.stats.MCeffRsq / system.constants.time_elapsed;

    // PRINT MAIN OUTPUT
    if (system.constants.ensemble == ENSEMBLE_UVT && system.constants.bias_uptake_switcher)
        printf("MCMD Monte Carlo: %s (%s): Loading bias (%s %i %s)\n", system.constants.jobname.c_str(), system.constants.inputfile.c_str(), "on:", (int)ceil(system.constants.bias_uptake), "molecules");
    else if (system.constants.ensemble == ENSEMBLE_UVT && !system.constants.bias_uptake_switcher)
        printf("MCMD Monte Carlo: %s (%s): Loading bias (%s)\n", system.constants.jobname.c_str(), system.constants.inputfile.c_str(), "off");
    else
        printf("MCMD Monte Carlo: %s (%s)\n", system.constants.jobname.c_str(), system.constants.inputfile.c_str());
    printf("Input atoms: %s\n",system.constants.atom_file.c_str());
    if (!system.constants.simulated_annealing)
        printf("Ensemble: %s; T = %.3f K\n", system.constants.ensemble_str.c_str(), system.constants.temp);
    else
        printf("Ensemble: %s; T = %.3f K (Simulated annealing on)\n",system.constants.ensemble_str.c_str(), system.constants.temp);

    printf("Time elapsed = %.2f s = %.4f sec/step; ETA = %.3f min = %.3f hrs\n",system.constants.time_elapsed,system.constants.sec_per_step,ETA,ETA_hrs);
    printf("Step: %i / %li; Progress = %.3f%%; Efficiency = %.3f\n",system.stats.MCstep+system.constants.step_offset,system.constants.finalstep,progress,efficiency);
    printf("Total accepts: %i ( %.2f%% Ins / %.2f%% Rem / %.2f%% Dis / %.2f%% Vol )  \n",
           (int)system.stats.total_accepts,
           system.stats.ins_perc,
           system.stats.rem_perc,
           system.stats.dis_perc,
           system.stats.vol_perc);

    printf("BF avg = %.4f       ( %.3f Ins / %.3f Rem / %.3f Dis / %.3f Vol ) \n",
           system.stats.bf_avg,
           system.stats.ibf_avg,
           system.stats.rbf_avg,
           system.stats.dbf_avg,
           system.stats.vbf_avg);

    printf("AR avg = %.4f       ( %.3f Ins / %.3f Rem / %.3f Dis / %.3f Vol )  \n",
           (system.stats.ar_tot),
           (system.stats.ar_ins),
           (system.stats.ar_rem),
           (system.stats.ar_dis),
           (system.stats.ar_vol));

    printf("RD avg =              %.5f +- %.5f K (%.2f %%)\n", // (LJ = %.4f, LRC = %.4f, LRC_self = %.4f)\n",
           system.stats.rd.average, system.stats.rd.sd, system.stats.rd.average/system.stats.potential.average *100); //, system.stats.lj.average, system.stats.lj_lrc.average, system.stats.lj_self_lrc.average);
    printf("ES avg =              %.5f +- %.5f K (%.2f %%)\n", //(real = %.4f, recip = %.4f, self = %.4f)\n",
           system.stats.es.average, system.stats.es.sd, system.stats.es.average/system.stats.potential.average *100); //, system.stats.es_real.average, system.stats.es_recip.average, system.stats.es_self.average);
    printf("Polar avg =           %.5f +- %.5f K (%.2f %%); iterations = %.3f +- %.3f\n",
           system.stats.polar.average, system.stats.polar.sd, system.stats.polar.average/system.stats.potential.average*100, system.stats.polar_iterations.average, system.stats.polar_iterations.sd);
    printf("Total potential avg = %.5f +- %.5f K ( %.3f +- %.3f kJ/mol )\n",system.stats.potential.average, system.stats.potential.sd, system.stats.potential.average*system.constants.kb/1000.0*system.constants.NA, system.stats.potential.sd*system.constants.kb/1000.0*system.constants.NA);
    printf("Volume avg  = %.2f +- %.2f A^3 = %.2f nm^3\n",system.stats.volume.average, system.stats.volume.sd, system.stats.volume.average/1000.0);
    for (int i=0; i<system.proto.size(); i++) {
        double mmolg = system.stats.wtpME[i].average * 10 / (system.proto[i].mass*system.constants.amu2kg*1000*system.constants.NA);
        double cm3gSTP = mmolg*22.4;
        double mgg = mmolg * (system.proto[i].mass*system.constants.amu2kg*1000*system.constants.NA);
        double cm3cm3 = cm3gSTP*system.stats.frozenmass.value*1000*system.constants.NA/(system.stats.volume.value*1e-24);
        string flspacing = "";
        if (system.proto[i].name.length() == 3) flspacing="           ";// e.g. CO2
        else flspacing="            "; // stuff like H2, O2 (2 chars)
        if (system.stats.count_frozens > 0) {
            printf("-> %s wt %% =%s   %.5f +- %.5f %%; %.5f cm^3/g (STP)\n", system.proto[i].name.c_str(),flspacing.c_str(), system.stats.wtp[i].average, system.stats.wtp[i].sd, cm3gSTP);
            printf("      wt %% ME =            %.5f +- %.5f %%; %.5f mmol/g\n",system.stats.wtpME[i].average, system.stats.wtpME[i].sd, mmolg);
        }
        if (system.stats.count_frozens > 0) {
            printf("      N_movables =         %.5f +- %.5f;   %.5f mg/g\n",
                   system.stats.Nmov[i].average, system.stats.Nmov[i].sd, mgg);
            printf("      avg N/f.u. =         %.5f +- %.5f;   %.5f cm^3/cm^3 (STP)\n", system.stats.Nmov[i].average / (double)system.constants.num_fu, system.stats.Nmov[i].sd / (double)system.constants.num_fu, cm3cm3);
        } else {
            printf("-> %s N_movables = %.5f +- %.5f;   %.5f mg/g\n",
                   system.proto[i].name.c_str(),system.stats.Nmov[i].average, system.stats.Nmov[i].sd, mgg);
        }
        if (system.stats.excess[i].average > 0 && system.constants.free_volume > 0)
            printf("      Excess ads. ratio =  %.5f +- %.5f mg/g\n", system.stats.excess[i].average, system.stats.excess[i].sd);
        printf("      Density avg = %.6f +- %.3f g/mL = %6f g/L = kg/m^3\n",system.stats.density[i].average, system.stats.density[i].sd, system.stats.density[i].average*1000.0);
        if (system.proto.size() > 1)
            printf("      Selectivity = %.3f +- %.3f\n",system.stats.selectivity[i].average, system.stats.selectivity[i].sd);
    } // end prototype molecules loop for uptake data

    if (system.constants.ensemble == ENSEMBLE_UVT) {
        if (system.proto.size() == 1) {
            if (system.stats.qst.average > 0)
                printf("Qst = %.5f kJ/mol\n", system.stats.qst.value); //, system.stats.qst.sd);
            if (system.stats.qst_nvt.average > 0)
                printf("U/N avg = %.5f kJ/mol\n", system.stats.qst_nvt.value); //, system.stats.qst_nvt.sd);
        }
        printf("N_molecules = %i N_movables = %i N_sites = %i\n", (int)system.molecules.size(), system.stats.count_movables, system.constants.total_atoms);
    }
    if (system.proto.size() == 1 && system.stats.count_frozen_molecules == 0)
        printf("Compressibility factor Z avg = %.6f +- %.6f (for homogeneous gas %s) \n",system.stats.z.average, system.stats.z.sd, system.proto[0].name.c_str());
    if (system.constants.ensemble != ENSEMBLE_NVE && system.proto.size() ==1)
        printf("Heat capacity = %.5f +- %.5f kJ/molK\n", system.stats.heat_capacity.value, system.stats.heat_capacity.sd);

    if (system.constants.dist_within_option) {
        printf("N of %s within %.5f A of origin: %.5f +- %.3f (actual: %i)\n", system.constants.dist_within_target.c_str(), system.constants.dist_within_radius, system.stats.dist_within.average, system.stats.dist_within.sd, (int)system.stats.dist_within.value);
    }
    //if (system.stats.Q.value > 0) printf("Q (parition function) = %.5e\n", system.stats.Q.value);
    printf("--------------------\n\n");

    if (system.molecules.size() > 0) {
        consolidatePDBIDs(system);

        // WRITE RESTART FILE AND OTHER OUTPUTS
        if (system.constants.xyz_traj_option)
            writeXYZ(system,system.constants.output_traj,system.constants.frame,t,0,system.constants.xyz_traj_movers_option);
        system.constants.frame++;
        writePDB(system, system.constants.restart_pdb); // all atoms
        writePDBrestartBak(system, system.constants.restart_pdb, system.constants.restart_pdb_bak);
        if (!system.constants.pdb_bigtraj_option) writePDBmovables(system, system.constants.restart_mov_pdb); // only movers
        if (system.constants.pdb_traj_option) {
            if (system.constants.pdb_bigtraj_option)
                writePDBtraj(system, system.constants.restart_pdb, system.constants.output_traj_pdb, t); // all atoms
            else writePDBtraj(system, system.constants.restart_mov_pdb, system.constants.output_traj_movers_pdb,t); // just movers
        }
        // ONLY WRITES DENSITY FOR FIRST SORBATE
        writeThermo(system, system.stats.potential.value, 0.0, 0.0, system.stats.potential.value, system.stats.rd.value, system.stats.es.value, system.stats.polar.value, system.stats.density[0].value*1000, system.constants.temp, system.constants.pres, t, system.stats.Nmov[0].value);
        if (system.stats.radial_dist) {
            radialDist(system);
            writeRadialDist(system);
        }
        if (t != 0 && system.constants.histogram_option)
            write_histogram(system.file_pointers.fp_histogram, system.grids.avg_histogram->grid, system);

        if ((system.constants.potential_form == POTENTIAL_LJPOLAR || system.constants.potential_form == POTENTIAL_LJESPOLAR) && system.constants.dipole_output_option) {
            write_dipole(system, t);
            write_molec_dipole(system, t);
        }
    } // end if N > 0

}



////////////////////////////////////////////////////////////////////////////////
// FILE 16/34: mc.cpp
// RELATIVE PATH: mcmd-cuda/mc.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>
#include "potential.cpp"
#include "rotatepoint.cpp"
#include "boltzmann.cpp"
#include "moves.cpp"

// PHAST2 NOT INCLUDED YET

// ================== MAIN MC FUNCTION. HANDLES MOVE TYPES AND BOLTZMANN ACCEPTANCE =================
// ACCORDING TO DIFFERENT ENSEMBLES
void runMonteCarloStep(System &system) {
  system.checkpoint("Entered runMonteCarloStep().");
  system.stats.MCmoveAccepted = false; // reset acceptance checker

  // VOLUME MOVE (only NPT)
  if (system.constants.ensemble == ENSEMBLE_NPT) {
    double VCP = system.constants.vcp_factor/(double)system.stats.count_movables; // Volume Change Probability
    double ranf = getrand(); // between 0 and 1
    if (ranf < VCP) {
      system.checkpoint("doing a volume change move.");
      changeVolumeMove(system);
      system.checkpoint("done with volume change move.");
      return; // we tried a volume change, so exit MC step.
    }
  }

  // ADD / REMOVE (only uVT)
  // We'll choose 0-0.5 for add; 0.5-1 for remove (equal prob.)
  if (system.constants.ensemble == ENSEMBLE_UVT) {
    double IRP = system.constants.insert_factor;
    double ranf = getrand(); // between 0 and 1
    if (ranf < IRP) {
      double ranf2 = getrand(); // 0->1
      // ADD A MOLECULE
      if (ranf2 < 0.5 || system.constants.bias_uptake_switcher) { // this will force insertions and never removes if the bias loading is activated.
        system.checkpoint("doing molecule add move.");
        addMolecule(system);
        system.checkpoint("done with molecule add move.");
      } // end add

      else { // REMOVE MOLECULE
        system.checkpoint("doing molecule delete move.");
        removeMolecule(system);
        system.checkpoint("done with molecule delete move.");
      } // end add vs. remove
      return; // we did the add or remove so exit MC step.
    } // end doing an add/remove.
  } // end if uVT


  // DISPLACE / ROTATE :: final default (for all: NPT, uVT, NVT, NVE); NVE has special BoltzFact tho.
  // make sure it's a movable molecule
  system.checkpoint("NOT volume/add/remove :: Starting displace or rotate..");
  displaceMolecule(system);
  system.checkpoint("done with displace/rotate");
  return; // done with move, so exit MC step
}



////////////////////////////////////////////////////////////////////////////////
// FILE 17/34: md.cpp
// RELATIVE PATH: mcmd-cuda/md.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

// ==================== MOVE ATOMS MD STYLE =========================
/* THIS IS THE MAIN INTEGRATOR FUNCTION. calculateForces() is called within */
void integrate(System &system) {
  system.checkpoint("started integrate()");
  int i,j;
  // DEBUG
  int_fast8_t debug=0;
  if (debug == 1) {
    for (j=0; j<system.molecules.size(); j++) {
      if (system.constants.md_mode == MD_MOLECULAR) system.molecules[j].printAll();
      for (i=0; i<system.molecules[j].atoms.size(); i++) {
        if (system.constants.md_mode == MD_ATOMIC) system.molecules[j].atoms[i].printAll();
      }
    }
  }
  // END IF DEBUG

  // Remember, on step 0 the force is pre-calculated, before the integration happens.

  /* ------------- NVE --------------- */
  // NVE velocity verlet
  if (system.constants.ensemble == ENSEMBLE_NVE && system.constants.integrator == INTEGRATOR_VV) {
    acceleration_velocity_verlet(system); // 1/2 step init
    position_verlet(system);
    doPBCcheck(system);
    calculateForces(system);
    acceleration_velocity_verlet(system); // 1/2 step final
  }
  // NVE RK4
  else if (system.constants.ensemble == ENSEMBLE_NVE && system.constants.integrator== INTEGRATOR_RK4) {
    acceleration_velocity_RK4(system);
    position_RK4(system);
    doPBCcheck(system);
    calculateForces(system);
  }

  /* ------------- NVT --------------- */
  // NVT velocity verlet, andersen
  else if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type == THERMOSTAT_ANDERSEN && system.constants.integrator == INTEGRATOR_VV) {
    acceleration_velocity_verlet(system); // 1/2 step init
    NVT_thermostat_andersen(system);
    position_verlet(system);
    doPBCcheck(system);
    calculateForces(system);
    acceleration_velocity_verlet(system); // 1/2 step final
  }
  // NVT velocity verlet, nose hoover
  else if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type==THERMOSTAT_NOSEHOOVER && system.constants.integrator == INTEGRATOR_VV) {
    // https://www2.ph.ed.ac.uk/~dmarendu/MVP/MVP03.pdf
    position_VV_NH(system);
    doPBCcheck(system);
    acceleration_velocity_verlet(system);
    calculateForces(system);
    updateLM(system,0); // first 1/2 step, using v(t)
    updateLM(system,1); // last 1/2 step, using v(t+dt/2)
    velocity_VV_NH_final(system);
  }
  // NVT RK4, andersen
  else if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type == THERMOSTAT_ANDERSEN && system.constants.integrator == INTEGRATOR_RK4) {
    acceleration_velocity_RK4(system);
    NVT_thermostat_andersen(system); // apply stochastic boltzmann velocities
    position_RK4(system);
    doPBCcheck(system);
    calculateForces(system);
  }
  // NVT RK4, nose hoover
  else if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER && system.constants.integrator == INTEGRATOR_RK4) {
    acceleration_velocity_RK4(system); // will pick up NH flag in integrator
    calculateNHLM_now(system); // calculate the friction term
    position_RK4(system);
    doPBCcheck(system);
    calculateForces(system);
  }

  /* ------------- uVT --------------- */
  // uVT velocity verlet, andersen
  else if (system.constants.ensemble == ENSEMBLE_UVT && system.constants.thermostat_type == THERMOSTAT_ANDERSEN && system.constants.integrator == INTEGRATOR_VV) {
    acceleration_velocity_verlet(system); // 1/2 step init
    NVT_thermostat_andersen(system);
    position_verlet(system);
    doPBCcheck(system);
    calculateForces(system);
    acceleration_velocity_verlet(system); // 1/2 step final
  }
  else if (system.constants.ensemble == ENSEMBLE_UVT) {
    printf("ERROR: uVT molecular dynamics only available with Andersen thermostat and velocity verlet integrator. Use `thermostat andersen` and `integrator vv`.\n");
    exit(EXIT_FAILURE);
  }

  system.checkpoint("Done with integrate() function.");
}// end integrate() function



////////////////////////////////////////////////////////////////////////////////
// FILE 18/34: md_functions.cpp
// RELATIVE PATH: mcmd-cuda/md_functions.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

#define SQRT2  1.414213562373095
// ================ gaussian function ==================
// returns a gaussian-probability-generated velocity basied on mean (temperature goal) velocity and S.D.
// sigma is SD of the gaussian curve
// the usage of erfInverse here may explode if getrand() ever yields exactly -1 or +1
// because erf^-1( +-1) = +-inf
// if that ever happens I just need to check for abs(ranf) == 1 and avoid it.
double gaussian(double sigma) { 
  double ranf = 2*((getrand())-0.5); // -1 to +1
  return sigma*SQRT2*erfInverse(ranf); //  + displacement;
}


void calculateForces(System &system) {
  //double dt = system.constants.md_dt;
  int_fast8_t model = system.constants.potential_form;

  system.checkpoint("Calculating forces.");
  // loop through all atoms for each molecule
  for (int i=0; i <system.molecules.size(); i++) {
    for (int j = 0; j < system.molecules[i].atoms.size(); j++) {
      system.molecules[i].atoms[j].force[0] = 0.0;
      system.molecules[i].atoms[j].force[1] = 0.0;
      system.molecules[i].atoms[j].force[2] = 0.0;
      system.molecules[i].atoms[j].V = 0.0;
    }
  }
  if (system.constants.calc_pressure_option)
    system.constants.fdotr_sum = 0.0;

  // GET FORCES
  // CPU style
  if (!system.constants.gpu) {
    // no pbc
    if (!system.constants.md_pbc) {
      if (model == POTENTIAL_LJ || model == POTENTIAL_LJES || model == POTENTIAL_LJESPOLAR || model == POTENTIAL_LJPOLAR)
        lj_force_nopbc(system);
      if (model == POTENTIAL_LJES || model == POTENTIAL_LJESPOLAR)
        coulombic_force_nopbc(system);
    }
    // pbc
    else {
      /* REPULSION -- DISPERSION */
      system.checkpoint("Computing RD force.");
      if (model == POTENTIAL_LJ || model == POTENTIAL_LJES || model == POTENTIAL_LJESPOLAR || model == POTENTIAL_LJPOLAR) {
#ifdef OMP
        if (system.constants.openmp_threads > 0)
          lj_force_omp(system);
        else
          lj_force(system);
#else
        lj_force(system);
#endif
      } else if (model == POTENTIAL_TT || model == POTENTIAL_TTES || model == POTENTIAL_TTESPOLAR)
        tt_forces(system);

      /* ELECTROSTATICS */
      system.checkpoint("Computing ES force.");
      if (model == POTENTIAL_LJES || model == POTENTIAL_LJESPOLAR || model == POTENTIAL_TTES || model == POTENTIAL_TTESPOLAR) {
#ifdef OMP
        if (system.constants.openmp_threads > 0)
          coulombic_real_force_omp(system);
        else
          coulombic_real_force(system);
#else
        coulombic_real_force(system);
#endif
      }

      /* POLARIZATION */
      system.checkpoint("Computing Polarization force.");
      if (model == POTENTIAL_LJESPOLAR || model == POTENTIAL_LJPOLAR || model == POTENTIAL_TTESPOLAR)
#ifdef OMP
        if (system.constants.openmp_threads > 0)
          polarization_force_omp(system);
        else
          polarization_force(system);
#else
      polarization_force(system);
#endif

      /* BONDING */
      system.checkpoint("Computing bonded forces.");
      if (system.constants.flexible_frozen || system.constants.md_mode == MD_FLEXIBLE) {
        if (system.constants.opt_bonds)
          morse_gradient(system);
        if (system.constants.opt_angles)
          angle_bend_gradient(system);
        if (system.constants.opt_dihedrals)
          torsions_gradient(system);
        if (system.constants.opt_LJ)
          LJ_intramolec_gradient(system);
        if ((model == POTENTIAL_LJES || model == POTENTIAL_LJESPOLAR) && system.constants.opt_ES) // only if electrostatics is on.
          ES_intramolec_gradient(system);
      }
    } // end if PBC
  } else {
#ifdef GPU
   GPU_force(system);
#endif
  }

  // atomic forces are done, so now calc molecular values
  for (int i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) continue;
    system.molecules[i].calc_force();
    if (system.constants.md_rotations && system.molecules[i].atoms.size() > 1)
      system.molecules[i].calc_torque();
  }

  // apply a constant external force if requested
  if (system.constants.md_external_force && system.stats.MDstep % system.constants.md_external_force_freq == 0) {
    // molecular motion
    if (system.constants.md_mode == MD_MOLECULAR) {
      for (int i=0; i<system.molecules.size(); i++) {
        if (!system.molecules[i].frozen) {
          for (int n=0; n<3; n++) {
            system.molecules[i].force[n] += system.constants.external_force_vector[n];
          }
        }
      }
    } else if (system.constants.md_mode == MD_ATOMIC || system.constants.md_mode == MD_FLEXIBLE) {
      for (int i=0; i<system.molecules.size(); i++) {
        for (int j=0; j<system.molecules[i].atoms.size(); j++) {
          if (!system.molecules[i].atoms[j].frozen) {
            for (int n=0; n<3; n++)
              system.molecules[i].atoms[j].force[n] += system.constants.external_force_vector[n];
          }
        }
      }
    } // end if molecular else atomic
  } // end if EXTERNAL force
  system.checkpoint("Done calculating forces.");
} // end force function.



void acceleration_velocity_verlet(System &system) {
  double dt = system.constants.md_dt;
  int i,j;
  for (j=0; j<system.molecules.size(); j++) {
    if (!system.molecules[j].frozen) { // only movable atoms should move.

      // if atoms allowed to move from molecules
      if (system.constants.md_mode == MD_ATOMIC) {
        for (i=0; i<system.molecules[j].atoms.size(); i++) {
          int nh = (system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER) ? 1 : 0;
          system.molecules[j].atoms[i].calc_vel_verlet(dt, nh, system.constants.lagrange_multiplier);
        } // end atomic loop i
      } // end if atomic
      // otherwise handle molecular movement with rigidity.
      else if (system.constants.md_mode == MD_MOLECULAR) {
        // translational
        if (system.constants.md_translations) {
          int nh = (system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER) ? 1 : 0;
          system.molecules[j].calc_vel_verlet(dt, nh, system.constants.lagrange_multiplier);
        }

        // rotational
        if (system.constants.md_rotations) {
          system.molecules[j].calc_ang_acc();
          system.molecules[j].calc_ang_vel(dt);
        }
      }
      // or flexible molecules
      else if (system.constants.md_mode == MD_FLEXIBLE) {
        int nh = (system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER) ? 1 : 0;
        for (i=0; i<system.molecules[j].atoms.size(); i++) {
          system.molecules[j].atoms[i].calc_vel_verlet(dt, nh, system.constants.lagrange_multiplier);
        }
      }
    } // end if movable
  } // end for j molecules
  if (system.constants.flexible_frozen) {
    int nh = (system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER) ? 1 : 0;
    for (j=0; j<system.molecules[0].atoms.size(); j++) {
      system.molecules[0].atoms[j].calc_vel_verlet(dt, nh, system.constants.lagrange_multiplier);
    }
  } // end flexible MOF dynamics
}
// end a and v calculator

void acceleration_velocity_RK4(System &system) {
  double dt = system.constants.md_dt;
  int i,j;
  int nh=0;

  if (system.constants.ensemble==ENSEMBLE_NVT && system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER)
    nh=1;

  for (j=0; j<system.molecules.size(); j++) {
    if (!system.molecules[j].frozen) { // only movable atoms should move.

      // if atoms allowed to move from molecules
      if (system.constants.md_mode == MD_ATOMIC) {
        for (i=0; i<system.molecules[j].atoms.size(); i++) {
          system.molecules[j].atoms[i].calc_vel(dt,nh,system.constants.lagrange_multiplier);
        } // end atomic loop i
      } // end if atomic
      // otherwise handle molecular movement with rigidity.
      else {
        printf("ERROR: RK4 is not available for molecular or flexible md_mode. Use `md_mode atomic` instead.\n");
        exit(EXIT_FAILURE);
      }
    } // end if movable
  } // end for j molecules
}


void NVT_thermostat_andersen(System &system) {
  int i,j,n;
  if (system.constants.ensemble == ENSEMBLE_NVT || system.constants.ensemble == ENSEMBLE_UVT) {
    if (system.constants.thermostat_type == THERMOSTAT_ANDERSEN) {
      // loop through all molecules and adjust velocities by Anderson Thermostat method
      // this process makes the NVT MD simulation stochastic/ Markov / MC-like,
      // which is usually good for obtaining equilibrium quantities.
      double probab = system.constants.md_thermostat_probab;
      double ranf;
      double sigma;
      if (system.constants.md_mode == MD_MOLECULAR && system.constants.md_translations) {
        for (i=0; i<system.molecules.size(); i++) {
          if (system.molecules[i].frozen && !system.constants.flexible_frozen) continue; // skip frozens
          ranf = getrand(); // 0 -> 1
          if (ranf < probab) {
            for (int z=0; z<system.proto.size(); z++) {
              if (system.proto[z].name == system.molecules[i].name) {
                sigma = system.proto[z].md_velx_goal;
                break;
              }
            }
            // adjust the velocity components of the molecule.
            for (n=0; n<3; n++) {
              system.molecules[i].vel[n] = gaussian(sigma);
            }
          }
        }
      } else if (system.constants.md_mode == MD_ATOMIC) {
        for (i =0; i<system.molecules.size(); i++) {
          for (j=0; j<system.molecules[i].atoms.size(); j++) {
            if (system.molecules[i].atoms[j].frozen && !system.constants.flexible_frozen) continue; // skip frozen atoms
            ranf = getrand(); // 0 -> 1
            if (ranf <probab) {
              for (int z=0; z<system.proto.size(); z++) {
                if (system.proto[z].name == system.molecules[i].name) {
                  sigma = system.proto[z].md_velx_goal;
                  break;
                }
              }
              for (n=0; n<3; n++) {
                system.molecules[i].vel[n] = gaussian(sigma);
              }
            }
          }
        }
        // end if atomic mode
      } else if (system.constants.md_mode == MD_FLEXIBLE) {
        for (i=0; i<system.molecules.size(); i++) {
          if (system.molecules[i].frozen && !system.constants.flexible_frozen) continue;
          for (j=0; j<system.molecules[i].atoms.size(); j++) {
            ranf = getrand(); // 0 -> 1
            if (ranf < probab) {
              sigma = system.molecules[i].atoms[j].md_velx_goal;
              for (n=0; n<3; n++) {
                system.molecules[i].atoms[j].vel[n] = gaussian(sigma);
              }
            }
          }
        }
      } // end if flexible
    } // end Andersen thermostat
  } // end if uVT or NVT (thermostat)
}
// end thermostat function

void calculateNHLM_now(System &system) {
  // Rapaport p158-159
  unsigned int i,j;
  double vdotF_sum = 0;
  double mv2_sum = 0;
  if (system.constants.md_mode == MD_MOLECULAR) {
    for (i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen && !system.constants.flexible_frozen) continue;
      vdotF_sum += dddotprod(system.molecules[i].vel, system.molecules[i].force);
      mv2_sum += system.molecules[i].mass*system.constants.amu2kg * dddotprod(system.molecules[i].vel, system.molecules[i].vel);
    }
    system.constants.lagrange_multiplier = -vdotF_sum / (mv2_sum/system.constants.kb*1e10);
  }
  else if (system.constants.md_mode == MD_ATOMIC || system.constants.md_mode == MD_FLEXIBLE) {
    for (i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen && !system.constants.flexible_frozen) continue;
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        vdotF_sum += dddotprod(system.molecules[i].atoms[j].vel, system.molecules[i].atoms[j].force);
        mv2_sum += system.molecules[i].atoms[j].mass*system.constants.amu2kg * dddotprod(system.molecules[i].atoms[j].vel, system.molecules[i].atoms[j].vel);
      }
    }
    system.constants.lagrange_multiplier = -vdotF_sum / (mv2_sum/system.constants.kb*1e10);
  }
  // units of LM are 1/fs
}

void calculateNH_Q(System &system) {
  double dt=system.constants.md_dt;
  double dof = system.constants.DOF; // computed in main()
  double tau = 20.0*dt; // a minimum to pick is 20dt
  double Q = dof*system.constants.temp*tau*tau;  // units Kfs^2. http://www.courses.physics.helsinki.fi/fys/moldyn/lectures/L5.pdf
  system.constants.NH_Q = Q * system.constants.NH_Q_scale;
  printf("Calculated Nose-Hoover Q parameter = %f K fs^2 with scale factor = %f.\n",system.constants.NH_Q,system.constants.NH_Q_scale);
}

void position_RK4(System &system) {
  // GOOD FOR SINGLE-ATOM MOLECULES ONLY
  double k1,k2,k3,k4,dxt,tmp_pos[3];
  double dt = system.constants.md_dt;
  // tmp_pos stores the original position of atom
  for (int j=0; j<system.molecules.size(); j++) {
    for (int n=0; n<3; n++)
      tmp_pos[n] = system.molecules[j].atoms[0].pos[n];

    for (int n=0; n<3; n++) {
      k1 = dt*system.molecules[j].vel[n];
      system.molecules[j].atoms[0].pos[n] = tmp_pos[n] + 0.5*k1;
      singleAtomForceLJ(system,j,0);
      dxt = system.molecules[j].vel[n] + system.molecules[j].atoms[0].force[n]*system.constants.KA2Afs2/system.molecules[j].atoms[0].mass*(0.5*dt);

      k2 = dt*dxt;
      system.molecules[j].atoms[0].pos[n] = tmp_pos[n] + 0.5*k2;
      singleAtomForceLJ(system,j,0);
      dxt = system.molecules[j].vel[n] + system.molecules[j].atoms[0].force[n]*system.constants.KA2Afs2/system.molecules[j].atoms[0].mass*(0.5*dt);

      k3 = dt*dxt;
      system.molecules[j].atoms[0].pos[n] = tmp_pos[n] + k3;
      singleAtomForceLJ(system,j,0);
      dxt = system.molecules[j].vel[n] + system.molecules[j].atoms[0].force[n]*system.constants.KA2Afs2/system.molecules[j].atoms[0].mass*dt;

      k4 = dt*dxt;
      system.molecules[j].atoms[0].pos[n] = tmp_pos[n] + (k1 + 2.0*(k2 + k3) + k4)/6.0;
    }
  }
}

void position_verlet(System &system) {
  int i,j,n;
  double dt = system.constants.md_dt;
  // if molecular motion
  if (system.constants.md_mode == MD_MOLECULAR) {
    double prevangpos[3];
    for (j=0; j<system.molecules.size(); j++) {
      if (!system.molecules[j].frozen) {
        // TRANSLATION
        if (system.constants.md_translations) {
          if (system.constants.integrator == INTEGRATOR_VV)
            system.molecules[j].calc_pos(dt);
        }

        // ROTATION
        // TESTING ROTATE-BY-DELTA-THETA INSTEAD OF ROTATE-BY-THETA
        // THIS IS THE BEST SETUP THUS FAR. NVE IS ALMOST CONSERVING AND THE SYSTEM IS SPATIALLY STABLE
        if (system.constants.md_rotations && system.molecules[j].atoms.size() > 1) {
          for (n=0; n<3; n++) prevangpos[n] = system.molecules[j].ang_pos[n];
          system.molecules[j].calc_ang_pos(dt);

          // rotate molecules
          for (i=0; i<system.molecules[j].atoms.size(); i++) {
            // ROTATE IN X
            double* rotatedx = rotatePointRadians(system,
                system.molecules[j].atoms[i].pos[0] - system.molecules[j].com[0],
                system.molecules[j].atoms[i].pos[1] - system.molecules[j].com[1],
                system.molecules[j].atoms[i].pos[2] - system.molecules[j].com[2],
                0, system.molecules[j].ang_pos[0] - prevangpos[0] );
            for (n=0; n<3; n++)
              system.molecules[j].atoms[i].pos[n] = rotatedx[n] + system.molecules[j].com[n];

            // ROTATE IN Y
            double* rotatedy = rotatePointRadians(system,
                system.molecules[j].atoms[i].pos[0] - system.molecules[j].com[0],
                system.molecules[j].atoms[i].pos[1] - system.molecules[j].com[1],
                system.molecules[j].atoms[i].pos[2] - system.molecules[j].com[2],
                1, system.molecules[j].ang_pos[1] - prevangpos[1] );
            for (n=0; n<3; n++)
              system.molecules[j].atoms[i].pos[n] = rotatedy[n] + system.molecules[j].com[n];

            // ROTATE IN Z
            double* rotatedz = rotatePointRadians(system,
                system.molecules[j].atoms[i].pos[0] - system.molecules[j].com[0],
                system.molecules[j].atoms[i].pos[1] - system.molecules[j].com[1],
                system.molecules[j].atoms[i].pos[2] - system.molecules[j].com[2],
                2, system.molecules[j].ang_pos[2] - prevangpos[2] );
            for (n=0; n<3; n++)
              system.molecules[j].atoms[i].pos[n] = rotatedz[n] + system.molecules[j].com[n];
          } // end loop over atoms i
        } // end if rotations allowed and >1 atom
      } // end if movable molecule
    } // end for molecules j
  } // end if molecular motion
  // if atomic/flexible motion
  else if (system.constants.md_mode == MD_ATOMIC || system.constants.md_mode == MD_FLEXIBLE) {
    for (i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) continue;
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        system.molecules[i].atoms[j].calc_pos(dt);
      }
    }
  }
  // flexible "frozen" (MOF) atoms integration
  if (system.constants.flexible_frozen) {
    // ASSUMES THERE IS ONLY ONE "FROZEN" (MOF) MOLECULE
    for (i=0; i<system.molecules[0].atoms.size(); i++) {
      system.molecules[0].atoms[i].calc_pos(dt);
    }
  }
  // end if frozen (MOF) is flexible
}


void position_VV_NH(System &system) {
  int i,j,n;
  double dt = system.constants.md_dt;
  // if molecular motion
  if (system.constants.md_mode == MD_MOLECULAR) {
    double prevangpos[3];
    for (j=0; j<system.molecules.size(); j++) {
      if (!system.molecules[j].frozen) {
        // TRANSLATION
        if (system.constants.md_translations) {
          if (system.constants.integrator == INTEGRATOR_VV)
            system.molecules[j].calc_pos_VV_NH(dt,system.constants.lagrange_multiplier);
        }

        // ROTATION
        // TESTING ROTATE-BY-DELTA-THETA INSTEAD OF ROTATE-BY-THETA
        // THIS IS THE BEST SETUP THUS FAR. NVE IS ALMOST CONSERVING AND THE SYSTEM IS SPATIALLY STABLE
        if (system.constants.md_rotations && system.molecules[j].atoms.size() > 1) {
          for (n=0; n<3; n++) prevangpos[n] = system.molecules[j].ang_pos[n];
          system.molecules[j].calc_ang_pos(dt);

          // rotate molecules
          for (i=0; i<system.molecules[j].atoms.size(); i++) {
            // ROTATE IN X
            double* rotatedx = rotatePointRadians(system,
                system.molecules[j].atoms[i].pos[0] - system.molecules[j].com[0],
                system.molecules[j].atoms[i].pos[1] - system.molecules[j].com[1],
                system.molecules[j].atoms[i].pos[2] - system.molecules[j].com[2],
                0, system.molecules[j].ang_pos[0] - prevangpos[0] );
            for (n=0; n<3; n++)
              system.molecules[j].atoms[i].pos[n] = rotatedx[n] + system.molecules[j].com[n];

            // ROTATE IN Y
            double* rotatedy = rotatePointRadians(system,
                system.molecules[j].atoms[i].pos[0] - system.molecules[j].com[0],
                system.molecules[j].atoms[i].pos[1] - system.molecules[j].com[1],
                system.molecules[j].atoms[i].pos[2] - system.molecules[j].com[2],
                1, system.molecules[j].ang_pos[1] - prevangpos[1] );
            for (n=0; n<3; n++)
              system.molecules[j].atoms[i].pos[n] = rotatedy[n] + system.molecules[j].com[n];

            // ROTATE IN Z
            double* rotatedz = rotatePointRadians(system,
                system.molecules[j].atoms[i].pos[0] - system.molecules[j].com[0],
                system.molecules[j].atoms[i].pos[1] - system.molecules[j].com[1],
                system.molecules[j].atoms[i].pos[2] - system.molecules[j].com[2],
                2, system.molecules[j].ang_pos[2] - prevangpos[2] );
            for (n=0; n<3; n++)
              system.molecules[j].atoms[i].pos[n] = rotatedz[n] + system.molecules[j].com[n];
          } // end loop over atoms i
        } // end if rotations allowed and >1 atom
      } // end if movable molecule
    } // end for molecules j
  } // end if molecular motion
  // if atomic/flexible motion
  else if (system.constants.md_mode == MD_ATOMIC || system.constants.md_mode == MD_FLEXIBLE) {
    for (i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) continue;
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        system.molecules[i].atoms[j].calc_pos_VV_NH(dt, system.constants.lagrange_multiplier);
      }
    }
  }
  // flexible "frozen" (MOF) atoms integration
  if (system.constants.flexible_frozen) {
    // ASSUMES THERE IS ONLY ONE "FROZEN" (MOF) MOLECULE
    for (i=0; i<system.molecules[0].atoms.size(); i++) {
      system.molecules[0].atoms[i].calc_pos_VV_NH(dt, system.constants.lagrange_multiplier);
    }
  }
  // end if frozen (MOF) is flexible
}

void velocity_VV_NH_final(System &system) {
  // the last step in velocity verlet for Nose Hoover thermostat
  unsigned int i,j;
  double dt = system.constants.md_dt;
  if (system.constants.md_mode==MD_MOLECULAR) { // rigid molecules
    for (i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) continue;
      system.molecules[i].calc_vel_VV_NH_final(dt,system.constants.lagrange_multiplier);
    }
  } else { // atomic/flexible systems
    for (i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen && !system.constants.flexible_frozen) continue;
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        system.molecules[i].atoms[j].calc_vel_VV_NH_final(dt,system.constants.lagrange_multiplier);
      }
    }
  }
}


void doPBCcheck(System &system) {
  unsigned int j;
  if (system.constants.md_pbc && system.constants.md_translations) {
    for (j=0; j<system.molecules.size(); j++) {
      if (!system.molecules[j].frozen) {
        checkInTheBox(system,j); // also computes COM
      } // end if movable
    } // end loop j molecules
  } // end if PBC
}

void updateLM(System &system, int s) {
  unsigned int i,j;
  double dt=system.constants.md_dt;
  double dof = system.constants.DOF; // computed in main()
  double Q = system.constants.NH_Q;  // units Kfs^2. http://www.courses.physics.helsinki.fi/fys/moldyn/lectures/L5.pdf
  double chunk = 0.5*dof*system.constants.temp; // in K. 1/2 per DOF
  double dto2q = 0.5*dt/Q; // units 1/(K*fs)
  double mv2sum=0;
  if (s==0) { // first half step (i.e. use the original v(t))
    if (system.constants.md_mode==MD_MOLECULAR) { // rigid molecules
      for (i=0; i<system.molecules.size(); i++) {
        mv2sum += system.molecules[i].mass * dddotprod(system.molecules[i].ov,system.molecules[i].ov);
      }
    } else { // atomic/flexible systems
      for (i=0; i<system.molecules.size(); i++) {
        for (j=0; j<system.molecules[i].atoms.size(); j++) {
          mv2sum += system.molecules[i].atoms[j].mass * dddotprod(system.molecules[i].atoms[j].ov, system.molecules[i].atoms[j].ov);
        }
      }
    }
  } else if (s==1) { // next to full dt step (i.e. use the updated v(t+dt/2))
    if (system.constants.md_mode==MD_MOLECULAR) { // rigid molecules
      for (i=0; i<system.molecules.size(); i++) {
        mv2sum += system.molecules[i].mass * dddotprod(system.molecules[i].vel,system.molecules[i].vel);
      }
    } else { // atomic/flexible systems
      for (i=0; i<system.molecules.size(); i++) {
        for (j=0; j<system.molecules[i].atoms.size(); j++) {
          mv2sum += system.molecules[i].atoms[j].mass * dddotprod(system.molecules[i].atoms[j].vel, system.molecules[i].atoms[j].vel);
        }
      }
    }
  }
  mv2sum *= 0.5 * system.constants.reduced2K; // ,  0.5 mv^2. convert amu*A^2/fs^2 --> K

  system.constants.lagrange_multiplier += dto2q*(mv2sum - chunk); // so units are 1/fs
}



////////////////////////////////////////////////////////////////////////////////
// FILE 19/34: mixing.cpp
// RELATIVE PATH: mcmd-cuda/mixing.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

using namespace std;

// LENNARD-JONES
// ==================================
// Lorentz-Berthelot
double lj_lb_eps(double e1, double e2) {
  if (e1 != e2) return sqrt(e1*e2);
  else return e1;
}
double lj_lb_sig(double s1, double s2) {
  if (s1 != s2) return 0.5*(s1 + s2);
  else return s1;
}

// W-H and H are not being used now but code is provided for future use.

// Waldman-Hagler
double lj_wh_sig(double s1, double s2) {
  double si6 = s1;
  si6 *= si6*si6;
  si6 *= si6;

  double sj6 = s2;
  sj6 *= sj6*sj6;
  sj6 *= sj6;

  return pow(0.5*(si6+sj6), 1./6.);
}
double lj_wh_eps(double e1, double e2, double s1, double s2) {
  double si3 = s1*s1*s1;
  double sj3 = s2*s2*s2;
  double si6 = si3*si3;
  double sj6 = sj3*sj3;

  return sqrt(e1*e2) * 2.0*si3*sj3/(si6+sj6);
}

// Halgren
double lj_h_sig(double s1, double s2) {
  double si2 = s1*s1;
  double sj2 = s2*s2;
  return (si2*s1 + sj2*s2)/(si2 + sj2);
}
double lj_h_eps(double e1, double e2) {
  return 4*e1*e2 / pow(sqrt(e1) + sqrt(e2), 2);
}



// TANG TOENNIES
// =======================================
double tt_sigma(double sigi, double sigj) {
  return 0.5*(sigi + sigj);
}
double tt_b(double bi, double bj) {
  return 2.0*bi*bj/(bi + bj);
}
double tt_c6(double c6i, double c6j) {
  return sqrt(c6i*c6j)*0.021958709/(3.166811429*0.000001); // Convert H*Bohr^6 to K*Angstrom^6, etc
}
double tt_c8(double c8i, double c8j) {
  return sqrt(c8i*c8j)*0.0061490647/(3.166811429*0.000001); // Convert H*Bohr^6 to K*Angstrom^6, etc
}
double tt_c10(double c6, double c8) {
  if (c6 != 0 && c8 != 0)
    return 49./40.*c8*c8/c6;
  else
    return 0.0;
}





////////////////////////////////////////////////////////////////////////////////
// FILE 20/34: moves.cpp
// RELATIVE PATH: mcmd-cuda/moves.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

// for debuggin
void printEnergies(System &system) {
  int debug=0;
  if (debug) {
    printf("rd: %f es: %f pol: %f tot: %f\n", system.stats.rd.value, system.stats.es.value, system.stats.polar.value, system.stats.potential.value);
  }
}

int getRandomMovableMolecule(System &system) {
  // re-do list of movable IDs only if uVT (the vector is defined in main.cpp)
  if (system.constants.ensemble == ENSEMBLE_UVT) {
    system.stats.movids.clear();
    // get a list of movable IDs
    for (int i=0; i<system.molecules.size(); i++)
      if (!system.molecules[i].frozen)
        system.stats.movids.push_back(i);
  }
  // get random id
  return system.stats.movids[floor(getrand()*(double)system.stats.count_movables)];
}

void translate(System &system, int molid) {
  double randx,randy,randz;
  randx = system.constants.displace_factor * (getrand()*2-1);
  randy = system.constants.displace_factor * (getrand()*2-1);
  randz = system.constants.displace_factor * (getrand()*2-1);

  system.molecules[molid].com[0] += randx;
  system.molecules[molid].com[1] += randy;
  system.molecules[molid].com[2] += randz;

  for (int i=0; i<system.molecules[molid].atoms.size(); i++) {
    system.molecules[molid].atoms[i].pos[0] += randx;
    system.molecules[molid].atoms[i].pos[1] += randy;
    system.molecules[molid].atoms[i].pos[2] += randz;
  }
} // end translate()

void rotate(System &system, int molid) {
  system.checkpoint("doing a rotation move.");
  double com[3], randangle;
  int DIM, i, n;

  for (DIM=0; DIM<3; DIM++) { // 3 planes of rotation
    // 1) GET RANDOM ANGLE
    randangle = system.constants.rotate_angle_factor*getrand();

    // 2) SAVE CURRENT COM
    for (n=0; n<3; n++) com[n] = system.molecules[molid].com[n];

    // 3) MOVE MOLECULE TO ORIGIN TEMPORARILY
    for (i=0; i<system.molecules[molid].atoms.size(); i++) {
      for (n=0; n<3; n++) {
        system.molecules[molid].atoms[i].pos[n] -= com[n];
      }
    }

    // 4) ROTATE THE MOLECULE ABOUT ORIGIN IN ALL 3 DIMS
    for (i=0; i<system.molecules[molid].atoms.size(); i++) {
      double* rotated = rotatePoint(system, system.molecules[molid].atoms[i].pos[0], system.molecules[molid].atoms[i].pos[1], system.molecules[molid].atoms[i].pos[2], DIM, randangle);
      system.molecules[molid].atoms[i].pos[0] = rotated[0];
      system.molecules[molid].atoms[i].pos[1] = rotated[1];
      system.molecules[molid].atoms[i].pos[2] = rotated[2];
    } // end for i

    // 5) MOVE MOLECULE BACK TO COM POSITION, BUT ROTATED
    for (i=0; i<system.molecules[molid].atoms.size(); i++)
      for (n=0; n<3; n++)
        system.molecules[molid].atoms[i].pos[n] += com[n];

  } // end 3D
} // end rotate();


/* (RE)DEFINE THE BOX LENGTHS */
void defineBox(System &system) { // takes input in A
  // easy 90 90 90 systems
  if (system.pbc.alpha == 90 && system.pbc.beta == 90 && system.pbc.gamma == 90) {
    // assumes x_length, y_length, z_length are defined already in system.
    // i.e. the volume-change function does that before calling this function

    system.pbc.basis[0][0] = system.pbc.x_length;
    system.pbc.basis[1][1] = system.pbc.y_length;
    system.pbc.basis[2][2] = system.pbc.z_length;

    system.pbc.x_max = system.pbc.x_length/2.0;
    system.pbc.x_min = -system.pbc.x_max;
    system.pbc.y_max = system.pbc.y_length/2.0;
    system.pbc.y_min = -system.pbc.y_max;
    system.pbc.z_max = system.pbc.z_length/2.0;
    system.pbc.z_min = -system.pbc.z_max;

    system.pbc.calcVolume();
    system.pbc.calcRecip();
    system.pbc.calcCutoff();
    system.constants.ewald_alpha = 3.5/system.pbc.cutoff; // update ewald_alpha if we have a vol change
    // no need for vertices and planes for 90/90/90

  }
  // universal definitions
  else {
    // this could forseeably be a problem if, for some weird reason, someone wants to do NPT with a weird box.
    system.pbc.calcVolume();
    system.pbc.calcRecip();
    system.pbc.calcCutoff();
    system.constants.ewald_alpha = 3.5/system.pbc.cutoff;
    system.pbc.calcBoxVertices();
    system.pbc.calcPlanes();
  }
}

/* CHANGE VOLUME OF SYSTEM BY BOLTZMANN PROB -- FOR NPT */
void changeVolumeMove(System &system) {
  system.stats.volume_attempts++;
  // generate small random distance change for volume adjustment
  double ranf = getrand();  // for boltz check
  double ranv = getrand(); // for volume change
  double old_energy, new_energy;
  double new_com[3], old_com[3], delta_pos[3];
  int i,j,n;

  old_energy=system.stats.potential.value; //getTotalPotential(system);

  system.pbc.old_volume = system.pbc.volume;

  // change the volume to test new energy.
  double new_volume = exp(log(system.pbc.volume) + (ranv-0.5)*system.constants.volume_change);// mpmc default = 2.5
  double basis_scale_factor = pow(new_volume/system.pbc.volume, 1.0/3.0);
  system.pbc.x_length *= basis_scale_factor;
  system.pbc.y_length *= basis_scale_factor;
  system.pbc.z_length *= basis_scale_factor;
  defineBox(system);

  // scale molecule positions
  for (i=0; i<system.molecules.size(); i++) {
    for (n=0; n<3; n++) {
      old_com[n] = system.molecules[i].com[n];
      new_com[n] = system.molecules[i].com[n]*basis_scale_factor;
      delta_pos[n] = new_com[n] - old_com[n];
    }
    // move atoms one by one
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      for (n=0; n<3; n++) {
        system.molecules[i].atoms[j].pos[n] += delta_pos[n];
      }
    }
    system.molecules[i].calc_center_of_mass();
  }

  new_energy=getTotalPotential(system);

  double boltzmann_factor = get_boltzmann_factor(system, old_energy, new_energy, MOVETYPE_VOLUME);

  if (ranf < boltzmann_factor && system.constants.iter_success == 0) {
    // accept move
    system.stats.volume_change_accepts++;
    system.stats.MCmoveAccepted = true;
    printEnergies(system);
  } else {
    system.constants.iter_success = 0;
    // reject move (move volume back)
    system.pbc.x_length /= basis_scale_factor;
    system.pbc.y_length /= basis_scale_factor;
    system.pbc.z_length /= basis_scale_factor;
    defineBox(system);

    // move molecules back
    for (i=0; i<system.molecules.size(); i++) {
      for (n=0; n<3; n++) {
        old_com[n] = system.molecules[i].com[n];
        new_com[n] = system.molecules[i].com[n]/basis_scale_factor;
        delta_pos[n] = new_com[n] - old_com[n];
      }
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        for (n=0; n<3; n++)
          system.molecules[i].atoms[j].pos[n] += delta_pos[n];
      }
      system.molecules[i].calc_center_of_mass();
    }
  }
}


/* ADD A MOLECULE */
void addMolecule(System &system) {
  system.checkpoint("starting addMolecule");
  system.stats.insert_attempts++;
  int protoid;

  // get current energy.
  double old_potential = system.stats.potential.value; //getTotalPotential(system);

  // select a random prototype molecule
  if (system.proto.size() == 1) protoid=0;
  else {
    protoid = (rand() % (int)(system.proto.size()));
  }
  system.molecules.push_back(system.proto[protoid]);
  system.constants.currentprotoid = protoid; // for getting boltz factor later.
  system.stats.count_movables += 1;

  //id in vector INDEX. .ID is PDB ID
  int last_molecule_id = (int)system.molecules.size()-1;
  system.molecules[last_molecule_id].PDBID = system.molecules[last_molecule_id -1].PDBID + 1; // .PDBID is the last one +1
  int last_molecule_PDBID = system.molecules[last_molecule_id].PDBID;

  // set mol_id variable on individual atoms
  for (int i=0; i<system.molecules[last_molecule_id].atoms.size(); i++) {
    system.molecules[last_molecule_id].atoms[i].mol_PDBID = last_molecule_PDBID;
    system.molecules[last_molecule_id].atoms[i].PDBID = system.constants.total_atoms + 1;
    system.constants.total_atoms += 1;
  }

  // for random placement in the unit cell
  double randn[3];
  int p,q; //,n;
  double move[3];
  for (p=0; p<3; p++)
    randn[p] = 0.5 - getrand();
  for (p=0; p<3; p++) {
    move[p]=0;
    for (q=0; q<3; q++)
      move[p] += system.pbc.basis[q][p]*randn[q];
  }

  // translate the new molecule's atoms to random place.
  for (int i=0; i<system.molecules[last_molecule_id].atoms.size(); i++) {
    for (int n=0; n<3; n++)
      system.molecules[last_molecule_id].atoms[i].pos[n] += move[n];
  }

  // rotate the molecule here by random amount.
  rotate(system, last_molecule_id);

  // **IMPORTANT: MAKE SURE THE MOLECULE IS IN THE BOX**
  checkInTheBox(system, last_molecule_id);

  // FULLY DONE ADDING MOLECULE TO SYSTEM IN PLACE. NOW GET NEW ENERGY
  double new_potential = getTotalPotential(system);

  // BOLTZMANN ACCEPT OR REJECT
  double boltz_factor = get_boltzmann_factor(system, old_potential, new_potential, MOVETYPE_INSERT);

  double ranf = getrand();
  if (ranf < boltz_factor && system.constants.iter_success ==0) {
    system.stats.insert_accepts++; //accept (keeps new molecule)
    system.stats.MCmoveAccepted = true;
    if (system.constants.mode == "md") {
      system.molecules[last_molecule_id].calc_inertia(); // need this for MD
    }
    printEnergies(system);
  } else {
    system.constants.iter_success = 0;
    // remove the new molecule.
    system.molecules.pop_back();
    system.constants.total_atoms -= (int)system.proto[protoid].atoms.size();
    system.stats.count_movables--;
  }
  system.checkpoint("done with addMolecule");
}


/* REMOVE A MOLECULE */
void removeMolecule(System &system) {
  system.checkpoint("starting removeMolecule");

  if (system.stats.count_movables == 0 ||
      (system.constants.no_zero_option && system.stats.count_movables == 1)) {
    return; // skip if no molecules are there to be removed, or if 1 left and no-zero option on.
  }
  system.stats.remove_attempts++;

  // get original energy.
  double old_potential = system.stats.potential.value; //getTotalPotential(system);

  system.checkpoint("getting random movable.");
  int randm = getRandomMovableMolecule(system);
  system.checkpoint("random movable selected.");

  // save a copy of this moleucule.
  Molecule tmp_molecule = system.molecules[randm];

  // delete the molecule
  system.molecules.erase(system.molecules.begin() + randm);
  system.stats.count_movables--;
  system.constants.total_atoms -= tmp_molecule.atoms.size(); //(int)system.proto[protoid].atoms.size();

  // get new energy
  double new_potential = getTotalPotential(system);

  // calculate BOLTZMANN FACTOR
  double boltz_factor = get_boltzmann_factor(system, old_potential, new_potential, MOVETYPE_REMOVE);

  // accept or reject
  double ranf = getrand();
  if (ranf < boltz_factor && system.constants.iter_success == 0) {
    system.stats.remove_accepts++;
    system.stats.MCmoveAccepted = true;
    printEnergies(system);
  } else {
    system.constants.iter_success = 0;
    // put the molecule back.
    system.molecules.push_back(tmp_molecule);
    system.constants.total_atoms += tmp_molecule.atoms.size(); //(int)system.proto.atoms.size();
    system.stats.count_movables++;
  }   // end boltz accept/reject
}


/* DISPLACE (TRANSLATE AND ROTATE) */
void displaceMolecule(System &system) {
  double tmpcom[3], d[3]; //, rsq;

  if (system.stats.count_movables == 0) return; // skip if no sorbate molecules are in the cell.
  system.stats.displace_attempts++;
  int randm = getRandomMovableMolecule(system);
  system.checkpoint("Got the random molecule.");

  for (int n=0; n<3; n++) tmpcom[n] = system.molecules[randm].com[n];

  double old_V=0.0;
  double new_V=0.0;

  // first calculate the system's current potential energy
  old_V = system.stats.potential.value; //getTotalPotential(system);

  // save a temporary copy of molecule to go back if needed
  Molecule tmp_molecule = system.molecules[randm];

  // do rotation AND translation
  // TRANSLATE
  system.checkpoint("doing translate move.");
  translate(system, randm);
  // ROTATION
  if (system.molecules[randm].atoms.size() > 1 && system.constants.rotate_option) { // try rotation
    rotate(system, randm);
  } // end rotation option

  // check P.B.C. (move the molecule back in the box if needed)
  checkInTheBox(system, randm);

  new_V = getTotalPotential(system);

  // now accept or reject the move based on Boltzmann probability
  double boltzmann_factor = get_boltzmann_factor(system, old_V, new_V, MOVETYPE_DISPLACE);

  // make ranf for probability pick
  double ranf = getrand(); // a value between 0 and 1

  // apply selection Frenkel Smit p. 30
  if (ranf < boltzmann_factor && system.constants.iter_success == 0) {
    system.stats.displace_accepts++;
    system.stats.MCmoveAccepted = true;

    // for MC efficiency measurement (Frenkel p44)
    for (int n=0; n<3; n++) d[n] = (system.molecules[randm].com[n] - tmpcom[n]);
    system.stats.MCeffRsq += dddotprod(d, d);

    printEnergies(system);

  } // end accept
  else {
    system.constants.iter_success =0;
    // reject for whole molecule
    for (int i=0; i<system.molecules[randm].atoms.size(); i++) {
      for (int n=0; n<3; n++) {
        system.molecules[randm].atoms[i].pos[n] = tmp_molecule.atoms[i].pos[n];
      }
    }
    system.molecules[randm].calc_center_of_mass();
  } // end reject
}



////////////////////////////////////////////////////////////////////////////////
// FILE 21/34: observables.cpp
// RELATIVE PATH: mcmd-cuda/observables.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <cmath>
#include <stdlib.h>
#include <string>
#include <string.h>

using namespace std;

/* these calculations are only a select few
   most calculations are performed within averages.cpp
   e.g. kinetic energy, diffusion, Cv, etc.
   */

double calcTemperature(System &system, int * N_local, double * v2_sum) {
  // returns the whole system temperature
  // get Temperature. Frenkel p64 and p84
  // each sorbate has its own contribution to total T,
  // scaled by representation N_sorb/N_total
  // TODO --- integrate the movable MOF temperature here by its D.O.F.
  double T=0;

  if (system.constants.md_mode == MD_MOLECULAR) {
    double dof_total = 0;
    for (unsigned int z=0; z<system.proto.size(); z++) {
      if (N_local[z] < 1) continue; // no contribution from N=0 sorbates
      double Tcontrib = 1e10*v2_sum[z]*system.proto[z].mass*system.constants.amu2kg/N_local[z]/system.proto[z].dof/system.constants.kb;
      Tcontrib *= ((double)N_local[z]/system.stats.count_movables); // ratio of this type N to total N
      T += Tcontrib;
      dof_total += system.proto[z].dof * N_local[z];
    }
    if (system.constants.ensemble==ENSEMBLE_NVT && system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER)
      T *= (dof_total)/(dof_total+1.); // there is 1 extra DOF for NH thermostat.
  }
  else if (system.constants.md_mode == MD_FLEXIBLE || system.constants.md_mode == MD_ATOMIC) {
    double mv2_sum=0;
    double v2=0;
    unsigned int dof=0;
    double N = (system.constants.flexible_frozen ? system.constants.total_atoms : system.constants.total_atoms - system.stats.count_frozens);
    for (unsigned int i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen && !system.constants.flexible_frozen) continue;
      for (unsigned int j=0; j<system.molecules[i].atoms.size(); j++) {
        v2 = dddotprod(system.molecules[i].atoms[j].vel, system.molecules[i].atoms[j].vel);
        mv2_sum += system.molecules[i].atoms[j].mass*system.constants.amu2kg*v2;
      }
    }
    dof = N*3.0 - 3.0; // - (int)system.constants.uniqueBonds.size();
    T = 1e10*mv2_sum/(double)dof/system.constants.kb;
    if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type==THERMOSTAT_NOSEHOOVER)
      T *= dof/(dof+1.0); // there is 1 extra DOF for NH thermostat.
  }
  // temperature from the MOF itself (???)
  /*
     if (system.constants.flexible_frozen) {
     double v2=0.; // vx^2 + vy^2 + vz^2
     for (int j=0;j<system.molecules[0].atoms.size();j++) {
     for (int n=0;n<3;n++)
     v2 += system.molecules[0].atoms[j].vel[n]*system.molecules[0].atoms[j].vel[n];
// assume DOF of the atom is 3.0
// TODO :::: address DOF exactly for the whole system
double Tcontrib = 1e10*v2*system.molecules[0].atoms[j].m/1.0/3.0/system.constants.kb;
Tcontrib /= system.stats.count_frozens;
T += Tcontrib;
}
}
*/
return T;
}

double calcPressureNVT(System &system) {
  double P=0;
  system.stats.fdotr_sum.value = system.constants.fdotr_sum;
  system.stats.fdotr_sum.calcNewStats();
  double V = system.stats.volume.value;
  int N = (system.constants.flexible_frozen ? system.constants.total_atoms : system.constants.total_atoms - system.stats.count_frozens);
  double rho = N/V;
  double T = system.constants.temp;

  P = rho*T + 1./(3.0*V)*system.stats.fdotr_sum.average;  // in K/A^3
  P *= system.constants.KA32ATM; // to atm
  return P;
}

double calcDOF(System &system) {
  int i;
  double dof=0;
  // molecular/rigid
  if (system.constants.md_mode == MD_MOLECULAR) {
    for (i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) continue;
      dof += system.molecules[i].dof;
    }
    if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type==THERMOSTAT_NOSEHOOVER)
      dof += 1.0;
    // atomic/flexible
  } else {
    double N = (system.constants.flexible_frozen ? system.constants.total_atoms : system.constants.total_atoms - system.stats.count_frozens);
    dof = 3.0*N - 3.0;
    if (system.constants.ensemble == ENSEMBLE_NVT && system.constants.thermostat_type==THERMOSTAT_NOSEHOOVER)
      dof += 1.0;
  }
  system.constants.DOF = dof;
  return dof;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 22/34: optimize.cpp
// RELATIVE PATH: mcmd-cuda/optimize.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>

using namespace std;

int pickRandomAtom(System &system) {
  return floor(getrand()*(double)system.molecules[0].atoms.size());
}

void perturbAtom(System &system, int i, double mf) {
  double rand[3] = {mf*(getrand()*2-1), mf*(getrand()*2-1), mf*(getrand()*2-1)}; // 3 vals from (-1 -> +1)*movefactor
  for (int n=0; n<3; n++)
    system.molecules[0].atoms[i].pos[n] += rand[n];
  return;
}

double move_factor(double energy, int N) {
  // a simple scalar modifier to the explorable volume for optimization
  // the move_factor scales down to 0 as energy approaches 0
  // thus we save some time optimizing by not trying dumb (big) moves
  // when energy is very low.
  // normalized by 10 kcal/mol per atom
  return 1.0 -exp(-energy*energy / (10.0*N*N)); // reverse bell-curve
}

void outputEnergies(System &system, int step, double Ef, double delta_E, double sec_per_step) {
  printf("==============================================================\n");
#ifndef WINDOWS
  printf("Optimization Step %i (%.4f sec/step) %s\nEnergy =         %f kcal/mol; \u0394E = %f kcal/mol; \n\n", step, sec_per_step, system.constants.atom_file.c_str(),  Ef * system.constants.kbk, delta_E * system.constants.kbk);
#else
  printf("Optimization Step %i (%.4f sec/step) %s\nEnergy =         %f kcal/mol; dE = %f kcal/mol; \n\n", step, sec_per_step, system.constants.atom_file.c_str(),  Ef * system.constants.kbk, delta_E * system.constants.kbk);
#endif
  printf("Bonds =          %f kcal/mol\nAngle-bends =    %f kcal/mol\nDihedrals =      %f kcal/mol\nIntramolec. LJ = %f kcal/mol\nIntramolec. ES = %f kcal/mol\n",
      system.stats.Ustretch.value * system.constants.kbk,
      system.stats.Uangles.value * system.constants.kbk,
      system.stats.Udihedrals.value * system.constants.kbk,
      system.stats.UintraLJ.value * system.constants.kbk,
      system.stats.UintraES.value * system.constants.kbk);
}

void printBondParameters(System &system) {
  // print out all the bonds
  printf("================================================================================\n");
  printf("Dynamically-found Bonds Summary:\n");
  printf("================================================================================\n");
  printf("bond-id :: mol-id :: atom1 :: atom2 ::  elements :: length   :: r_ij\n");
  for (int n=0; n<system.constants.uniqueBonds.size(); n++) {
    //printf("Atom %i (UFF: %s)\n", i, system.molecules[0].atoms[i].UFFlabel.c_str());
    int mol=system.constants.uniqueBonds[n].mol;
    int atom1=system.constants.uniqueBonds[n].atom1;
    int atom2=system.constants.uniqueBonds[n].atom2;
    double value = system.constants.uniqueBonds[n].value;
    double rij = system.constants.uniqueBonds[n].rij;
    printf("%7i :: %6i :: %5i :: %5i :: %4s%1s%4s :: %5f :: %5f\n",
        n,
        mol,
        atom1,
        atom2,
        system.molecules[mol].atoms[atom1].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom2].name.c_str(),
        value,
        rij
          );
  }
  // and angles
  printf("================================================================================\n");
  printf("Dynamically-found Angles Summary:\n");
  printf("================================================================================\n");
  printf("angle-id :: mol-id :: atom1 :: atom2 :: atom3 ::    elements    :: angle     :: theta_ijk\n");
  for (int n=0; n<system.constants.uniqueAngles.size(); n++) {
    int mol = system.constants.uniqueAngles[n].mol;
    int atom1= system.constants.uniqueAngles[n].atom1;
    int atom2 = system.constants.uniqueAngles[n].atom2;
    int atom3 = system.constants.uniqueAngles[n].atom3;
    double value = system.constants.uniqueAngles[n].value;
    double theta_ijk = system.constants.uniqueAngles[n].theta_ijk*180.0/M_PI;
    printf("%8i :: %6i :: %5i :: %5i :: %5i :: %4s%1s%4s%1s%4s :: %3.5f :: %3.5f\n", n,
        mol,
        atom1,
        atom2,
        atom3,
        system.molecules[mol].atoms[atom1].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom2].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom3].name.c_str(),
        value*180./M_PI,
        theta_ijk);
  }
  // and Dihedrals
  printf("================================================================================\n");
  printf("Dynamically-found Dihedrals Summary:\n");
  printf("================================================================================\n");
  printf("dihedral-id :: mol-id :: atom1 :: atom2 :: atom3 :: atom4 ::       elements      :: angle     :: phi_ijkl\n");
  for (int n=0; n<system.constants.uniqueDihedrals.size(); n++) {
    int mol = system.constants.uniqueDihedrals[n].mol;
    int atom1 = system.constants.uniqueDihedrals[n].atom1;
    int atom2 = system.constants.uniqueDihedrals[n].atom2;
    int atom3 = system.constants.uniqueDihedrals[n].atom3;
    int atom4 = system.constants.uniqueDihedrals[n].atom4;
    double value = system.constants.uniqueDihedrals[n].value;
    double phi_ijkl = system.constants.uniqueDihedrals[n].phi_ijkl*180.0/M_PI;
    printf("%11i :: %6i :: %5i :: %5i :: %5i :: %5i :: %4s%1s%4s%1s%4s%1s%4s :: %3.5f :: %3.5f\n", n,
        mol, atom1,atom2,atom3,atom4,
        system.molecules[mol].atoms[atom1].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom2].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom3].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom4].name.c_str(),
        value*180./M_PI, phi_ijkl);
  }

  // and Impropers
  printf("================================================================================\n");
  printf("Dynamically-found Impropers Summary:\n");
  printf("================================================================================\n");
  printf("improper-id :: mol-id :: atom1 :: atom2 :: atom3 :: atom4 ::       elements      :: angle \n");
  for (int n=0; n<system.constants.uniqueImpropers.size(); n++) {
    int mol = system.constants.uniqueImpropers[n].mol;
    int atom1 = system.constants.uniqueImpropers[n].atom1;
    int atom2 = system.constants.uniqueImpropers[n].atom2;
    int atom3 = system.constants.uniqueImpropers[n].atom3;
    int atom4 = system.constants.uniqueImpropers[n].atom4;
    double value = system.constants.uniqueImpropers[n].value;
    printf("%11i :: %6i :: %5i :: %5i :: %5i :: %5i :: %4s%1s%4s%1s%4s%1s%4s :: %3.5f \n", n,
        mol, atom1,atom2,atom3,atom4,
        system.molecules[mol].atoms[atom1].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom2].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom3].name.c_str(),
        "-",
        system.molecules[mol].atoms[atom4].name.c_str(),
        value*180./M_PI);
  }


  printf("================================================================================\n");
  printf("Dynamically-found UFF atom-types:\n");
  printf("================================================================================\n");
  printf("mol-id :: atom-id :: element :: UFF-label :: num-bonds\n");
  int molecule_limit = 1;
  if (system.constants.md_mode == MD_FLEXIBLE) molecule_limit = system.molecules.size();
  for (int i=0; i<molecule_limit; i++) {
    if (system.molecules[i].frozen && system.constants.mode != "opt" && !system.constants.flexible_frozen && !system.constants.write_lammps) continue; // skip frozens if not optimization mode
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      printf("%6i :: %7i :: %7s :: %9s :: %9i\n",
          i, j,
          system.molecules[i].atoms[j].name.c_str(),
          system.molecules[i].atoms[j].UFFlabel.c_str(),
          (int)system.molecules[i].atoms[j].bonds.size());
    }
  }
  printf("================================================================================\n");

  printf("There are:\n %i atoms\n %i bonds\n %i angles\n %i dihedrals\n %i impropers\n %i LJ/ES qualified pairs.\n\n", system.constants.total_atoms, (int)system.constants.uniqueBonds.size(), (int)system.constants.uniqueAngles.size(), (int)system.constants.uniqueDihedrals.size(), (int)system.constants.uniqueImpropers.size(), (int)system.constants.uniqueLJNonBonds.size());
}

// Optimize the molecule (ID=0) via MM forcefield(s)
void optimize(System &system) {

  //int i;
  std::chrono::steady_clock::time_point begin_opt = std::chrono::steady_clock::now();

  printBondParameters(system);

  /* START OPTIMIZATION */
  int converged = 0;
  double error_tolerance = system.constants.opt_error;
  int step_limit = system.constants.opt_step_limit; //100;
  double Ef = totalBondedEnergy(system);
  double Ei;
  double delta_E;
  double tmp_pos[3] = {0,0,0};
  int randatom;
  int step=0;
  writeXYZ(system, system.constants.output_traj, 0, step, 0, 0);

  int optmode = system.constants.opt_mode;
  if (optmode == OPTIMIZE_SD)
    printf("STEEPEST DESCENT STRUCTURE OPTIMIZATION\n");
  else if (optmode == OPTIMIZE_MC)
    printf("MONTE CARLO STRUCTURE OPTIMIZATION\n");

  outputEnergies(system, 0, Ef, 0, 0);

  // Monte Carlo sytle opt.
  if (optmode == OPTIMIZE_MC) {
    int N = (int)system.molecules[0].atoms.size();
    while (!converged) {
      Ei = Ef;

      // select random atom and perturb it.
      randatom = pickRandomAtom(system);
      for (int n=0; n<3; n++) tmp_pos[n] = system.molecules[0].atoms[randatom].pos[n];
      perturbAtom(system, randatom, move_factor(Ei, N));

      // get new energy
      Ef = totalBondedEnergy(system);
      delta_E = Ef - Ei;


      if (delta_E < 0) { // allow some positives a la Monte Carlo
        // accept
        step++;
        writeXYZ(system, system.constants.output_traj, 0, step, 0, 0);

        std::chrono::steady_clock::time_point end= std::chrono::steady_clock::now();
        double time_elapsed = (std::chrono::duration_cast<std::chrono::microseconds>(end - begin_opt).count()) /1000000.0;
        double sec_per_step = time_elapsed/step;

        outputEnergies(system, step, Ef, delta_E, sec_per_step);
        if (fabs(delta_E) < error_tolerance && delta_E!=0) {
          printf("Finished with energy = %f kcal/mol \n", Ef * system.constants.kbk);
          converged=1;
        }
      } else {
        // reject
        for (int n=0; n<3; n++) system.molecules[0].atoms[randatom].pos[n] = tmp_pos[n];
      }

      // check max-steps convergence
      if (step >= step_limit) {
        printf("Finished with energy = %f kcal/mol \n", Ef * system.constants.kbk);
        converged=1;
      }

    } // end while loop for convergence
  } // end MC style opt

  // steepest desent (follow the negative gradient)
  else if (optmode == OPTIMIZE_SD) {
    const double move_factor = 0.02;
    double grad_mag=0;
    while (!converged) {
      Ei = Ef;
      // re-initialize gradient
      for (int i=0; i<system.molecules[0].atoms.size(); i++)
        for (int n=0; n<3; n++)
          system.molecules[0].atoms[i].force[n]=0;

      //printf("COMPUTING GRADIENTS...\n");
      // compute the gradients
      if (system.constants.opt_bonds)
        morse_gradient(system);
      if (system.constants.opt_angles)
        angle_bend_gradient(system);
      if (system.constants.opt_dihedrals)
        torsions_gradient(system);
      if (system.constants.opt_LJ)
        LJ_intramolec_gradient(system);
      if (system.constants.opt_ES)
        ES_intramolec_gradient(system);

      grad_mag = 0;
      // get gradient magnitude
      for (int i=0; i<system.molecules[0].atoms.size(); i++) {
        for (int n=0; n<3; n++) {
          //printf("gradient %i[%i] = %f\n", i,n, system.molecules[0].atoms[i].force[n]);
          grad_mag += system.molecules[0].atoms[i].force[n]*system.molecules[0].atoms[i].force[n];
        }
      }
      grad_mag = sqrt(grad_mag);
      //printf("Gradient magnitude: %f\n", grad_mag);

      // move the atoms by their (negative!) gradients
      // normalized by the gradient magnitude
      for (int i=0; i<system.molecules[0].atoms.size(); i++)
        for (int n=0; n<3; n++)
          system.molecules[0].atoms[i].pos[n] += move_factor/grad_mag * system.molecules[0].atoms[i].force[n];

      Ef = totalBondedEnergy(system);
      delta_E = Ef - Ei;

      step++;
      writeXYZ(system, system.constants.output_traj, step, step, 0, 0);
      std::chrono::steady_clock::time_point end= std::chrono::steady_clock::now();
      double time_elapsed = (std::chrono::duration_cast<std::chrono::microseconds>(end - begin_opt).count()) /1000000.0;
      double sec_per_step = time_elapsed/step;
      outputEnergies(system, step, Ef, delta_E, sec_per_step);

      if ((fabs(delta_E) < error_tolerance && delta_E!=0) || step >= step_limit) {
        printf("Finished with energy = %f kcal/mol \n", Ef * system.constants.kbk);
        converged=1;
      }
    }
  }
} // end optimize



////////////////////////////////////////////////////////////////////////////////
// FILE 23/34: pairs.cpp
// RELATIVE PATH: mcmd-cuda/pairs.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <vector>

using namespace std;

void make_pairs(System &system) {
  int i,j,k,l,p; //,q,r;
  int molsize = (int)system.molecules.size();
  int frozenatoms = system.stats.count_frozens;

  if (system.stats.MCstep == 0 || system.constants.ensemble != ENSEMBLE_NVT) {
    // (re-)set up sizes for 4D array
    system.pairs.resize(molsize);
    for (i=0; i<molsize; ++i) {
      system.pairs[i].resize(frozenatoms);
      for (j=0; j< frozenatoms; ++j) {
        system.pairs[i][j].resize(molsize);
        for (k=0; k<molsize; ++k) {
          system.pairs[i][j][k].resize(frozenatoms);
        }
      }
    }
  }
  // done resizing distarray.

  // gets all the needed pairwise distances for the entire system in one shot.
  for (i=0; i<molsize; i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      for (k=i; k<molsize; k++) {
        for (l=0; l<system.molecules[k].atoms.size(); l++) {
          if (i==k && j==l) continue; // always skip self-atom distance
          if (system.molecules[i].frozen && system.molecules[k].frozen) continue; // I don't think I ever use frozen-pair distances.
          double *distances = getDistanceXYZ(system, i,j,k,l);
          double r = distances[3];
          system.pairs[i][j][k][l].r = r;
          for (p=0; p<3; p++) system.pairs[i][j][k][l].d[p] = distances[p];

          if (r != system.pairs[i][j][k][l].prev_r) {
            // mark for recalculate
            system.pairs[i][j][k][l].recalculate = 1;
          } else {
            system.pairs[i][j][k][l].recalculate = 0;
            system.pairs[i][j][k][l].prev_r = r;
            for (p=0; p<3; p++) system.pairs[i][j][k][l].prev_d[p] = distances[p];
          }
          //printf("system.dist.distarray[%i][%i][%i][%i] = %f\n", i,j,k,l, system.dist.distarray[i][j][k][l]);
        }
      }
    }
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 24/34: polar.cpp
// RELATIVE PATH: mcmd-cuda/polar.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>

#include "thole_iterative.cpp"
#ifdef OMP
#include "thole_iterative_omp.cpp"
#endif

#define OneOverSqrtPi 0.56418958354

using namespace std;

void makeAtomMap(System &system) {
  //int count =0;
  int i,j;
  // delete all elements from the atommap!! (i wasn't doing this before. This was the bug)
  system.atommap.clear();

  vector<int> local = vector<int>(2);
  //int v[2];
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      local = {i,j};
      system.atommap.push_back(local);

      //printf("system.atommap[%i] = {%i,%i}\n", count, system.atommap[count][0], system.atommap[count][1]);
      //  count++;
    }
  }
  //printf("SIZE OF ATOM MAP: %i\n", (int)system.atommap.size());
  return;
}

void print_matrix(System &system, int N, double **matrix) {
  int i,j;
  printf("\n");
  for (i=0; i<N; i++) {
    for (j=0; j<N; j++) {
      printf("%.3f ", matrix[i][j]);
    }
    printf("\n");
  }
  printf("\n");

  /* This is for the 1/2 A-matrix, deactivated for now.
  // NEW ***
  int blocksize=3, inc=0;
  printf("\n");
  for (i=0; i<N; i++) {
  for (j=0; j<blocksize; j++) {
  printf("%.3f ", matrix[i][j]);
  }
  printf("\n");
  inc++;
  if (inc%3==0) blocksize+=3;
  }
  */
}

void zero_out_amatrix(System &system, int N) {
  int i,j;
  // half matrix
  if (!system.constants.full_A_matrix_option) {
    int blocksize=3, inc=0;
    for (i=0; i<3*N; i++) {
      for (j=0; j<blocksize; j++) {
        system.constants.A_matrix[i][j] = 0;
      }
      inc++;
      if (inc%3==0) blocksize+=3;
    }
    // full matrix
  } else {
    for (i=0; i<3*N; i++) {
      for (j=0; j<3*N; j++) {
        system.constants.A_matrix_full[i][j]=0;
      }
    }
  }
  return;
}

double get_dipole_rrms (System &system) {
  double N, dipole_rrms;
  dipole_rrms = N = 0;
  int i,j;
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      //if (isfinite(system.molecules[i].atoms[j].dipole_rrms))
      if (system.molecules[i].atoms[j].dipole_rrms != system.molecules[i].atoms[j].dipole_rrms)
        dipole_rrms += system.molecules[i].atoms[j].dipole_rrms;
      N++;
    }
  }

  return dipole_rrms / N;
}

/* for uvt runs, resize the A matrix */
void thole_resize_matrices(System &system) {

  int i, N, dN, oldN;

  //just make the atom map of indices no matter what.
  // for whatever reason things get buggy when I try to
  // minimize calls to this function. It's not expensive anyway.
  makeAtomMap(system);

  /* determine how the number of atoms has changed and realloc matrices */
  oldN = 3*system.last.thole_total_atoms; //will be set to zero if first time called
  system.last.thole_total_atoms = system.constants.total_atoms;
  N = 3*system.last.thole_total_atoms;
  dN = N-oldN;

  //printf("oldN: %i     N: %i     dN: %i\n",oldN,N,dN);

  if(!dN) {
    return;
  }

  // 1/2 matrix
  if (!system.constants.full_A_matrix_option) {
    for (i=0; i< oldN; i++) free(system.constants.A_matrix[i]);
    free(system.constants.A_matrix);
    system.constants.A_matrix = (double **) calloc(N, sizeof(double*));
    int blocksize=3, inc=0;
    for (i=0; i<N; i++) {
      system.constants.A_matrix[i] = (double *) malloc(blocksize*sizeof(double));
      inc++;
      if (inc%3==0) blocksize+=3;
    }
    // full matrix
  } else {
    for (i=0; i<oldN; i++) free(system.constants.A_matrix_full[i]);
    free(system.constants.A_matrix_full);
    system.constants.A_matrix_full = (double **) calloc(N, sizeof(double*));
    for (i=0; i<N; i++) {
      system.constants.A_matrix_full[i] = (double *) malloc(N*sizeof(double));
    }
  }
  return;
}

/* calculate the dipole field tensor */
void thole_amatrix(System &system) {

  int i, j, ii, jj, N, p, q;
  int w, x, y, z;
  double damp1=0, damp2=0; //, wdamp1=0, wdamp2=0; // v, s; //, distancesp[3], rp;
  double r, r2, ir3, ir5, ir=0;
  const double rcut = system.pbc.cutoff;
  //const double rcut2=rcut*rcut;
  //const double rcut3=rcut2*rcut;
  const double l=system.constants.polar_damp;
  const double l2=l*l;
  const double l3=l2*l;
  double explr; //exp(-l*r)
  const double explrcut = exp(-l*rcut);
  const double MAXVALUE = 1.0e40;
  N = (int)system.constants.total_atoms;
  double rmin = 1.0e40;

  zero_out_amatrix(system,N);

  /* set the diagonal blocks */
  for(i = 0; i < N; i++) {
    ii = i*3;
    w = system.atommap[i][0];
    x = system.atommap[i][1];

    // 1/2 matrix
    if (!system.constants.full_A_matrix_option) {
      for (p=0; p<3; p++) {
        if (system.molecules[w].atoms[x].polar != 0.0)
          system.constants.A_matrix[ii+p][ii+p] = 1.0/system.molecules[w].atoms[x].polar;
        else
          system.constants.A_matrix[ii+p][ii+p] = MAXVALUE;
      }
      // full matrix
    } else {
      for (p=0; p<3; p++) {
        if (system.molecules[w].atoms[x].polar != 0.0)
          system.constants.A_matrix_full[ii+p][ii+p] = 1.0/system.molecules[w].atoms[x].polar;
        else
          system.constants.A_matrix_full[ii+p][ii+p] = MAXVALUE;
      }
    }

  }

  /* calculate each Tij tensor component for each dipole pair */
  for(i = 0; i < (N - 1); i++) {
    ii = i*3;
    w = system.atommap[i][0];
    x = system.atommap[i][1];
    for(j = (i + 1);  j < N; j++) {
      jj = j*3;
      y = system.atommap[j][0];
      z = system.atommap[j][1];

      //printf("i %i j %i ======= w %i x %i y %i z %i \n",i,j,w,x,y,z);

      double* distances = getDistanceXYZ(system, w,x,y,z);
      r = distances[3];

      if (r<rmin && (system.molecules[w].atoms[x].polar!=0 && system.molecules[y].atoms[z].polar!=0))
        rmin=r; // for ranking, later


      // this on-the-spot distance calculator works, but the new method
      // below does not work, even though everywhere else, it does...
      //rp = system.pairs[w][x][y][z].r;
      //for (int n=0;n<3;n++) distancesp[n] = system.pairs[w][x][y][z].d[n];
      r2 = r*r;

      //printf("r: %f; rp: %f\n", r, rp);

      //printf("distances: x %f y %f z %f r %f\n", distances[0], distances[1], distances[2], r);

      /* inverse displacements */
      if(r == 0.)
        ir3 = ir5 = MAXVALUE;
      else {
        ir = 1.0/r;
        ir3 = ir*ir*ir;
        ir5 = ir3*ir*ir;
      }

      //evaluate damping factors for tensor T
      explr = exp(-l*r);
      damp1 = 1.0 - explr*(0.5*l2*r2 + l*r + 1.0);
      damp2 = damp1 - explr*(l3*r2*r/6.0);

      /* Here, we can add the term for the dipole interaction tensor T,
       * for long-range "Full Ewald Polarization" (FEP)
       * given on pg 184112-4 of Keith: J. Chem. Phys. 139, 184112 (2013) */

      /* build the tensor */
      // 1/2 MATRIX
      if (!system.constants.full_A_matrix_option) {
        for (p=0; p<3; p++) {
          for (q=0; q<3; q++) {
            system.constants.A_matrix[jj+p][ii+q] = -3.0*distances[p]*distances[q]*damp2*ir5;
            // additional diagonal term
            if (p==q)
              system.constants.A_matrix[jj+p][ii+q] += damp1*ir3;
          }
        }
        // full matrix
      } else {
        for (p=0; p<3; p++) {
          for (q=0; q<3; q++) {
            system.constants.A_matrix_full[ii+p][jj+q] = -3.0 * distances[p]*distances[q] * damp2 * ir5;
            // additional diagonal term
            if (p==q)
              system.constants.A_matrix_full[ii+p][jj+q] += damp1*ir3;
          }
        }
      } // end full matrix

      // fill in other half of full matrix if app.
      if (system.constants.full_A_matrix_option) {
        for (p=0; p<3; p++) {
          for (q=0; q<3; q++) {
            system.constants.A_matrix_full[jj+p][ii+q] = system.constants.A_matrix_full[ii+p][jj+q];
          }
        }
      } // end full matrix
    } /* end j */
  } /* end i */

  system.constants.polar_rmin = rmin;
  return;
}

#ifdef OMP
/* OMP version -- A matrix solver */
void thole_amatrix_omp(System &system) {

  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();
  double rmin_all = 1e40; // big, to start.
  zero_out_amatrix(system,(int)system.constants.total_atoms);

  double start = omp_get_wtime();
#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    int i, j, ii, jj, N, p, q;
    int w, x, y, z;
    double damp1=0, damp2=0; //, wdamp1=0, wdamp2=0; // v, s; //, distancesp[3], rp;
    double r, r2, ir3, ir5, ir=0;
    const double rcut = system.pbc.cutoff;
    //const double rcut2=rcut*rcut;
    //const double rcut3=rcut2*rcut;
    const double l=system.constants.polar_damp;
    const double l2=l*l;
    const double l3=l2*l;
    double explr; //exp(-l*r)
    const double explrcut = exp(-l*rcut);
    const double MAXVALUE = 1.0e40;
    N = (int)system.constants.total_atoms;
    double rmin = 1.0e40;
    const int fao = system.constants.full_A_matrix_option;


    /* set the diagonal blocks */
    int counter=-1;
    for(i = 0; i < N; i++) {
      counter++;
      if ((counter + thread_id) % nthreads_local != 0) continue;
      ii = i*3;
      w = system.atommap[i][0];
      x = system.atommap[i][1];

      // 1/2 matrix
      if (!fao) {
        for (p=0; p<3; p++) {
          if (system.molecules[w].atoms[x].polar != 0.0)
            system.constants.A_matrix[ii+p][ii+p] = 1.0/system.molecules[w].atoms[x].polar;
          else
            system.constants.A_matrix[ii+p][ii+p] = MAXVALUE;
        }
        // full matrix
      } else {
        for (p=0; p<3; p++) {
          if (system.molecules[w].atoms[x].polar != 0.0)
            system.constants.A_matrix_full[ii+p][ii+p] = 1.0/system.molecules[w].atoms[x].polar;
          else
            system.constants.A_matrix_full[ii+p][ii+p] = MAXVALUE;
        }
      }

    }

    double rimg;
    double d[3],di[3],img[3],dimg[3];
    double ri,ri2;
    double tmpx[3];
    double b[3][3], rb[3][3];
    for (p=0; p<3; p++) {
      for (q=0; q<3; q++) {
        b[p][q] = system.pbc.basis[p][q];
        rb[p][q] = system.pbc.reciprocal_basis[p][q];
      }
    }

    /* calculate each Tij tensor component for each dipole pair */
    counter = -1;
    for(i = 0; i < (N - 1); i++) {
      counter++;
      if ((counter + thread_id) % nthreads_local != 0) continue;
      ii = i*3;
      w = system.atommap[i][0];
      x = system.atommap[i][1];
      for (int n=0; n<3; n++) tmpx[n] = system.molecules[w].atoms[x].pos[n];

      for(j = (i + 1);  j < N; j++) {
        jj = j*3;
        y = system.atommap[j][0];
        z = system.atommap[j][1];

        //printf("i %i j %i ======= w %i x %i y %i z %i \n",i,j,w,x,y,z);

        for (int n=0; n<3; n++) d[n] = tmpx[n] - system.molecules[y].atoms[z].pos[n];
        // images from reciprocal basis.
        for (p=0; p<3; p++) {
          img[p] = 0;
          for (q=0; q<3; q++) {
            img[p] += rb[q][p]*d[q];
          }
          img[p] = rint(img[p]);
        }
        // get d_image
        for (p=0; p<3; p++) {
          di[p]=0;
          for (q=0; q<3; q++) {
            di[p] += b[q][p]*img[q];
          }
        }
        // correct displacement
        for (p=0; p<3; p++)
          di[p] = d[p] - di[p];
        // pythagorean terms
        r2=0;
        ri2=0;
        for (p=0; p<3; p++) {
          r2 += d[p]*d[p];
          ri2 += di[p]*di[p];
        }
        r = sqrt(r2);
        ri = sqrt(ri2);
        if (ri != ri) {
          rimg = r;
          for (p=0; p<3; p++)
            dimg[p] = d[p];
        } else {
          rimg = ri;
          for (p=0; p<3; p++)
            dimg[p] = di[p];
        }
        for (int n=0; n<3; n++) d[n] = dimg[n];
        r = rimg;

        if (r<rmin && (system.molecules[w].atoms[x].polar!=0 && system.molecules[y].atoms[z].polar!=0))
          rmin=r; // for ranking, later


        // this on-the-spot distance calculator works, but the new method
        // below does not work, even though everywhere else, it does...
        //rp = system.pairs[w][x][y][z].r;
        //for (int n=0;n<3;n++) distancesp[n] = system.pairs[w][x][y][z].d[n];
        r2 = r*r;

        //printf("r: %f; rp: %f\n", r, rp);

        //printf("distances: x %f y %f z %f r %f\n", distances[0], distances[1], distances[2], r);

        /* inverse displacements */
        if(r == 0.)
          ir3 = ir5 = MAXVALUE;
        else {
          ir = 1.0/r;
          ir3 = ir*ir*ir;
          ir5 = ir3*ir*ir;
        }

        //evaluate damping factors for tensor T
        explr = exp(-l*r);
        damp1 = 1.0 - explr*(0.5*l2*r2 + l*r + 1.0);
        damp2 = damp1 - explr*(l3*r2*r/6.0);

        /* Here, we can add the term for the dipole interaction tensor T,
         * for long-range "Full Ewald Polarization" (FEP)
         * given on pg 184112-4 of Keith: J. Chem. Phys. 139, 184112 (2013) */

        /* build the tensor */
        // 1/2 MATRIX
        if (!fao) {
          for (p=0; p<3; p++) {
            for (q=0; q<3; q++) {
              system.constants.A_matrix[jj+p][ii+q] = -3.0*d[p]*d[q]*damp2*ir5;
              // additional diagonal term
              if (p==q)
                system.constants.A_matrix[jj+p][ii+q] += damp1*ir3;
            }
          }
          // full matrix
        } else {
          for (p=0; p<3; p++) {
            for (q=0; q<3; q++) {
              system.constants.A_matrix_full[ii+p][jj+q] = -3.0 * d[p]*d[q] * damp2 * ir5;
              // additional diagonal term
              if (p==q)
                system.constants.A_matrix_full[ii+p][jj+q] += damp1*ir3;
            }
          }
        } // end full matrix

        // fill in other half of full matrix if app.
        if (fao) {
          for (p=0; p<3; p++) {
            for (q=0; q<3; q++) {
              system.constants.A_matrix_full[jj+p][ii+q] = system.constants.A_matrix_full[ii+p][jj+q];
            }
          }
        } // end full matrix
      } /* end j */
    } /* end i */
    if (rmin < rmin_all) {
      rmin_all = rmin;
    }

  } // end OMP block
  double end=omp_get_wtime();
  // printf("polar omp a matrix time = %f",end-start);
  system.constants.polar_rmin = rmin_all;
  return;
}
#endif



/* Here we can add a standard method for calculating non-induced Electric field
 * in order to do FEP, Full Ewald Polarization (including long-range)
 * mentioned by Keith in J. Chem. Phys. 139, 184112 (2013) (pg 4)
 * see https://physics.stackexchange.com/questions/308006/how-to-calculate-static-electric-field-produced-by-multiple-point-charges-at-a-p
 * */


void thole_field(System &system) {
  // Wolf Electric field with damping, for Thole polarization.
  // pg. 184112-5 of Keith: J. Chem. Phys. 139, 184112 (2013)
  int i,j,k,l,p;
  const double SMALL_dR = 1e-12;
  double r, rr; //r and 1/r (reciprocal of r)
  const double R = system.pbc.cutoff;
  const double rR = 1./R;
  //used for polar_wolf_alpha (aka polar_wolf_damp)
  const double a = system.constants.polar_wolf_alpha; //, distances[3];
  const double erR=erfc(a*R); //complementary error functions
  const double cutoffterm = (erR*rR*rR + 2.0*a*OneOverSqrtPi*exp(-a*a*R*R)*rR);
  double bigmess=0;


  // first zero-out field vectors
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      for (p=0; p<3; p++) {
        system.molecules[i].atoms[j].efield[p] = 0;
        system.molecules[i].atoms[j].efield_self[p] = 0;
      }
    }
  }


  for(i=0; i<system.molecules.size(); i++) {
    for(j=0; j<system.molecules[i].atoms.size(); j++) {
      for(k=i+1; k<system.molecules.size(); k++) { // molecules not allowed to self-polarize
        for (l=0; l<system.molecules[k].atoms.size(); l++) {

          if ( system.molecules[i].frozen && system.molecules[k].frozen ) continue; //don't let the MOF polarize itself

          double* distances = getDistanceXYZ(system, i,j,k,l);
          r = distances[3];
          //r = system.pairs[i][j][k][l].r;
          //for (int n=0;n<3;n++) distances[n] = system.pairs[i][j][k][l].d[n];

          if((r - SMALL_dR  < system.pbc.cutoff) && (r != 0.)) {
            rr = 1./r;

            if ( a != 0 )
              bigmess=(erfc(a*r)*rr*rr+2.0*a*OneOverSqrtPi*exp(-a*a*r*r)*rr);

            for ( p=0; p<3; p++ ) {
              //see JCP 124 (234104) [[ Keith: J. Chem. Phys. 139, 184112 (2013) ]]
              if ( a == 0 ) {
                // no damping
                system.molecules[i].atoms[j].efield[p] +=
                  (system.molecules[k].atoms[l].C)*
                  (rr*rr-rR*rR)*distances[p]*rr;

                system.molecules[k].atoms[l].efield[p] -=
                  (system.molecules[i].atoms[j].C )*
                  (rr*rr-rR*rR)*distances[p]*rr;

              } else {
                // with damping (default)
                system.molecules[i].atoms[j].efield[p] +=
                  (system.molecules[k].atoms[l].C )*
                  (bigmess-cutoffterm)*distances[p]*rr;

                system.molecules[k].atoms[l].efield[p] -=
                  (system.molecules[i].atoms[j].C )*
                  (bigmess-cutoffterm)*distances[p]*rr;
              }
              //      printf("efield[%i]: %f\n", p,system.molecules[i].atoms[j].efield[p]);

            } // end p

          } //cutoff
        } // end l
      }  // end k
    } // end j
  } // end i

  /*
     printf("THOLE ELECTRIC FIELD: \n");
     for (int i=0; i<system.molecules.size(); i++)
     for (int j=0; j<system.molecules[i].atoms.size(); j++)
     printf("ij efield: %f %f %f\n", system.molecules[i].atoms[j].efield[0], system.molecules[i].atoms[j].efield[1], system.molecules[i].atoms[j].efield[2]);
     printf("=======================\n");
     */
  return;


} // end thole_field()

void thole_field_nopbc(System &system) {
  int p, i, j, k,l;
  double r;
  const double SMALL_dR = 1e-12; //, distances[3];

  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      for (k=i+1; k<system.molecules.size(); k++) {
        for (l=0; l<system.molecules[k].atoms.size(); l++) {
          if (system.molecules[i].frozen && system.molecules[k].frozen) continue;
          double* distances = getDistanceXYZ(system,i,j,k,l);
          r = distances[3];
          //r = system.pairs[i][j][k][l].r;
          //for (int n=0;n<3;n++) distances[n] = system.pairs[i][j][k][l].d[n];

          if ( (r-SMALL_dR < system.pbc.cutoff) && (r != 0.)) {
            for (p=0; p<3; p++) {
              system.molecules[i].atoms[j].efield[p] += system.molecules[k].atoms[l].C * distances[p]/(r*r*r);
              system.molecules[k].atoms[l].efield[p] -= system.molecules[i].atoms[j].C * distances[p]/(r*r*r);
            }
          }
        }
      }
    }
  }
} // end thole_field_nopbc



void polarization_force(System &system) {
  // gets force on atoms due to dipoles calculated via iterative method
  int i,j,k,l,n;
  double common_factor, r, rinv, r2, r2inv, r3, r3inv, r5inv, r7inv;
  double x2,y2,z2,x,y,z; // distance relations
  double udotu, ujdotr, uidotr; // dot products
  const double damp = system.constants.polar_damp;
  const double cc2inv = (1.0/system.pbc.cutoff)*(1.0/system.pbc.cutoff); // coulombic cutoff is same as LJ; this is -1*f_shift
  double f_local[3]= {0,0,0}; // temp forces
  double u_i[3]= {0,0,0}, u_j[3]= {0,0,0}; // temp. dipoles
  double q_i,q_j; // temp. charges
  double t1, t2, t3, p1, p2, p3, p4, p5; // terms and prefactors

  if (system.constants.ensemble == ENSEMBLE_UVT) { // uVT is the only ensemble that changes N
    thole_resize_matrices(system);
  }

  thole_amatrix(system); // fill in the A-matrix
  thole_field(system); // calculate electric field at each atom (assume PBC)
  int num_iterations = thole_iterative(system); // iteratively solve the dipoles
  system.stats.polar_iterations.value = (double)num_iterations;
  system.stats.polar_iterations.calcNewStats();
  system.constants.dipole_rrms = get_dipole_rrms(system);

#ifdef OMP
  double start=omp_get_wtime();
#endif
  // ready for forces; loop all atoms
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      // initializers for atom
      q_i = system.molecules[i].atoms[j].C;
      for (n=0; n<3; n++) u_i[n] = system.molecules[i].atoms[j].dip[n];

      // loop pairs
      for (k=i+1; k<system.molecules.size(); k++) { // no self-molecule interactions
        for (l=0; l<system.molecules[k].atoms.size(); l++) {
          // there are 3 pairwise contributions to polar force:
          // (1) u_i -- q_j  ||  (2) u_j -- q_i  ||  (3) u_i -- u_j
          for (n=0; n<3; n++) f_local[n]=0;

          double* distances = getDistanceXYZ(system,i,j,k,l);
          r = distances[3];
          if (r > system.pbc.cutoff) continue; // only within r_cc
          x = distances[0];
          y = distances[1];
          z = distances[2];
          x2 = x*x;
          y2 = y*y;
          z2 = z*z;
          r2 = r*r;
          r3 = r2*r;
          rinv = 1./r;
          r2inv = rinv*rinv;
          r3inv = r2inv*rinv;
          for (n=0; n<3; n++) u_j[n] = system.molecules[k].atoms[l].dip[n];

          // (1) u_i -- q_j
          if (system.molecules[k].atoms[l].C != 0 && system.molecules[i].atoms[j].polar != 0) {
            q_j = system.molecules[k].atoms[l].C;
            common_factor = q_j*r3inv;

            f_local[0] += common_factor*((u_i[0]*(r2inv*(-2*x2 + y2 + z2) - cc2inv*(y2 + z2))) + (u_i[1]*(r2inv*(-3*x*y) + cc2inv*x*y)) + (u_i[2]*(r2inv*(-3*x*z) + cc2inv*x*z)));

            f_local[1] += common_factor*(u_i[0]*(r2inv*(-3*x*y) + cc2inv*x*y) + u_i[1]*(r2inv*(-2*y2 + x2 + z2) - cc2inv*(x2 + z2)) + u_i[2]*(r2inv*(-3*y*z) + cc2inv*y*z));

            f_local[2] += common_factor*(u_i[0]*(r2inv*(-3*x*z) + cc2inv*x*z) + u_i[1]*(r2inv*(-3*y*z) + cc2inv*y*z) + u_i[2]*(r2inv*(-2*z2 + x2 + y2) - cc2inv*(x2 + y2)));
          }

          // (2) u_j -- q_i
          if (q_i != 0 && system.molecules[k].atoms[l].polar != 0) {
            common_factor = q_i*r3inv;

            f_local[0] -= common_factor*((u_j[0]*(r2inv*(-2*x2 + y2 + z2) - cc2inv*(y2 + z2))) + (u_j[1]*(r2inv*(-3*x*y) + cc2inv*x*y)) + (u_j[2]*(r2inv*(-3*x*z) + cc2inv*x*z)));

            f_local[1] -= common_factor*(u_j[0]*(r2inv*(-3*x*y) + cc2inv*x*y) + u_j[1]*(r2inv*(-2*y2 + x2 + z2) - cc2inv*(x2 + z2)) + u_j[2]*(r2inv*(-3*y*z) + cc2inv*y*z));

            f_local[2] -= common_factor*(u_j[0]*(r2inv*(-3*x*z) + cc2inv*x*z) + u_j[1]*(r2inv*(-3*y*z) + cc2inv*y*z) + u_j[2]*(r2inv*(-2*z2 + x2 + y2) - cc2inv*(x2 + y2)));
          }

          // (3) u_i -- u_j  -- assume exponential damping.
          if (system.molecules[i].atoms[j].polar != 0 && system.molecules[k].atoms[l].polar !=0) {
            r5inv = r2inv*r3inv;
            r7inv = r5inv*r2inv;
            udotu = dddotprod(u_i,u_j);
            uidotr = dddotprod(u_i,distances);
            ujdotr = dddotprod(u_j,distances);

            t1 = exp(-damp*r);
            t2 = 1. + damp*r + 0.5*damp*damp*r2;
            t3 = t2 + damp*damp*damp*r3/6.;
            p1 = 3*r5inv*udotu*(1. - t1*t2) - r7inv*15.*uidotr*ujdotr*(1. - t1*t3);
            p2 = 3*r5inv*ujdotr*(1. - t1*t3);
            p3 = 3*r5inv*uidotr*(1. - t1*t3);
            p4 = -udotu*r3inv*(-t1*(damp*rinv + damp*damp) + rinv*t1*damp*t2);
            p5 = 3*r5inv*uidotr*ujdotr*(-t1*(rinv*damp + damp*damp + 0.5*r*damp*damp*damp) + rinv*t1*damp*t3);

            f_local[0] += p1*x + p2*u_i[0] + p3*u_j[0] + p4*x + p5*x;
            f_local[1] += p1*y + p2*u_i[1] + p3*u_j[1] + p4*y + p5*y;
            f_local[2] += p1*z + p2*u_i[2] + p3*u_j[2] + p4*z + p5*z;
          }
          // done with this (i,j)--(k,l) pair. Apply Newton's law
          for (n=0; n<3; n++) {
            system.molecules[i].atoms[j].force[n] += f_local[n];
            system.molecules[k].atoms[l].force[n] -= f_local[n];

            if (system.constants.calc_pressure_option)
              system.constants.fdotr_sum += f_local[n]*distances[n];
          }
        } // end loop l atoms in k
      } // end loop k molecules
    } // end loop j atoms in i
  } // end loop i molecules
#ifdef OMP
  double end=omp_get_wtime();
  //printf("polopenmp loop time = %f\n",end-start);
#endif
} // end polarization forces function


#ifdef OMP
void polarization_force_omp(System &system) {
  // gets force on atoms due to dipoles calculated via iterative method
  if (system.constants.ensemble == ENSEMBLE_UVT) { // uVT is the only ensemble that changes N
    thole_resize_matrices(system);
  }

  thole_amatrix_omp(system); // fill in the A-matrix
  thole_field(system); // calculate electric field at each atom (assume PBC)
  int num_iterations = thole_iterative_omp(system); // iteratively solve the dipoles
  system.stats.polar_iterations.value = (double)num_iterations;
  system.stats.polar_iterations.calcNewStats();
  system.constants.dipole_rrms = get_dipole_rrms(system);

  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

  double start=omp_get_wtime();
#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();

    int i,j,k,l,n;
    double common_factor, r, rinv, r2, r2inv, r3, r3inv, r5inv, r7inv;
    double x2,y2,z2,x,y,z; // distance relations
    double udotu, ujdotr, uidotr; // dot products
    const double damp = system.constants.polar_damp;
    const double cc2inv = (1.0/system.pbc.cutoff)*(1.0/system.pbc.cutoff); // coulombic cutoff is same as LJ; this is -1*f_shift
    double flocal[3]= {0,0,0}; // temp forces
    double u_i[3]= {0,0,0}, u_j[3]= {0,0,0}; // temp. dipoles
    double q_i,q_j; // temp. charges
    double t1, t2, t3, p1, p2, p3, p4, p5; // terms and prefactors
    double b[3][3], rb[3][3], xtmp[3];
    for (i=0; i<3; i++) {
      for (j=0; j<3; j++) {
        b[i][j] = system.pbc.basis[i][j];
        rb[i][j] = system.pbc.reciprocal_basis[i][j];
      }
    }
    double rimg;
    double d[3],di[3],img[3],dimg[3];
    int p,q;
    double ri,ri2;
    const double cutoff = system.pbc.cutoff;

    int counter=-1;
    // ready for forces; loop all atoms
    for (i=0; i<system.molecules.size(); i++) {
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        counter++;
        if ((counter + thread_id) % nthreads_local != 0) continue;
        for (n=0; n<3; n++) flocal[n] = 0;
        for (n=0; n<3; n++) xtmp[n] = system.molecules[i].atoms[j].pos[n];

        // initializers for atom
        q_i = system.molecules[i].atoms[j].C;
        for (n=0; n<3; n++) u_i[n] = system.molecules[i].atoms[j].dip[n];

        // loop pairs
        for (k=0; k<system.molecules.size(); k++) { // no self-molecule interactions
          if (i==k) continue; // skip self molecule
          for (l=0; l<system.molecules[k].atoms.size(); l++) {
            // there are 3 pairwise contributions to polar force:
            // (1) u_i -- q_j  ||  (2) u_j -- q_i  ||  (3) u_i -- u_j
            //for (n=0;n<3;n++) f_local[n]=0;

            // get r
            for (n=0; n<3; n++) d[n] = xtmp[n] - system.molecules[k].atoms[l].pos[n];
            // images from reciprocal basis.
            for (p=0; p<3; p++) {
              img[p] = 0;
              for (q=0; q<3; q++) {
                img[p] += rb[q][p]*d[q];
              }
              img[p] = rint(img[p]);
            }
            // get d_image
            for (p=0; p<3; p++) {
              di[p]=0;
              for (q=0; q<3; q++) {
                di[p] += b[q][p]*img[q];
              }
            }
            // correct displacement
            for (p=0; p<3; p++)
              di[p] = d[p] - di[p];
            // pythagorean terms
            r2=0;
            ri2=0;
            for (p=0; p<3; p++) {
              r2 += d[p]*d[p];
              ri2 += di[p]*di[p];
            }
            r = sqrt(r2);
            ri = sqrt(ri2);
            if (ri != ri) {
              rimg = r;
              for (p=0; p<3; p++)
                dimg[p] = d[p];
            } else {
              rimg = ri;
              for (p=0; p<3; p++)
                dimg[p] = di[p];
            }
            r = rimg;
            for (n=0; n<3; n++) d[n] = dimg[n];
            if (r > cutoff) continue; // only within r_cc
            x = d[0];
            y = d[1];
            z = d[2];
            x2 = x*x;
            y2 = y*y;
            z2 = z*z;
            r2 = r*r;
            r3 = r2*r;
            rinv = 1./r;
            r2inv = rinv*rinv;
            r3inv = r2inv*rinv;
            for (n=0; n<3; n++) u_j[n] = system.molecules[k].atoms[l].dip[n];

            // (1) u_i -- q_j
            if (system.molecules[k].atoms[l].C != 0 && system.molecules[i].atoms[j].polar != 0) {
              q_j = system.molecules[k].atoms[l].C;
              common_factor = q_j*r3inv;

              flocal[0] += common_factor*((u_i[0]*(r2inv*(-2*x2 + y2 + z2) - cc2inv*(y2 + z2))) + (u_i[1]*(r2inv*(-3*x*y) + cc2inv*x*y)) + (u_i[2]*(r2inv*(-3*x*z) + cc2inv*x*z)));

              flocal[1] += common_factor*(u_i[0]*(r2inv*(-3*x*y) + cc2inv*x*y) + u_i[1]*(r2inv*(-2*y2 + x2 + z2) - cc2inv*(x2 + z2)) + u_i[2]*(r2inv*(-3*y*z) + cc2inv*y*z));

              flocal[2] += common_factor*(u_i[0]*(r2inv*(-3*x*z) + cc2inv*x*z) + u_i[1]*(r2inv*(-3*y*z) + cc2inv*y*z) + u_i[2]*(r2inv*(-2*z2 + x2 + y2) - cc2inv*(x2 + y2)));
            }

            // (2) u_j -- q_i
            if (q_i != 0 && system.molecules[k].atoms[l].polar != 0) {
              common_factor = q_i*r3inv;

              flocal[0] -= common_factor*((u_j[0]*(r2inv*(-2*x2 + y2 + z2) - cc2inv*(y2 + z2))) + (u_j[1]*(r2inv*(-3*x*y) + cc2inv*x*y)) + (u_j[2]*(r2inv*(-3*x*z) + cc2inv*x*z)));

              flocal[1] -= common_factor*(u_j[0]*(r2inv*(-3*x*y) + cc2inv*x*y) + u_j[1]*(r2inv*(-2*y2 + x2 + z2) - cc2inv*(x2 + z2)) + u_j[2]*(r2inv*(-3*y*z) + cc2inv*y*z));

              flocal[2] -= common_factor*(u_j[0]*(r2inv*(-3*x*z) + cc2inv*x*z) + u_j[1]*(r2inv*(-3*y*z) + cc2inv*y*z) + u_j[2]*(r2inv*(-2*z2 + x2 + y2) - cc2inv*(x2 + y2)));
            }

            // (3) u_i -- u_j  -- assume exponential damping.
            if (system.molecules[i].atoms[j].polar != 0 && system.molecules[k].atoms[l].polar !=0) {
              r5inv = r2inv*r3inv;
              r7inv = r5inv*r2inv;
              udotu = dddotprod(u_i,u_j);
              uidotr = dddotprod(u_i,d);
              ujdotr = dddotprod(u_j,d);

              t1 = exp(-damp*r);
              t2 = 1. + damp*r + 0.5*damp*damp*r2;
              t3 = t2 + damp*damp*damp*r3/6.;
              p1 = 3*r5inv*udotu*(1. - t1*t2) - r7inv*15.*uidotr*ujdotr*(1. - t1*t3);
              p2 = 3*r5inv*ujdotr*(1. - t1*t3);
              p3 = 3*r5inv*uidotr*(1. - t1*t3);
              p4 = -udotu*r3inv*(-t1*(damp*rinv + damp*damp) + rinv*t1*damp*t2);
              p5 = 3*r5inv*uidotr*ujdotr*(-t1*(rinv*damp + damp*damp + 0.5*r*damp*damp*damp) + rinv*t1*damp*t3);

              flocal[0] += p1*x + p2*u_i[0] + p3*u_j[0] + p4*x + p5*x;
              flocal[1] += p1*y + p2*u_i[1] + p3*u_j[1] + p4*y + p5*y;
              flocal[2] += p1*z + p2*u_i[2] + p3*u_j[2] + p4*z + p5*z;
            }
            // done with this (i,j)--(k,l) pair. Apply Newton's law
            //for (n=0;n<3;n++) {
            //    system.molecules[i].atoms[j].force[n] += f_local[n];
            //    system.molecules[k].atoms[l].force[n] -= f_local[n];
            //}
          } // end loop l atoms in k
        } // end loop k molecules
        for (n=0; n<3; n++) system.molecules[i].atoms[j].force[n] += flocal[n];
      } // end loop j atoms in i
    } // end loop i molecules
  } // end OMP
  double end=omp_get_wtime();
  //printf("polopenmp loop time = %f\n",end-start);
} // end polarization forces function
#endif


void get_long_range_polarization()
{
}


// =========================== POLAR POTENTIAL ========================
double polarization(System &system) {

  // POLAR ITERATIVE METHOD FROM THOLE/APPLEQUIST IS WHAT I USE.
  // THERE ARE OTHERS, E.G. MATRIX INVERSION OR FULL EWALD
  // MPMC CAN DO THOSE TOO, BUT WE ALMOST ALWAYS USE ITERATIVE.
  double potential;
  int i,j,num_iterations;

  // 00) RESIZE THOLE A MATRIX IF NEEDED
  system.checkpoint("resize matrices start");
  if (system.constants.ensemble == ENSEMBLE_UVT) { // uVT is the only ensemble that changes N
    thole_resize_matrices(system);
  }
  system.checkpoint("resize matrices end");

  // 0) MAKE THOLE A MATRIX
  system.checkpoint("fill A matrix start");
#ifdef OMP
  if (system.constants.openmp_threads > 0)
    thole_amatrix_omp(system);
  else
    thole_amatrix(system);
#else
  thole_amatrix(system); // ***this function also makes the i,j -> single-index atommap.
#endif
  system.checkpoint("fill A matrix end");

  // 1) CALCULATE ELECTRIC FIELD AT EACH SITE
  system.checkpoint("e field start");
  if (system.constants.mc_pbc)
    thole_field(system);
  else
    thole_field_nopbc(system); // maybe in wrong place? doubt it. 4-13-17
  system.checkpoint("e field end");

  // 2) DO DIPOLE ITERATIONS
  system.checkpoint("dipole iterations start");
#ifdef OMP
  if (system.constants.openmp_threads > 0)
    num_iterations = thole_iterative_omp(system);
  else
    num_iterations = thole_iterative(system);
#else
  num_iterations = thole_iterative(system);
#endif
  system.stats.polar_iterations.value = (double)num_iterations;
  system.stats.polar_iterations.calcNewStats();
  system.constants.dipole_rrms = get_dipole_rrms(system);
  system.checkpoint("dipole iterations end");

  system.checkpoint("calc E_polar start");
  // 3) CALCULATE POLARIZATION ENERGY 1/2 mu*E
  potential=0;
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      potential +=
        dddotprod(system.molecules[i].atoms[j].dip, system.molecules[i].atoms[j].efield);

      if (system.constants.polar_palmo) {
        potential += dddotprod(system.molecules[i].atoms[j].dip, system.molecules[i].atoms[j].efield_induced_change);
      }
    }
  }

  potential *= -0.5;
  system.checkpoint("calc E_polar end");
  return potential;
} // end polarization() function



////////////////////////////////////////////////////////////////////////////////
// FILE 25/34: potential.cpp
// RELATIVE PATH: mcmd-cuda/potential.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

//#include "distance.cpp"
#include "mixing.cpp"
#include "lj.cpp"
#include "commy.cpp"
#include "coulombic.cpp"
#include "polar.cpp"
#include "tt.cpp"
#include "pairs.cpp"

// =================== MAIN FUNCTION ======================
// ---------------POTENTIAL OF ENTIRE SYSTEM --------------

double getTotalPotential(System &system) {
  system.checkpoint("started getTotalPotential()");
  int_fast8_t model = system.constants.potential_form;

  // initializers
  double total_potential=0;
  double total_rd=0.0;
  double total_es = 0.0;
  double total_polar=0.0;
  double total_bonded=0.0;

  system.constants.auto_reject=0;

  // =========================================================================
  if (system.molecules.size() > 0) { // don't bother with 0 molecules!

    // REPULSION DISPERSION.
    if (model == POTENTIAL_LJ || model == POTENTIAL_LJES || model == POTENTIAL_LJPOLAR || model == POTENTIAL_LJESPOLAR) {
      total_rd = lj(system);
    } else if (model == POTENTIAL_COMMY || model == POTENTIAL_COMMYES || model == POTENTIAL_COMMYESPOLAR) {
      total_rd = commy(system);
    } else if (model == POTENTIAL_TT || model == POTENTIAL_TTES || model == POTENTIAL_TTESPOLAR) {
      total_rd = tt(system);
    }

    // ELECTROSTATIC
    if (model == POTENTIAL_LJES || model == POTENTIAL_LJESPOLAR || model == POTENTIAL_COMMYES || model == POTENTIAL_COMMYESPOLAR || model == POTENTIAL_TTES || model == POTENTIAL_TTESPOLAR) {

      if (system.constants.mode=="md" || (!system.constants.auto_reject_option || !system.constants.auto_reject)) { // these only run if MD, or if no bad contact was discovered in MC
        if (system.constants.ewald_es)
          total_es = coulombic_ewald(system); // using ewald method for es
        else
          total_es = coulombic(system); // plain old coloumb
      }
    }

    // POLARIZATION
    if (model == POTENTIAL_LJESPOLAR || model == POTENTIAL_LJPOLAR || model == POTENTIAL_COMMYESPOLAR || model == POTENTIAL_TTESPOLAR) {

      if (system.constants.mode=="md" || (!system.constants.auto_reject_option || !system.constants.auto_reject)) { // these only run if MD, or no bad contact was discovered in MC

        total_polar = polarization(system);
      }

    }

    // BONDED TERMS
    if (system.constants.flexible_frozen || system.constants.md_mode == MD_FLEXIBLE) {
      // bond stretches, angle-bends, torsion
      total_bonded = totalBondedEnergy(system); // in K
      // LJ intramolecular
      if (model == POTENTIAL_LJ || model == POTENTIAL_LJES || model == POTENTIAL_LJPOLAR || model == POTENTIAL_LJESPOLAR)
        total_rd += system.stats.UintraLJ.value; // in K
      // Coulombic intramolecular
      if (model == POTENTIAL_LJES || model == POTENTIAL_LJESPOLAR || model == POTENTIAL_COMMYES || model == POTENTIAL_COMMYESPOLAR || model == POTENTIAL_TTES || model == POTENTIAL_TTESPOLAR)
        total_es += system.stats.UintraES.value; // in K
    }

  }
  // ==========================================================================

  total_potential = total_rd + total_es + total_polar + total_bonded;

  // save values to system vars
  system.stats.rd.value = total_rd;
  system.stats.es.value = total_es;
  system.stats.polar.value = total_polar;
  system.stats.bonded.value = total_bonded;
  system.stats.potential.value = total_potential;
  system.stats.potential_sq.value = total_potential*total_potential;

  system.checkpoint("ended getTotalPotential()");
  return total_potential;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 26/34: radial_dist.cpp
// RELATIVE PATH: mcmd-cuda/radial_dist.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <string>
#ifdef WINDOWS
#include <string.h>
#else
#include <strings.h>
#endif
#include <algorithm>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>
#include <ostream>
#include <sstream>
#include <fstream>

/* quick function for getting volume of a sphere (for normalization of distribution) */
double sphere_volume(double r) {
  return (4.0/3.0)*M_PI*(r*r*r);
}

/* THIS FUNCTION SETS UP THE INITIAL VECTOR FOR RADIAL DISTRIBUTION */
void setupRadialDist(System &system) {

  int num_bins = ceil(system.stats.radial_max_dist / system.stats.radial_bin_size);
  printf("The number of radial bins to create is %i\n", num_bins);
  printf("The number of different g(r) pair calculations is %i\n", (int)system.stats.radial_centroid.size());

  vector<long unsigned int> dummy; // dummy to push into the vector of g(r)'s

  // make vectors to hold each g(r), and fill each with zero in all bins
  for (int z=0; z<system.stats.radial_centroid.size(); z++) {
    for (int i=0; i<num_bins; i++) {
      dummy.push_back(0); // fill each g(r) bin with zero
    }
    system.stats.radial_bins.push_back(dummy);
    dummy.clear();
  }
  // so if max = 10 and size = 0.2, 50 bins are created with index 0->49.
  // if dist between 0.0 and 0.2, index 0++, etc.
  // ... if dist between 9.8 and 10.0, index 49++.

  return;
}


/* THIS FUNCTION WILL BE CALLED EVERY CORRTIME AND WILL ADD TO BINS AS NEEDED */
void radialDist(System &system) {
  const double bin_size = system.stats.radial_bin_size;
  const double max_dist = system.stats.radial_max_dist;

  for (int y=0; y<(int)system.stats.radial_bins.size(); y++) {

    string centroid = system.stats.radial_centroid[y];
    string counterpart = system.stats.radial_counterpart[y];

    // loop through all the atom pairs. Doing intramolecular too b/c MD needs it sometimes.
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        for (int k=0; k<system.molecules.size(); k++) { // k=i+1 would skip intramolec
          for (int l=0; l<system.molecules[k].atoms.size(); l++) {
            // and only if its a centroid/counterpart pair
            if (
                !(i==k && j==l) // don't do self interaction (r=0)
                && ((system.molecules[i].atoms[j].name == centroid && system.molecules[k].atoms[l].name == counterpart)
                  || (system.molecules[i].atoms[j].name == counterpart && system.molecules[k].atoms[l].name == centroid)))
            {
              if (system.stats.radial_exclude_molecules && i==k) continue; // exclude self-molecule interactions
              double* distances = getDistanceXYZ(system, i, j, k, l);
              double r = distances[3];
              if (r < max_dist) {
                // determine index of radial_bins
                int indexr = floor(r / bin_size);  // so 0.02/0.2 -> index 0; 0.25/0.2 -> index 1..
                system.stats.radial_bins[y][indexr]++;
              } // end dist<max_dist
            } // end if proper pair.
          } // end atoms-in-k loop l
        } // end molecules loop k
      } // end atoms-in-i loop j
    } // end molecules loop i
    //system.checkpoint("ending radialDist");

  } // end bins loop for different g(r)'s
  return;
}

/* THIS FUNCTION WILL BE CALLED AFTER EACH CORRTIME AND WRITE THE RADIAL DISTRIBUTION DATA TO FILE */
void writeRadialDist(System &system) {

  for (int y=0; y<(int)system.stats.radial_bins.size(); y++) {
    string suffix = to_string(y);
    string radfilename = system.stats.radial_file;
    radfilename = radfilename + suffix;
    remove(radfilename.c_str()); // JIC

    ofstream radfile;
    radfile.open (radfilename, ios_base::app);
    radfile << "#r_(" << system.stats.radial_centroid[y].c_str() << "--" << system.stats.radial_counterpart[y].c_str() << ")   #count(normalized%)\n";
    radfile << "0       0\n";

    double spherev = 0.0;
    double prevspherev = 0.0;
    double sum = 0.0;

    //loop to generate sum

    for (int i=0; i<system.stats.radial_bins[y].size(); i++) {
      spherev = sphere_volume((i+1)*system.stats.radial_bin_size);
      sum += system.stats.radial_bins[y][i]/(spherev - prevspherev);
      prevspherev = spherev;
    }

    // reset previous sphere volume
    prevspherev=0.0;

    // loop to write normalized counts
    for (int i=0; i<system.stats.radial_bins[y].size(); i++) {
      spherev = sphere_volume((i+1)*system.stats.radial_bin_size);
      radfile << (((double)(i+1) * system.stats.radial_bin_size) - (system.stats.radial_bin_size/2.0)); // offset to middle of bin-range
      radfile << "        ";
      // normalize as density of sorbates in selected r-region (N/V)
      // with respect to sum. i.e. the integral of g(r) from 0 -> maximum r = 1
      radfile << system.stats.radial_bins[y][i]/(spherev - prevspherev)/sum; //*100;
      radfile << "\n";
      prevspherev = spherev;
    }
    radfile.close();

  } // end loop y for different g(r)'s
  return;
}


// this is a special-case g(r) where atoms within a radius from (0,0,0) are counted.
void countAtomInRadius(System &system, string atomname, double radius) {
  int count=0;
  double r=0;
  // loop through all atoms and count the number that are within radius
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      if (system.molecules[i].atoms[j].name == atomname) {
        for (int n=0; n<3; n++)
          r += system.molecules[i].atoms[j].pos[n] * system.molecules[i].atoms[j].pos[n];

        r = sqrt(r);
        if (r <= radius) count++;
      }
    }
  }

  system.stats.dist_within.value = count;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 27/34: rotatepoint.cpp
// RELATIVE PATH: mcmd-cuda/rotatepoint.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

double * rotatePoint(System &system, double x, double y, double z, int plane, double angle) {

    double finalx, finaly, finalz;
    // the function takes an ANGLE 0->360, trig functions take rads
    angle = angle*M_PI/180.0;
    if (plane == 0) {
        finalx = x;
        finaly = y*cos(angle) -z*sin(angle);
        finalz = y*sin(angle) + z*cos(angle);
    } else if (plane == 1) {
        finalx = x*cos(angle) + z*sin(angle);
        finaly = y;
        finalz = -x*sin(angle) + z*cos(angle);
    } else if (plane == 2) {
        finalx = x*cos(angle) - y*sin(angle);
        finaly = x*sin(angle) + y*cos(angle);
        finalz = z;
    }

    static double output[3];
    output[0] = finalx;
    output[1] = finaly;
    output[2] = finalz;
    return output;
}

double * rotatePointRadians(System &system, double x, double y, double z, int plane, double angle) {

    double finalx, finaly, finalz;
    if (plane == 0) {
        finalx = x;
        finaly = y*cos(angle) -z*sin(angle);
        finalz = y*sin(angle) + z*cos(angle);
    } else if (plane == 1) {
        finalx = x*cos(angle) + z*sin(angle);
        finaly = y;
        finalz = -x*sin(angle) + z*cos(angle);
    } else if (plane == 2) {
        finalx = x*cos(angle) - y*sin(angle);
        finaly = x*sin(angle) + y*cos(angle);
        finalz = z;
    }

    static double output[3];
    output[0] = finalx;
    output[1] = finaly;
    output[2] = finalz;
    return output;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 28/34: sp.cpp
// RELATIVE PATH: mcmd-cuda/sp.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>

using namespace std;

/*
 * Functions for single-point energy of a given molecule
 */

double avgr(double r) {
  // returns sqrt(<r^2>) of a sphere with radius r.
  return sqrt(3./5.*r*r);
}

void singlePointEnergy(System &system) {

  int i,j; // atom id
  int n; // dimensions
  double q, x, y, z, comx, comy, comz, ax,ay,az,a2; // temporary charge holder, pos. vector
  double multipole0 = 0; // charge sum
  double multipole1[3] = {0,0,0}; // dipole moment
  double dipole_magnitude = 0;
  double multipole2[6] = {0,0,0,0,0,0}; // quadrupole moment
  // 0: xx; 1: yy: 2: zz; 3: xy; 4: xz; 5: yz
  double o[18] = {0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0}; // octapole moment, writing as "o" b/c it's faster.
  // 0: xxx; 1: xyy; 2: xzz; 3: yxx; 4: yyy; 5: yzz; 6: zxx; 7: zyy; 8: zzz  (trace)
  // 9: xxy; 10: xxz; 11: xyz; 12: yxy; 13: yxz; 14: yyz; 15: zxy; 16: zxz; 17: zyz

  printf("Input atoms: %s\n=============================================\n\n", system.constants.atom_file.c_str());

  system.molecules[0].calc_center_of_mass();

  // multiple 0 (total charge)
  for (i=0; i<system.molecules[0].atoms.size(); i++) {
    q = system.molecules[0].atoms[i].C/system.constants.E2REDUCED;
    // charge sum
    multipole0 += q;
    x = system.molecules[0].atoms[i].pos[0];
    y = system.molecules[0].atoms[i].pos[1];
    z = system.molecules[0].atoms[i].pos[2];

    comx = system.molecules[0].com[0];
    comy = system.molecules[0].com[1];
    comz = system.molecules[0].com[2];

    ax = x-comx;
    ay = y-comy;
    az=z-comz;
    a2 = ax*ax + ay*ay + az*az;

    // dipole

    multipole1[0] += q*ax;
    multipole1[1] += q*ay;
    multipole1[2] += q*az;
    /*
       multipole1[0] += q*x;
       multipole1[1] += q*y;
       multipole1[2] += q*z;
       */

    // quadrupole
    multipole2[0] += q*(1.5*(ax*ax) - 0.5*(a2));
    multipole2[1] += q*(1.5*(ay*ay) - 0.5*(a2));
    multipole2[2] += q*(1.5*(az*az) - 0.5*(a2));
    multipole2[3] += q*1.5*ax*ay;
    multipole2[4] += q*1.5*ax*az;
    multipole2[5] += q*1.5*ay*az;

    // octapole                        d_yz   d_xz   d_xy   // delta f'ns
    o[0]  += q*(2.5*ax*ax*ax - 0.5*a2*(ax*1 + ax*1 + ax*1));
    o[1]  += q*(2.5*ax*ay*ay - 0.5*a2*(ax*1 + ay*0 + ay*0));
    o[2]  += q*(2.5*ax*az*az - 0.5*a2*(ax*1 + az*0 + az*0));
    o[3]  += q*(2.5*ay*ax*ax - 0.5*a2*(ay*1 + ax*0 + ax*0));
    o[4]  += q*(2.5*ay*ay*ay - 0.5*a2*(ay*1 + ay*1 + ay*1));
    o[5]  += q*(2.5*ay*az*az - 0.5*a2*(ay*1 + az*0 + az*0));
    o[6]  += q*(2.5*az*ax*ax - 0.5*a2*(az*1 + ax*0 + ax*0));
    o[7]  += q*(2.5*az*ay*ay - 0.5*a2*(az*1 + ay*0 + ay*0));
    o[8]  += q*(2.5*az*az*az - 0.5*a2*(az*1 + az*1 + az*1)); // trace is done
    o[9]  += q*(2.5*ax*ax*ay - 0.5*a2*(ax*0 + ax*0 + ay*1));
    o[10] += q*(2.5*ax*ax*az - 0.5*a2*(ax*0 + ax*0 + az*1));
    o[11] += q*(2.5*ax*ay*az - 0.5*a2*(ax*0 + ay*0 + az*0));
    o[12] += q*(2.5*ay*ax*ay - 0.5*a2*(ay*0 + ax*1 + ay*0));
    o[13] += q*(2.5*ay*ax*az - 0.5*a2*(ay*0 + ax*0 + az*0));
    o[14] += q*(2.5*ay*ay*az - 0.5*a2*(ay*0 + ay*0 + az*1));
    o[15] += q*(2.5*az*ax*ay - 0.5*a2*(az*0 + ax*0 + ay*0));
    o[16] += q*(2.5*az*ax*az - 0.5*a2*(az*0 + ax*1 + az*0));
    o[17] += q*(2.5*az*ay*az - 0.5*a2*(az*0 + ay*1 + az*0));

  }

  for (n=0; n<3; n++)
    multipole1[n] *= system.constants.eA2D;

  for (n=0; n<3; n++)
    dipole_magnitude += multipole1[n]*multipole1[n];
  dipole_magnitude = sqrt(dipole_magnitude);

  for (n=0; n<6; n++)
    multipole2[n] *= system.constants.eA2D;

  for (n=0; n<18; n++)
    o[n] *= system.constants.eA2D;

  printf("Multipole 0 (total charge), e\n");
  printf("{ %9.5f   } \n\n", multipole0);

  printf("Multipole 1 (dipole moment), Debye\n");
  printf("{ %9.5f %9.5f %9.5f   } \n", multipole1[0], multipole1[1], multipole1[2]);
  printf("(dipole magnitude)  = { %9.5f   } \n\n", dipole_magnitude);

  printf("Multipole 2 (quadrupole moment), Debye A\n");
  printf("{ %9.5f %9.5f %9.5f   } \n", multipole2[0], multipole2[3], multipole2[4]);
  printf("{ %9.5f %9.5f %9.5f   } \n", multipole2[3], multipole2[1], multipole2[5]);
  printf("{ %9.5f %9.5f %9.5f   } \n\n", multipole2[4], multipole2[5], multipole2[2]);

  printf("Multipole 3 (octapole moment), Debye A^2\n");
  printf("{ %9.5f %9.5f %9.5f\n", o[0], o[9], o[10]);
  printf("{ %9.5f %9.5f %9.5f\n", o[9], o[1], o[11]);
  printf("{ %9.5f %9.5f %9.5f\n", o[10], o[11], o[2]);
  printf("                                  %9.5f %9.5f %9.5f\n", o[3], o[12], o[13]);
  printf("                                  %9.5f %9.5f %9.5f\n", o[12], o[4], o[14]);
  printf("                                  %9.5f %9.5f %9.5f\n", o[13], o[14], o[5]);
  printf("                                                                  %9.5f %9.5f %9.5f }\n", o[6], o[15], o[16]);
  printf("                                                                  %9.5f %9.5f %9.5f }\n", o[15], o[7], o[17]);
  printf("                                                                  %9.5f %9.5f %9.5f }\n\n", o[16], o[17], o[8]);


  double r, potential=0, sig, eps, sr6;
  double lj=0,es=0;

  // Repulsion-Dispersion from long-range (non-bonded)
  // LJ RD
  for (i=0; i<system.molecules[0].atoms.size(); i++) {
    for (j=i+1; j<system.molecules[0].atoms.size(); j++) {
      sig = lj_lb_sig(system.molecules[0].atoms[i].sig, system.molecules[0].atoms[j].sig);
      eps = lj_lb_eps(system.molecules[0].atoms[i].eps, system.molecules[0].atoms[j].eps);
      if (sig == 0 || eps == 0) continue;
      double* distances = getDistanceXYZ(system, 0,i,0,j);
      r = distances[3];
      if (r >= system.pbc.mincutoff) {
        sr6 = sig/r;
        sr6 *= sr6;
        sr6 *= sr6*sr6;
        lj += 4.0*eps*(sr6*sr6 - sr6);
      } // end if r >= rmin
    } // end j
  } // end i

  // Coulombic interactions
  double chargeprod;
  // ES
  for (i=0; i<system.molecules[0].atoms.size(); i++) {
    for (j=i+1; j<system.molecules[0].atoms.size(); j++) {
      chargeprod = system.molecules[0].atoms[i].C * system.molecules[0].atoms[j].C;

      if (!chargeprod) continue;

      double* distances = getDistanceXYZ(system,0,i,0,j);
      r = distances[3];
      es += chargeprod/r;
    }
  }

  // Nuclear repulsions
  double nucrepul=0;
  double Zi, Zj; // atomic num's
  for (i=0; i<system.molecules[0].atoms.size(); i++) {
    for (j=i+1; j<system.molecules[0].atoms.size(); j++) {
      Zi = system.constants.E2REDUCED*system.constants.elements[system.molecules[0].atoms[i].name];
      Zj = system.constants.E2REDUCED*system.constants.elements[system.molecules[0].atoms[j].name];

      double* distances = getDistanceXYZ(system,0,i,0,j);
      r = distances[3];

      nucrepul += (Zi)*(Zj)/r;
    }
  }

  // Electron-nucleus attractions
  // THIS ASSUMES NEUTRALITY OF THE MOLECULE
  double elec=0, negi, posj;
  //double bohr = system.constants.bohr;
  //double reducefactor;
  for (i=0; i<system.molecules[0].atoms.size(); i++) {
    for (j=0; j<system.molecules[0].atoms.size(); j++) {
      Zi = system.constants.E2REDUCED*system.constants.elements[system.molecules[0].atoms[i].name];
      Zj = system.constants.E2REDUCED*system.constants.elements[system.molecules[0].atoms[j].name];
      negi = -Zi;
      posj = Zj;

      double* distances = getDistanceXYZ(system,0,i,0,j);
      r = distances[3];

      if (i==j) {
        // 1 - (x-1)/x is a decreasing factor from 1 to 0, for Hydrogen, this factor is 1,
        // for large elements, it is closer to zero.
        // we use this to reduce the effective average distance between electrons within atoms.
        double Ni = (double)system.constants.elements[system.molecules[0].atoms[i].name];
        //reducefactor = 1.0 - (Ni - 1.0)/Ni;
        double radius = system.constants.radii[system.molecules[0].atoms[i].name];
        r = avgr(radius);//*reducefactor;
        elec += (negi*posj/r); //  approx r as fraction of bohr radius
      } else elec += negi*posj/r;


    }
  }

  double elecrepul=0;
  double Ni;
  double Ninteracts;
  // each atom's electrons repel their local neighbors (on the same atom)
  // THIS ASSUMES NEUTRALITY OF THE MOLECULE
  for (i=0; i<system.molecules[0].atoms.size(); i++) {
    Ni = (double)system.constants.elements[system.molecules[0].atoms[i].name];
    Ninteracts = (Ni*Ni - Ni)/2.;
    elecrepul += system.constants.E2REDUCED*-1*system.constants.E2REDUCED*-1*Ninteracts;
  }
  // now contributions from elec's on different atoms
  for (i=0; i<system.molecules[0].atoms.size(); i++) {
    for (j=i+1; j<system.molecules[0].atoms.size(); j++) {
      Zi = system.constants.E2REDUCED*system.constants.elements[system.molecules[0].atoms[i].name];
      Zj = system.constants.E2REDUCED*system.constants.elements[system.molecules[0].atoms[j].name];
      double* distances = getDistanceXYZ(system, 0,i,0,j);
      r = distances[3];
      elecrepul += Zi*Zj/r;
    }
  }

  double toh = system.constants.K2Eh;
  potential = lj + es + nucrepul + elec + elecrepul;

  printf("========================================================================================\n");
  printf("The below is a very crude, pseudo-quantum mechanical approximation to the molecular energy:\n\n");

  printf("LJ RD (>= %f)  = %f Eh;\nES                   = %f Eh\nNuc. Repul.          = %f Eh\nElectronic Disp.     = %f Eh\nElectronic Repul.    = %f Eh\n\n", system.pbc.mincutoff, lj*toh, es*toh, nucrepul*toh, elec*toh, elecrepul*toh);

  printf("Total Energy         = %9.5f Eh\n                     = %9.5f K\n                     = %9.5f kJ/mol\n", potential*system.constants.K2Eh, potential, potential*system.constants.K2KJMOL);

}



////////////////////////////////////////////////////////////////////////////////
// FILE 29/34: system.cpp
// RELATIVE PATH: mcmd-cuda/system.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <math.h>
#include <string>
#include <map>
#include <vector>
#include <chrono>

using namespace std;

class System {
  public:
    System();
    vector<Molecule> molecules; // added 2-5-17
    vector<Molecule> proto; // prototypes (i.e. sorbate molecules which can be moved/inserted/removed
    Constants constants; // some variables here are not "constant" but merely store information.
    Pbc pbc;
    Stats stats;
    Last last; // to hold previous values for reversion if needed (checkpointing variables)

    vector<vector<int>> atommap; // index map from [(i,j), atom-atom] notation to [(i,j,k,l) molecule/atom-molecule/atom]
    vector<vector<vector<vector<Pair>>>> pairs; // r

    // histogram stuff
    int n_histogram_bins=0;
    double hist_resolution=0.7; // default 0.7 A
    Grid grids;
    FilePointer file_pointers;

    // defines the "previous checkpoint" time object
    std::chrono::time_point<std::chrono::system_clock> previous_checkpoint = std::chrono::system_clock::now();

    // a function for de-bugging. Prints the current datetime and a string of text supplied in code.
    void checkpoint(string thetext) {
      if (constants.checkpoints_option) {
        std::chrono::time_point<std::chrono::system_clock> now = std::chrono::system_clock::now();
        std::time_t thetime = std::chrono::system_clock::to_time_t(now);
        double time_elapsed = (std::chrono::duration_cast<std::chrono::microseconds>(now - previous_checkpoint).count()) /1000.0; // in ms

        printf("  ---> %.4f ms from last:  %s \n", time_elapsed, thetext.c_str());
        previous_checkpoint = std::chrono::system_clock::now();
      }
    }
};

System::System() {
}



////////////////////////////////////////////////////////////////////////////////
// FILE 30/34: system_functions.cpp
// RELATIVE PATH: mcmd-cuda/system_functions.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <string>
#ifdef WINDOWS
#include <string.h>
#else
#include <strings.h>
#endif
#include <sstream>
#include <algorithm>
#include <iterator>
#include <fstream>
#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <map>
#include <vector>
#include <stdlib.h>
#include <time.h>
#include <chrono>
using namespace std;

double getrand() {
#ifndef WINDOWS
  return drand48();
#else
  return (std::rand()/(RAND_MAX+1));
#endif
}

/* GET BOX LIMIT COORDINATE FOR PBC */
double getBoxLimit(System &system, int planeid, double x, double y, double z) {

  // 0: -x; 1: +x; 2: -y; 3: +y; 4: -z; 5: +z;
  if (planeid == 0) return (-system.pbc.D[0] - system.pbc.B[0]*y - system.pbc.C[0]*z)/system.pbc.A[0]; // -x
  else if (planeid == 1) return (-system.pbc.D[1] - system.pbc.B[1]*y - system.pbc.C[1]*z)/system.pbc.A[1]; // +x
  else if (planeid == 2) return (-system.pbc.D[2] - system.pbc.A[2]*x - system.pbc.C[2]*z)/system.pbc.B[2]; // -y
  else if (planeid == 3) return (-system.pbc.D[3] - system.pbc.A[3]*x - system.pbc.C[3]*z)/system.pbc.B[3]; // +y
  else if (planeid == 4) return (-system.pbc.D[4] - system.pbc.A[4]*x - system.pbc.B[4]*y)/system.pbc.C[4]; // -z
  else if (planeid == 5) return (-system.pbc.D[5] - system.pbc.A[5]*x - system.pbc.B[5]*y)/system.pbc.C[5]; // +z
  else {
    printf("error: planeid is not valid.\n");
    std::exit(0);
  }
}


/* MOVE ALL ATOMS SUCH THAT THEY ARE CENTERED ABOUT 0,0,0 */
void centerCoordinates(System &system) {
  printf("Centering all coordinates...\n");
  int size = system.constants.total_atoms;
#ifndef WINDOWS
  double xtemp[size];
  double ytemp[size];
  double ztemp[size];
#else
  double* xtemp = new double[size];
  double* ytemp = new double[size];
  double* ztemp = new double[size];
#endif
  int temp_index=0;

  for (int j=0; j<system.molecules.size(); j++) {
    for (int i=0; i<system.molecules[j].atoms.size(); i++) {
      xtemp[temp_index] = system.molecules[j].atoms[i].pos[0];
      ytemp[temp_index] = system.molecules[j].atoms[i].pos[1];
      ztemp[temp_index] = system.molecules[j].atoms[i].pos[2];
      temp_index++;
    }
  }

  double xmax= *std::max_element(xtemp, xtemp+size);
  double ymax= *std::max_element(ytemp, ytemp+size);
  double zmax= *std::max_element(ztemp, ztemp+size);

  double xmin= *std::min_element(xtemp, xtemp+size);
  double ymin= *std::min_element(ytemp, ytemp+size);
  double zmin= *std::min_element(ztemp, ztemp+size);

  printf("Pre-centered values:\n");
  printf("----> xmax: %.5f ymax: %.5f zmax: %.5f\n", xmax, ymax, zmax);
  printf("----> xmin: %.5f ymin: %.5f zmin: %.5f\n", xmin, ymin, zmin);
  printf("----> xlen: %.5f ylen: %.5f zlen: %.5f\n", xmax-xmin, ymax-ymin, zmax-zmin);

  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      if (system.constants.ac_x) system.molecules[i].atoms[j].pos[0] = system.molecules[i].atoms[j].pos[0] - (xmin + (xmax - xmin)/2.0);
      if (system.constants.ac_y) system.molecules[i].atoms[j].pos[1] = system.molecules[i].atoms[j].pos[1] - (ymin + (ymax - ymin)/2.0);
      if (system.constants.ac_z) system.molecules[i].atoms[j].pos[2] = system.molecules[i].atoms[j].pos[2] - (zmin + (zmax - zmin)/2.0);
    }
  }
  printf("Done centering coordinates.\n\n");
}


/* CALCULATE CENTER OF MASS OF THE SYSTEM */
double * centerOfMass(System &system) {

  double x_mass_sum=0.0;
  double y_mass_sum=0.0;
  double z_mass_sum=0.0;
  double mass_sum=0.0;

  for (int j=0; j<system.molecules.size(); j++) {
    for (int i=0; i<system.molecules[j].atoms.size(); i++) {
      double atom_mass = system.molecules[j].atoms[i].mass;
      mass_sum += atom_mass;

      x_mass_sum += system.molecules[j].atoms[i].pos[0]*atom_mass;
      y_mass_sum += system.molecules[j].atoms[i].pos[1]*atom_mass;
      z_mass_sum += system.molecules[j].atoms[i].pos[2]*atom_mass;
    }
  }

  double comx = x_mass_sum/mass_sum;
  double comy = y_mass_sum/mass_sum;
  double comz = z_mass_sum/mass_sum;

  double* output = new double[3];
  output[0] = comx;
  output[1] = comy;
  output[2] = comz;
  return output;
}


/* CHECK IF MOLECULE IS IN BOX AND MOVE BACK IN IF NOT */
void checkInTheBox(System &system, int i) { // i is molecule id passed in function call.

  // first the easy systems, alpha=beta=gamma=90
  // saves some time because box limits need not be recomputed
  if (system.pbc.alpha == 90 && system.pbc.beta == 90 && system.pbc.gamma == 90) {

    system.molecules[i].calc_center_of_mass();

    if (system.molecules[i].com[0] > system.pbc.x_max) { // right of box
      system.molecules[i].diffusion_corr[0] += system.pbc.x_length;
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        system.molecules[i].atoms[k].pos[0] -= system.pbc.x_length;
      }
      system.molecules[i].calc_center_of_mass();
    }
    else if (system.molecules[i].com[0] < system.pbc.x_min) {
      system.molecules[i].diffusion_corr[0] -= system.pbc.x_length;
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        system.molecules[i].atoms[k].pos[0] += system.pbc.x_length;
      }
      system.molecules[i].calc_center_of_mass();
    }
    if (system.molecules[i].com[1] > system.pbc.y_max) {
      system.molecules[i].diffusion_corr[1] += system.pbc.y_length;
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        system.molecules[i].atoms[k].pos[1] -= system.pbc.y_length;
      }
      system.molecules[i].calc_center_of_mass();
    }
    else if (system.molecules[i].com[1] < system.pbc.y_min) {
      system.molecules[i].diffusion_corr[1] -= system.pbc.y_length;
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        system.molecules[i].atoms[k].pos[1] += system.pbc.y_length;
      }
      system.molecules[i].calc_center_of_mass();
    }
    if (system.molecules[i].com[2]  > system.pbc.z_max) {
      system.molecules[i].diffusion_corr[2] += system.pbc.z_length;
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        system.molecules[i].atoms[k].pos[2] -= system.pbc.z_length;
      }
      system.molecules[i].calc_center_of_mass();
    }
    else if (system.molecules[i].com[2] < system.pbc.z_min) {
      system.molecules[i].diffusion_corr[2] -= system.pbc.z_length;
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        system.molecules[i].atoms[k].pos[2] += system.pbc.z_length;
      }
      system.molecules[i].calc_center_of_mass();
    }
  } // end if alpha=beta=gamma=90

  // the universal treatment, alpha != beta ?= gamma
  else {
    double box_limit[6]; //-x, +x, -y, +y, -z, +z limits, which are functions of atom position in other dims.
    double newlimit[6]; // an array to hold temporary new planes for movements.
    double tmp_com[3]; // temporary COM to track diffusion corrections

    // first refresh COM
    system.molecules[i].calc_center_of_mass();

    // find appropriate values for box limits based on atom coordinates.
    // check in this order: (-x, +x, -y, +y, -z, +z)
    for (int n=0; n<6; n++)
      box_limit[n] = getBoxLimit(system, n, system.molecules[i].com[0], system.molecules[i].com[1], system.molecules[i].com[2]);

    if (system.molecules[i].com[0] < box_limit[0]) { // left of box
      for (int n=0; n<3; n++) tmp_com[n] = system.molecules[i].com[n];
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        double ydiff = system.molecules[i].atoms[k].pos[1] - newlimit[2];
        double zdiff = system.molecules[i].atoms[k].pos[2] - newlimit[4];

        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0] + system.pbc.x_length, system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0] + system.pbc.x_length, system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        system.molecules[i].atoms[k].pos[0] += system.pbc.x_length;
        system.molecules[i].atoms[k].pos[1] = newlimit[2] + ydiff;
        system.molecules[i].atoms[k].pos[2] = newlimit[4] + zdiff;
      }
      system.molecules[i].calc_center_of_mass();
      for (int n=0; n<3; n++) system.molecules[i].diffusion_corr[n] -= system.molecules[i].com[n] - tmp_com[n];
    }
    else if (system.molecules[i].com[0] > box_limit[1]) { // right of box
      for (int n=0; n<3; n++) tmp_com[n] = system.molecules[i].com[n];
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        double ydiff = system.molecules[i].atoms[k].pos[1] - newlimit[2];
        double zdiff = system.molecules[i].atoms[k].pos[2] - newlimit[4];

        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0] - system.pbc.x_length, system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0] - system.pbc.x_length, system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        system.molecules[i].atoms[k].pos[0] -= system.pbc.x_length;
        system.molecules[i].atoms[k].pos[1] = newlimit[2] + ydiff;
        system.molecules[i].atoms[k].pos[2] = newlimit[4] + zdiff;
      }
      system.molecules[i].calc_center_of_mass();
      for (int n=0; n<3; n++) system.molecules[i].diffusion_corr[n] -= system.molecules[i].com[n] - tmp_com[n];
    }
    if (system.molecules[i].com[1] < box_limit[2]) { // below box
      for (int n=0; n<3; n++) tmp_com[n] = system.molecules[i].com[n];
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        double xdiff = system.molecules[i].atoms[k].pos[0] - newlimit[0];
        double zdiff = system.molecules[i].atoms[k].pos[2] - newlimit[4];

        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1] + system.pbc.y_length, system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1] + system.pbc.y_length, system.molecules[i].atoms[k].pos[2]);

        system.molecules[i].atoms[k].pos[0] = newlimit[0] + xdiff;
        system.molecules[i].atoms[k].pos[1] += system.pbc.y_length;
        system.molecules[i].atoms[k].pos[2] = newlimit[4] + zdiff;
      }
      system.molecules[i].calc_center_of_mass();
      for (int n=0; n<3; n++) system.molecules[i].diffusion_corr[n] -= system.molecules[i].com[n] - tmp_com[n];
    }
    else if (system.molecules[i].com[1] > box_limit[3]) { // above box
      for (int n=0; n<3; n++) tmp_com[n] = system.molecules[i].com[n];
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        double xdiff = system.molecules[i].atoms[k].pos[0] - newlimit[0];
        double zdiff = system.molecules[i].atoms[k].pos[2] - newlimit[4];

        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1] - system.pbc.y_length, system.molecules[i].atoms[k].pos[2]);
        newlimit[4] = getBoxLimit(system, 4, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1] - system.pbc.y_length, system.molecules[i].atoms[k].pos[2]);


        system.molecules[i].atoms[k].pos[0] = newlimit[0] + xdiff;
        system.molecules[i].atoms[k].pos[1] -= system.pbc.y_length;
        system.molecules[i].atoms[k].pos[2] = newlimit[4] + zdiff;
      }
      system.molecules[i].calc_center_of_mass();
      for (int n=0; n<3; n++) system.molecules[i].diffusion_corr[n] -= system.molecules[i].com[n] - tmp_com[n];

    }
    if (system.molecules[i].com[2] < box_limit[4]) { // behind box
      for (int n=0; n<3; n++) tmp_com[n] = system.molecules[i].com[n];
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        double xdiff = system.molecules[i].atoms[k].pos[0] - newlimit[0];
        double ydiff = system.molecules[i].atoms[k].pos[1] - newlimit[2];

        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2] + system.pbc.z_length);
        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2] + system.pbc.z_length);

        system.molecules[i].atoms[k].pos[0] = newlimit[0] + xdiff;
        system.molecules[i].atoms[k].pos[1] = newlimit[2] + ydiff;
        system.molecules[i].atoms[k].pos[2] += system.pbc.z_length;
      }
      system.molecules[i].calc_center_of_mass();
      for (int n=0; n<3; n++) system.molecules[i].diffusion_corr[n] -= system.molecules[i].com[n] - tmp_com[n];
    }
    else if (system.molecules[i].com[2] > box_limit[5]) { // in front of box
      for (int n=0; n<3; n++) tmp_com[n] = system.molecules[i].com[n];
      for (int k=0; k<system.molecules[i].atoms.size(); k++) {
        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);
        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2]);

        double xdiff = system.molecules[i].atoms[k].pos[0] - newlimit[0];
        double ydiff = system.molecules[i].atoms[k].pos[1] - newlimit[2];

        newlimit[0] = getBoxLimit(system, 0, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2] - system.pbc.z_length);
        newlimit[2] = getBoxLimit(system, 2, system.molecules[i].atoms[k].pos[0], system.molecules[i].atoms[k].pos[1], system.molecules[i].atoms[k].pos[2] - system.pbc.z_length);

        system.molecules[i].atoms[k].pos[0] = newlimit[0] + xdiff;
        system.molecules[i].atoms[k].pos[1] = newlimit[2] + ydiff;
        system.molecules[i].atoms[k].pos[2] -= system.pbc.z_length;
      }
      system.molecules[i].calc_center_of_mass();
      for (int n=0; n<3; n++) system.molecules[i].diffusion_corr[n] -= system.molecules[i].com[n] - tmp_com[n];
    }
  } // end if non-90/90/90
} // end pbc function


void addAtomToProto(System &system, int protoid, string name, string molname, string MF, double x, double y, double z, double mass, double charge, double polarizability, double epsilon, double sigma) {
  // initialize
  Atom atom;
  // PDBIDS
  int last_mol_index, last_mol_pdbid, last_atom_pdbid;
  if (system.molecules.size() > 0) {
    last_mol_index = system.molecules.size() - 1;
    last_mol_pdbid = system.molecules[last_mol_index].PDBID;
    last_atom_pdbid = system.molecules[last_mol_index].atoms[system.molecules[last_mol_index].atoms.size() - 1].PDBID;
    atom.PDBID = (int)(last_atom_pdbid + 1);
    atom.mol_PDBID = (int)(last_mol_pdbid + 1);
  } else {
    atom.PDBID = 1;
    atom.mol_PDBID = 1;
  }


  atom.name = name;
  atom.mol_name = molname;
  if (MF == "M") atom.frozen = 0;
  else if (MF == "F") atom.frozen = 1;
  atom.pos[0] = x;
  atom.pos[1] = y;
  atom.pos[2] = z;
  atom.mass = mass;// * system.constants.cM;
  atom.C = charge * system.constants.E2REDUCED;
  atom.polar = polarizability;
  atom.eps = epsilon;
  atom.sig = sigma;

  system.proto[protoid].mass += atom.mass;
  // push the atom into the protoype molecule
  system.proto[protoid].atoms.push_back(atom);

}

void moleculePrintout(System &system) {
  // CONFIRM ATOMS AND MOLECULES PRINTOUT

  // an excessive full list of atoms/molecules.
  /*
     for (int b=0; b<system.molecules.size(); b++) {
     printf("Molecule PDBID = %i: %s has %i atoms and frozen=%i; The first atom has PDBID = %i\n", system.molecules[b].PDBID, system.molecules[b].name.c_str(), (int)system.molecules[b].atoms.size(), system.molecules[b].frozen, system.molecules[b].atoms[0].PDBID);
     for (int c=0; c<system.molecules[b].atoms.size(); c++) {
     system.molecules[b].atoms[c].printAll();
     printf("\n");
     }

     }
     */

  if (system.constants.mode == "mc" || system.constants.mode == "md" || system.constants.mode == "sp") { // prototypes will be considered for MC and MD (for multisorb stuff)
    // CHANGE THE PROTOTYPE IF USER SUPPLIED A KEYWORD IN INPUT
    // THIS WILL OVERWRITE ANY PROTOTYPE IN THE INPUT ATOMS FILE if user put it there, e.g. whatever.pdb
    if (system.constants.sorbate_name.size() > 0) {
      // clear the initial prototype
      if (system.proto.size() > 0) {
        system.proto[0].reInitialize();
      }
      else if (system.proto.size() == 0) {
        Molecule firstie;
        system.proto.push_back(firstie);
      }
      for (int i=0; i<system.constants.sorbate_name.size(); i++) {
        Molecule noobie;
        if (i>0) system.proto.push_back(noobie);
        int last_mol_index;
        int last_mol_pdbid=0;

        string sorbmodel = system.constants.sorbate_name[i];
        if (system.molecules.size() > 0) {
          last_mol_index = system.molecules.size() -1;
          last_mol_pdbid = system.molecules[last_mol_index].PDBID;
        }
        system.proto[i].PDBID = last_mol_pdbid+1;
        system.proto[i].frozen = 0;

        // each call to addAtomToProto takes 12 arguments which correspond to PDB-style input
        // proto id, atom name, molecule name, x, y, z, m, q, a, eps, sig
        // HYDROGEN H2
        if (sorbmodel == "h2_buch") {
          addAtomToProto(system, i, "H2G", "H2", "M", 0.0, 0.0, 0.0, 2.016, 0.0, 0.0, 34.2, 2.96);
          system.proto[i].name = "H2";
          system.proto[i].dof = 3;
        }
        else if (sorbmodel == "h2_bss") {
          addAtomToProto(system, i, "H2G", "H2", "M", 0.0, 0.0, 0.0, 0.0, -0.74640, 0.0, 8.85160, 3.2293);
          addAtomToProto(system, i, "H2E", "H2", "M", 0.371, 0.0, 0.0, 1.008, 0.37320, 0.0, 0.0, 0.0);
          addAtomToProto(system, i, "H2E", "H2", "M", -0.371, 0.0, 0.0, 1.008, 0.37320, 0.0, 0.0, 0.0);
          addAtomToProto(system, i,"H2N", "H2", "M", 0.329, 0.0, 0.0, 0.0, 0.0, 0.0, 4.06590, 2.3406);
          addAtomToProto(system, i,"H2N", "H2", "M", -0.329, 0.0, 0.0, 0.0, 0.0, 0.0, 4.06590, 2.3406);
          system.proto[i].name = "H2";
          system.proto[i].dof = 5;
        }
        else if (sorbmodel == "h2_dl") {
          addAtomToProto(system, i,"H2G", "H2", "M", 0.00, 0.0, 0.0,   0.0, -0.93600, 0.0, 36.7, 2.958);
          addAtomToProto(system, i,"H2E", "H2", "M", -0.370, 0.0, 0.0, 1.008, 0.468, 0.0, 0.0, 0.0);
          addAtomToProto(system, i,"H2E", "H2", "M", 0.370, 0.0, 0.0,  1.008, 0.468, 0.0, 0.0, 0.0);
          system.proto[i].name = "H2";
          system.proto[i].dof = 5;
        }
        else if (sorbmodel == "h2_bssp") {
          addAtomToProto(system,i, "H2G", "H2", "M", 0.0, 0.0, 0.0, 0.0, -0.7464, 0.6938, 12.76532, 3.15528);
          addAtomToProto(system,i, "H2E", "H2", "M", 0.371, 0.0, 0.0, 1.008, 0.3732, 0.00044, 0.0, 0.0);
          addAtomToProto(system,i, "H2E", "H2", "M", -0.371, 0.0, 0.0, 1.008, 0.37320, 0.00044, 0.0, 0.0);
          addAtomToProto(system,i, "H2N", "H2", "M", 0.363, 0.0, 0.0, 0.0, 0.0, 0.0, 2.16726, 2.37031);
          addAtomToProto(system,i, "H2N", "H2", "M", -0.363, 0.0, 0.0, 0.0, 0.0, 0.0, 2.16726, 2.37031);
          system.proto[i].name = "H2";
          system.proto[i].dof = 5;
        }
        // HELIUM He (useful for theor. calc. of pore vol.). See http://pubs.acs.org/doi/abs/10.1021/jp050948l
        // and http://onlinelibrary.wiley.com/doi/10.1002/aic.690470521/abstract
        // and our paper ESI http://pubs.rsc.org/en/Content/ArticleLanding/2014/CC/c4cc03070b#!divAbstract
        else if (sorbmodel == "he" || sorbmodel == "He") {
          addAtomToProto(system, i,"He", "He", "M", 0.0, 0.0, 0.0, 4.002602, 0.0, 0.0, 10.220, 2.280);
          system.proto[i].name = "He";
          system.proto[i].dof = 3;
        }
        else if (sorbmodel == "he_hogan") {
          addAtomToProto(system, i,"He", "He", "M", 0.0, 0.0, 0.0, 4.0026, 0.0, 0.2049407, 9.071224, 2.653089);
          system.proto[i].name = "He";
          system.proto[i].dof = 3;
        }
        // OTHER NOBLE GASES
        else if (sorbmodel == "ne_hogan") {
          addAtomToProto(system, i, "Ne", "Ne", "M", 0.0, 0.0, 0.0, 20.1797, 0.0, 0.3913212, 36.824138, 2.785823);
          system.proto[i].name = "Ne";
          system.proto[i].dof = 3;
        }
        else if (sorbmodel == "ar_hogan") {
          addAtomToProto(system, i, "Ar", "Ar", "M", 0.0, 0.0, 0.0, 39.948, 0.0, 1.6392212, 128.326802, 3.371914);
          system.proto[i].name = "Ar";
          system.proto[i].dof = 3;
        } else if (sorbmodel == "kr_hogan") {
          addAtomToProto(system, i, "Kr", "Kr", "M", 0.0, 0.0, 0.0, 83.798, 0.0, 2.5004096, 183.795833, 3.601271);
          system.proto[i].name = "Kr";
          system.proto[i].dof = 3;
        } else if (sorbmodel == "xe_hogan") {
          addAtomToProto(system, i, "Xe", "Xe", "M", 0.0, 0.0, 0.0, 131.293, 0.0, 4.0232578, 237.985247, 3.956802);
          system.proto[i].name = "Xe";
          system.proto[i].dof = 3;
        }
        // CARBON DIOXIDE CO2
        else if (sorbmodel == "co2_phast") {
          addAtomToProto(system, i,"COG", "CO2", "M", 0.0, 0.0, 0.0, 12.0107, 0.77106, 0.0, 8.52238, 3.05549);
          addAtomToProto(system, i,"COE", "CO2", "M", 1.162, 0.0, 0.0, 15.9994, -0.38553, 0.0, 0.0, 0.0);
          addAtomToProto(system, i,"COE", "CO2", "M", -1.162, 0.0, 0.0, 15.9994, -0.38553, 0.0, 0.0, 0.0);
          addAtomToProto(system, i,"CON", "CO2", "M", 1.091, 0.0, 0.0, 0.0, 0.0, 0.0, 76.76607, 2.94473);
          addAtomToProto(system, i,"CON", "CO2", "M", -1.091, 0.0, 0.0, 0.0, 0.0, 0.0, 76.76607, 2.94473);
          system.proto[i].name = "CO2";
          system.proto[i].dof = 5;
        }
        else if (sorbmodel == "co2_phast*" || sorbmodel == "co2_phastp") {
          addAtomToProto(system, i, "COG", "CO2", "M", 0.0, 0.0, 0.0, 12.0107, 0.77134, 1.22810, 19.61757, 3.03366);
          addAtomToProto(system, i, "COE", "CO2", "M", 1.162, 0.0, 0.0, 15.9994, -0.38567, 0.73950, 0.0, 0.0);
          addAtomToProto(system, i, "COE", "CO2", "M", -1.162, 0.0, 0.0, 15.9994, -0.38567, 0.73950, 0.0, 0.0);
          addAtomToProto(system, i, "CON", "CO2", "M", 1.208, 0.0, 0.0, 0.0, 0.0, 0.0, 46.47457, 2.99429);
          addAtomToProto(system, i,"CON", "CO2", "M", -1.208, 0.0, 0.0, 0.0, 0.0, 0.0, 46.47457, 2.99429);
          system.proto[i].name = "CO2" ;
          system.proto[i].dof = 5;
        }
        else if (sorbmodel == "co2_phastq*" || sorbmodel == "co2_phastqp") {
          addAtomToProto(system, i, "COG", "CO2", "M", 0.0, 0.0, 0.0, 12.0107, 0.66134, 1.22810, 26.89402, 3.18054);
          addAtomToProto(system, i, "COE", "CO2", "M", 1.162, 0.0, 0.0, 15.9994, -0.33067, 0.73950, 0.0, 0.0);
          addAtomToProto(system, i, "COE", "CO2", "M", -1.162, 0.0, 0.0, 15.9994, -0.33067, 0.73950, 0.0, 0.0);
          addAtomToProto(system, i, "CON", "CO2", "M", 1.187, 0.0, 0.0, 0.0, 0.0, 0.0, 70.24356, 2.75458);
          addAtomToProto(system, i,"CON", "CO2", "M", -1.187, 0.0, 0.0, 0.0, 0.0, 0.0, 70.24356, 2.75458);
          system.proto[i].name = "CO2" ;
          system.proto[i].dof = 5;


        }
        else if (sorbmodel == "co2_trappe") {
          addAtomToProto(system,i, "COG", "CO2", "M", 0.0, 0.0, 0.0, 12.01, 0.7, 0.0, 27.0, 2.80);
          addAtomToProto(system,i, "COE", "CO2", "M", 1.160, 0.0, 0.0, 16.0, -0.35, 0.0, 79.0, 3.05);
          addAtomToProto(system,i, "COE", "CO2", "M", -1.160, 0.0, 0.0, 16.0, -0.35, 0.0, 79.0, 3.05);
          system.proto[i].name = "CO2";
          system.proto[i].dof = 5;
        }
        else if (sorbmodel == "co2_becker") {
          // A polar model adapted from TraPPE. Becker et al. 10.1021/acs.jpcc.6b12052
          addAtomToProto(system,i, "COG", "CO2", "M", 0.0, 0.0, 0.0, 12.01, 0.7, 0.916, 23.4, 2.8);
          addAtomToProto(system, i, "COE", "CO2", "M", 1.16, 0.0, 0.0, 16.0, -0.35, 0.575, 73.08, 3.05);
          addAtomToProto(system, i, "COE", "CO2", "M", -1.16, 0.0, 0.0, 16.0, -0.35, 0.575, 73.08, 3.05);
          system.proto[i].name = "CO2";
          system.proto[i].dof = 5;
        }
        else if (sorbmodel == "co2_epm2") {
          // Harris and Yung, 1995, J. Phys. Chem.
          // https://pubs.acs.org/doi/pdf/10.1021/j100031a034
          addAtomToProto(system,i, "COG", "CO2", "M", 0.0, 0.0, 0.0, 12.01, 0.6512, 0.00, 28.129, 2.757);
          addAtomToProto(system, i, "COE", "CO2", "M", 1.149, 0.0, 0.0, 16.0, -0.3256, 0.00, 80.507, 3.033);
          addAtomToProto(system, i, "COE", "CO2", "M", -1.149, 0.0, 0.0, 16.0, -0.3256, 0.00, 80.507, 3.033);
          system.proto[i].name = "CO2";
          system.proto[i].dof = 5;
        }

        // NITROGEN N2
        else if (sorbmodel == "n2_mcquarrie") {
          addAtomToProto(system,i, "N2G", "N2", "M", 0.0, 0.0, 0.0, 28.01344, 0.0, 0.0, 95.1, 3.7);
          system.proto[i].name = "N2";
          system.proto[i].dof = 3;
        } else if (sorbmodel == "n2_trappe") {
          addAtomToProto(system,i, "N2G", "N2", "M", 0.0, 0.0, 0.0, 0.0, 0.964, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "N2E", "N2", "M", 0.550, 0.0, 0.0, 14.0067, -0.482, 0.0, 36.0, 3.31);
          addAtomToProto(system,i, "N2E", "N2", "M", -0.550, 0.0, 0.0, 14.0067, -0.482, 0.0, 36.0, 3.31);
          system.proto[i].name = "N2";
          system.proto[i].dof = 5;
        } else if (sorbmodel == "n2_nonpolar") {
          addAtomToProto(system,i,"N2G", "N2", "M", 0.000,   0.000,   0.000,  0.00000,  1.04742,  0.00000, 17.60293,  3.44522);
          addAtomToProto(system,i,"N2E", "N2", "M", 0.549,   0.000,   0.000, 14.00670, -0.52371,  0.00000,  0.00000,  0.00000);
          addAtomToProto(system,i,"N2E", "N2", "M", -0.549,   0.000,   0.000, 14.00670, -0.52371,  0.00000,  0.00000,  0.00000);
          addAtomToProto(system,i,"N2N", "N2", "M", 0.738,   0.000,   0.000,  0.00000,  0.00000,  0.00000, 18.12772,  3.15125);
          addAtomToProto(system,i,"N2N", "N2", "M", -0.738,   0.000,   0.000,  0.00000,  0.00000,  0.00000, 18.12772,  3.15125);
          system.proto[i].name = "N2";
          system.proto[i].dof = 5;
        } else if (sorbmodel == "n2_polar") {
          addAtomToProto(system,i,"N2G", "N2", "M", 0.192, 1.574, -4.563,  0.00000, 1.04742, 1.45590, 20.63650,  3.42344);
          addAtomToProto(system,i,"N2E", "N2", "M", -0.346, 1.624, -4.662, 14.00670, -0.52371,  0.51380,  0.00000,  0.00000);
          addAtomToProto(system,i,"N2E", "N2", "M", 0.730, 1.524,  -4.463, 14.00670, -0.52371,  0.51380,  0.00000,  0.00000);
          addAtomToProto(system,i,"N2N", "N2", "M", -0.537, 1.642, -4.698,  0.00000, 0.00000,  0.00000, 16.14200,  3.16141);
          addAtomToProto(system,i,"N2N", "N2", "M", 0.921, 1.506,  -4.428,  0.00000,  0.00000,  0.00000, 16.14200,  3.16141);
          system.proto[i].name = "N2";
          system.proto[i].dof = 5;
        }

        // METHANE CH4
        else if (sorbmodel == "ch4_trappe") {
          addAtomToProto(system,i, "CHG", "CH4", "M", 0.0, 0.0, 0.0, 16.0426, 0.0, 0.0, 148.0, 3.73);
          system.proto[i].name = "CH4";
          system.proto[i].dof = 3;
        }
        else if (sorbmodel == "ch4_9site") {
          addAtomToProto(system,i, "CHG", "CH4", "M", 0.0, 0.0, 0.0, 12.011, -0.5868, 0.0, 58.53869, 2.22416);
          addAtomToProto(system,i, "CHE", "CH4", "M", 0.0, 0.0, 1.099, 1.0079, 0.14670, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "CHE", "CH4", "M", 1.036, 0.0, -0.366, 1.0079, 0.14670, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "CHE", "CH4", "M", -0.518, -0.897, -0.366, 1.0079, 0.14670, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "CHE", "CH4", "M", -0.518, 0.897, -0.366, 1.0079, 0.14670, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "MOV", "CH4", "M", 0.0, 0.0, 0.816, 0.0, 0.0, 0.0, 16.85422, 2.96286);
          addAtomToProto(system,i, "MOV", "CH4", "M", 0.769, 0.0, -0.271, 0.0, 0.0, 0.0, 16.85422, 2.96286);
          addAtomToProto(system,i, "MOV", "CH4", "M", -0.385, -0.668, -0.271, 0.0, 0.0, 0.0, 16.85422, 2.96286);
          addAtomToProto(system,i, "MOV", "CH4", "M", -0.385,   0.668,  -0.271,  0.00000,  0.00000,  0.00000, 16.85422,  2.96286);
          system.proto[i].name = "CH4";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "ch4_9site*") {
          addAtomToProto(system,i, "CHG",  "CH4", "M", 0.000,  -0.000,  -0.000, 12.01100, -0.58680,  1.09870, 45.09730,  2.16247); //  0.00000  0.00000
          addAtomToProto(system,i, "CHE", "CH4", "M", 0.000,  0.000,1.099,  1.00790,  0.14670,  0.42460,  0.00000,  0.0000);
          addAtomToProto(system,i, "CHE",  "CH4", "M",  1.036,  -0.000,  -0.366,  1.00790,  0.14670,  0.42460, 0.00000,  0.00000); //  0.00000  0.00000
          addAtomToProto(system,i, "CHE",  "CH4", "M", -0.518, -0.897, -0.366,  1.00790,  0.14670,  0.42460,  0.00000,  0.00000); //  0.00000  0.00000
          addAtomToProto(system,i, "CHE",  "CH4", "M", -0.518,   0.897,  -0.366,  1.00790,  0.14670,  0.42460,  0.00000,  0.00000); //  0.00000  0.00000
          addAtomToProto(system,i, "MOV", "CH4", "M", 0.000,  -0.000,   0.814,  0.00000,  0.00000,  0.00000, 18.57167,  2.94787); //  0.00000  0.00000
          addAtomToProto(system,i, "MOV", "CH4", "M", 0.768,  -0.000,  -0.270,  0.00000,  0.00000,  0.00000, 18.57167,  2.94787);//  0.00000  0.00000
          addAtomToProto(system,i, "MOV",  "CH4", "M", -0.383,  -0.666, -0.270,  0.00000,  0.00000,  0.00000, 18.57167,  2.94787); //  0.00000  0.00000
          addAtomToProto(system,i, "MOV",  "CH4", "M", -0.383,   0.666,  -0.270,  0.00000,  0.00000,  0.00000, 18.57167,  2.94787); //  0.00000  0.00000
          system.proto[i].name = "CH4";
          system.proto[i].dof = 6;
        }

        // NITRIC OXIDE
        // from Meuwly et al. 2002. https://doi.org/10.1016/S0301-4622(02)00093-5
        else if (sorbmodel == "no_3site") {
          addAtomToProto(system, i,"N", "NO", "M", 0.0000, 0.0000, -0.6154, 14.007, -0.250, 0.000, 80.4839, 3.57);
          addAtomToProto(system, i,"O", "NO", "M", 0.0000, 0.0000,  0.5356, 15.999, -0.345, 0.000, 100.6049, 3.66);
          addAtomToProto(system, i,"CoM", "NO", "M", 0.0001, 0.0017, -0.0309, 0.0000,  0.595, 0.000, 0.00000, 0.000);
          system.proto[i].name = "NO";
          system.proto[i].dof = 5;
        }

        // CARBON MONOXIDE
        // from Straub et al. 1991.  https://doi.org/10.1016/0301-0104(91)87068-7
        else if (sorbmodel == "co_3site") {
          addAtomToProto(system, i,"C", "CO", "M", -1.8980, -0.2855, 0.0000, 12.011, -0.750, 0.000, 13.1709, 3.830);
          addAtomToProto(system, i,"O", "CO", "M", -0.7735, -0.1963, 0.0000, 15.999, -0.850, 0.000, 80.0312, 3.120);
          addAtomToProto(system, i,"CoM", "CO", "M", -1.3488, -0.2402, 0.0000, 0.0000,  1.600, 0.000, 0.00000, 0.000);
          system.proto[i].name = "CO";
          system.proto[i].dof = 5;
        }

        // ACETYLENE C2H2
        else if (sorbmodel == "c2h2" || sorbmodel == "acetylene") {
          addAtomToProto(system,i, "CoM", "ACE", "M", 0,0,0, 0, 0, 0, 0, 0);
          addAtomToProto(system,i, "C2G", "ACE", "M", 0.605, 0.0, 0.0, 12.011, -0.29121, 0.0, 81.35021, 3.40149);
          addAtomToProto(system,i, "C2G", "ACE", "M", -0.605, 0.0, 0.0, 12.011, -0.29121, 0.0, 81.35021, 3.40149);
          addAtomToProto(system,i, "H2G", "ACE", "M", 1.665, 0.0, 0.0, 1.008, 0.29121, 0.0, 0.00026, 4.77683);
          addAtomToProto(system,i, "H2G", "ACE", "M", -1.665, 0.0, 0.0, 1.008, 0.29121, 0.0, 0.00026, 4.77683);
          system.proto[i].name = "ACE";
          system.proto[i].dof = 5;
        }
        else if (sorbmodel == "c2h2*" || sorbmodel == "acetylene*") {
          addAtomToProto(system,i, "CoM", "ACE", "M", 0,0,0, 0, 0, 0, 0, 0);
          addAtomToProto(system,i, "C2G", "ACE", "M", 0.605, 0.0, 0.0, 12.011, -0.29121, 1.55140, 70.81797, 3.42964);
          addAtomToProto(system,i, "C2G", "ACE", "M", -0.605, 0.0, 0.0, 12.011, -0.29121, 1.55140, 70.81797, 3.42964);
          addAtomToProto(system,i, "H2G", "ACE", "M", 1.665, 0.0, 0.0, 1.008, 0.29121, 0.14480, 0.00026, 4.91793);
          addAtomToProto(system,i, "H2G", "ACE", "M", -1.665, 0.0, 0.0, 1.008, 0.29121, 0.14480, 0.00026, 4.91793);
          system.proto[i].name = "ACE";
          system.proto[i].dof = 5;
        }
        // ETHLYENE C2H4
        else if (sorbmodel == "c2h4" || sorbmodel == "ethlyene" || sorbmodel == "ethene") {
          addAtomToProto(system,i, "CoM", "ETH", "M", 0,0,0, 0, 0, 0, 0, 0);
          addAtomToProto(system,i, "C2G", "ETH", "M", 0.666, 0.0, 0.0, 10.011, -0.34772, 0.0, 69.08116, 3.51622);
          addAtomToProto(system,i, "C2G", "ETH", "M", -0.666, 0.0, 0.0, 10.011, -0.34772, 0.0, 69.08116, 3.51622);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.230, 0.921, 0.0, 1.0079, 0.17386, 0.0, 3.169, 2.41504);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.230, -0.921, 0.0, 1.0079, 0.17386, 0.0, 3.169, 2.41504);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.230, 0.921, 0.0, 1.0079, 0.17386, 0.0, 3.169, 2.41504);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.230, -0.921, 0.0, 1.0079, 0.17386, 0.0, 3.169, 2.41504);
          system.proto[i].name = "ETH";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "c2h4*" || sorbmodel == "ethlyene*" || sorbmodel == "ethene*") {
          addAtomToProto(system,i, "CoM", "ETH", "M", 0,0,0, 0, 0, 0, 0, 0);
          addAtomToProto(system,i, "C2G", "ETH", "M", 0.666, 0.0, 0.0, 10.011, -0.34772, 1.6304, 52.22317, 3.58174);
          addAtomToProto(system,i, "C2G", "ETH", "M", -0.666, 0.0, 0.0, 10.011, -0.34772, 1.6304, 52.22317, 3.58174);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.230, 0.921, 0.0, 1.0079, 0.17386, 0.19, 7.47472, 2.26449);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.230, -0.921, 0.0, 1.0079, 0.17386, 0.19, 7.47472, 2.26449);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.230, 0.921, 0.0, 1.0079, 0.17386, 0.19, 7.47472, 2.26449);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.230, -0.921, 0.0, 1.0079, 0.17386, 0.19, 7.47472, 2.26449);
          system.proto[i].name = "ETH";
          system.proto[i].dof = 7;
        }
        else if (sorbmodel == "c2h4_trappe") {
          addAtomToProto(system,i, "CH2",  "ETH",  "M", -0.665,   0.000,   0.000, 14.02200, -0.000,  0.00000, 85.000,  3.675);
          addAtomToProto(system,i, "CH2",  "ETH",  "M", 0.665,   0.000,   0.000, 14.02200, -0.000,  0.00000, 85.000,  3.675);
          system.proto[i].dof = 5;
        }

        // ETHANE C2H6
        else if (sorbmodel == "c2h6" || sorbmodel == "ethane") {
          addAtomToProto(system,i, "CoM", "ETH", "M", 0,0,0, 0, 0, 0, 0, 0);
          addAtomToProto(system,i, "C2G", "ETH", "M", -0.762,   0.000,   0.000, 12.01100, -0.04722,  0.00000, 141.80885,  3.28897); //  0.00000  0.00000
          addAtomToProto(system,i, "C2G", "ETH", "M", 0.762,   0.000,   0.000, 12.01100, -0.04722,  0.00000, 141.80885,  3.28897);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.156, 1.015, 0.0, 1.0079, 0.01574, 0.0, 0.62069, 2.88406);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.156, -0.508, 0.879, 1.0079, 0.01574, 0.0, 0.62069, 2.88406);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.156, -0.508, -0.879, 1.0079, 0.01574, 0.0, 0.62069, 2.88406);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.156, 0.508, 0.879, 1.0079, 0.01574, 0.0, 0.62069, 2.88406);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.156, 0.508, -0.879, 1.0079, 0.01574, 0.0, 0.62069, 2.88406);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.156, -1.015, 0.0, 1.0079, 0.01574, 0.0, 0.62069, 2.88406);
          system.proto[i].name = "ETH";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "c2h6*" || sorbmodel == "ethane*") {
          addAtomToProto(system,i, "CoM", "ETH", "M", 0,0,0, 0, 0, 0, 0, 0);
          addAtomToProto(system,i, "C2G", "ETH", "M", -0.762,0.000, 0.000,12.01100, -0.04722,0.6967,98.63326,3.37151);
          addAtomToProto(system,i, "C2G", "ETH", "M", 0.762,0.000,0.000,12.01100,-0.04722,0.6967,98.63326,  3.37151);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.156, 1.015, 0.0, 1.0079, 0.01574, 0.4758, 2.60236, 2.57302);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.156, -0.508, 0.879, 1.0079, 0.01574, 0.4758, 2.60236, 2.57302);
          addAtomToProto(system,i, "H2G", "ETH", "M", -1.156, -0.508, -0.879, 1.0079, 0.01574, 0.4758, 2.60236, 2.57302);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.156, 0.508, 0.879, 1.0079, 0.01574, 0.4758, 2.60236, 2.57302);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.156, 0.508, -0.879, 1.0079, 0.01574, 0.4758, 2.60236, 2.57302);
          addAtomToProto(system,i, "H2G", "ETH", "M", 1.156, -1.015, 0.0, 1.0079, 0.01574, 0.4758, 2.60236, 2.57302);
          system.proto[i].name = "ETH";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "c2h6_trappe") {
          addAtomToProto(system, i, "C2G",  "ETH",  "M", 0.770,   0.000,   0.000,  15.035, 0.0000,  0.00000, 98.00,  3.750);
          addAtomToProto(system, i, "C2G",  "ETH",  "M", -0.770,   0.000,   0.000,  15.035, 0.0000,  0.00000, 98.00,  3.750);
          system.proto[i].name = "ETH";
          system.proto[i].dof = 5;
        }
        // PROPYNE C3H4 -- Hogan made. See SI of https://doi.org/10.1002/anie.201904312
        else if (sorbmodel == "c3h4" || sorbmodel == "propyne") {
          addAtomToProto(system,i,"C","PRO","M",-0.496283, -0.087396, 0.018611, 12.011, 0.27794, 1.28860, 59.44730, 3.37409);
          addAtomToProto(system,i,"C","PRO","M",-1.688096, -0.299038, 0.060781, 12.011, -0.68447, 1.28860, 59.44730, 3.37409);
          addAtomToProto(system,i,"C","PRO","M",0.946631, 0.167831, -0.033934, 12.011, -0.46702, 1.28860, 59.44730, 3.37409);
          double hsig = 2.62802;
          double heps = 1.68278;
          double halp = 0.4138;
          addAtomToProto(system,i,"H","PRO","M", -2.734565, -0.485212, 0.097659, 1.008, 0.38484, halp, heps, hsig);
          addAtomToProto(system,i,"H","PRO","M",1.457545, -0.349203, 0.780465, 1.008, 0.16274, halp, heps, hsig);
          addAtomToProto(system,i,"H","PRO","M", 1.150775, 1.236404, 0.055917, 1.008, 0.16290, halp, heps, hsig);
          addAtomToProto(system,i,"H","PRO","M", 1.363972, -0.183395, -0.979511, 1.008, 0.16307, halp, heps, hsig);
          system.proto[i].name = "PRO";
          system.proto[i].dof = 6;
        }
        // PROPENE C3H6 -- Franz made w copt dft aug-cc-pvtz chelpg charge fit to ESP.
        else if (sorbmodel == "c3h6" || sorbmodel == "propene" || sorbmodel == "propylene") {
          addAtomToProto(system,i,"C","PRO","M", -0.316,   1.089,   0.071, 12.01100, -0.63057, 1.288599, 52.837986, 3.430851);
          addAtomToProto(system,i,"C","PRO","M",0.332,  -0.079,   0.154, 12.01100, 0.16400, 1.288599, 52.837986, 3.430851);
          addAtomToProto(system,i,"H","PRO","M",0.213,  2.028,  0.200, 1.00790, 0.20492, 0.413835, 22.141632, 2.571134);
          addAtomToProto(system,i,"H","PRO","M",-1.382,  1.137,  -0.127, 1.00790, 0.22965, 0.413835, 22.141632, 2.571134);
          addAtomToProto(system,i,"C","PRO","M",-0.319,  -1.413,  -0.008, 12.01100, -0.40470, 1.288599, 52.837986, 3.430851);
          addAtomToProto(system,i,"H","PRO","M",1.402,  -0.078,   0.353, 1.00790, 0.06821, 0.413835, 22.141632, 2.571134);
          addAtomToProto(system,i,"H","PRO","M",-1.402,  -1.330,  -0.145, 1.00790, 0.13160, 0.413835, 22.141632,2.571134);
          addAtomToProto(system,i,"H","PRO","M",-0.135, -2.028, 0.878, 1.00790, 0.11707, 0.413835, 22.141632, 2.571134);
          addAtomToProto(system,i,"H","PRO","M",0.099, -1.929,  -0.878, 1.00790, 0.11983, 0.413835, 22.141632, 2.571134);
          system.proto[i].name = "PRO";
          system.proto[i].dof = 6;
        }
        // PROPANE C3H8 -- TraPPE model. http://trappe.oit.umn.edu/
        else if (sorbmodel == "c3h8" || sorbmodel == "propane") {
          double cmass = 12.011;
          //double hmass = 1.008;
          addAtomToProto(system,i,"C","PRO","M",0.0, 0.5863, 0.0, cmass, 0.0, 0.0, 46.0, 3.95);
          addAtomToProto(system,i,"C","PRO","M",-1.2681,   -0.2626, 0.0000, cmass, 0.0, 0.0, 98.0, 3.75);
          addAtomToProto(system,i,"C","PRO","M",1.2681,    -0.2626, -0.0000, cmass, 0.0, 0.0, 98.0, 3.75);
          // H are just ghosties for LJ TraPPE C3H8.
          addAtomToProto(system,i,"H","PRO","M", 0.0000,   1.2449,  0.8760, 1.008, 0.0, 0.0, 0.0, 0.0);
          addAtomToProto(system,i,"H","PRO","M", -0.0003,  1.2453,  -0.8758, 1.008, 0.0, 0.0, 0.0, 0.0);
          addAtomToProto(system,i,"H","PRO","M", -2.1576,  0.3742,  0.0000, 1.008, 0.0, 0.0, 0.0, 0.0);
          addAtomToProto(system,i,"H","PRO","M", 2.1576,   0.3743,  -0.0000, 1.008, 0.0, 0.0, 0.0, 0.0);
          addAtomToProto(system,i,"H","PRO","M", -1.3271,  -0.9014, 0.8800, 1.008, 0.0, 0.0, 0.0, 0.0);
          addAtomToProto(system,i,"H","PRO","M", -1.3271,  -0.9014, -0.8800, 1.008, 0.0, 0.0, 0.0, 0.0);
          addAtomToProto(system,i,"H","PRO","M", 1.3271,   -0.9014, -0.8800, 1.008, 0.0, 0.0, 0.0, 0.0);
          addAtomToProto(system,i,"H","PRO","M", 1.3272,   -0.9014, 0.8800, 1.008, 0.0, 0.0, 0.0, 0.0);
          system.proto[i].name = "PRO";
          system.proto[i].dof = 6;
        }
        // WATER H2O (TIP3P)
        else if (sorbmodel == "h2o" || sorbmodel == "water" || sorbmodel == "tip3p" || sorbmodel == "h2o_tip3p") {
          addAtomToProto(system,i, "OXY", "H2O", "M", 0.0, 0.0, 0.0, 16.0, -0.834, 0.0, 76.42, 3.151);
          addAtomToProto(system,i, "HYD", "H2O", "M", -0.757, -0.586, 0.0, 1.008, 0.417, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "HYD", "H2O", "M", 0.757, -0.586, 0.0, 1.008, 0.417, 0.0, 0.0, 0.0);
          system.proto[i].name = "H2O";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "tip4p" || sorbmodel == "water_tip4p" || sorbmodel == "h2o_tip4p") {
          addAtomToProto(system,i, "OXY", "H2O", "M", 0.0, 0.0, 0.0, 16.0, 0.0, 0.0, 78.0, 3.154);
          addAtomToProto(system,i, "HYD", "H2O","M",  0.58588, 0.75695, 0.0, 1.008, 0.52, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "HYD", "H2O","M",  0.58588, -0.75695, 0.0, 1.008, 0.52, 0.0, 0.0, 0.0);
          addAtomToProto(system,i, "M", "H2O", "M", 0.15, 0.0, 0.0, 0.0, -1.04, 0.0, 0.0, 0.0);
          system.proto[i].name = "H2O";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "h2o_roney") { // Ben Roney's polarizable H2O model

          addAtomToProto(system,i,"OXY",  "H2O", "M", 0.000,  0.000,  0.000, 15.99900, -0.66900,  0.83700, 78.22000,  3.16600);
          addAtomToProto(system,i,"HYD","H2O","M",-0.761, -0.588,   0.000,  1.00790,  0.33450,  0.49500,  0.00000,  0.00000);
          addAtomToProto(system,i,"HYD",  "H2O", "M", 0.761, -0.588,  0.000, 1.00790,  0.33450,  0.49500,  0.00000,  0.00000);
          system.proto[i].name = "H2O";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "h2o_pol3") {
          addAtomToProto(system,i,"OXY",  "H2O", "M", 0.000,   0.000,   0.000, 15.99900, -0.73000,  0.52800, 78.50225,  3.59600);
          addAtomToProto(system,i,"HYD","H2O", "M",-0.816, -0.577,   0.000,  1.00790,  0.36500,  0.17000,  0.00000,  0.00000);
          addAtomToProto(system,i,"HYD","H2O", "M",   0.816,  -0.577,   0.000,  1.00790,  0.36500,  0.17000,  0.00000,  0.00000);
          system.proto[i].name = "H2O";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "h2o_franz") {
          addAtomToProto(system,i,"OXY",  "H2O", "M", 0.000,   0.000,   0.000, 15.99900, -0.73000,  0.52800, 78.50225,  3.59600);
          addAtomToProto(system,i,"HYD","H2O", "M",-0.816, -0.577,   0.000,  1.00790,  0.36500,  0.17000,  22.14, 2.571);
          addAtomToProto(system,i,"HYD","H2O", "M",   0.816,  -0.577,   0.000,  1.00790,  0.36500,  0.17000,  22.14, 2.571);
          system.proto[i].name = "H2O";
          system.proto[i].dof = 6;
        }

        // SULFUR DIOXIDE -- Peng et al. http://pubs.acs.org/doi/pdf/10.1021/acs.jpcc.7b01925 (Table 1)
        else if (sorbmodel == "so2") {
          addAtomToProto(system,i,"SUL", "SO2", "M", 0.00000, 0.00000, 0.0, 32.060, 0.4700, 2.4744476, 154.4, 3.585);
          addAtomToProto(system,i,"OXY", "SO2", "M", -1.4321, 0.00000, 0.0, 15.999, -0.235, 0.852, 62.3, 2.993);
          addAtomToProto(system,i,"OXY", "SO2", "M", 0.70520, 1.24636, 0.0, 15.999, -0.235, 0.852, 62.3, 2.993);
          system.proto[i].name = "SO2";
          system.proto[i].dof = 6;
        }
        // METHANOL CH3OH -- my model: UFF sig/eps; charges from dft aug-cc-pvtz on CCSDT=FULL aug-cc-pvtz geometry (CCCBDB); van Deuynen polariz's
        else if (sorbmodel == "methanol" || sorbmodel == "ch3oh" || sorbmodel == "ch4o") {
          addAtomToProto(system,i, "CME", "MET", "M", -0.046520, 0.662923, 0.0, 12.0107, 0.074830, 1.2886, 52.84, 3.431);
          addAtomToProto(system,i, "OME", "MET", "M", -0.046520, -0.754865, 0.0, 15.9994, -0.577001, 0.852, 30.19, 3.118);
          addAtomToProto(system,i, "HME", "MET", "M", -1.086272, 0.976083, 0.0, 1.00794, 0.085798, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HME", "MET", "M", 0.437877, 1.070546, 0.888953, 1.00794, 0.015921, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HME", "MET", "M", 0.437877, 1.070546, -0.888953, 1.00794, 0.016558, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HME", "MET", "M", 0.861794, -1.055796, 0.0, 1.00794, 0.383895, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "CoM", "MET", "M", -0.020179, -0.063588, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
          system.proto[i].name = "MET";
          system.proto[i].dof = 6;
        }
        // ETHANOL C2H5OH -- my model: UFF sig/eps; charges from dft aug-cc-pvtz pbe0 on CCSDT aug-cc-pvtz geomtry (CCCBDB); van Deuynen polariz's

        else if (sorbmodel == "ethanol" || sorbmodel == "c2h5oh" || sorbmodel == "c2h6o") {
          addAtomToProto(system,i, "CET", "ETH", "M", 1.161583, -0.406755, 0.0, 12.0107, -0.352167, 1.2886, 52.84, 3.431);
          addAtomToProto(system,i, "CET", "ETH", "M", 0.0, 0.552718, 0.0, 12.0107, 0.362477, 1.2886, 52.84, 3.431);
          addAtomToProto(system,i, "OET", "ETH", "M", -1.187114, -0.212860, 0.0, 15.9994, -0.619551, 0.852, 30.19, 3.118);
          addAtomToProto(system,i, "HET", "ETH", "M", -1.932434, 0.383817, 0.0, 1.00794, 0.367986, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HET", "ETH", "M", 2.102860, 0.135840, 0.0, 1.00794, 0.072973, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HET", "ETH", "M", 1.122347, -1.039829, 0.881134, 1.00794, 0.115255, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HET", "ETH", "M", 1.122347, -1.039829, -0.881134, 1.00794, 0.114702, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HET", "ETH", "M", 0.056147, 1.193553, 0.880896, 1.00794, -0.031564, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "HET", "ETH", "M", 0.056147, 1.193553, -0.880896, 1.00794, -0.030110, 0.41380, 22.14, 2.571);
          addAtomToProto(system,i, "CoM", "ETH", "M", -0.054141, -0.017774, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
          system.proto[i].name = "ETH";
          system.proto[i].dof = 6;
        }

        // BENZENE
        else if (sorbmodel == "benzene" || sorbmodel == "c6h6") {
          double wp = 1.4*sqrt(3)/2.0;
          double s=3.695, e=50.5, m=13.01833;
          addAtomToProto(system,i,"CH","BNZ","M", 1.4, 0, 0, m, 0, 0,e,s);
          addAtomToProto(system,i,"CH", "BNZ", "M", 0.7,wp,0, m, 0,0,e,s);
          addAtomToProto(system,i,"CH", "BNZ", "M", -0.7, wp, 0, m,0,0,e,s);
          addAtomToProto(system,i,"CH","BNZ","M",-1.4,0,0,m,0,0,e,s);
          addAtomToProto(system,i,"CH","BNZ","M",-0.7,-wp,0,m,0,0,e,s);
          addAtomToProto(system,i,"CH","BNZ","M",0.7,-wp,0,m,0,0,e,s);
          system.proto[i].name = "BNZ";
          system.proto[i].dof = 6;
        }
        // TraPPE benzene 9-site
        else if (sorbmodel == "c6h6_9site" || sorbmodel == "benzene_9site") {
          double wp = 1.4*sqrt(3)/2.0;
          double s=3.74, e=48.0, m=13.01833;
          addAtomToProto(system,i,"CH","BNZ","M", 1.4, 0, 0, m, 0, 0,e,s);
          addAtomToProto(system,i,"CH", "BNZ", "M", 0.7,wp,0, m, 0,0,e,s);
          addAtomToProto(system,i,"CH", "BNZ", "M", -0.7, wp, 0, m,0,0,e,s);
          addAtomToProto(system,i,"CH","BNZ","M",-1.4,0,0,m,0,0,e,s);
          addAtomToProto(system,i,"CH","BNZ","M",-0.7,-wp,0,m,0,0,e,s);
          addAtomToProto(system,i,"CH","BNZ","M",0.7,-wp,0,m,0,0,e,s);
          addAtomToProto(system,i,"CoM","BNZ", "M", 0,0,0,0,2.42,0,0,0);
          addAtomToProto(system,i,"PI","BNZ","M",0.785,0,0,0,-1.21,0,0,0);
          addAtomToProto(system,i,"PI","BNZ","M",-0.785,0,0,0,-1.21,0,0,0);
          system.proto[i].name = "BNZ";
          system.proto[i].dof = 6;
        }
        // CYCLOHEXANE: hybrid of TraPPE model and CCCBDB
        // coordinates are from CCD cc-pvDZ geometry CCCBDB, rest is TraPPE params.
        else if (sorbmodel == "cyclohexane" || sorbmodel == "c6h12") {
          double s=3.91, e=52.5, m=84.16/6;
          addAtomToProto(system,i,"CH2","CHX","M",-1.2221530,  -0.6603440,  0.3930520, m, 0, 0,e,s);
          addAtomToProto(system,i,"CH2","CHX","M",0.0001370,  1.5281720,  -0.0001270, m, 0, 0, e,s);
          addAtomToProto(system,i,"CH2","CHX","M",1.2221530,   -0.6604920, -0.3929090, m, 0,0,e,s);
          addAtomToProto(system,i,"CH2","CHX","M",1.2221530, 0.6603440,  0.3930520, m, 0,0,e,s);
          addAtomToProto(system,i,"CH2","CHX","M", -0.0001370,  -1.5281720,  -0.0001270,m,0,0,e,s);
          addAtomToProto(system,i,"CH2","CHX","M", -1.2221530, 0.6604920,  -0.3929090,m,0,0,e,s);
          system.proto[i].name = "CHX";
          system.proto[i].dof = 6;
        }

        // OXYGEN : TraPPE : using p-table mass
        else if (sorbmodel == "o2" || sorbmodel == "oxygen") {
          double s=3.02, e=49.0, m=7.9997;
          addAtomToProto(system,i,"O","O2", "M", -0.605,0,0,m,-0.113,0,e,s);
          addAtomToProto(system,i,"CoM","O2","M", 0,0,0,0,0.226,0,0,0);
          addAtomToProto(system,i,"O","O2", "M", 0.605, 0,0,m,-0.113,0,e,s);
          system.proto[i].name = "O2";
          system.proto[i].dof = 5;
        }

        // AMMONIA : TraPPE (hybrid: p-table mass, using CCCBDB experimental geometry for NH3: 1966 Herzberg)
        else if (sorbmodel == "nh3" || sorbmodel == "ammonia") {
          addAtomToProto(system,i,"M","NH3","M", 0,0,0.08, 0, -1.23, 0,0,0);
          addAtomToProto(system,i,"N","NH3","M", 0,0,0,14.0067, 0,0,185.0,3.42);
          addAtomToProto(system,i,"H","NH3","M", 0.0000,  -0.9377, -0.3816, 1.00794, 0.41, 0, 0,0);
          addAtomToProto(system,i,"H","NH3","M", 0.8121,  0.4689,  -0.3816, 1.00794, 0.41, 0,0,0);
          addAtomToProto(system,i,"H","NH3","M", -0.8121, 0.4689,  -0.3816, 1.00794, 0.41, 0,0,0);
          system.proto[i].name = "AMM";
          system.proto[i].dof = 6;
        }

        // OCTANE
        else if (sorbmodel == "octane" || sorbmodel == "c8h18") {
          // only 8 sites with params. H are dummies for viz.
          // MP2 6-31G* geom from cccbdb
          double q=0., a=0., se=3.75, sm=3.95, ee=98., em=46., ch3=15.0345, ch2=14.02658;
          addAtomToProto(system,i,"C1","OCT","M", -2.7969990,  3.5306670,   0.0000000,ch3,q,a,ee,se);
          addAtomToProto(system,i,"C2","OCT","M", 0.0002360,   0.7653030,   0.0000000,ch2,q, a,em,sm);
          addAtomToProto(system,i,"C3","OCT","M", -0.0002360,  -0.7653030, 0.0000000,ch2,q,a,em,sm);
          addAtomToProto(system,i,"C4","OCT","M",-1.3965500,   1.3904300,   0.0000000,ch2,q,a,em,sm);
          addAtomToProto(system,i,"C5","OCT","M",1.3965500,    -1.3904300,  0.0000000,ch2,q,a,em,sm);
          addAtomToProto(system,i,"C6","OCT","M",-1.3965500,   2.9196300,   0.0000000,ch2,q,a,em,sm);
          addAtomToProto(system,i,"C7","OCT","M",1.3965500,    -2.9196300,  0.0000000,ch2,q,a,em,sm);
          addAtomToProto(system,i,"C8","OCT","M",2.7969990,   -3.5306670,  0.0000000,ch3,q,a,ee,se);
          addAtomToProto(system,i,"H","OCT","M",0.5528930,    1.1233910,  0.8793430,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",0.5528930,    1.1233910,  -0.8793430,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-0.5528930,   -1.1233910, 0.8793430,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-0.5528930,   -1.1233910, -0.8793430,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-1.9500370,   1.0332110,  -0.8794270,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-1.9500370,   1.0332110,  0.8794270,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",1.9500370,    -1.0332110, -0.8794270,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",1.9500370,    -1.0332110, 0.8794270,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-0.8416580,   3.2747210,  0.8781290,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-0.8416580,   3.2747210,  -0.8781290,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",0.8416580,    -3.2747210, 0.8781290,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",0.8416580,    -3.2747210, -0.8781290,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-2.7682840,   4.6251440,  0.0000000,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-3.3616990,   3.2150460,  -0.8828340,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",-3.3616990,   3.2150460,  0.8828340,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",2.7682840,    -4.6251440, 0.0000000,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",3.3616990,    -3.2150460, -0.8828340,0.,0.,0.,0.,0.);
          addAtomToProto(system,i,"H","OCT","M",3.3616990,    -3.2150460, 0.8828340,0.,0.,0.,0.,0.);
          system.proto[i].name = "OCT";
          system.proto[i].dof = 6;
        }
        else if (sorbmodel == "bf4" || sorbmodel=="bf4-") {
          // boron tetrafluoride anion (-1)
          // polarizability B alpha= 0.6634 from http://pubs.rsc.org/-/content/articlehtml/2017/cp/c7cp00924k#fn1
          double qB = 0.785727, qF = -0.446432;
          double sB = 4.083*system.constants.uff2mpmc, sF = 3.364*system.constants.uff2mpmc;
          double eB = 0.180/system.constants.kbk, eF = 0.05/system.constants.kbk;
          double aB = 0.6634, aF = 3.0013;
          double mB = 10.81, mF = 18.998;
          addAtomToProto(system,i,"B","BF4","M", 4.0557951459,   10.9438141063,       10.6815655407, mB, qB, aB, eB, sB);
          addAtomToProto(system,i,"F","BF4","M", 4.4811413817,   12.1935648431,       11.2443468872, mF, qF, aF, eF, sF);

          addAtomToProto(system,i,"F","BF4","M",  2.9022370967,    11.1553422360,     9.8652950248, mF, qF, aF, eF, sF);
          addAtomToProto(system,i,"F","BF4","M",  3.7305284247,  10.0328608252,  11.7431569709, mF, qF, aF, eF, sF);
          addAtomToProto(system,i,"F","BF4","M", 5.1075017722,   10.3969420588,     9.8785197493, mF, qF, aF, eF, sF);
          system.proto[i].name = "BF4";
          system.proto[i].dof = 6;
        }
        // USER SORBATE MODEL NOT FOUND; ERROR OUT
        else {
          std::cout << "ERROR: The sorbate model name you supplied, " << sorbmodel.c_str() << ", was not found in the database. Check your spelling or use a manual model in your input atoms file.";
          printf("\n");
          std::exit(0);
        }

        // add proto to system molecule list if there's nothing there yet (i.e. no input file is OK)
        if (system.molecules.size() == 0) {
          system.molecules.push_back(system.proto[i]);
          system.stats.count_movables++;
          system.constants.total_atoms += system.proto[i].atoms.size();
        }

      } // end for all sorbate names
    } // end if sorbate name vector<string> has values (user inputs)

    // finally, zero the prototype coordinates and set fugacities (from user input)

    if (system.proto.size() > 0 && system.constants.sorbate_fugacity.size() > 0) { // this is needed to avoid seg fault
      // error out if the sorbates do not all have fugacities
      if (system.proto.size() != system.constants.sorbate_fugacity.size()) {
        printf("ERROR: The sorbate molecule count does not match the assigned fugacities count. Check your input file to see if all sorbates have a fugacity assigned.\n");
        std::exit(0);
      }
      for (int i=0; i<system.proto.size(); i++) {
        system.proto[i].fugacity = system.constants.sorbate_fugacity[i];
        system.proto[i].calc_center_of_mass();
        for (int j=0; j<system.proto[i].atoms.size(); j++) {
          for (int k=0; k<3; k++) system.proto[i].atoms[j].pos[k] -= system.proto[i].com[k];
        }
        system.proto[i].calc_center_of_mass();

      } // end protos loop
    } // end if we have protos yet

    // check for Manually-entered DOFs
    if (system.proto.size() > 0 && system.constants.sorbate_dof.size() > 0) {
      // use manual sorbate Degrees of Freedom
      if (system.proto.size() != system.constants.sorbate_dof.size()) {
        printf("ERROR: The number of manual sorbate DOFs you supplied (%i) does not match the number of sorbates in the system (%i)\n", (int)system.constants.sorbate_dof.size(), (int)system.proto.size());
        std::exit(0);
      }

      // apply the manual DOFs
      for (int z=0; z<system.proto.size(); z++)
        system.proto[z].dof = system.constants.sorbate_dof[z];
    }

    // finally, show the current proto molecules
    printf("\n::: PROTOTYPE (SORBATE) MOLECULES :::\n");
    for (int i=0; i<system.proto.size(); i++) {
      printf("\n:: %i :: Prototype molecule %i has PDBID %i ( name %s ) and has %i atoms\n",i,i, system.proto[i].PDBID, system.proto[i].name.c_str(), (int)system.proto[i].atoms.size());
      //system.proto.printAll();
      for (int j=0; j<system.proto[i].atoms.size(); j++) {
        system.proto[i].atoms[j].printAll();
      }
    }
    printf("\n");

  } // end if MC

  // END MOLECULE PRINTOUT
}

void setupBox(System &system) {
  if (system.pbc.alpha == 90 && system.pbc.beta == 90 && system.pbc.gamma == 90) {
    system.pbc.x_max = system.pbc.x_length/2.0;
    system.pbc.x_min = -system.pbc.x_max;
    system.pbc.y_max = system.pbc.y_length/2.0;
    system.pbc.y_min = -system.pbc.y_max;
    system.pbc.z_max = system.pbc.z_length/2.0;
    system.pbc.z_min = -system.pbc.z_max;
  }
  system.pbc.calcVolume();
  system.pbc.calcRecip();
  system.pbc.calcCutoff();
  system.constants.ewald_alpha = 3.5/system.pbc.cutoff;
  system.pbc.calcBoxVertices();
  system.pbc.calcPlanes();
  //system.pbc.printBasis();
}

void setCheckpoint(System &system) {
  // saves variables of interest to temporary storage JIC

  // VALUES
  // ENERGY
  system.last.rd = system.stats.rd.value;
  system.last.lj_lrc = system.stats.lj_lrc.value;
  system.last.lj_self_lrc = system.stats.lj_self_lrc.value;
  system.last.lj = system.stats.lj.value;
  system.last.es = system.stats.es.value;
  system.last.es_self = system.stats.es_self.value;
  system.last.es_real = system.stats.es_real.value;
  system.last.es_recip = system.stats.es_recip.value;
  system.last.polar = system.stats.polar.value;
  system.last.potential = system.stats.potential.value;
  system.last.potential_sq = system.stats.potential_sq.value;
  // VOLUME
  system.last.volume = system.stats.volume.value;
  // CHEMICAL POTENTIAL
  system.last.chempot = system.stats.chempot.value;
  // Z
  system.last.z = system.stats.z.value;
  // QST
  system.last.qst = system.stats.qst.value;
  system.last.qst_nvt = system.stats.qst_nvt.value;

  for (int i=0; i<system.proto.size(); i++) {
    // DENSITY // Nmov
    system.last.density[i] = system.stats.density[i].value;
    system.last.Nmov[i] = system.stats.Nmov[i].value;
  }

  // N
  system.last.total_atoms = system.constants.total_atoms;
}

void revertToCheckpoint(System &system) {
  // reverts variables of interest if needed

  // VALUES
  // ENERGY
  system.stats.rd.value = system.last.rd;
  system.stats.lj_lrc.value = system.last.lj_lrc;
  system.stats.lj_self_lrc.value = system.last.lj_self_lrc;
  system.stats.lj.value = system.last.lj;
  system.stats.es.value = system.last.es;
  system.stats.es_self.value = system.last.es_self;
  system.stats.es_real.value = system.last.es_real;
  system.stats.es_recip.value = system.last.es_recip;
  system.stats.polar.value = system.last.polar;
  system.stats.potential.value = system.last.potential;
  system.stats.potential_sq.value = system.last.potential_sq;
  // VOLUME
  system.stats.volume.value = system.last.volume;
  // CHEMICAL POTENTIAL
  system.stats.chempot.value = system.last.chempot;
  // Z
  system.stats.z.value = system.last.z;
  // QST
  system.stats.qst.value = system.last.qst;
  system.stats.qst_nvt.value = system.last.qst_nvt;

  for (int i=0; i<system.proto.size(); i++) {
    // DENSITY // Nmov
    system.stats.density[i].value = system.last.density[i];
    system.stats.Nmov[i].value = system.last.Nmov[i];
  }

  // N
  system.constants.total_atoms = system.last.total_atoms;

}

void initialize(System &system) {

  // i only needed these for testing, I think they're useless right now,
  // so I'm not dealing with the problem of adding a name to each vector
  // instance of Nmov

  system.stats.Nsq.name = "Nsq";
  system.stats.NU.name = "NU";
  system.stats.qst.name = "qst";
  system.stats.rd.name = "rd";
  system.stats.es.name = "es";
  system.stats.polar.name = "polar";
  system.stats.potential.name = "potential";
  system.stats.volume.name = "volume";
  system.stats.z.name = "z";
  for (int i=0; i<system.proto.size(); i++) {
    system.stats.Nmov[i].name="Nmov";
    system.stats.wtp[i].name="wtp";
    system.stats.wtpME[i].name="wtpME";
    system.stats.movablemass[i].name="movablemass";
    system.stats.density[i].name="density";
  }
  system.stats.lj_lrc.name = "lj_lrc";
  system.stats.lj_self_lrc.name = "lj_self_lrc";
  system.stats.lj.name = "lj";
  system.stats.es_self.name = "es_self";
  system.stats.es_real.name = "es_real";
  system.stats.es_recip.name = "es_recip";
  system.stats.chempot.name = "chempot";
  system.stats.totalmass.name = "totalmass";
  system.stats.frozenmass.name = "frozenmass";
  system.stats.pressure.name = "pressure";
  system.stats.temperature.name= "temperature";
  system.stats.fdotr_sum.name="fdotr_sum";

  system.stats.dist_within.name="dist_within";
  system.stats.heat_capacity.name = "heat_capacity";
}

void setupFugacity(System &system) {
  // called in main()
  if (system.constants.fugacity_single == 1) {
    // we don't do anything unless user put a fugacity sorbate in input.
    if (system.constants.fugacity_single_sorbate == "h2") system.proto[0].fugacity = h2_fugacity(system.constants.temp, system.constants.pres);
    else if (system.constants.fugacity_single_sorbate == "n2") system.proto[0].fugacity = n2_fugacity(system.constants.temp, system.constants.pres);
    else if (system.constants.fugacity_single_sorbate == "co2") system.proto[0].fugacity = co2_fugacity(system.constants.temp, system.constants.pres);
    else if (system.constants.fugacity_single_sorbate == "ch4") system.proto[0].fugacity = ch4_fugacity(system, system.constants.temp, system.constants.pres);
    else if (system.constants.fugacity_single_sorbate == "off") system.proto[0].fugacity = system.constants.pres;

  } else if (system.proto.size() == 1) {
    // presumably this means we want to use use I.G. approx for the sorbate
    system.proto[0].fugacity = system.constants.pres;
  }

  // (over)write CO2 fugacity with Luci's fits if user desires
  if (system.constants.co2_fit_fugacity) {
    printf("Using Laratelli CO2 fugacity fits with pressure = %f atm.\n",system.constants.pres);
    for (int i=0; i<system.constants.sorbate_name.size(); i++) {
      if (system.constants.sorbate_name[i] == "co2_phast*" || system.constants.sorbate_name[i]=="co2_phastp") {
        system.proto[i].fugacity = phast_star(system.constants.pres);
      } else if (system.constants.sorbate_name[i] == "co2_phastq*" || system.constants.sorbate_name[i]=="co2_phastqp") {
        system.proto[i].fugacity = phast_q_star(system.constants.pres);
      } else if (system.constants.sorbate_name[i] == "co2_trappe") {
        system.proto[i].fugacity = trappe(system.constants.pres);
      }
    }
  }

  for (int i=0; i<system.proto.size(); i++) {
    printf("Fugacity for prototype %i ( %s ) = %f atm\n", i, system.proto[i].name.c_str(), system.proto[i].fugacity);
  }

  return;


}

void setupNBias(System &system) {
  // lots of messy math here but all I'm doing is converting
  // various units to/from N_molecules.

  // frozen atoms total mass
  for (int c=0; c<system.molecules.size(); c++) {
    for (int d=0; d<system.molecules[c].atoms.size(); d++) {
      double thismass = system.molecules[c].atoms[d].mass*system.constants.amu2kg/system.constants.NA;
      if (system.molecules[c].frozen) system.stats.frozenmass.value += thismass;
    }
  }


  string unit = system.constants.bias_uptake_unit;
  double x = system.constants.bias_uptake;
  double thevalue=0; // converted to N for safekeeping
  if (unit == "n" || unit == "") {
    thevalue = x;
  } else if (unit == "wt%") {
    thevalue = (-x*system.stats.frozenmass.value/1000.) / system.proto[0].mass*system.constants.amu2kg / (x/100. -1) / 100.;
  } else if (unit == "wt%ME") {
    thevalue = x * (system.stats.frozenmass.value*1000)*system.constants.NA/1000/(system.proto[0].mass*system.constants.amu2kg*1000*system.constants.NA)/1000/10*100;
  } else if (unit == "cm^3/g") {
    thevalue = x * system.stats.frozenmass.value * system.constants.NA / 1000. / 22.4;
  } else if (unit == "mmol/g") {
    thevalue = x*system.stats.frozenmass.value*system.constants.NA/1000;
  } else if (unit == "mg/g") {
    thevalue = x * (system.stats.frozenmass.value*1000)*system.constants.NA/1000/(system.proto[0].mass*system.constants.amu2kg*1000*system.constants.NA)/1000;
  } else if (unit == "g/mL" || unit == "g/cm^3") {
    thevalue = x * 1e6 / 1e30 * (system.pbc.volume) * system.constants.NA / (system.proto[0].mass*system.constants.amu2kg*1000*system.constants.NA);
  }

  system.constants.bias_uptake = thevalue;
  printf("Calculated bias-uptake goal-N = %f molecules (in the box) = %f %s\n", thevalue, x, unit.c_str());
}


void fragmentMaker(System &system) {
  int numfrags = system.constants.numfrags; // number of base- frags to make
  // (will be multiplied by the number of atoms_per_frag's chosen

  int currentfrag = 0; // counter for fragments (local)
  int globalfrag = 0; // counter for fragments (global)
  int successfrags = 0; // counter for successful, non-duplicate, written fragments
  int currentatom = 0; // counter for atoms in a frag.
  double bondlength = system.constants.frag_bondlength; // Angstroms
  vector<vector<int>> fragment_atom_ids; // to check for duplicate fragments.
  int duplicatefrags = 0; // counter for duplicates just to inform user

  // first, get the unique atom names.
  // because we want fragments which represent
  // each atom in a buried environment
  printf("\n:: Making unique atoms vector for fragment creation.\n");
  vector<string> atomlabels;
  for (int i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        string theatom = system.molecules[i].atoms[j].name;
        if (std::find(atomlabels.begin(), atomlabels.end(), theatom) != atomlabels.end()) {
          // the atom is already in our unique set "atomlabels"
          continue;
        } else {
          atomlabels.push_back(theatom);
        }
      }
    }
  }

  // confirm the unique atoms to user
  for (int x=0; x<atomlabels.size(); x++)
    printf(":: ---> Unique atom %i = %s\n", x+1, atomlabels[x].c_str());

  // loop through fragsizes (could be multiple depending on user input)
  for (int fs=0; fs<(int)system.constants.fragsize.size(); fs++) {
    // the size for this round of frags
    int fragsize = (int)system.constants.fragsize[fs];
    currentfrag=0; // reset
    printf("Making %i-atom fragments...\n", fragsize);
    // make fragment for each unique atom
    // cycles through uniques until numfrags is reached.
    for (int x=0; x<atomlabels.size(); x++) {
      string theatom = atomlabels[x];
      currentatom=0; // reset
      bondlength = system.constants.frag_bondlength; // reset

      vector<Atom> currentFrag; // the fragment being built
      vector<vector<double>> building_points; // holds the coordinates of the fractal'd focus-atoms
      vector<int> fragPDBIDs; // holds the PDBIDs of each atom in the frag to avoid duplicates
      // get the most central occurrence of the atom
      int found=0;
      double probe_radius=0.0;
      while (!found) {
        probe_radius += 3.0; // expand by 3.0 A each time to find the atom

        for (int i=0; i<system.molecules.size(); i++) {
          if (!system.molecules[i].frozen) continue; // skip movers, we want frozens
          for (int j=0; j<system.molecules[i].atoms.size(); j++) {
            if (system.molecules[i].atoms[j].name != theatom) continue; // only consider atoms of interest
            // found-it checker
            if (fabs(system.molecules[i].atoms[j].pos[0]) < probe_radius &&
                fabs(system.molecules[i].atoms[j].pos[1]) < probe_radius &&
                fabs(system.molecules[i].atoms[j].pos[2]) < probe_radius) {
              found=1;
              probe_radius=0;
              vector<double> tempcoords = vector<double>(3);
              for (int n=0; n<3; n++) tempcoords[n] = system.molecules[i].atoms[j].pos[n];
              building_points.push_back(tempcoords);
              currentFrag.push_back(system.molecules[i].atoms[j]); // add the atom to frag.
              fragPDBIDs.push_back(system.molecules[i].atoms[j].PDBID); // and the PDBID to the vector for housekeeping
              currentatom++;
            }
          } // end j
        } // end i
      } // end while loop to find central atom

      // build it, son.
      double r; // pair distance
      int builders_size; // = (int)building_points.size();
      while (currentatom < fragsize) {
        // find atoms (pseudo-)bonded to the builder atom, fractal style
        builders_size = (int)building_points.size();
        vector<vector<double>> temp_building_points;
        for (int bl=0; bl<builders_size; bl++) {
          for (int i=0; i<system.molecules.size(); i++) {
            if (!system.molecules[i].frozen) continue;
            for (int j=0; j<system.molecules[i].atoms.size(); j++) {
              if (!system.molecules[i].atoms[j].frozen) continue;
              double temp[3];
              for (int n=0; n<3; n++) temp[n] = building_points[bl][n];
              double * distances = getR(system, temp, system.molecules[i].atoms[j].pos, 0);
              r = distances[3];
              if (r <= bondlength) { // look for a bonded atom
                // make sure it's not a duplicate atom
                if (std::find(fragPDBIDs.begin(), fragPDBIDs.end(), system.molecules[i].atoms[j].PDBID) != fragPDBIDs.end()) {
                  continue;
                }
                vector<double> tempvec = vector<double>(3);
                for (int n=0; n<3; n++) tempvec[n] = system.molecules[i].atoms[j].pos[n];
                temp_building_points.push_back(tempvec);
                currentFrag.push_back(system.molecules[i].atoms[j]);
                fragPDBIDs.push_back(system.molecules[i].atoms[j].PDBID);
                currentatom++;
              } // end if bonded-atom
              if (currentatom >= fragsize) break; // make sure we kill the loop as soon as the max # of atoms hits (don't wait until this inner loop finishes)
            } // end j
          } // end i (the pair-loop is over now.)
        } // end loop through builder atoms
        //printf("made it here\n");
        // if no additional bonders were detected, boost the bond-length so we can find some atoms
        if (building_points == temp_building_points || temp_building_points.size()==0) {
          bondlength += 0.1;
        } else {
          // reset the current (untapped) building points if new connections were found
          building_points.clear();
          building_points = temp_building_points;
        }
      } // end while loop adding atoms to frag



      // frag has been made.
      // write the frag and move to next
      // first check duplicate fragment
      int dupeFlag=0;
      sort( fragPDBIDs.begin(), fragPDBIDs.end() ); // sort so that the dupes are correctly found
      for (int fi=0; fi<fragment_atom_ids.size(); fi++) {
        if (fragPDBIDs == fragment_atom_ids[fi]) dupeFlag = 1;
      }

      // write the new fragment now, since it's not a duplicate.
      if (dupeFlag == 0) {
        string fragid = to_string(globalfrag);
        std::string fragtail = std::string(5 - fragid.length(), '0') + fragid;
        char suffix[7] = "-";
        strcat(suffix, fragtail.c_str());
        char filename[20] = "fragment";
        strcat(filename, suffix);
        char extension[5] = ".xyz";
        strcat(filename, extension);

        FILE *f = fopen(filename, "w");
        if (f == NULL) {
          printf("Error opening fragment file! Name = %s\n", filename);
          exit(EXIT_FAILURE);
        }
        fprintf(f, "%i\n", (int)currentFrag.size());
        double charge_sum=0.;
        for (int i=0; i<currentFrag.size(); i++) charge_sum += currentFrag[i].C / system.constants.E2REDUCED;

        fprintf(f, "Fragment # %i centered around %s with total charge = %.9f e produced by MCMD\n", globalfrag+1, theatom.c_str(), charge_sum);
        for (int i=0; i<currentFrag.size(); i++) {
          fprintf(f, "%s %.9f %.9f %.9f %.7f\n", currentFrag[i].name.c_str(), currentFrag[i].pos[0], currentFrag[i].pos[1], currentFrag[i].pos[2], currentFrag[i].C / system.constants.E2REDUCED);
        }
        fclose(f);

        successfrags++;
        printf("Built fragment %i with filename %s centered on %s\n", globalfrag+1, filename, theatom.c_str());
        currentfrag++;
        globalfrag++;
        fragment_atom_ids.push_back(fragPDBIDs); // to check duplicates
      } else {
        // the frag was a duplicate, so we skip it from writing
        duplicatefrags++;
        currentfrag++;
        globalfrag++;
      }

      if (x == ((int)atomlabels.size()-1) && currentfrag < numfrags) {
        x=-1;
        continue; // keep cycling the unique atoms if numfrags not reached yet
        // negative one bc it's about to do x++ again
      }
      if (currentfrag >= numfrags)  {
        break; // break out if numfrags reached
      }


    } // end x loop (unique atoms loop, which makes 1 frag per iter)
  } // end fs loop (frag-size loop, for different size frags)

  printf("%i duplicate fragments were detected and not written.\n", duplicatefrags);
  printf("%i fragments were successfully created.\n", successfrags);

}

void setupCrystalBuild(System &system) {
  // build out a periodic box according to user's desire
  int xdim,ydim,zdim;
  double xlen,ylen,zlen;
  int i,j;

  xdim = system.constants.crystalbuild_x;
  ydim = system.constants.crystalbuild_y;
  zdim = system.constants.crystalbuild_z;

  system.constants.free_volume *= (xdim*ydim*zdim); // adjusts free volume by multiplicity

  xlen= system.pbc.x_length;
  ylen = system.pbc.y_length;
  zlen = system.pbc.z_length;

  double origa = system.pbc.a;
  double origb = system.pbc.b;
  double origc = system.pbc.c;

  double orig_basis[3][3];
  for (int i=0; i<3; i++)
    for (int j=0; j<3; j++)
      orig_basis[i][j] = system.pbc.basis[i][j];


  // assumes ONE frozen molecule!!
  int size = (int)system.molecules.size();
  int asize=0;
  for (int i=0; i<system.molecules.size(); i++) {
    if (system.molecules[i].frozen) {
      asize = system.molecules[i].atoms.size();
      break;
    }
  }

  printf("Building out crystal by %ix, %iy, %iz of the original.\n", xdim,ydim,zdim);
  printf(" --> using xlen = %f; ylen = %f; zlen = %f;\n", xlen,ylen,zlen);

  // DUPLICATE IN X
  if (fabs(xdim) > 1) {
    for (int iter=0; iter < fabs(xdim)-1; iter++) {
      system.pbc.a += origa;
      system.pbc.calcNormalBasis();
      setupBox(system);

      for (i =0; i <size; i++) {
        if (system.molecules[i].frozen ) {
          for (j=0; j<asize; j++) {
            Atom newatom = system.molecules[i].atoms[j];

            for (int n=0; n<3; n++) {
              if (xdim>0)
                newatom.pos[n] += orig_basis[0][n]*(iter+1);
              else
                newatom.pos[n] -= orig_basis[0][n]*(iter+1);
            }

            system.molecules[i].mass += newatom.mass;
            system.molecules[i].atoms.push_back(newatom);
            system.constants.total_atoms++;
            system.stats.count_frozens++;
          }
        } else if (system.constants.crystalbuild_includemovers) {
          Molecule newmolecule = system.molecules[i];
          for (j=0; j<newmolecule.atoms.size(); j++) {
            system.constants.total_atoms++;
            for (int n=0; n<3; n++) {
              if (xdim>0)
                newmolecule.atoms[j].pos[n] += orig_basis[0][n]*(iter+1);
              else
                newmolecule.atoms[j].pos[n] -= orig_basis[0][n]*(iter+1);
            }
          }
          system.stats.count_movables++;
          system.molecules.push_back(newmolecule);
        }
      }
    } // end iterations x
    // reset the atom count
    size=(int)system.molecules.size();
    asize=0;
    for (int i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) {
        asize = system.molecules[i].atoms.size();
        break;
      }
    }


  }
  // DUPLICATE IN Y
  if (fabs(ydim) > 1) {
    for (int iter=0; iter < fabs(ydim)-1; iter++) {
      system.pbc.b += origb;
      system.pbc.calcNormalBasis();
      setupBox(system);

      for (i=0; i<size; i++) {
        if (system.molecules[i].frozen) {
          for (j=0; j< asize; j++) {
            Atom newatom = system.molecules[i].atoms[j];
            for (int n=0; n<3; n++) {
              if (ydim>0)
                newatom.pos[n] += orig_basis[1][n]*(iter+1);
              else
                newatom.pos[n] -= orig_basis[1][n]*(iter+1);
            }

            system.molecules[i].mass += newatom.mass;
            system.molecules[i].atoms.push_back(newatom);
            system.constants.total_atoms++;
            system.stats.count_frozens++;
          }
        } else if (system.constants.crystalbuild_includemovers) {
          Molecule newmolecule = system.molecules[i];
          for (j=0; j<newmolecule.atoms.size(); j++) {
            system.constants.total_atoms++;
            for (int n=0; n<3; n++) {
              if (ydim>0)
                newmolecule.atoms[j].pos[n] += orig_basis[1][n]*(iter+1);
              else
                newmolecule.atoms[j].pos[n] -= orig_basis[1][n]*(iter+1);
            }
          }
          system.stats.count_movables++;
          system.molecules.push_back(newmolecule);
        }

      }
    } // end iterations y
    // reset the atom count.
    size=(int)system.molecules.size();
    asize=0;
    for (int i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) {
        asize = system.molecules[i].atoms.size();
        break;
      }
    }
  }
  // DUPLICATE IN Z
  if (fabs(zdim) > 1) {
    for (int iter=0; iter < fabs(zdim)-1; iter++) {
      system.pbc.c += origc;
      system.pbc.calcNormalBasis();
      setupBox(system);

      for (i=0; i<size; i++) {
        if (system.molecules[i].frozen) {
          for (j=0; j<asize; j++) {
            Atom newatom = system.molecules[i].atoms[j];
            for (int n=0; n<3; n++) {
              if (zdim>0)
                newatom.pos[n] += orig_basis[2][n]*(iter+1);
              else
                newatom.pos[n] -= orig_basis[2][n]*(iter+1);

            }
            system.molecules[i].mass += newatom.mass;
            system.molecules[i].atoms.push_back(newatom);
            system.constants.total_atoms++;
            system.stats.count_frozens++;
          }
        } else if (system.constants.crystalbuild_includemovers) {
          Molecule newmolecule = system.molecules[i];
          for (j=0; j<newmolecule.atoms.size(); j++) {
            system.constants.total_atoms++;
            for (int n=0; n<3; n++) {
              if (zdim>0)
                newmolecule.atoms[j].pos[n] += orig_basis[2][n]*(iter+1);
              else
                newmolecule.atoms[j].pos[n] -= orig_basis[2][n]*(iter+1);
            }
          }
          system.stats.count_movables++;
          system.molecules.push_back(newmolecule);
        }
      }
    } // end iterations z
    // reset the atom count
    size=(int)system.molecules.size();
    asize=0;
    for (int i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) {
        asize = system.molecules[i].atoms.size();
        break;
      }
    }
  }


  printf("Done building crystal.\n\n");
  if (system.constants.autocenter) centerCoordinates(system);
  setupBox(system); // final box setup JIC

  // this is a just in case measure. If user inputs an xyz file we need to re-write the PDBIDs before proceeding.
  // CONSOLIDATE ATOM AND MOLECULE PDBID's
  // quick loop through all atoms to make PDBID's pretty (1->N)
  if (system.molecules.size() > 0) {
    int molec_counter=1, atom_counter=1;
    for (int i=0; i<system.molecules.size(); i++) {
      system.molecules[i].PDBID = molec_counter;
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        system.molecules[i].atoms[j].PDBID = atom_counter;
        system.molecules[i].atoms[j].mol_PDBID = system.molecules[i].PDBID;
        atom_counter++;
      } // end loop j
      molec_counter++;
    } // end loop i
  } // end if molecules exist
}

void scaleCharges(System &system) {
  for (int i=0; i < system.molecules.size(); i++) {
    for (int j=0; j < system.molecules[i].atoms.size(); j++) {
      if (system.molecules[i].atoms[j].frozen)
        system.molecules[i].atoms[j].C *= system.constants.scale_charges_factor;
    }
  }
  printf("Finished scaling all atomic charges by %f.\n", system.constants.scale_charges_factor);
}

double getDOF(System &system) {
  // needs attention for more general definition
  int N = system.stats.count_movables;
  return (N>0) ? 3.0*N-3.0 : 3.0;
}

int getNlocal(System &system, int protoid) {
  // get the number of molecules of a given sorbate-type
  int N=0;
  for (int i=0; i<system.molecules.size(); i++)
    if (system.molecules[i].name == system.proto[protoid].name)
      N++;

  return N;
}

void initialVelMD(System &system, int startupflag) {
  double randv;
  int userflag=0, i, n, z;
  double v_init, v_init_AVG;

  // user-defined velocities
  if (startupflag && system.constants.md_manual_init_vel) {
    userflag=1;
    for (i=0; i<system.molecules.size(); i++) {
      for (n=0; n<3; n++) {
        randv = (getrand()*2 - 1) * sqrt(system.constants.md_init_vel * system.constants.md_init_vel/3.);
        system.molecules[i].vel[n] = randv; // that is, +- 0->1 * user param
      }
    }
    printf("Assigned initial velocities via user-defined value: %f A/fs\n",system.constants.md_init_vel);

    // thermostat information (and apply init. vel if needed)
  }
  if (system.constants.thermostat_type == THERMOSTAT_ANDERSEN || system.constants.thermostat_type == THERMOSTAT_NOSEHOOVER) {
    if (system.constants.md_mode == MD_MOLECULAR) {
      v_init_AVG=0;
      for (z=0; z<system.proto.size(); z++) {

        v_init = 1e-5*sqrt(system.constants.kb*system.constants.temp*system.proto[z].dof / (system.proto[z].mass*system.constants.amu2kg));
        system.proto[z].md_velx_goal = sqrt(v_init*v_init/3.);

        // apply thermostat velocities if user did not specify an init. vel.
        if (!userflag) {
          for (i=0; i<system.molecules.size(); i++) {
            if (system.proto[z].name == system.molecules[i].name) {
              v_init_AVG += v_init * (1. / (double)system.stats.count_movables);
              for (n=0; n<3; n++) {
                double pm = (getrand() > 0.5) ? 1.0 : -1.0;
                system.molecules[i].vel[n] = pm * system.proto[z].md_velx_goal;
              }
            }
          } // end molecules loop i
          system.constants.md_init_vel = v_init_AVG;
        } // end if user-defined init. vel's
      } // end prototype loop z
    }
    // FLEXIBLE MODELING -- "FREE" BONDED ATOMS
    else if (system.constants.md_mode == MD_FLEXIBLE || system.constants.md_mode == MD_ATOMIC) {
      v_init_AVG=0;
      int N = (system.constants.flexible_frozen ? system.constants.total_atoms : system.constants.total_atoms - system.stats.count_frozens);
      unsigned int dof_total=3.*N - 3.0; // - (int)system.constants.uniqueBonds.size();
      for (unsigned int i=0; i<system.molecules.size(); i++) {
        if (system.molecules[i].frozen && !system.constants.flexible_frozen) continue;
        for (unsigned int j=0; j<system.molecules[i].atoms.size(); j++) {
          // normalized atom velocity based on total DOF from bonds and such
          v_init = 1e-5*sqrt(system.constants.kb*system.constants.temp*dof_total/N / (system.molecules[i].atoms[j].mass*system.constants.amu2kg));
          v_init_AVG += v_init;
          system.molecules[i].atoms[j].md_velx_goal = sqrt(v_init*v_init/3.);
          // apply velocities to atoms
          if (!userflag) {
            for (n=0; n<3; n++) {
              double pm = (getrand() > 0.5) ? 1.0 : -1.0;
              system.molecules[i].atoms[j].vel[n] = pm * system.molecules[i].atoms[j].md_velx_goal;
            }
          }
        }
      }
      v_init_AVG /= (double)N;
      system.constants.md_init_vel = v_init_AVG;
    } // end if flexible MD
  } // end if thermostat

  // write initial velocities to the saved array for each molecule
  for (unsigned int i=0; i<system.molecules.size(); i++) {
    for (unsigned int n=0; n<3; n++) {
      system.molecules[i].original_vel[n] = system.molecules[i].vel[n];
      if (system.molecules[i].vel[n] != 0) system.constants.zero_init_vel_flag = 0; // flag this so that we can change original_vel to make VACF nonzero on first step.
    }
  }


} // end initialVelMD()

void consolidatePDBIDs(System &system) {
  // CONSOLIDATE ATOM AND MOLECULE PDBID's
  // quick loop through all atoms to make PDBID's pretty (1->N)
  int molec_counter=1, atom_counter=1;
  for (int i=0; i<system.molecules.size(); i++) {
    system.molecules[i].PDBID = molec_counter;
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      system.molecules[i].atoms[j].PDBID = atom_counter;
      system.molecules[i].atoms[j].mol_PDBID = system.molecules[i].PDBID;
      atom_counter++;
    } // end loop j
    molec_counter++;
  } // end loop i
}

int getNElectrons(System &system, int molid) {
  int i;
  int numelec=0;
  for (i=0; i < system.molecules[molid].atoms.size(); i++) {
    numelec += system.constants.elements[system.molecules[molid].atoms[i].name];
  }
  return numelec - system.constants.user_charge; // so if user says it's +2, we remove those.
}

int calcAtomPairs(System &system, int unique) {
  int pairs = 0;
  if (!unique) {
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        for (int k=0; k<system.molecules.size(); k++) {
          for (int l=0; l<system.molecules[k].atoms.size(); l++) {
            pairs++;
          }
        }
      }
    }
  } else { // unique pairs ((N^2 - N) / 2)
    for (int i=0; i<system.molecules.size(); i++) {
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        for (int k=i+1; k<system.molecules.size(); k++) {
          for (int l=0; l<system.molecules[k].atoms.size(); l++) {
            pairs++;
          }
        }
      }
    }

  }
  return pairs;
}

void updateMolecularDOFs(System &system) {
  unsigned int i,z;
  // updates the DOF of each molecule in the system
  // based on its prototype name info
  for (z=0; z<system.proto.size(); z++) {
    for (i=0; i<system.molecules.size(); i++) {
      if (system.proto[z].name == system.molecules[i].name) {
        system.molecules[i].dof = system.proto[z].dof;
      }
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 31/34: thole_iterative.cpp
// RELATIVE PATH: mcmd-cuda/thole_iterative.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>

#define MAX_ITERATION_COUNT 128

//set dipoles to alpha*E_static
void init_dipoles (System &system) {
  unsigned int i, j, p;
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      for (p=0; p<3; p++) {
        system.molecules[i].atoms[j].dip[p] =
          system.molecules[i].atoms[j].polar *
          (system.molecules[i].atoms[j].efield[p] + system.molecules[i].atoms[j].efield_self[p]);
        // improve convergence
        system.molecules[i].atoms[j].dip[p] *= system.constants.polar_gamma;
      }
    }
  }
  return;
}

void contract_dipoles (System &system, int * ranked_array ) {
  unsigned int i, j, ii, jj, p, index, n, ti, tj, tk, tl;

  for(i = 0; i < system.constants.total_atoms; i++) {
    index = ranked_array[i]; //do them in the order of the ranked index
    ii = index*3;

    ti = system.atommap[index][0];
    tj = system.atommap[index][1];

    if ( system.molecules[ti].atoms[tj].polar == 0 ) { //if not polar
      for (n=0; n<3; n++) {
        system.molecules[ti].atoms[tj].newdip[n] = 0;
        system.molecules[ti].atoms[tj].dip[n] = 0;
      }
      continue;
    }

    for(j = 0; j < system.constants.total_atoms; j++) {
      jj = j*3;
      if(index != j) {
        tk = system.atommap[j][0];
        tl = system.atommap[j][1];
        for(p = 0; p < 3; p++) {
          for (int q=0; q<3; q++) {
            // account for the 1/2 matrix
            if (!system.constants.full_A_matrix_option) {
              if (j>index) {
                system.molecules[ti].atoms[tj].efield_induced[p] -=
                  system.constants.A_matrix[jj+p][ii+q] * system.molecules[tk].atoms[tl].dip[q];
              } else {
                system.molecules[ti].atoms[tj].efield_induced[p] -=
                  system.constants.A_matrix[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
              }
              // full matrix computation
            } else {
              system.molecules[ti].atoms[tj].efield_induced[p] -=
                system.constants.A_matrix_full[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
            }
          } // end q
          // correct old matrix, written out dot prod
          //(system.constants.A_matrix[ii+p]+jj)[0] * system.molecules[tk].atoms[tl].dip[0] +
          //(system.constants.A_matrix[ii+p]+jj)[1] * system.molecules[tk].atoms[tl].dip[1] +
          //(system.constants.A_matrix[ii+p]+jj)[2] * system.molecules[tk].atoms[tl].dip[2];
        } // end p
      }
    } /* end j */

    /* dipole is the sum of the static and induced parts */
    for(p = 0; p < 3; p++) {
      system.molecules[ti].atoms[tj].newdip[p] = system.molecules[ti].atoms[tj].polar *
        (system.molecules[ti].atoms[tj].efield[p] +
         system.molecules[ti].atoms[tj].efield_self[p] +
         system.molecules[ti].atoms[tj].efield_induced[p]);

      if (system.constants.polar_gs || system.constants.polar_gs_ranked) {
        system.molecules[ti].atoms[tj].dip[p] = system.molecules[ti].atoms[tj].newdip[p];
      }
    }
  } /* end matrix multiply */

  return;
}

void calc_dipole_rrms (System &system) {
  unsigned int i, j, p;
  double carry;
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      // mean square distance
      system.molecules[i].atoms[j].dipole_rrms=0;
      for (p=0; p<3; p++) {
        carry = system.molecules[i].atoms[j].newdip[p] - system.molecules[i].atoms[j].olddip[p];
        system.molecules[i].atoms[j].dipole_rrms += carry*carry;
      }
      // normalize
      system.molecules[i].atoms[j].dipole_rrms /= dddotprod(system.molecules[i].atoms[j].newdip, system.molecules[i].atoms[j].newdip);
      system.molecules[i].atoms[j].dipole_rrms = sqrt(system.molecules[i].atoms[j].dipole_rrms);

      if (system.molecules[i].atoms[j].dipole_rrms != system.molecules[i].atoms[j].dipole_rrms)
        system.molecules[i].atoms[j].dipole_rrms=0;
    }
  }
  return;
}

int are_we_done_yet (System &system, int iteration_counter ) {
  unsigned int i, p, ti, tj;
  double allowed_sqerr, error;
  int N = system.constants.total_atoms;

  if (system.constants.polar_precision == 0.0) {  /* DEFAULT ... by fixed iteration ... */
    if(iteration_counter != system.constants.polar_max_iter)
      return 1;
  }
  else { /* ... or by dipole precision */
    allowed_sqerr = system.constants.polar_precision*system.constants.polar_precision*
      system.constants.DEBYE2SKA*system.constants.DEBYE2SKA;

    for(i = 0; i < N; i++) { //check the change in each dipole component
      ti= system.atommap[i][0];
      tj = system.atommap[i][1];
      for(p = 0; p < 3; p++) {
        error = system.molecules[ti].atoms[tj].newdip[p] -
          system.molecules[ti].atoms[tj].olddip[p];
        if(error*error > allowed_sqerr)
          return 1; //we broke tolerance
      }
    }


  }
  return 0;
}

void palmo_contraction (System &system, int * ranked_array ) {
  unsigned int i, j, ii, jj, index, p, q,ti,tj, tk, tl;
  int N = system.constants.total_atoms;

  /* calculate change in induced field due to this iteration */
  for(i = 0; i < N; i++) {
    index = ranked_array[i];
    ii = index*3;

    ti = system.atommap[index][0];
    tj = system.atommap[index][1];

    for (p=0; p<3; p++ )
      system.molecules[ti].atoms[tj].efield_induced_change[p] = -system.molecules[ti].atoms[tj].efield_induced[p];

    for(j = 0; j < N; j++) {
      jj = j*3;
      if(index != j) {
        tk = system.atommap[j][0];
        tl = system.atommap[j][1];
        for(p = 0; p < 3; p++) {
          for (q=0; q<3; q++) {
            // account for the 1/2 matrix
            if (!system.constants.full_A_matrix_option) {
              if (j>index) {
                system.molecules[ti].atoms[tj].efield_induced_change[p] -=
                  system.constants.A_matrix[jj+p][ii+q] * system.molecules[tk].atoms[tl].dip[q];
              } else {
                system.molecules[ti].atoms[tj].efield_induced_change[p] -=
                  system.constants.A_matrix[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
              }
              // full matrix
            } else {
              system.molecules[ti].atoms[tj].efield_induced_change[p] -=
                system.constants.A_matrix_full[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
            }

            // old correct full A matrix
            //system.molecules[ti].atoms[tj].efield_induced_change[p] -=
            //dddotprod((system.constants.A_matrix[ii+p]+jj), system.molecules[tk].atoms[tl].dip);
          } // end q
        }// end p
      }
    }
  }
}


void update_ranking (System &system, int * ranked_array ) {
  unsigned int i, j, k,l,sorted, tmp, trk, trl, trk1, trl1, rankedj, rankedj1;
  const double rmin = system.constants.polar_rmin*1.5;
  double r;

  int N = system.constants.total_atoms;

  // initialize rank metrics
  for (i=0; i<system.molecules.size(); i++)
    for (j=0; j<system.molecules[i].atoms.size(); j++)
      system.molecules[i].atoms[j].rank_metric = 0;


  // set rank metrics
  int hits=0;
  int paircount=0;
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      if (system.molecules[i].atoms[j].polar == 0) continue;
      for (k=i; k<system.molecules.size(); k++) {
        for (l=0; l<system.molecules[k].atoms.size(); l++) {
          if (system.molecules[k].atoms[l].polar ==0) continue;
          if ((i==k && j>=l)) continue; // don't do self, or double count.
          double* distances = getDistanceXYZ(system, i,j,k,l);
          r = distances[3]; // in MPMC, this is NOT rimg, as it is here. There may be a reason for that.
          if (r <= rmin) {
            system.molecules[i].atoms[j].rank_metric += 1.0;
            system.molecules[k].atoms[l].rank_metric += 1.0;
            hits++;
          }
          paircount++;
        } // l
      } // k
    } // j
  } // i end rank metric determination

  /* rank the dipoles by bubble sort */
  for(i = 0; i < N; i++) {
    for(j = 0, sorted = 1; j < (N-1); j++) {

      rankedj = ranked_array[j];
      trk = system.atommap[rankedj][0];
      trl = system.atommap[rankedj][1];

      rankedj1 = ranked_array[j+1];
      trk1 = system.atommap[rankedj1][0];
      trl1 = system.atommap[rankedj1][1];

      if(system.molecules[trk].atoms[trl].rank_metric < system.molecules[trk1].atoms[trl1].rank_metric) {
        sorted = 0;
        tmp = ranked_array[j];
        ranked_array[j] = ranked_array[j+1];
        ranked_array[j+1] = tmp;
      }
    }
    if(sorted) break;
  }
}


/* iterative solver of the dipole field tensor */
/* returns the number of iterations required */
int thole_iterative(System &system) {
  unsigned int i, j, N, p, ti, tj;
  unsigned int iteration_counter, keep_iterating;
  int *ranked_array;

  N = system.constants.total_atoms;

  /* array for ranking */
  ranked_array = (int *) calloc(N, sizeof(int));
  for(i = 0; i < N; i++) ranked_array[i] = i;

  //set all dipoles to alpha*E_static * polar_gamma
  init_dipoles(system);


  /* iterative solver of the dipole field equations */
  keep_iterating = 1;
  iteration_counter = 0;
  while (keep_iterating) {
    iteration_counter++;

    /* divergence detection */
    /* if we fail to converge, then return dipoles as alpha*E */
    if(iteration_counter >= MAX_ITERATION_COUNT && system.constants.polar_precision) 
    {
      for(i = 0; i < N; i++) {
        ti = system.atommap[i][0];
        tj = system.atommap[i][1];
        for(p = 0; p < 3; p++) {
          system.molecules[ti].atoms[tj].dip[p] =
            system.molecules[ti].atoms[tj].polar *
            (system.molecules[ti].atoms[tj].efield[p] +
             system.molecules[ti].atoms[tj].efield_self[p]);
          system.molecules[ti].atoms[tj].efield_induced_change[p] = 0.0; //so we don't break palmo
        }
      }
      //set convergence failure flag
      system.constants.iter_success = 1;
      printf("POLAR CONVERGENCE FAILURE\n");

      free(ranked_array);
      return(iteration_counter);
    }

    //zero out induced e-field
    for (i=0; i<system.molecules.size(); i++) {
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        for (p=0; p<3; p++)
          system.molecules[i].atoms[j].efield_induced[p] = 0;
      }
    }

    //save the current dipole information if we want to calculate precision (or if needed for relaxation)
    if ( system.constants.polar_rrms || system.constants.polar_precision > 0)  {
      for(i = 0; i < N; i++) {
        ti = system.atommap[i][0];
        tj = system.atommap[i][1];
        for(p = 0; p < 3; p++)
          system.molecules[ti].atoms[tj].olddip[p] = system.molecules[ti].atoms[tj].dip[p];
      }
    }

    // contract the dipoles with the field tensor (gauss-seidel/gs-ranked optional)
    contract_dipoles(system, ranked_array);

    if ( system.constants.polar_rrms || system.constants.polar_precision > 0 )
      calc_dipole_rrms(system);

    /* determine if we are done... */
    keep_iterating = are_we_done_yet(system, iteration_counter);

    // if we would be finished, contract once more to get the next induced field for palmo
    if (system.constants.polar_palmo && !keep_iterating) {
      palmo_contraction(system, ranked_array);
    }

    //new gs_ranking if needed
    if ( system.constants.polar_gs_ranked && keep_iterating )
      update_ranking(system, ranked_array);

    /* save the dipoles for the next pass */
    for(i = 0; i < N; i++) {
      ti = system.atommap[i][0];
      tj= system.atommap[i][1];
      for(p = 0; p < 3; p++) {
        system.molecules[ti].atoms[tj].dip[p] = system.molecules[ti].atoms[tj].newdip[p];
      }
    }

  } //end iterate
  free(ranked_array);

  /* return the iteration count */
  return(iteration_counter);
}





////////////////////////////////////////////////////////////////////////////////
// FILE 32/34: thole_iterative_omp.cpp
// RELATIVE PATH: mcmd-cuda/thole_iterative_omp.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>

#define MAX_ITERATION_COUNT 128

//set dipoles to alpha*E_static
void init_dipoles_omp (System &system) {
  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    unsigned int i, j, p;
    int counter=-1;
    for (i=0; i<system.molecules.size(); i++) {
      counter++;
      if ((counter + thread_id) % nthreads_local != 0) continue;
      for (j=0; j<system.molecules[i].atoms.size(); j++) {

        for (p=0; p<3; p++) {
          system.molecules[i].atoms[j].dip[p] =
            system.molecules[i].atoms[j].polar *
            (system.molecules[i].atoms[j].efield[p] + system.molecules[i].atoms[j].efield_self[p]);
          // improve convergence
          system.molecules[i].atoms[j].dip[p] *= system.constants.polar_gamma;
        }
      }
    }
  } // end OMP block
  return;
}

void contract_dipoles_omp (System &system, int * ranked_array ) {
  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    unsigned int i, j, ii, jj, p, index, n, ti, tj, tk, tl;

    int counter = -1;
    for(i = 0; i < system.constants.total_atoms; i++) {
      counter++;
      if ((counter + thread_id) % nthreads_local != 0) continue;

      index = ranked_array[i]; //do them in the order of the ranked index
      ii = index*3;

      ti = system.atommap[index][0];
      tj = system.atommap[index][1];

      if ( system.molecules[ti].atoms[tj].polar == 0 ) { //if not polar
        for (n=0; n<3; n++) {
          system.molecules[ti].atoms[tj].newdip[n] = 0;
          system.molecules[ti].atoms[tj].dip[n] = 0;
        }
        continue;
      }

      for(j = 0; j < system.constants.total_atoms; j++) {
        jj = j*3;
        if(index != j) {
          tk = system.atommap[j][0];
          tl = system.atommap[j][1];
          for(p = 0; p < 3; p++) {
            for (int q=0; q<3; q++) {
              // account for the 1/2 matrix
              if (!system.constants.full_A_matrix_option) {
                if (j>index) {
                  system.molecules[ti].atoms[tj].efield_induced[p] -=
                    system.constants.A_matrix[jj+p][ii+q] * system.molecules[tk].atoms[tl].dip[q];
                } else {
                  system.molecules[ti].atoms[tj].efield_induced[p] -=
                    system.constants.A_matrix[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
                }
                // full matrix computation
              } else {
                system.molecules[ti].atoms[tj].efield_induced[p] -=
                  system.constants.A_matrix_full[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
              }
            } // end q
            // correct old matrix, written out dot prod
            //(system.constants.A_matrix[ii+p]+jj)[0] * system.molecules[tk].atoms[tl].dip[0] +
            //(system.constants.A_matrix[ii+p]+jj)[1] * system.molecules[tk].atoms[tl].dip[1] +
            //(system.constants.A_matrix[ii+p]+jj)[2] * system.molecules[tk].atoms[tl].dip[2];
          } // end p
        }
      } /* end j */

      /* dipole is the sum of the static and induced parts */
      for(p = 0; p < 3; p++) {
        system.molecules[ti].atoms[tj].newdip[p] = system.molecules[ti].atoms[tj].polar *
          (system.molecules[ti].atoms[tj].efield[p] +
           system.molecules[ti].atoms[tj].efield_self[p] +
           system.molecules[ti].atoms[tj].efield_induced[p]);

        if (system.constants.polar_gs || system.constants.polar_gs_ranked) {
          system.molecules[ti].atoms[tj].dip[p] = system.molecules[ti].atoms[tj].newdip[p];
        }
      }
    } /* end matrix multiply  (i) */
  } // end OMP block
  return;
}

void calc_dipole_rrms_omp (System &system) {
  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    unsigned int i, j, p;
    double carry;
    int counter=-1;
    for (i=0; i<system.molecules.size(); i++) {
      counter++;
      if ((counter + thread_id) % nthreads_local != 0) continue;

      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        // mean square distance
        system.molecules[i].atoms[j].dipole_rrms=0;
        for (p=0; p<3; p++) {
          carry = system.molecules[i].atoms[j].newdip[p] - system.molecules[i].atoms[j].olddip[p];
          system.molecules[i].atoms[j].dipole_rrms += carry*carry;
        }
        // normalize
        system.molecules[i].atoms[j].dipole_rrms /= dddotprod(system.molecules[i].atoms[j].newdip, system.molecules[i].atoms[j].newdip);
        system.molecules[i].atoms[j].dipole_rrms = sqrt(system.molecules[i].atoms[j].dipole_rrms);

        if (system.molecules[i].atoms[j].dipole_rrms != system.molecules[i].atoms[j].dipole_rrms)
          system.molecules[i].atoms[j].dipole_rrms=0;
      }
    }
  } // end OMP block
  return;
}

int are_we_done_yet_omp (System &system, int iteration_counter ) {
  unsigned int i, p, ti, tj;
  double allowed_sqerr, error;
  int N = system.constants.total_atoms;

  if (system.constants.polar_precision == 0.0) {  /* DEFAULT ... by fixed iteration ... */
    if(iteration_counter != system.constants.polar_max_iter)
      return 1;
  }
  else { /* ... or by dipole precision */
    allowed_sqerr = system.constants.polar_precision*system.constants.polar_precision*
      system.constants.DEBYE2SKA*system.constants.DEBYE2SKA;

    for(i = 0; i < N; i++) { //check the change in each dipole component
      ti= system.atommap[i][0];
      tj = system.atommap[i][1];
      for(p = 0; p < 3; p++) {
        error = system.molecules[ti].atoms[tj].newdip[p] -
          system.molecules[ti].atoms[tj].olddip[p];
        if(error*error > allowed_sqerr)
          return 1; //we broke tolerance
      }
    }


  }
  return 0;
}

void palmo_contraction_omp (System &system, int * ranked_array ) {
  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int nthreads_local = omp_get_num_threads();
    unsigned int i, j, ii, jj, index, p, q,ti,tj, tk, tl;
    int N = system.constants.total_atoms;
    const int fao = system.constants.full_A_matrix_option;

    /* calculate change in induced field due to this iteration */
    int counter=-1;
    for(i = 0; i < N; i++) {
      counter++;
      if ((counter + thread_id) % nthreads_local != 0) continue;
      index = ranked_array[i];
      ii = index*3;

      ti = system.atommap[index][0];
      tj = system.atommap[index][1];

      for (p=0; p<3; p++ )
        system.molecules[ti].atoms[tj].efield_induced_change[p] = -system.molecules[ti].atoms[tj].efield_induced[p];

      for(j = 0; j < N; j++) {
        jj = j*3;
        if(index != j) {
          tk = system.atommap[j][0];
          tl = system.atommap[j][1];
          for(p = 0; p < 3; p++) {
            for (q=0; q<3; q++) {
              // account for the 1/2 matrix
              if (!fao) {
                if (j>index) {
                  system.molecules[ti].atoms[tj].efield_induced_change[p] -=
                    system.constants.A_matrix[jj+p][ii+q] * system.molecules[tk].atoms[tl].dip[q];
                } else {
                  system.molecules[ti].atoms[tj].efield_induced_change[p] -=
                    system.constants.A_matrix[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
                }
                // full matrix
              } else {
                system.molecules[ti].atoms[tj].efield_induced_change[p] -=
                  system.constants.A_matrix_full[ii+p][jj+q] * system.molecules[tk].atoms[tl].dip[q];
              }
            } // end q
          }// end p
        }
      }
    }
  }// end OMP block
  return;
}


void update_ranking_omp (System &system, int * ranked_array ) {
  unsigned int i, j, k,l,sorted, tmp, trk, trl, trk1, trl1, rankedj, rankedj1;
  const double rmin = system.constants.polar_rmin*1.5;
  double r;

  int N = system.constants.total_atoms;

  // initialize rank metrics
  for (i=0; i<system.molecules.size(); i++)
    for (j=0; j<system.molecules[i].atoms.size(); j++)
      system.molecules[i].atoms[j].rank_metric = 0;


  // set rank metrics
  int hits=0;
  int paircount=0;
  for (i=0; i<system.molecules.size(); i++) {
    for (j=0; j<system.molecules[i].atoms.size(); j++) {
      if (system.molecules[i].atoms[j].polar == 0) continue;
      for (k=i; k<system.molecules.size(); k++) {
        for (l=0; l<system.molecules[k].atoms.size(); l++) {
          if (system.molecules[k].atoms[l].polar ==0) continue;
          if ((i==k && j>=l)) continue; // don't do self, or double count.
          double* distances = getDistanceXYZ(system, i,j,k,l);
          r = distances[3]; // in MPMC, this is NOT rimg, as it is here. There may be a reason for that.
          if (r <= rmin) {
            system.molecules[i].atoms[j].rank_metric += 1.0;
            system.molecules[k].atoms[l].rank_metric += 1.0;
            hits++;
          }
          paircount++;
        } // l
      } // k
    } // j
  } // i end rank metric determination

  /* rank the dipoles by bubble sort */
  for(i = 0; i < N; i++) {
    for(j = 0, sorted = 1; j < (N-1); j++) {

      rankedj = ranked_array[j];
      trk = system.atommap[rankedj][0];
      trl = system.atommap[rankedj][1];

      rankedj1 = ranked_array[j+1];
      trk1 = system.atommap[rankedj1][0];
      trl1 = system.atommap[rankedj1][1];

      if(system.molecules[trk].atoms[trl].rank_metric < system.molecules[trk1].atoms[trl1].rank_metric) {
        sorted = 0;
        tmp = ranked_array[j];
        ranked_array[j] = ranked_array[j+1];
        ranked_array[j+1] = tmp;
      }
    }
    if(sorted) break;
  }
  return;
}


/* iterative solver of the dipole field tensor */
/* returns the number of iterations required */
int thole_iterative_omp(System &system) {

  omp_set_num_threads(system.constants.openmp_threads);
  int nthreads = omp_get_num_threads();

  unsigned int i, j, N, p, ti, tj;
  unsigned int iteration_counter, keep_iterating;
  int *ranked_array;

  N = system.constants.total_atoms;

  /* array for ranking */
  ranked_array = (int *) calloc(N, sizeof(int));
  for(i = 0; i < N; i++) ranked_array[i] = i;

  //set all dipoles to alpha*E_static * polar_gamma
  init_dipoles_omp(system);


  /* iterative solver of the dipole field equations */
  keep_iterating = 1;
  iteration_counter = 0;
  while (keep_iterating) {
    iteration_counter++;

    /* divergence detection */
    /* if we fail to converge, then return dipoles as alpha*E */
    if(iteration_counter >= MAX_ITERATION_COUNT && system.constants.polar_precision)
    {
      omp_set_num_threads(system.constants.openmp_threads);
      int nthreads = omp_get_num_threads();
#pragma omp parallel
      {
        int thread_id = omp_get_thread_num();
        int nthreads_local = omp_get_num_threads();
        unsigned int tii,tjj,pp;
        int counter=-1;
        for(i = 0; i < N; i++) {
          counter++;
          if ((counter + thread_id) % nthreads_local != 0) continue;
          tii = system.atommap[i][0];
          tjj = system.atommap[i][1];
          for(pp = 0; pp < 3; pp++) {
            system.molecules[tii].atoms[tjj].dip[pp] =
              system.molecules[tii].atoms[tjj].polar *
              (system.molecules[tii].atoms[tjj].efield[pp] +
               system.molecules[tii].atoms[tjj].efield_self[pp]);
            system.molecules[tii].atoms[tjj].efield_induced_change[pp] = 0.0; //so we don't break palmo
          }
        }
      } // end OMP block
      //set convergence failure flag
      system.constants.iter_success = 1;
      printf("POLAR CONVERGENCE FAILURE\n");

      free(ranked_array);
      return(iteration_counter);
    }

    //zero out induced e-field
    for (i=0; i<system.molecules.size(); i++) {
      for (j=0; j<system.molecules[i].atoms.size(); j++) {
        for (p=0; p<3; p++)
          system.molecules[i].atoms[j].efield_induced[p] = 0;
      }
    }

    //save the current dipole information if we want to calculate precision (or if needed for relaxation)
    if ( system.constants.polar_rrms || system.constants.polar_precision > 0)  {
      for(i = 0; i < N; i++) {
        ti = system.atommap[i][0];
        tj = system.atommap[i][1];
        for(p = 0; p < 3; p++)
          system.molecules[ti].atoms[tj].olddip[p] = system.molecules[ti].atoms[tj].dip[p];
      }
    }

    // contract the dipoles with the field tensor (gauss-seidel/gs-ranked optional)
    contract_dipoles_omp(system, ranked_array);

    if ( system.constants.polar_rrms || system.constants.polar_precision > 0 )
      calc_dipole_rrms_omp(system);

    /* determine if we are done... */
    keep_iterating = are_we_done_yet_omp(system, iteration_counter);

    // if we would be finished, contract once more to get the next induced field for palmo
    if (system.constants.polar_palmo && !keep_iterating) {
      palmo_contraction_omp(system, ranked_array);
    }

    //new gs_ranking if needed
    if ( system.constants.polar_gs_ranked && keep_iterating )
      update_ranking_omp(system, ranked_array);

    /* save the dipoles for the next pass */
    for(i = 0; i < N; i++) {
      ti = system.atommap[i][0];
      tj= system.atommap[i][1];
      for(p = 0; p < 3; p++) {
        system.molecules[ti].atoms[tj].dip[p] = system.molecules[ti].atoms[tj].newdip[p];
      }
    }


  } //end iterate
  free(ranked_array);

  /* return the iteration count */
  return(iteration_counter);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 33/34: tt.cpp
// RELATIVE PATH: mcmd-cuda/tt.cpp
////////////////////////////////////////////////////////////////////////////////

#include <string>
#include <algorithm>
#include <stdio.h>
#include <math.h>
#include <map>
#include <string>
#include <stdlib.h>

using namespace std;

/* POTENTIAL ENERGY STUFF */
// Credit to Adam Hogan for originally coding this
// algorithm in MPMC.

// Long range energy for a pair
double tt_lrc(System &system, double c6, double c8, double c10) {
  const double rc = system.pbc.cutoff;
  const double rc2 = rc*rc;
  const double rc5 = rc2*rc2*rc;
  return -4.0*M_PI*(c6/(3.0*rc*rc2) + c8/(5.0*rc5) + c10/(7.0*rc5*rc2))/system.pbc.volume;
}

// self energy for an atom
double tt_self(System &system, int i, int j) {
  const double rc = system.pbc.cutoff;
  const double rc2 = rc*rc;
  const double rc5 = rc2*rc2*rc;
  const double c6 = system.molecules[i].atoms[j].c6;
  const double c8 = system.molecules[i].atoms[j].c8;
  const double c10 = system.molecules[i].atoms[j].c10;
  return -4.0*M_PI*(c6/(3.0*rc2*rc) + c8/(5.0*rc5) + c10/(7.0*rc5*rc2))/system.pbc.volume;
}

// f_2n(bR) damping function in the paper.
double tt_damp(int n, double br) {
  double sum=0;
  int i;
  for (i=0; i<=n; i++)
    sum += pow(br,i)/factorial(i);

  const double result = 1.0 - exp(-br)*sum;

  if (result>0.000000001)
    return result;
  else
    return 0.0;
}

/* the Tang-Toennies potential for the entire system */
double tt(System &system) {
  double potential=0, repulsive=0, attractive = 0;
  double c6,c8,c10,sig,b; // for the pair itself.

  // energy from atom pairs
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      for (int k=i; k<system.molecules.size(); k++) {
        for (int l=0; l<system.molecules[k].atoms.size(); l++) {
          // skip frozens
          if (system.molecules[i].frozen && system.molecules[k].frozen) continue;

          // do mixing
          c6  = tt_c6(system.molecules[i].atoms[j].c6, system.molecules[k].atoms[l].c6);
          c8  = tt_c8(system.molecules[i].atoms[j].c8, system.molecules[k].atoms[l].c8);
          c10 = tt_c10(c6,c8);
          sig = tt_sigma(system.molecules[i].atoms[j].sig, system.molecules[k].atoms[l].sig);
          b   = tt_b(system.molecules[i].atoms[j].eps, system.molecules[k].atoms[l].eps);

          // LRC applies to all unique pairs (and should include intramolec.)
          if (system.constants.rd_lrc && ((i==k && j<l) || (i<k))   ) {
            potential += tt_lrc(system, c6, c8, c10);
          }

          double* distances = getDistanceXYZ(system, i,j,k,l);
          const double r = distances[3];
          const double r2 = r*r;
          const double r4 = r2*r2;
          const double r6 = r4*r2;
          const double r8 = r6*r2;
          const double r10 = r8*r2;
          if (i<k) { // not intramolecular
            repulsive = 315.7750382111558307123944638*exp(-b*(r-sig));

            attractive = -tt_damp(6,b*r)*c6/r6 - tt_damp(8,b*r)*c8/r8 - tt_damp(10,b*r)*c10/r10;

            // total potential from this pair with LRC.
            potential += attractive + repulsive;
          }// end if within r_c
        }// end l
      }// end k
    }// end j
  }// end i

  // and calculate self LRC contribution to energy if needed.
  if (system.constants.rd_lrc) {
    for (int i=0; i<system.molecules.size(); i++) {
      if (system.molecules[i].frozen) continue; // skip frozen
      for (int j=0; j<system.molecules[i].atoms.size(); j++) {
        potential += tt_self(system, i, j);
      }
    }
  }
  return potential;
}



/* FORCE STUFF, -dU/dr */
// Douglas Franz, 2017

void tt_forces(System &system) {
  double c6,c8,c10,sig,b; // for the pair itself.
  double holder; // temp to store forces
  double sum,innersum,A,B; // temp to store damping sum for dispersion forces
  double ctmp; // C parameter tmp

  // energy from atom pairs
  for (int i=0; i<system.molecules.size(); i++) {
    for (int j=0; j<system.molecules[i].atoms.size(); j++) {
      for (int k=i; k<system.molecules.size(); k++) {
        for (int l=0; l<system.molecules[k].atoms.size(); l++) {
          // skip frozens
          if (system.molecules[i].frozen && system.molecules[k].frozen) continue;

          // do mixing
          c6  = tt_c6(system.molecules[i].atoms[j].c6, system.molecules[k].atoms[l].c6);
          c8  = tt_c8(system.molecules[i].atoms[j].c8, system.molecules[k].atoms[l].c8);
          c10 = tt_c10(c6,c8);
          sig = tt_sigma(system.molecules[i].atoms[j].sig, system.molecules[k].atoms[l].sig);
          b   = tt_b(system.molecules[i].atoms[j].eps, system.molecules[k].atoms[l].eps);

          double* distances = getDistanceXYZ(system, i,j,k,l);
          const double r = distances[3];
          double ir_array[13]; // from r^0 to r^-12
          ir_array[0] = 1.0;
          ir_array[1] = 1./distances[3];
          for (int z=2; z<13; z++) ir_array[z] = ir_array[z-1]*ir_array[1]; // assign r^-2, r^-3, ... r^-12

          if (i<k) { // not intramolecular
            for (int q=0; q<3; q++) { // 3 DIMS
              holder = 0;

              // repulsion force
              holder += 315.7750382111558307123944638*b*distances[q]*exp(b*sig)*exp(-b*r)/r;

              // damped dispersion force (attractive)
              sum = 0;
              for (int d=6; d<=10; d+=2) { // so we cover d6, d8, d10 terms.
                if (d==6) ctmp = c6;
                else if (d==8) ctmp = c8;
                else if (d==10) ctmp = c10;

                sum += -d*distances[q]*ctmp*ir_array[d+2]; // e.g. for d10, we divide by ir_array[12], which is r^-12.
                innersum = 0;
                for (int n=0; n<d+2; n++) {  // e.g., for 10-damping, this sum goes from n=0 -> n=11
                  if (n==0) {
                    A = (d-n)*pow(b,n)/factorial(n);
                    B = 0;
                  } else if (n==d+1) {
                    A = 0;
                    B = pow(b,n)/factorial(n-1);
                  } else {
                    A = (d-n)*pow(b,n)/factorial(n);
                    B = pow(b,n)/factorial(n-1);
                  }
                  innersum += (A+B)*ir_array[d+1-n]; // so for n=0 and 10-damping, the last term in sum, we take ir_array[11] = r^-11
                }
                sum += innersum*ctmp*distances[q]*exp(-b*r)/r;

              } // end damping functions
              holder += sum;


              // Apply Newton pair for this dimension
              system.molecules[i].atoms[j].force[q] += holder;
              system.molecules[k].atoms[l].force[q] -= holder;
            } // end 3D

          }// end if not intramolec.
        }// end l
      }// end k
    }// end j
  }// end i
}







////////////////////////////////////////////////////////////////////////////////
// FILE 34/34: usefulmath.cpp
// RELATIVE PATH: mcmd-cuda/usefulmath.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include <stdlib.h>

double dddotprod( double * a, double * b ) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

double iidotprod( int * a, int * b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

double * crossprod( double * a, double * b) {
    static double output[3];

    output[0] = a[1]*b[2] - a[2]*b[1];
    output[1] = a[2]*b[0] - a[0]*b[2];
    output[2] = a[0]*b[1] - a[1]*b[0];

    return output;
}

// custom erf^-1(x)
// http://stackoverflow.com/questions/27229371/inverse-error-function-in-c
double erfInverse(double x) {

    double tt1, tt2, lnx, sgn;
    sgn = (x < 0) ? -1.0 : 1.0;

    x = (1 -x)*(1 + x);
    lnx = log(x);

    tt1 = 2/(M_PI*0.147) + 0.5 * lnx;
    tt2 = 1/(0.147) * lnx;

    return (sgn*sqrt(-tt1 + sqrt(tt1*tt1 - tt2)));
}

double factorial(double f) {
    if ( f==0 )
        return 1.0;
    return(f * factorial(f - 1));
}




