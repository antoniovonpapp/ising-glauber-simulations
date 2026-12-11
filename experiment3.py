import numpy as np
from datetime import datetime

from ising import run_coupling_experiment
from analysis import(
 empirical_coupling_threshold,
 coupling_quantiles_confidence_intervals,
 hamming_upper_bound,
 fast_mixing_upper_bound   
)

# CREATE FOLDER TO SAVE RESULTS
from pathlib import Path
Path("results/experiment_3").mkdir(parents=True, exist_ok=True)

# ------------------------
# PARAMETERS
# ------------------------

SEED = 1
RUNS = 500

BETA_VALUES = [0.1, 0.2]
N_VALUES = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,
                21,23,25,27,29,31,33,35,37,40,43,46,49,52,55,60,70]    # side lengths n

FIXED_N = 40                # side length n
SWEEPS = 30

rng = np.random.default_rng(SEED)

# ------------------------
# SIMULATION
# ------------------------

for beta in BETA_VALUES:
    for n in N_VALUES:
        print("Beta:")
        print(beta)
        print("n:")
        print(n)
        print(datetime.now())
        N = n**2
        T = SWEEPS*N
        times = np.unique(np.linspace(0,T,SWEEPS*100+1).astype(int))    # Roughly SWEEPS=30*100 + 1 times for which data is saved

        result = run_coupling_experiment(n,beta,times,RUNS,rng)
        coupling_times = result["coupling_times"]

        # Empirical 75% coupling-time quantile
        t_coup = empirical_coupling_threshold(coupling_times,0.25)
        if t_coup is None:
            t_coup = np.nan

        # 95% Confidence Interval for t_coup
        t_coup_low, t_coup_high = coupling_quantiles_confidence_intervals(coupling_times, 0.25,0.05)

        # Add used SEED and quantiles to result dictionary
        result.update(
            seed=SEED,
            t_coup_hat=t_coup,
            t_coup_high=t_coup_high,
            t_coup_low=t_coup_low,
            D_bound= hamming_upper_bound(N,beta,times),
            t_bound= fast_mixing_upper_bound(N,beta,0.25)
        )

        # Save data
        np.savez_compressed(
            f"results/experiment_3/coupling_n{n}_beta{beta}.npz",
            **result
        )