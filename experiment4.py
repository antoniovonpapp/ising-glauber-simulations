import numpy as np

from ising import run_chain_experiment
from analysis import (
    estimate_event,
    magnetization_confidence_intervals)

# CREATE FOLDER TO SAVE RESULTS
from pathlib import Path
Path("results/experiment_4").mkdir(parents=True, exist_ok=True)

# PARAMETERS

SEED = 1
RUNS = 500
BETA = 0.6
N_VALUES = [1,2,4,5,7,8,9,10,11,12,13]
SWEEPS = 50000
KEEP_PATHS = 0
rng = np.random.default_rng(SEED)

# Simulation

for n in N_VALUES:
    N = n**2
    T = SWEEPS*N

    # Ten observations point per Sweep
    times = np.unique(
        np.linspace(0,T,SWEEPS*10+1).astype(int)
    )

    print(f"n={n}")

    # Event: {M_t > 0} => threshold=1

    result = run_chain_experiment(
        n, BETA, times, RUNS, rng, thresholds=1, start="plus", keep_paths=KEEP_PATHS 
    )

    interval = estimate_event(
        counts = result["counts"],
        runs=RUNS,
        stationary_probability=0.5
    )

    p_lower = interval["lower"]+0.5
    p_upper = interval["upper"]+0.5

    t_mag_interval = magnetization_confidence_intervals(result["times"],p_lower,threshold=0.75)
    
    result.update(
        seed=SEED,
        L_hat = interval["estimate"],
        L_lower=interval["lower"],
        L_upper=interval["upper"],
        p_lower=p_lower,
        p_upper=p_upper,
        t_mag_interval=t_mag_interval
    )

    np.savez_compressed(f"results/experiment_4/beta{BETA}_n{n}.npz", **result)