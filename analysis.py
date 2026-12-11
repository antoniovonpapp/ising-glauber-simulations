import numpy as np
from scipy.stats import beta as beta_distribution, binom

def clopper_pearson(counts, runs, alpha=0.05):
    '''
    Compute Clopper-Pearson confidence intervals for binomial probabilities.
    counts ~ Bin(runs, p), where p is the event probability for which we construct a confidence interval.
    p_hat = counts/runs is our estimated probability. This function calculates the confidence interval with lower <= p_hat <= upper
    Input:
        counts: array with number of runs in which the event holds at each observation time
        runs: number of total runs
        alpha: significance level for the two-sided confidence interval (default: 0.05)
    Output:
        lower: array with lower value of confidence interval for each time
        upper: array with upper value of confidence interval for each time
    '''
    counts = np.asarray(counts)

    # Boundary values for the cases counts = 0 and counts = runs
    lower = np.zeros(counts.shape)
    upper = np.ones(counts.shape)

    has_successes = counts>0    # Boolean array, False if counts=0, else True
    has_failures = counts<runs       # Boolean array, False if counts=runs, else True

    lower[has_successes] = beta_distribution.ppf(
        alpha/2,
        counts[has_successes],
        runs - counts[has_successes] + 1
    )

    upper[has_failures] = beta_distribution.ppf(
        1 - alpha/2,
        counts[has_failures] + 1,
        runs - counts[has_failures]
    )
    return lower, upper

def estimate_event(counts, runs, stationary_probability, alpha=0.05):
    '''
    Estimate L_N(t) = P_+ (X_t in A_t) - pi(A_t) at each observation time
    Input:
        counts: array with number of runs in which the event holds at each observation time
        runs: number of total runs
        stationary_probability: known equilibrium probability of the event at each observation time
        alpha: significance level for the two-sided confidence interval (default: 0.05)
    
    Returns the estimate and its lower and upper pointwise confidence limits.
    '''
    lower, upper = clopper_pearson(counts, runs, alpha)

    stationary = np.broadcast_to(stationary_probability, counts.shape)  # array of same shape as counts, lower and upper
    return dict(
        estimate = np.asarray(counts)/ runs - stationary,
        lower = lower-stationary,
        upper = upper - stationary
    )

def empirical_coupling_threshold(coupling_times, epsilon=0.25):
    '''
    Find the first time at which at most a fraction epsilon of the runs remain uncoupled.
    i.e. the first time where the probability of coupling_time > t <= epsilon
        
    Input:
        coupling_times: one coupling time per run. Use NaN for runs that did not couple before the simulation ended.
        epsilon: Maximum fraction of runs allowed to remain uncoupled (default: 0.25).

    Return the threshold in time steps, or None if it was not reached during the simulation.
    '''
    taus = np.asarray(coupling_times)
    taus = np.where(np.isnan(taus), np.inf, taus)
    taus = np.sort(taus)

    # Maximum number of runs that are allowed to be uncoupled
    allowed = int(np.floor(len(taus)*epsilon))

    # Find the coupling time such that only 'allowed' coupling times are larger
    threshold = taus[len(taus) - allowed - 1]

    # If the threshold is infinity, it was not reached
    if not np.isfinite(threshold):
        return None
        
    return int(threshold)
    
def mean_magnetization_beta_zero(N, times):
    '''
    Compute the expected magnetization at beta = 0 when started from the all-plus configuration
    Input:
        N: total number of spins
        times: each observation time where the expected magnetization is calculated
    Output: expected magnetization at each time in times
    '''

    # Expected magnetization m(t) = N(1 - 1/N)^t
    exp_mag = N * (1 - 1/N)**times
    return exp_mag

def stationary_positive_tail_beta_zero(N, thresholds):
    '''
    Compute the stationary probability P(M >= threshold) at beta = 0.
    Input:
        N: total number of spins
        thresholds: magnetization thresholds
    Output: stationary probability that the magnetization is at least the given threshold
    '''
    thresholds = np.asarray(thresholds)
    # M = 2B - N, thus M >= threshold => B >= (N + threshold)/2
    k = np.ceil((N + thresholds) / 2)
    # B is bin(N, 0.5)
    return binom.sf(k - 1, N, 0.5)   # We need P(B > k-1) = P(B >= k)

def chebyshev_lower_bound(N, times):
    '''
    Compute the Chebyshev lower bound on the total variation distance d(t) at beta = 0, when started from the all-plus configuration
    Input:
        N: total number of spins
        times: observation times

    Return the lower bound at each observation time, with negative values replaced by zero
    '''
    # Expected magnetization at beta = 0
    m = mean_magnetization_beta_zero(N, times)
    # Chebyshev bound: 1 - 8N / m(t)^2
    bound = 1 - 8 * N / m**2
    return np.maximum(0, bound)

def hamming_upper_bound(N, beta, times):
    '''
    Compute an upper bound for the expected Hamming distance
    Input:
        N: total number of spins
        beta: inverse temperature
        times: time steps where the bound is calculated
    Output: upper bound for the Hamming distance at each time
    '''
    c = 1 - 4 * np.tanh(beta)
    # Hamming distance upper bound: N * (1 - c/N)^t
    return N * (1 - c/N)**times

def fast_mixing_upper_bound(N, beta, epsilon=0.25):
    '''
    Compute an upper bound for the mixing time.
    Input:
        N: total number of spins
        beta: inverse temperature
        epsilon: desired distance from the stationary distribution
    '''
    c = 1 - 4 * np.tanh(beta)
    # Under assumption c >= 0:
    bound = N/c * np.log(N/epsilon)
    return int(np.ceil(bound))
    
def coupling_quantiles_confidence_intervals(coupling_times, epsilon=0.25, alpha=0.05):
    '''
    Compute a confidence interval for the (1-epsilon)-quantile
    of the empirical coupling times, since the (1-epsilon)-quantile is our estimated coupling time
    B~Bin(runs, 1-epsilon): by symmetry the lower and upper binomial leave alpha/2 probability in each tail.
    Reference:
        David, H. A. and Nagaraja, H. N. (2003): Order Statistics, 3rd ed., Section 7.1
    Input:
        coupling_times: coupling times
        epsilon
        alpha: confidence level
    Output:
        lower
        upper
    '''
    taus = np.sort(np.asarray(coupling_times))
    runs = len(taus)

    p = 1 - epsilon

    lower_index = int(binom.ppf(alpha/2, runs, p))
    upper_index = int(binom.ppf(1-alpha/2, runs, p)) + 1

    # Since arrays start with index 0, shift the index 1 back
    lower = taus[lower_index-1]
    upper = taus[upper_index-1]

    return lower,upper

def magnetization_confidence_intervals(times, lower_bound, threshold=0.75):
    '''
    Return the last observed time before the lower bound of the confidence interval falls to or below the threshold.
    If threshold is not reached: return nan
    
    Input:
        times: times for lower_bound entries
        lower_bound  
    '''

    times = np.asarray(times)
    lower_bound = np.asarray(lower_bound)

    crossing = np.where(lower_bound<=threshold)[0]

    # If never reached:
    if len(crossing)==0:
        return np.nan

    if crossing[0]==0: return 0

    return int(times[crossing[0] - 1])