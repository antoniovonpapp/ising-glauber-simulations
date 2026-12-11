import numpy as np
from scipy.sparse import csr_matrix

def make_neighbours(n):
    # Order vertices from 0 to n^2 - 1
    # For each side size n, return a list of neighbours for each vertex
    neighbours = []
    for i in range(n):
        for j in range(n):
            adjacent = []
            if i>0:     adjacent.append((i-1)*n+j)
            if i<n-1:   adjacent.append((i+1)*n+j)
            if j>0:     adjacent.append(i*n+(j-1))
            if j<n-1:   adjacent.append(i*n+(j+1))
            neighbours.append(adjacent)
    return neighbours

def local_field(sigma, v, neighbours):
    # Calculate h_sigma(v)
    return sum(sigma[w] for w in neighbours[v])

def p_plus(sigma, v, beta, neighbours):
    # Calculate transition probability p(sigma, v)
    p = 0.5 * (1.0 + np.tanh(beta*local_field(sigma, v, neighbours)))
    return p

def initial_state(n, start):
    # Creates initial state für start="plus" or start="minus"
    if start not in ("plus", "minus"):
        raise ValueError("start must be 'plus' or 'minus'")
    value = 1
    if start=="minus": value = -1
    return np.full(n*n, value)

def magnetization(sigma):
    return np.sum(sigma) #Calculates the magnetization of the configuration

def random_update(N, rng):
    # Selects a random vertex and a random number between 0 and 1
    return rng.integers(N), rng.random()

def update_vertex(sigma, v, u, beta, neighbours):
    #Update configuration and return difference of spins
    old = sigma[v]
    new = -1
    if u < p_plus(sigma, v, beta, neighbours): new = +1

    # Update sigma: 
    sigma[v] = new
    # Return difference in spin, updates the value outside of the function
    return new - old

def crosses(sigma, neighbours, starts, target):
    # Check if a positive-spin path connects the starts to the target
    # Create list of possible starting states
    stack = [v for v in starts if sigma[v] == 1]
    # Create set of vertices already visited 
    seen = set(stack)

    while stack:
        #Take one vertex of stack and eliminate it of the list
        v = stack.pop()
        if(target(v)):
            #If v is in the target, it can be reached by a Plus path from starts.
            return True

        for w in neighbours[v]:
            if sigma[w]==1 and w not in seen:
                # w has positive spin and can be reached
                seen.add(w)
                stack.append(w)
    #If stack is empty and target was not reached, target cannot be reached with positive spins starting from starts
    return False

def in_S_plus(sigma, n):
    # Convert sigma to a one-dimensional numpy array
    sigma = np.asarray(sigma).reshape(-1) 
    neighbours = make_neighbours(n)

    # Vertices at the left border
    left = range(0, n*n, n)
    # Target function: True for vertices at the right border
    def target_right(v):
        return v in range(n-1, n*n, n)
    # Check if Plus crossing from left to right
    left_to_right = crosses(sigma, neighbours, left, target_right)

    # Vertices at the bottom border
    bottom = range(n)
    # Target function: True for vertices at the top border
    def target_top(v):
        return v >= n*(n-1)
    # Check if Plus crossing from top to bottom
    # The order of the borders does not matter
    top_to_bottom = crosses(sigma, neighbours, bottom, target_top)

    # Return True if there are both plus crossings from left_to_right and top_to_bottom 
    return left_to_right and top_to_bottom

def simulate_chain(n, beta, times, rng, start):
    """
    Simulate a chain and record the magnetization at selected time steps
    Input:
        n: side length of the n x n lattice
        beta: inverse temperature
        times: list of time steps at which the magnetization is recored
        rng: random number generator
        start: initial state, either "plus" or "minus" 
    Output: 
        values: magnetization values at each time in times
    """

    sigma = initial_state(n, start)
    neighbours = make_neighbours(n)
    M = magnetization(sigma)
    t = 0 # Initial time 
    values = np.empty(len(times)) 

    for k, target in enumerate(times):
        while t < target:
            v, u = random_update(n*n, rng)
            M += update_vertex(sigma, v, u, beta, neighbours)
            t += 1
        values[k] = M
    return values

def simulate_coupled_pair(n, beta, times, rng):
    '''
    Simulate two coupled chains, one starting from all-plus and one from all-minus
    Input:
        n: side length of the n x n lattice
        beta: inverse temperature
        times: list of time steps at which the magnetization is recored
        rng: random number generator 
    Output: 
        values: distance between the two chains at each time in times
        t: coupling time if the chains couple, else 'None' 
    '''
    x = initial_state(n, "plus")
    y = initial_state(n, "minus")
    neighbours = make_neighbours(n)

    D = n*n     #Initial distance between x and y (plus and minus)
    t = 0       #Initial time

    values = np.zeros(len(times))
    for k, target in enumerate(times):
        while t < target:
            v, u = random_update(n*n, rng)
            old_difference = int(x[v] != y[v]) # 1 if x and y differ on v, else 0

            update_vertex(x, v, u, beta, neighbours)
            update_vertex(y, v, u, beta, neighbours)

            D += int(x[v] != y[v]) - old_difference # New distance between x and y

            t+= 1   # Increase t counter

            if D == 0:
                # If distance is 0 the chains have coupled
                return values, t
        values[k] = D
    #If the chains never coupled, coupling time is 'None'
    return values, None

def run_chain_experiment(n, beta, times, runs, rng, thresholds, start, keep_paths=0):
    '''
    Run the same chain several times and collect data
    Input:
        n: side length of the n x n lattice
        beta: inverse temperature
        times: times where the Magnetization is recorded
        runs: number of independent simulations
        rng: random number generator 
        thresholds: threshold values for the magnetization
        start: starting configuration ("plus" or "minus")
        keep_paths: number of complete magnetization paths to be saved

    For every run, a chain is simulated and the magnetization M is recorded.
    Count how often M is greater or equal than the threshold,
    calculate the mean of M and optionally save individual paths.
    Output: 
        dict: dictionary containing parameters and results of the experiment
    '''

    counts = np.zeros(len(times))
    total = np.zeros(len(times))
    paths = np.empty((keep_paths, len(times)))

    for r in range(runs):
        M = simulate_chain(n, beta, times, rng, start)
        counts += M >= thresholds
        total += M  
        if r < keep_paths: paths[r] = M
    return dict(
        n=n,
        N = n*n,
        beta=beta,
        runs=runs,
        times=times.copy(),
        max_time=times[-1], # Last element of times
        thresholds=thresholds,
        counts=counts,
        mean_M=total/runs,
        paths=paths,
        start=start
    )

def run_coupling_experiment(n, beta, times, runs, rng):
    '''
    Run the coupling started at all plus and all minus several times and collect data
    Input:
        n: side length of the n x n lattice
        beta: inverse temperature
        times: times where the distance between the two chains is recorded
        runs: number of independent simulations
        rng: random number generator 
        
    For every run, a coupling of the all plus and all minus chains 
    is simulated and the distance between those chains is recorded
    (number of disagreeing spins).
    The coupling time is also recorded for each run.
    Output: 
        dict: dictionary containing parameters and results of the experiment
    '''
    total = np.zeros(len(times))
    coupling_times = np.full(runs, np.inf) # Initialise with all coupling times = infinity

    for r in range(runs):
        D, coupl_time = simulate_coupled_pair(n, beta, times, rng)
        total += D

        if coupl_time is not None:
            coupling_times[r] = coupl_time
    return dict(
        n=n,
        N=n*n,
        beta=beta,
        runs=runs,
        times=times,
        max_time=times[-1], # Last element of times
        mean_D=total / runs,
        coupling_times=coupling_times
    )

def enumerate_states(n):
    '''
    Creates state matrix. Every row is a configuration: list of length N and values -1, +1.
    Input: n: side length of the n x n lattice
    Output: states: 2**N x N matrix containing all possible configurations
    '''
    N = n*n

    # Write the Bit-Matrix with dimensions 2^N x N
    bits = ((np.arange(2**N)[:, None]) >> np.arange(N)) & 1 

    # Transform 0-1 Matrix to -1 +1 Matrix
    states = 2*bits - 1
    return states

def energies(states,n):
    '''
    Calculate the energy of every possible spin configuration.
    Input: 
        states: matrix where each row is one spin configuration
        n: side length of the n x n lattice
    Output:
        energies: array with the energy of each configuration
    '''
    H = np.zeros(states.shape[0])
    for v, neighbours in enumerate(make_neighbours(n)):
        # neighbours contains the neighbours of v
        for w in neighbours:
            if w > v:       # important to not count twice each edge
                H -= states[:,v] * states[:,w]  #multiplies column v of each row with column w of each row
    return H

def gibbs_distribution(states, n, beta):
    log_weights = -beta * energies(states, n)
    weights = np.exp(log_weights)
    return weights/weights.sum()

def build_transition_matrix(states, n, beta):
    '''
    Build the transition matrix of the Markov Chain
    Input:
        states: matrix containing all possible spin configurations
        n: side length of the n x n lattice
        beta: inverse temperature
    Output:
        P: sparse transition matrix where P[s,t] is the transition probability 
        from state[s] to state[t]
    '''

    N = n*n
    size = len(states)
    neighbours = make_neighbours(n)

    rows = []
    cols = []
    data = []

    '''
    We only store the entries different to zero.
    For every i, rows[i], cols[i] and data[i] mean:
    P[ rows[i], cols[i] ] += data[i]
    We sum because there can be more then one entry for the same states.      
    '''
    
    for s, sigma in enumerate(states):
        # Loop through each configuration. s is the index
        for v in range(N):
            # Loop through each vertex of the lattice. 
            p = p_plus(sigma, v, beta, neighbours)
            '''
              The transition matrix is not zero for two entries:
              s_v+ is the state equal to s in all vertices w with w!=v, and in v=+1
              s_v- is the state equal to s in all vertices w with w!=v, and in v=-1
              We have to add two values to rows, cols and data 
            '''
            rows.extend((s,s))
            # Now compute s_v+ and s_v-
            s_v_plus = s | (1<<v)
            s_v_minus = s & ~(1<<v)
            cols.extend((s_v_plus, s_v_minus))
            data.extend((p/N, (1-p)/N))
    P = csr_matrix(
        (data, (rows, cols)), (size,size)
    )

    P.sum_duplicates()
    return P

def compute_mixing_time(P, pi, max_steps=10000):
    '''
    Compute the mixing time of the Markov Chain
    Input:
        P: transition matrix
        pi: stationary distribution
        max_steps: maximum number of simulation steps allowed. Default = 10 000
    Output:
        t: mixing_time
        ds: largest total variation distance for each time up to mixing_time
        worst: index of the worst starting state at each time
    '''

    epsilon = 0.25
    size = P.shape[0]
    # P^0 identity matrix:
    Pt = np.eye(size)
    ds = []
    worst = []

    for t in range(max_steps+1):
        # Variation distance from pi for every starting state
        tv = 0.5 * np.abs(Pt - pi[None,:]).sum(axis=1) # axis=1 is row sum
        k = np.argmax(tv)
        ds.append(tv[k])
        worst.append(k)

        if tv[k] <= epsilon:
            return t, np.asarray(ds), np.asarray(worst)
        
        if t<max_steps:
            Pt = np.asarray(P @ Pt)
    raise RuntimeError(f"Mixing Time not found within max_steps: {max_steps}")

def conductance(P,pi,A):
    '''
    Compute the conductance Q(A,A^c)/pi(A) of a set A.
    Input:
        P: transition matrix
        pi: stationary distribution
        A: boolean list of length 2**N. True/False for every possible configuration
    Output:
        phi: conductance of set A
    '''
    # Stationariy probability of set A
    stat_prob = pi[A].sum()

    # Probability of leaving A from each state in A
    exit_prob = np.asarray(
        P[A][:, ~A].sum(axis=1) #axis=1 is row sum
    ).reshape(-1)

    # Probability from A to A^c
    exit_total_prob = np.sum(pi[A] * exit_prob)

    return exit_total_prob/stat_prob

def bottleneck_mixing_bound(P, pi, set):
    '''
    Compute the lower bound 1/(4phi(A)) of the mixing time using the conductance.
    Input:
        P: transition matrix
        pi: stationary distribution
        set: boolean list of length 2**N. True/False for every possible configuration
    Output: lower bound of t_mix
    '''    
    phi = conductance(P,pi,set)
    stat_prob = pi[set].sum()
    if stat_prob > 0.5:
        raise ValueError("The theorem requires pi(A) <= 1/2")

    return 1/(4*phi)

