"""
precompute_random_samples.py

Randomised versions of the pooled hypergraphs, used as the null model of the
simpliciality and multiplicity figure (precompute_simpliciality_multiplicity.py).
For each chamber and each hypergraph listed in SAMPLED (by default the one used
so far: Congresses 93-118, with singletons, all parties, territories and
reintroductions) it writes, in the folder given by load_hypergraphs.samples_folder,

    ../hypergraphs/{chamber}_93-118_with_singletons_samples/sample_{1..100}.hif
    ../hypergraphs/{chamber}_93-118_with_singletons_samples/convergence.pdf

(the folder name carries the hypergraph's version, as its .hif file does).

The samples are produced by hypergraph_swap_mcmc_fast_by_congress (see its
docstring): 1000 x (number of hyperedges) proposed swaps (rejected proposals
count as steps), 20% burn-in, 100 samples.
convergence.pdf shows the share of repeated hyperedges and the degree
assortativity along the chain.

The samples' nodes are integer ids, not bioguideIds, and they carry no node or
edge attributes: only the member sets of the hyperedges are randomised and kept.

Run once from the project folder:  python precompute_random_samples.py
SEED = None gives different samples on every run; set it to an integer for
reproducible samples.
"""
import os
import copy
import random
from collections import Counter, defaultdict

import numpy as np
import xgi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from load_hypergraphs import load_congress_hypergraph_giant, samples_folder

SEED = 42
N_SAMPLES = 100
STEPS_PER_EDGE = 1000      # proposed swaps per hyperedge (rejected proposals included)
BURN_IN_FRAC = 0.2

# The pooled hypergraphs to randomise: (initial, final, options of load_congress_hypergraph_giant).
# Add entries to randomise other versions, e.g.
#   (93, 118, dict(include_reintroductions=False)),
#   (96, 118, dict()),
SAMPLED = [
    (93, 118, dict()),       # with singletons, all parties, territories and reintroductions
]


def my_assortativity_function(hyperedge_list):
    H = xgi.from_hyperedge_list(hyperedge_list)
    ass = xgi.degree_assortativity(H, kind='uniform', exact=False, num_samples=10000)
    return ass


def count_duplicate_hyperedges_share(H=None, edges=None):
    """
    Share of hyperedges that are repetitions of another hyperedge.

    A hyperedge is a duplicate if the same set of nodes appears more than once.
    Duplicates are the hyperedges that are NOT the first occurrence of their
    set, i.e. (total_edges - number_of_unique_sets) / total_edges.

    Parameters
    ----------
    H     : xgi Hypergraph, optional
    edges : iterable of iterables, optional
        Raw edge member lists (used if H is not provided)

    Returns
    -------
    float : share of duplicate hyperedges
    """
    if H is not None:
        edge_iter = (frozenset(H.edges.members(e)) for e in H.edges)
    elif edges is not None:
        edge_iter = (frozenset(e) for e in edges)
    else:
        raise ValueError("Provide either H or edges.")

    counts      = Counter(edge_iter)
    n_total     = sum(counts.values())
    n_unique    = len(counts)
    n_duplicate = n_total - n_unique

    return n_duplicate/n_total


def hypergraph_swap_mcmc_fast_by_congress(
    H,
    total_steps,
    n_samples,
    burn_in_frac=0.2,
    assortativity_fn=None,
    seed=None
):
    """
    Degree- and size-preserving randomisation by node swaps between pairs of
    hyperedges of the same Congress.

    Each step proposes a swap: it picks a hyperedge e1 uniformly among all
    hyperedges (so each Congress is picked in proportion to its number of bills,
    and every bill gets the same number of proposals on average), a second
    hyperedge e2 of the same Congress, a member u of e1 and a member v of e2, and
    swaps them (u -> e2, v -> e1). The swap is rejected if u == v or if it would
    put a legislator twice in the same hyperedge; otherwise it is accepted.
    Swaps that create duplicate hyperedges are accepted. Every hyperedge keeps
    its size and its Congress, every legislator keeps their degree, and
    legislators only join bills of Congresses they served in.

    Every proposal counts as a step, rejected or not: a rejected proposal leaves
    the hypergraph as it is for that step (as in a Metropolis chain with
    symmetric proposals), so the chain samples the valid configurations
    uniformly. total_steps steps are made; after the first burn_in_frac of them,
    n_samples hyperedge lists are stored at evenly spaced steps. Every 1% of the
    steps, the share of duplicate hyperedges (and, if assortativity_fn is given,
    its value) is recorded to check convergence.

    Returns (samples, assortativities, nr_multiples, acceptance_rate); each
    sample is a list of arrays of integer node ids (the position of the node in
    list(H.nodes)).
    """
    rng = random.Random(seed)

    # --------------------------
    # Build representation
    # --------------------------
    nodes    = list(H.nodes)
    node_map = {n: i for i, n in enumerate(nodes)}

    edges         = []
    edge_congress = []   # parallel list: congress id (str) for each edge

    for eid in H.edges:
        members = [node_map[v] for v in H.edges.members(eid)]
        arr     = np.array(members, dtype=np.int32)
        edges.append(arr)

        # extract congress prefix from edge id, e.g. '93-hconres-1' -> '93'
        congress = str(eid).split('-')[0]
        edge_congress.append(congress)

    # build index: congress -> list of edge indices
    congress_to_indices = defaultdict(list)
    for idx, cong in enumerate(edge_congress):
        congress_to_indices[cong].append(idx)

    # edges that can be picked first: those of congresses with at least 2 edges (needed to form a pair)
    candidate_edges = [idx for cong, idxs in congress_to_indices.items() if len(idxs) >= 2 for idx in idxs]

    burn_in         = int(burn_in_frac * total_steps)
    effective_steps = total_steps - burn_in

    if n_samples > 0:
        sample_interval = effective_steps / n_samples
    else:
        sample_interval = float("inf")

    samples          = []
    assortativities  = []
    nr_multiples     = []
    accepted         = 0
    next_sample_at   = burn_in + sample_interval
    log_step         = max(1, total_steps // 100)

    # Compute initial metrics
    if assortativity_fn is not None:
        assortativities.append(assortativity_fn(edges))
    nr_multiples.append(count_duplicate_hyperedges_share(edges=edges))

    # --------------------------
    # MCMC LOOP
    # --------------------------
    for step in range(1, total_steps + 1):

        # pick the first edge uniformly among all edges, the second among the other edges of its congress
        i = rng.choice(candidate_edges)
        cong_idxs = congress_to_indices[edge_congress[i]]
        j = i
        while j == i:
            j = rng.choice(cong_idxs)

        e1 = edges[i]
        e2 = edges[j]

        u = e1[rng.randrange(len(e1))]
        v = e2[rng.randrange(len(e2))]

        # accept the swap unless it changes nothing or puts a legislator twice in one hyperedge;
        # a rejected proposal still counts as a step (the hypergraph stays as it is)
        if u != v and (v not in e1) and (u not in e2):
            new_e1 = e1.copy()
            new_e2 = e2.copy()
            new_e1[new_e1 == u] = v
            new_e2[new_e2 == v] = u
            edges[i] = new_e1
            edges[j] = new_e2
            accepted += 1

        if step % log_step == 0:
            if assortativity_fn is not None:
                print(f'{step}/{total_steps} (accepted {accepted / step:.1%})')
                assortativities.append(assortativity_fn(edges))
            nr_multiples.append(count_duplicate_hyperedges_share(edges=edges))

        # --------------------------
        # sampling schedule
        # --------------------------
        if step >= next_sample_at and len(samples) < n_samples:
            samples.append(copy.deepcopy(edges))
            next_sample_at += sample_interval

    acceptance_rate = accepted / total_steps if total_steps else float('nan')
    return samples, np.array(assortativities), np.array(nr_multiples), acceptance_rate


if __name__ == '__main__':
    for chamber in ['H', 'S']:
        for initial, final, options in SAMPLED:
            H = load_congress_hypergraph_giant(chamber, initial, final, **options)
            E = H.num_edges
            out_dir = samples_folder(chamber, initial, final, **options)
            os.makedirs(out_dir, exist_ok=True)
            name = os.path.basename(out_dir)

            print(f'[{name}] Taking random samples ...')
            samples, assortativities, nr_multiples, acceptance_rate = hypergraph_swap_mcmc_fast_by_congress(
                H, total_steps=STEPS_PER_EDGE * E, n_samples=N_SAMPLES, burn_in_frac=BURN_IN_FRAC,
                assortativity_fn=my_assortativity_function, seed=SEED)
            print(f'[{name}] Share of proposed swaps accepted: {acceptance_rate:.1%}')

            print(f'[{name}] Plotting evolution metrics from random walk ...')
            fig, ax1 = plt.subplots()
            ax1.plot(nr_multiples, marker='.', color='red')
            ax1.set_ylabel('Share of Repeated Hyperedges')
            ax2 = ax1.twinx()
            ax2.plot(assortativities, marker='.')
            ax2.set_ylabel('Degree Assortativity')
            ax1.set_xlabel('Number of Steps Measured')
            fig.savefig(f'{out_dir}/convergence.pdf', bbox_inches='tight')
            plt.close(fig)

            print(f'[{name}] Saving random samples ...')
            for i, hyperedge_list in enumerate(samples):
                print(f'[{name}]', i + 1)
                H_sample = xgi.from_hyperedge_list([list([int(node) for node in el]) for el in hyperedge_list])
                xgi.write_hif(H_sample, f'{out_dir}/sample_{i + 1}.hif')
