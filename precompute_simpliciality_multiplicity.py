"""
precompute_simpliciality_multiplicity.py

Precomputations for panels (d)-(f) of the fig3 notebook, for the empirical
pooled hypergraph of each chamber (Congresses 93-118, all bills: singletons,
all parties, territories and reintroductions, see BILLS) and its 100
randomised samples (precompute_random_samples.py, made from the same bills).
Writes, in precomputed_data/:

  {chamber}_duplicate_stats.pkl                   panel (d): share of repeated hyperedges by size
  {chamber}_simpliciality_counts.pkl              panel (e): unique hyperedges by lower-order simpliciality
  {chamber}_simpliciality_multiplicity_stats.pkl  panel (f): share of repeated hyperedges by simpliciality

Run once from the project folder:  python precompute_simpliciality_multiplicity.py
"""
import os
import xgi
import pickle
import numpy as np
from tqdm import tqdm
from load_hypergraphs import load_congress_hypergraph_giant, load_congress_hypergraph_giant_random_sample
from itertools import combinations # this one outputs the combinations themselves
from collections import Counter, defaultdict

# Bills used (the same as in the fig3 notebook and in the random samples)
BILLS = dict(include_singleton_edges=True, include_extra_parties=True,
             include_extra_territories=True, include_reintroductions=True)

####
####
## GET DATA FOR THE PANEL E (NUMBER OF UNIQUE HYPEREDGES IN EACH LEVEL OF SIMPLICIALITY, FOR SIZES 3,4,5)
####
####

def precompute_simpliciality_counts(chamber, sizes, output_dir="precomputed_data"):
    """
    Precomputes unique hyperedge simpliciality counts for both the empirical 
    hypergraph and 100 randomized samples, saving the results to a pickle file.
    
    Parameters:
    -----------
    chamber : str
        'H' for House, 'S' for Senate.
    sizes : list of int
        The hyperedge sizes to precompute (e.g., [3, 4, 5]).
    output_dir : str
        Directory where the pickle file will be saved.
    """
    # ── 1. Process Empirical Hypergraph ───────────────────────────────
    print(f"[{chamber}] Loading empirical hypergraph...")
    H_emp = load_congress_hypergraph_giant(chamber, initial=93, final=118, **BILLS)

    if sizes == 'all':
        sizes = xgi.unique_edge_sizes(H_emp)
    
    # Initialize the data structure
    # Structure: data[size]['empirical'] = {cat: count}
    #            data[size]['randomized'] = [{cat: count}, {cat: count}, ...]
    results = {
        size: {
            'empirical': {},
            'randomized': []
        } for size in sizes
    }

    # Helper function to extract raw unique counts for a specific size
    def get_counts_for_size(H_obj, target_size):
        categories = list(range(target_size, -1, -1))
        
        # Unique hyperedges of target size
        unique_edges = set(frozenset(H_obj.edges.members(e)) 
                           for e in H_obj.edges.filterby("size", target_size))
        
        # Subfaces of size - 1
        existing_subfaces = set(frozenset(H_obj.edges.members(e)) 
                                for e in H_obj.edges if len(H_obj.edges.members(e)) == target_size - 1)
        
        counts = {c: 0 for c in categories}
        for edge in unique_edges:
            e_list = list(edge)
            n_subedges = sum(1 for combo in combinations(e_list, target_size - 1) 
                              if frozenset(combo) in existing_subfaces)
            if n_subedges in counts:
                counts[n_subedges] += 1
                
        return counts


    for size in sizes:
        print(f"[{chamber}] Processing empirical counts for size {size}...")
        results[size]['empirical'] = get_counts_for_size(H_emp, size)

    # ── 2. Process 100 Randomized Samples ─────────────────────────────
    print(f"[{chamber}] Processing 100 randomized samples...")
    for i in range(1, 101):
        print(f"  -> Sample {i}/100", end="\r")
        try:
            H_rand = load_congress_hypergraph_giant_random_sample(chamber, 93, 118, sample_nr=i, **BILLS)
            
            # Extract counts for every size within this sample
            for size in sizes:
                sample_counts = get_counts_for_size(H_rand, size)
                results[size]['randomized'].append(sample_counts)
                
        except Exception as e:
            print(f"\n  ! Error loading sample {i}: {e}. Skipping.")
            continue
    print(f"\n[{chamber}] Finished processing all samples.")

    # ── 3. Save to Pickle File ────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"{chamber}_simpliciality_counts.pkl")
    
    with open(filename, 'wb') as f:
        pickle.dump(results, f)
        
    print(f"[{chamber}] Successfully saved precomputed data to {filename}\n")

####
####
## GET DATA FOR THE PANEL D (SHARE OF HYPEREDGES OF A GIVEN SIZE THAT ARE REPETITIONS)
####
####
def count_duplicate_hyperedges_share_by_size(H=None, edges=None):
    """
    Count the share of duplicate hyperedges for each hyperedge size.

    Parameters
    ----------
    H     : xgi Hypergraph, optional
    edges : iterable of iterables, optional
        Raw edge member lists (used if H is not provided)

    Returns
    -------
    dict  : A dictionary mapping hyperedge size (int) to the share of 
            duplicate hyperedges (float) for that size.
    """
    if H is not None:
        # H.edges.members(e) gives the nodes, len(...) gives the hyperedge size
        edge_data = [(len(H.edges.members(e)), frozenset(H.edges.members(e))) for e in H.edges]
    elif edges is not None:
        edge_data = [(len(e), frozenset(e)) for e in edges]
    else:
        raise ValueError("Provide either H or edges.")

    # Group the frozensets by their size
    size_to_edges = defaultdict(list)
    for size, edge_set in edge_data:
        size_to_edges[size].append(edge_set)

    # Calculate the share of duplicates for each size
    shares_by_size = {}
    for size, edge_list in size_to_edges.items():
        counts = Counter(edge_list)
        
        n_total = sum(counts.values())
        n_unique = len(counts)
        n_duplicate = n_total - n_unique
        
        # Avoid DivisionByZero if a size somehow has 0 edges
        shares_by_size[size] = n_duplicate / n_total if n_total > 0 else 0.0

    return shares_by_size


def build_and_store_chamber_duplicate_stats(chamber, n_samples=100, output_path=None):
    """
    Computes duplicate hyperedge statistics for:
      1) empirical chamber hypergraph
      2) randomized ensemble (n_samples realizations)

    Stores everything in a pickle.

    Parameters
    ----------
    chamber : str
        'H' or 'S'
    n_samples : int
        number of randomised hypergraphs
    output_path : str or None
        where to store pickle (auto-generated if None)

    Returns
    -------
    dict
        full results dictionary
    """
    # ── load empirical hypergraph ────────────────────────────────────
    hg = load_congress_hypergraph_giant(chamber, 93, 118, **BILLS)
    hg_duplicates_by_size = count_duplicate_hyperedges_share_by_size(hg)

    # ── random ensemble ──────────────────────────────────────────────
    random_results = {}

    for s in tqdm(range(1, n_samples + 1), desc=f"Randomised Hypergraphs {chamber}"):
        hg_sample = load_congress_hypergraph_giant_random_sample(chamber, 93, 118, sample_nr=s, **BILLS)
        hg_sample_duplicates_by_size = count_duplicate_hyperedges_share_by_size(hg_sample)
        random_results[s] = hg_sample_duplicates_by_size

    # ── package results ──────────────────────────────────────────────
    results = {"empirical": hg_duplicates_by_size, "random": random_results}

    # ── output path ──────────────────────────────────────────────────
    if output_path is None:
        output_path = f"precomputed_data/{chamber}_duplicate_stats.pkl"

    with open(output_path, "wb") as f:
        pickle.dump(results, f)

    print(f"Saved results to {output_path}")

    return results

####
####
## GET DATA FOR THE PANEL F (SHARE OF HYPEREDGES OF A GIVEN SIMPLICIALITY THAT ARE REPETITIONS)
####
####

def hyperedge_simpliciality_and_multiplicity(k, H=None, edges=None):
    """
    Computes total hyperedge count and duplicate hyperedge count per simpliciality level
    for hyperedges of size k.

    Parameters
    ----------
    k : int
        Hyperedge size.
    H : xgi.Hypergraph, optional
    edges : iterable of iterables, optional
        Raw edge lists.

    Returns
    -------
    pct_multi : np.ndarray
        Array of shape (k+1,) containing percentage of hyperedges (0 to 100) 
        with multiplicity >= 2 at each simpliciality level (i/k).
    counts_total : np.ndarray
        Total number of hyperedges falling into each bin.
    """
    if H is not None:
        raw_edges = [frozenset(H.edges.members(e)) for e in H.edges]
    elif edges is not None:
        raw_edges = [frozenset(e) for e in edges]
    else:
        raise ValueError("Must provide either H or edges.")

    # 1. Hyperedge counts (multiplicities)
    edge_counts = Counter(raw_edges)

    # 2. Existing (k-1) subfaces across the graph
    existing_subfaces = {e for e in raw_edges if len(e) == k - 1}
    total_subfaces = k  # comb(k, k - 1) = k

    counts_total = np.zeros(k + 1, dtype=float)
    counts_multi = np.zeros(k + 1, dtype=float)

    # 3. Process every total hyperedge of size k
    for fs, multiplicity in edge_counts.items():
        if len(fs) != k:
            continue

        n_subfaces = sum(1 for combo in combinations(fs, k - 1) if frozenset(combo) in existing_subfaces)
        simpliciality = n_subfaces / total_subfaces
        xi = int(round(simpliciality * k))

        if 0 <= xi <= k:
            # We add 'multiplicity' to total hyperedges in this bin
            counts_total[xi] += multiplicity
            
            # If this hyperedge appears >= 2 times, ALL instances of it are duplicates
            if multiplicity >= 2:
                counts_multi[xi] += multiplicity

    with np.errstate(invalid='ignore'):
        pct_multi = np.where(counts_total > 0, (counts_multi / counts_total) * 100.0, np.nan)

    return pct_multi, counts_total


def build_and_store_simpliciality_multiplicity_stats(
    chamber, 
    k_vals, 
    n_samples=100, 
    output_path=None
):
    """
    Computes simpliciality vs. multiplicity curves for:
      1) Empirical chamber hypergraph
      2) Randomized ensemble (n_samples realizations)

    Stores empirical curves and randomized (mean, std) matrices in a pickle file.
    """
    # ── Load Empirical ───────────────────────────────────────────────
    hg = load_congress_hypergraph_giant(chamber, 93, 118, **BILLS)

    empirical_results = {}
    for k in k_vals:
        pct_multi, _ = hyperedge_simpliciality_and_multiplicity(k, H=hg)
        empirical_results[k] = pct_multi

    # ── Load Random Ensemble ─────────────────────────────────────────
    random_samples_by_k = {k: [] for k in k_vals}

    for s in tqdm(range(1, n_samples + 1), desc=f"Simpliciality Stats {chamber}"):
        hg_sample = load_congress_hypergraph_giant_random_sample(chamber, 93, 118, sample_nr=s, **BILLS)
        for k in k_vals:
            pct_multi, _ = hyperedge_simpliciality_and_multiplicity(k, H=hg_sample)
            random_samples_by_k[k].append(pct_multi)

    # ── Compute Mean & Standard Deviation Matrices ───────────────────
    random_stats = {}
    for k in k_vals:
        rand_matrix = np.array(random_samples_by_k[k], dtype=float)  # shape: (n_samples, k+1)
        
        with np.errstate(invalid='ignore'):
            rand_mean = np.nanmean(rand_matrix, axis=0)
            rand_std = np.nanstd(rand_matrix, axis=0)
            
        random_stats[k] = {
            'matrix': rand_matrix,
            'mean': rand_mean,
            'std': rand_std
        }

    # ── Package & Save ───────────────────────────────────────────────
    results = {
        "empirical": empirical_results,
        "random": random_stats
    }

    if output_path is None:
        output_path = f"precomputed_data/{chamber}_simpliciality_multiplicity_stats.pkl"

    with open(output_path, "wb") as f:
        pickle.dump(results, f)

    print(f"Saved results to {output_path}")
    return results


if __name__ == '__main__':

    # Precompute data for both chambers and sizes 3, 4, and 5
    target_sizes = [3, 4, 5]

    #PANEL E - Number of hyperedges in each simpliciality kind
    precompute_simpliciality_counts('H', sizes=target_sizes)
    precompute_simpliciality_counts('S', sizes=target_sizes)

    #PANEL D - share of hyperedges of each size that are repetitions
    build_and_store_chamber_duplicate_stats('H', n_samples=100)
    build_and_store_chamber_duplicate_stats('S', n_samples=100)

    #PANEL F - share of hyperedges of each simpliciality kind that are repetitions
    build_and_store_simpliciality_multiplicity_stats('H', k_vals =target_sizes, n_samples=100)
    build_and_store_simpliciality_multiplicity_stats('S', k_vals =target_sizes, n_samples=100)