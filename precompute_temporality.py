"""
precompute_temporality.py

Computes the slow parts of MAIN_temporality_and_speed.ipynb once and saves them in
precomputed_data/, so that the notebook only loads them and draws (seconds instead of minutes):

    {chamber}_temporality_main.pkl          main figure: bills and size classes, null band of (d),
                                            alpha and the speed panels (e) and (f)  (compute_main_data)
    {chamber}_temporality_rs_sweep.pkl      SI, R_s(t) at several window lengths     (window_length_sweep)
    {chamber}_temporality_three_nulls.pkl   SI, the three null models of R_s(t)      (three_null_data)
    {chamber}_temporality_speed_sweep.pkl   SI, speed at several window lengths      (speed_window_length_sweep)
    alpha_temporality_matrix.pkl            SI, alpha matrix, both chambers           (alpha_matrix_centred)

All the computations are in temporality_data.py, the same code the notebook runs when a file is
missing, so the results are the same (same settings, same seeds, same random draws).
The settings below are the ones of the notebook; every file stores its settings, and the notebook
checks those of the main figure against its own call.

Usage (from the folder of the notebooks):
    python precompute_temporality.py                 # everything missing, both chambers
    python precompute_temporality.py --chambers H    # House only
    python precompute_temporality.py --parts main speed_sweep
    python precompute_temporality.py --overwrite     # compute again, even if the files exist
"""
import argparse
import os
import time

from temporality_data import (compute_main_data, window_length_sweep, speed_window_length_sweep,
                              three_null_data, alpha_matrix_centred, save_precomputed, precomputed_path,
                              SWEEP_CONGRESSES, SWEEP_N_NULL_SAMPLES, SWEEP_SEED, SWEEP_CI, SWEEP_N_BOOT,
                              LENGTH_GRID, WINDOW_LENGTHS, SIZE_CLASS_RULE, N_SIZE_CLASSES,
                              SPEED_SEED, SPEED_IGNORE_NO_GROWTH, SPEED_NULL_WITHIN_CONGRESS)

# ---- settings of the notebook ----------------------------------------------------------
CONGRESSES = range(97, 119)      # bills of the 97th-118th Congresses (join dates known)
WINDOW = 90                      # centred window of every panel, in days
N_PERMUTATIONS = 1000            # shuffles of the null model of R_s(t)
SEED = 0                         # seed of those shuffles
NULL_MODEL = 'batch'             # null model of panel (d)
CI_LEVEL = 95                    # band of the null model of R_s(t)
# speed panels: SPEED_N_BOOT, SPEED_N_NULL_SAMPLES, SPEED_SEED, ... of temporality_data.py
ALPHA_TIME_BINS = (4, 8, 12, 24, 49, 104)     # alpha matrix: numbers of time bins (window = 730 / n days)
ALPHA_SIZE_BINS = (2, 3, 4, 5, 6, 8)          # alpha matrix: numbers of size classes

PARTS = ('main', 'rs_sweep', 'three_nulls', 'speed_sweep', 'alpha_matrix')


def sweep_params(**extra):
    return dict(congress_range=(SWEEP_CONGRESSES[0], SWEEP_CONGRESSES[-1]), lengths=list(map(int, LENGTH_GRID)),
                kept_lengths=list(WINDOW_LENGTHS.values()), n_samples=SWEEP_N_NULL_SAMPLES,
                size_class_rule=SIZE_CLASS_RULE, n_size_classes=N_SIZE_CLASSES, **extra)


def compute(part, chamber):
    """The data of one part (one chamber, or both for the alpha matrix), with its settings in 'params'."""
    if part == 'main':
        return compute_main_data(chamber, CONGRESSES, WINDOW, N_PERMUTATIONS, SEED, NULL_MODEL, CI_LEVEL,
                                 with_speed=True)
    if part == 'rs_sweep':
        out = window_length_sweep(chamber, null='batch')
        out['params'] = sweep_params(seed=SWEEP_SEED, ci_level=SWEEP_CI, null='batch')
        return out
    if part == 'speed_sweep':
        out = speed_window_length_sweep(chamber)
        out['params'] = sweep_params(seed=SPEED_SEED, n_boot=SWEEP_N_BOOT, ignore_no_growth=SPEED_IGNORE_NO_GROWTH,
                                     within_congress=SPEED_NULL_WITHIN_CONGRESS)
        return out
    if part == 'three_nulls':
        out = three_null_data(chamber, CONGRESSES, WINDOW, N_PERMUTATIONS, SEED, CI_LEVEL)
        out['params'] = dict(congress_range=(CONGRESSES[0], CONGRESSES[-1]), window=WINDOW,
                             n_permutations=N_PERMUTATIONS, seed=SEED, ci_level=CI_LEVEL,
                             size_class_rule=SIZE_CLASS_RULE, n_size_classes=N_SIZE_CLASSES)
        return out
    if part == 'alpha_matrix':
        out = {}
        for ch in ('H', 'S'):
            alpha, actual = alpha_matrix_centred(ch, ALPHA_TIME_BINS, ALPHA_SIZE_BINS)
            out[ch] = dict(alpha=alpha, actual=actual)
        out['params'] = dict(n_time_bins_list=list(ALPHA_TIME_BINS), n_size_bins_list=list(ALPHA_SIZE_BINS),
                             congress_range=(SWEEP_CONGRESSES[0], SWEEP_CONGRESSES[-1]),
                             ignore_no_growth=SPEED_IGNORE_NO_GROWTH, size_class_rule=SIZE_CLASS_RULE)
        return out
    raise ValueError(part)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--chambers', nargs='+', default=['H', 'S'], choices=['H', 'S'])
    parser.add_argument('--parts', nargs='+', default=list(PARTS), choices=PARTS)
    parser.add_argument('--overwrite', action='store_true', help='compute again even if the file exists')
    args = parser.parse_args()

    for part in args.parts:
        # the alpha matrix holds both chambers in one file
        chambers = ['alpha'] if part == 'alpha_matrix' else args.chambers
        for chamber in chambers:
            path = precomputed_path(chamber, part)
            if os.path.exists(path) and not args.overwrite:
                print(f"{path} exists, skipped (--overwrite to compute it again)")
                continue
            print(f"\n=== {part}, {chamber} ===", flush=True)
            t0 = time.time()
            save_precomputed(compute(part, chamber), chamber, part)
            print(f"    done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == '__main__':
    main()
