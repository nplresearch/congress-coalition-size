"""
speed_data.py

Co-sponsorship speed analyses (MAIN_recruitment.ipynb panels b-d and its
window-length checks) and the null model of the temporality figures:

- prepare_bill_data_for_modeling: one row per bill with its introduction day,
  initial and final coalition size, lifetime and speed;
- size_classes: quantile or log classes of a size;
- rolling_medians: median of a value over rolling time windows [s, s + L),
  s = 0, 1, ..., T - L (shifted by one day);
- optimal_alpha: the exponent alpha that makes speed / size**alpha as similar
  as possible across size classes;
- constrained_shuffle_days: the null-model shuffle of introduction days.

The notebooks compute everything with these in place; nothing is precomputed.

Input: the hypergraph of each Congress 97-118 (create_hypergraphs.py, built
from ../data/final_dataset/), with all bills (BILLS below). The join date of
every member of a bill is the edge attribute join_dates ({legislator:
'YYYY-MM-DD'}, the sponsor on the introduction date). Congresses 93-96 have no
cosponsor join dates and are not used.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from plot_configs import size_bin_labels

T = 730                        # days in a congress

# Bills used: all bills (solo bills, all parties, territorial delegates and reintroductions) of
# Congresses 97-118, the Congresses with dated cosponsorships
BILLS = dict(include_singleton_edges=True, include_extra_parties=True,
             include_extra_territories=True, include_reintroductions=True)
CONGRESSES = range(97, 119)


def term_day(dates, congress):
    """Day of the Congress (0-729) of each date, counted from 3 January of its first year.
    29 February is not counted as a day of its own: bills of that day go to 28 February and
    every later day moves back by one, so day 363 is always 1 January (as in MAIN_temporality)."""
    start_year = 1787 + 2 * congress
    start = pd.to_datetime(pd.DataFrame({'year': start_year, 'month': 1, 'day': 3}))
    day = (dates - start).dt.days
    leap_year = start_year + 1
    is_leap = (leap_year % 4 == 0) & ((leap_year % 100 != 0) | (leap_year % 400 == 0))
    feb_29 = pd.to_datetime(pd.DataFrame({'year': leap_year, 'month': 3, 'day': 1})) - pd.Timedelta(days=1)
    return day - (is_leap & (dates >= feb_29)).astype(int)


@lru_cache(maxsize=None)
def _bill_dates(chamber, congress_range):
    """One row per bill of the chamber whose members all have a join date: Congress, number of
    members, number on the introduction day, introduction date and last join date."""
    from load_hypergraphs import load_congress_hypergraph
    rows, n_missing = [], 0
    for nr in congress_range:
        H = load_congress_hypergraph(chamber, nr, **BILLS)
        for bill_id in H.edges:
            attrs = H.edges[bill_id]
            dates = list((attrs.get('join_dates') or {}).values())
            intro = attrs.get('IntroducedDate')
            if not dates or intro is None or any(d is None for d in dates):
                n_missing += 1
                continue
            dates = pd.to_datetime(pd.Series(dates).astype(str).str[:10])
            intro = pd.Timestamp(str(intro)[:10])
            rows.append((bill_id, nr, len(dates), int((dates <= intro).sum()), intro, dates.max()))
    print(f"{chamber}, Congresses {congress_range[0]}-{congress_range[-1]}: {len(rows):,} bills"
          + (f" ({n_missing} without an introduction date or a join date for every member left out)" if n_missing else ""))
    return pd.DataFrame(rows, columns=['bill_id', 'congress', 'num_cosponsors', 'num_initial_cosponsors',
                                       'intro_dt', 'last_dt'])


def prepare_bill_data_for_modeling(chamber='H', congress_len_days=730.0, min_cosponsors=2,
                                   congress_range=CONGRESSES):
    """One row per bill (Congresses 97-118 by default, all bills of BILLS whose members all have
    a join date), with:
      num_cosponsors / s_final        - members (the sponsor and all cosponsors);
      num_initial_cosponsors / s_0    - members on the introduction day (the sponsor and the
                                        cosponsors who joined that day);
      intro_dt, last_dt               - introduction date and date the last member joined;
      lifetime_days                   - days from the introduction to the last join, both counted;
      day_of_term                     - day of the Congress of the introduction (term_day);
      t_intro, t_intro_safe           - day_of_term / congress_len_days (the latter capped at 0.999);
      speed                           - s_final / lifetime_days.
    min_cosponsors: minimum number of members (the sponsor included; 2 = at least one cosponsor).
    Bills introduced outside days 0-729 are left out."""
    df = _bill_dates(chamber, tuple(congress_range)).copy()
    df = df[df['num_cosponsors'] >= min_cosponsors].copy()

    df['lifetime_days'] = (df['last_dt'] - df['intro_dt']).dt.days + 1
    df['day_of_term'] = term_day(df['intro_dt'], df['congress'])
    df = df[(df['day_of_term'] >= 0) & (df['day_of_term'] < congress_len_days)].copy()

    # Features and targets
    df['t_intro'] = df['day_of_term'] / congress_len_days
    # Clip t_intro slightly away from 1.0 for numerical safety with power-law divergence
    df['t_intro_safe'] = np.minimum(df['t_intro'], 0.999)
    df['s_0'] = df['num_initial_cosponsors']
    df['s_final'] = df['num_cosponsors']
    df['speed'] = df['s_final'] / df['lifetime_days']

    return df.reset_index(drop=True)


# =============================================================================
# Null model: shuffle introduction days among a set of bills, keeping every
# bill inside the congress (exact uniform draw over all valid shuffles)
# =============================================================================
def constrained_shuffle_days(days, lifetimes, rng, T=730):
    days = np.asarray(days, dtype=np.int64)
    latest = np.maximum(np.minimum(T - np.asarray(lifetimes, np.int64), T - 1), days)
    counts = np.bincount(days, minlength=T)
    order = np.argsort(latest, kind='stable')
    levels, starts, sizes = np.unique(latest[order], return_index=True, return_counts=True)
    new_days = np.empty_like(days)
    for v, s, n in zip(levels, starts, sizes):
        draw = rng.multivariate_hypergeometric(counts[:v + 1], n, method='marginals')
        counts[:v + 1] -= draw
        picked = np.repeat(np.arange(v + 1), draw)
        rng.shuffle(picked)
        new_days[order[s:s + n]] = picked
    return new_days


# =============================================================================
# Size classes
# =============================================================================
def size_classes(sizes, num_size_bins, strategy='quantile'):
    """Class of each size: 'quantile' (pd.qcut; tied sizes can merge classes) or
    'log' (log-spaced edges rounded to integers). Returns (class index per
    size, labels '[first–last]'); classes are right-closed, the lowest size included."""
    sizes = np.asarray(sizes, float)
    if strategy == 'quantile':
        bins, edges = pd.qcut(sizes, q=num_size_bins, labels=False, retbins=True, duplicates='drop')
    elif strategy == 'log':
        edges = np.unique(np.round(np.geomspace(sizes.min(), sizes.max(), num_size_bins + 1)))
        if len(edges) < 2:
            edges = np.array([sizes.min(), sizes.max()])
        bins = pd.cut(sizes, bins=edges, labels=False, include_lowest=True)
    else:
        raise ValueError("strategy must be 'quantile' or 'log'")
    return np.asarray(bins, dtype=int), size_bin_labels(edges)


# =============================================================================
# Rolling-window medians. Bills are sorted by value and split into buckets of
# consecutive ranks; cumulative counts per day and bucket then give, for all
# windows at once, the bucket and position of the median, so every median is
# exact without looping over windows.
# =============================================================================
def rank_cumcounts(day_of_rank, bsize):
    """cum[d, j]: number of bills of rank bucket j introduced before day d."""
    n = len(day_of_rank)
    nb = -(-n // bsize)
    bucket = np.arange(n) // bsize
    counts = np.bincount(np.asarray(day_of_rank, np.int64) * nb + bucket, minlength=T * nb).reshape(T, nb)
    cum = np.zeros((T + 1, nb), np.int32)
    np.cumsum(counts, axis=0, out=cum[1:])
    return cum


def window_medians(sv, day_of_rank, cum, length, bsize):
    """Median of the values of the bills introduced in each window [s, s + length),
    s = 0, 1, ..., T - length. sv: values sorted increasingly; day_of_rank: their days."""
    n = len(sv)
    starts = np.arange(T - length + 1)
    ends = starts + length
    cwc = np.cumsum(cum[ends] - cum[starts], axis=1)        # bills per window up to each bucket
    tot = cwc[:, -1]
    rows = np.arange(len(starts))
    offs = np.arange(bsize)

    def kth(k):                                             # value of rank k (0-based) in each window
        j = (cwc > k[:, None]).argmax(axis=1)               # bucket holding it
        before = np.where(j > 0, cwc[rows, np.maximum(j - 1, 0)], 0)
        raw = j[:, None] * bsize + offs
        idx = np.minimum(raw, n - 1)
        d = day_of_rank[idx]
        inside = (raw < n) & (d >= starts[:, None]) & (d < ends[:, None])
        pos = (np.cumsum(inside, axis=1) > (k - before)[:, None]).argmax(axis=1)
        return sv[idx[rows, pos]]

    empty = tot == 0
    k1 = np.where(empty, 0, (tot - 1) // 2)
    k2 = np.where(empty, 0, tot // 2)
    med = 0.5 * (kth(k1) + kth(k2))
    med[empty] = np.nan
    return med


def rolling_medians(values, days, length):
    """Median of `values` over the bills introduced in each window [s, s + length),
    s = 0, ..., T - length (NaN where a window has no bills)."""
    values = np.asarray(values, float)
    order = np.argsort(values, kind='stable')
    sv, d = values[order], np.asarray(days)[order]
    bsize = max(1, int(np.sqrt(len(sv))))
    return window_medians(sv, d, rank_cumcounts(d, bsize), length, bsize)


def rolling_counts(days, length):
    """Number of bills introduced in each window [s, s + length)."""
    return np.convolve(np.bincount(np.asarray(days), minlength=T), np.ones(length, int), 'valid')


# =============================================================================
# Normalisation exponent
# =============================================================================
def optimal_alpha(df, window_length=30, num_size_bins=3, size_bin_strategy='quantile',
                  size_bin_reference='s_initial', alpha_bounds=(-2, 2), ignore_instantaneous_bills=True):
    """alpha that makes speed / size**alpha as similar as possible across size
    classes: minimises the mean, over rolling windows, of the variance across
    classes of the log median of speed / size**alpha. `size` (used both for the
    classes and for the normalisation) is s_0 ('s_initial') or s_final ('s_final')."""
    d = df[df['lifetime_days'] > 1] if ignore_instantaneous_bills else df
    col = {'s_initial': 's_0', 's_final': 's_final'}[size_bin_reference]
    d = d[np.isfinite(d[col]) & (d[col] > 0)]
    bins, labels = size_classes(d[col], num_size_bins, size_bin_strategy)
    speed, size, days = d['speed'].to_numpy(float), d[col].to_numpy(float), d['day_of_term'].to_numpy()
    groups = [(speed[bins == b], size[bins == b], days[bins == b])
              for b in range(len(labels)) if np.any(bins == b)]

    def loss(alpha):
        log_med = np.log(np.array([rolling_medians(v / s ** alpha, t, window_length) for v, s, t in groups]))
        valid = np.isfinite(log_med).sum(axis=0) >= 2
        if not valid.any():
            return np.inf
        return np.nanvar(log_med[:, valid], axis=0, ddof=1).mean()

    result = minimize_scalar(loss, bounds=alpha_bounds, method='bounded')
    return dict(optimal_alpha=result.x, minimum_loss=result.fun, n_size_bins=len(groups), labels=labels)
