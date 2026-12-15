"""
temporality_data.py

Everything MAIN_temporality_and_speed.ipynb computes, in one place, so that the slow parts can be
computed once by precompute_temporality.py and the notebook only draws:

- the bill table (bill_table: introduction day, size on that day, final size, lifetime, sponsor)
  and the size classes (size_classes);
- R_s(t) and its three null models (batch, free, lifetime: null_daily_counts, null_band);
- co-sponsor joining speed: medians over centred windows, bootstrap CIs, alpha, and the speed
  null model (speed_class_shuffles, speed_fan);
- the data of every figure: compute_main_data (main figure), window_length_sweep (R_s(t) at
  several window lengths), speed_window_length_sweep (speed at several window lengths),
  three_null_data (the three null models side by side), alpha_matrix_centred (alpha matrix);
- save_precomputed / load_precomputed: the files of precompute_temporality.py.

The settings that define the data (bills, size classes, windows, shuffles, seeds) are the
constants below and the arguments of the compute_* functions; precompute_temporality.py stores
them with every file, and the notebook checks that they match the ones it draws with.
"""
import os
import pickle
import warnings
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
from scipy.optimize import minimize_scalar

from load_hypergraphs import load_congress_hypergraph
from speed_data import constrained_shuffle_days, rank_cumcounts, T     # T = 730 days in a Congress
from plot_configs import CHAMBER_NAMES, CHAMBER_SIZE_PALETTE

PRECOMPUTED_DIR = 'precomputed_data'

# =============================================================================
# Bill table and size classes (used by every panel of the figure)
# =============================================================================

# Bills used in this notebook: all bills (singletons, all parties, territories and
# reintroductions) of Congresses 97-118, the Congresses with dated cosponsorships.
BILLS = dict(include_singleton_edges=True, include_extra_parties=True,
             include_extra_territories=True, include_reintroductions=True)

# Size classes of the size on the day of introduction, used everywhere:
#   'log'      - N_SIZE_CLASSES log-spaced classes between 1 and the largest attainable size of the chamber
#                (435 House, 100 Senate), the same for every dataset; the rule of the log-spaced bins of
#                MAIN_homophily: edges round(geomspace(1, max, N + 1)), classes closed on the right,
#                the lowest size included (log_size_classes);
#   'quantile' - N_SIZE_CLASSES classes with about the same number of bills (tertile_classes).
SIZE_CLASS_RULE = 'log'
N_SIZE_CLASSES = 3
CHAMBER_MAX_SIZE = {'H': 435, 'S': 100}


def term_day(dates, congress):
    """Day of the Congress (0-729) of each date, counted from 3 January of its first year.
    29 February is not counted as a day of its own: bills of that day go to 28 February
    and every later day moves back by one, so day 363 is always 1 January."""
    start_year = 1787 + 2 * congress
    start = pd.to_datetime(pd.DataFrame({'year': start_year, 'month': 1, 'day': 3}))
    day = (dates - start).dt.days
    leap_year = start_year + 1
    is_leap = (leap_year % 4 == 0) & ((leap_year % 100 != 0) | (leap_year % 400 == 0))
    feb_29 = pd.to_datetime(pd.DataFrame({'year': leap_year, 'month': 3, 'day': 1})) - pd.Timedelta(days=1)
    return day - (is_leap & (dates >= feb_29)).astype(int)


@lru_cache(maxsize=None)          # built once per chamber and range of Congresses, then reused (use .copy() before changing it)
def bill_table(chamber, congress_range):
    """One row per bill, from the hypergraph of each Congress (all bills, BILLS):
      day      - day of the Congress on which the bill was introduced (term_day of IntroducedDate);
      s0       - size on the day of introduction: the sponsor plus the cosponsors who joined that day;
      size     - final size (sponsor + all cosponsors);
      lifetime - days from the introduction to the last cosponsor joining, both counted (1 for
                 bills whose cosponsors all joined on the first day, and for solo bills);
      sponsor, party, gender, name - the sponsor and their attributes in that Congress.
    Bills without an introduction date, or with a cosponsor without a join date, are left out
    (counted and printed), as are bills introduced outside days 0-729."""
    rows, skipped = [], Counter()
    for nr in congress_range:
        H = load_congress_hypergraph(chamber, nr, **BILLS)
        for e in H.edges:
            attrs = H.edges[e]
            sponsor, intro = attrs.get('Sponsor'), attrs.get('IntroducedDate')
            members = H.edges.members(e)
            if intro is None:
                skipped['no introduction date'] += 1
                continue
            if sponsor not in members:
                skipped['sponsor not among the members'] += 1
                continue
            join_dates = attrs.get('join_dates') or {}
            cosponsor_dates = [join_dates.get(m) for m in members if m != sponsor]
            if any(d is None for d in cosponsor_dates):
                skipped['cosponsor without join date'] += 1
                continue
            node = H.nodes[sponsor]
            rows.append({'bill_id': e, 'congress': nr, 'sponsor': sponsor, 'party': node.get('Party'),
                         'gender': node.get('Gender'), 'name': node.get('Name'), 'size': len(members),
                         'intro': intro, 'cosponsor_dates': cosponsor_dates})

    df = pd.DataFrame(rows)
    df['day'] = term_day(pd.to_datetime(df['intro']), df['congress'])

    # join days of the cosponsors, on the same day scale
    cos = df[['congress', 'day', 'cosponsor_dates']].explode('cosponsor_dates').dropna(subset=['cosponsor_dates'])
    cos['join_day'] = term_day(pd.to_datetime(cos['cosponsor_dates']), cos['congress'])
    joined_first_day = (cos['join_day'] <= cos['day']).groupby(level=0).sum()
    last_join_day = cos['join_day'].groupby(level=0).max()
    df['s0'] = 1 + joined_first_day.reindex(df.index, fill_value=0).astype(int)
    df['lifetime'] = (last_join_day.reindex(df.index).fillna(df['day']) - df['day']).clip(lower=0).astype(int) + 1

    outside = ~df['day'].between(0, T - 1)
    skipped['introduced outside days 0-729'] += int(outside.sum())
    df = df[~outside].drop(columns=['cosponsor_dates']).reset_index(drop=True)
    print(f"{CHAMBER_NAMES[chamber]}, Congresses {congress_range[0]}-{congress_range[-1]}: "
          f"{len(df):,} bills kept; left out: {dict(skipped) or 'none'}")
    return df


def tertile_classes(s0, n_groups=None):
    """Class of every bill from its size on the day of introduction: n_groups (N_SIZE_CLASSES by
    default) classes with about the same number of bills, cut at the whole sizes closest to the
    shares 1/n, 2/n, ... (1/4, 1/2 and 3/4 for quarters). A size cannot be split between two
    classes: when a cut falls on the same size as the cut before (size 1 holds a large share of
    the bills), it moves to the next size up, so the classes stay distinct but less equal; only
    when there are fewer distinct sizes than classes do classes merge (a note is printed).
    A size cannot be split between two classes, so when many bills share a size (size 1 especially)
    the classes are unequal, and if two cuts fall on the same size the classes merge (a note is
    printed). Returns (class index per bill, list of (first size, last size) per class); the last
    class ends at the largest size on the day of introduction."""
    n_groups = N_SIZE_CLASSES if n_groups is None else n_groups
    s0 = np.asarray(s0, dtype=int)
    sizes, counts = np.unique(s0, return_counts=True)
    cum = np.cumsum(counts)                                    # bills with size <= sizes[i]
    ends = []
    for q in np.arange(1, n_groups) / n_groups:                # 1/n, 2/n, ...
        end = int(sizes[np.argmin(np.abs(cum - q * len(s0)))])  # whole size closest to that share
        if ends and end <= ends[-1]:                           # same size as the cut before:
            higher = sizes[sizes > ends[-1]]                   # move to the next size up
            end = int(higher[0]) if len(higher) else ends[-1]
        if not ends or end > ends[-1]:
            ends.append(end)
    ends = [e for e in ends if e < sizes[-1]] + [int(sizes[-1])]
    bounds = []
    first = int(sizes[0])
    for e in ends:
        bounds.append((first, e))
        first = e + 1
    cls = np.zeros(len(s0), dtype=int)
    for k, (a, b) in enumerate(bounds):
        cls[(s0 >= a) & (s0 <= b)] = k
    if len(bounds) < n_groups:
        print(f"Note: tied sizes left {len(bounds)} classes instead of {n_groups}.")
    return cls, bounds


def daily_class_counts(days, cls, num_cats):
    """(730 x num_cats) table: number of bills of each class introduced on each day."""
    counts = np.zeros((T, num_cats))
    np.add.at(counts, (np.asarray(days, int), np.asarray(cls, int)), 1.0)
    return counts



def ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def size_class_labels(bounds, n_groups=None):
    """Names of the classes after the sizes on the day of introduction they hold:
    'Size 1' for a single size, 'Sizes 3–5' for several (the last class ends at the largest size)."""
    return [f"Size {a}" if a == b else f"Sizes {a}–{b}" for a, b in bounds]


def size_class_colors(chamber, num_cats):
    """One colour per class, from light (smallest sizes) to dark: the darkest num_cats shades of the
    chamber's palette, or, for more classes than shades, colours spread evenly along the palette."""
    palette = list(CHAMBER_SIZE_PALETTE[chamber])
    if num_cats <= len(palette):
        return palette[-num_cats:]
    cmap = mcolors.LinearSegmentedColormap.from_list(f"sizes_{chamber}", palette)
    return [mcolors.to_hex(cmap(v)) for v in np.linspace(0, 1, num_cats)]


# =============================================================================
# Smoothing: centred window of every day, as pandas rolling(L, center=True, min_periods=1)
# =============================================================================
def centred_window_sums(daily, L):
    """Bills of each class in the centred window of every day, as in the main figure
    (pandas rolling(L, center=True, min_periods=1)): the window of day t covers days
    t - L//2, ..., t - L//2 + L - 1, cut at the edges of the Congress.
    daily: (..., 730, k) daily counts. Returns an array of the same shape."""
    daily = np.asarray(daily, dtype=float)
    zeros = np.zeros(daily.shape[:-2] + (1, daily.shape[-1]))
    cum = np.concatenate([zeros, np.cumsum(daily, axis=-2)], axis=-2)
    t = np.arange(T)
    first = np.maximum(t - L // 2, 0)
    last = np.minimum(t - L // 2 + L - 1, T - 1)
    return cum[..., last + 1, :] - cum[..., first, :]


def class_ratios(daily, L, baselines):
    """R_s(t): share of each class among the bills of the centred window of day t, divided by
    the class's share over all days (NaN for windows without bills)."""
    sums = centred_window_sums(daily, L)
    total = sums.sum(axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        share = np.where(total > 0, sums / total, np.nan)
    return share / baselines


# =============================================================================
# Null models of R_s(t): three ways of shuffling the introduction days within each Congress
# =============================================================================
NULL_TITLES = {
    'lifetime': 'Lifetime null: bills shuffled one by one,\neach keeping its lifetime inside the Congress',
    'free': 'Free null: bills shuffled one by one,\nno restriction',
    'batch': 'Batch null: batches (same sponsor, same day)\nshuffled as units',
}


def bill_batches(bills):
    """Batch of every bill: the bills of one sponsor introduced on the same day of the same Congress."""
    return bills.groupby(['congress', 'sponsor', 'day'], sort=False).ngroup().to_numpy()


def describe_batches(bills):
    """Print how many batches there are and how large they are."""
    sizes = pd.Series(bill_batches(bills)).value_counts()
    in_multi = sizes[sizes >= 2].sum() / len(bills)
    print(f"{len(bills):,} bills in {len(sizes):,} batches: mean {sizes.mean():.2f} bills per batch, "
          f"{in_multi:.0%} of the bills in batches of 2 or more, largest batch {sizes.max()} bills")


def null_daily_counts(bills, num_cats, n_samples, rng, null='batch'):
    """Daily counts per class, (n_samples, 730, classes), for n_samples shuffles of a null model.
    All three shuffle the introduction days within each Congress only:
      'lifetime' - bills one by one; each bill only to days that leave its lifetime inside the
                   Congress (constrained_shuffle_days); every day keeps its number of bills;
      'free'     - bills one by one, with no other restriction; every day keeps its number of bills;
      'batch'    - batches (all bills of one sponsor introduced on the same day) as units: the days
                   of the batches are shuffled among the batches of the Congress, and every bill
                   of a batch goes to its batch's new day; every day keeps its number of batches.
    Every class keeps its number of bills in all three."""
    days, cls = bills['day'].to_numpy(), bills['cls'].to_numpy()
    lifetimes, congress = bills['lifetime'].to_numpy(), bills['congress'].to_numpy()
    groups = [np.flatnonzero(congress == c) for c in np.unique(congress)]
    if null == 'batch':
        batch = bill_batches(bills)
        first = np.unique(batch, return_index=True)[1]             # one bill of each batch, in batch order
        batch_day, batch_congress = days[first], congress[first]
        batch_groups = [np.flatnonzero(batch_congress == c) for c in np.unique(batch_congress)]
    elif null not in ('lifetime', 'free'):
        raise ValueError("null must be 'lifetime', 'free' or 'batch'")

    out = np.empty((n_samples, T, num_cats), dtype=np.float32)
    for p in range(n_samples):
        if null == 'batch':
            new_batch_day = batch_day.copy()
            for g in batch_groups:
                new_batch_day[g] = rng.permutation(batch_day[g])
            shuffled = new_batch_day[batch]
        else:
            shuffled = days.copy()
            for g in groups:
                shuffled[g] = (constrained_shuffle_days(days[g], lifetimes[g], rng, T=T) if null == 'lifetime'
                               else rng.permutation(days[g]))
        out[p] = daily_class_counts(shuffled, cls, num_cats)
    return out


def null_band(bills, num_cats, window, n_samples, seed, ci_level, null='batch'):
    """Lower and upper bounds (730 x classes) of the central ci_level% of R_s(t) over the shuffles."""
    observed_daily = daily_class_counts(bills['day'], bills['cls'], num_cats)
    baselines = observed_daily.sum(axis=0) / observed_daily.sum()
    null_ratios = class_ratios(null_daily_counts(bills, num_cats, n_samples, np.random.default_rng(seed), null),
                               window, baselines)
    q = [(100 - ci_level) / 2, 100 - (100 - ci_level) / 2]
    with warnings.catch_warnings():                                    # days without bills
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(null_ratios, q, axis=0)
    return lo, hi


def plot_rs_curve(ax, x, observed, lo, hi, color, lw=1.6):
    """Observed curve with its null band. All of the curve has the same width: the parts
    outside the band are solid, the parts inside it dotted. Each solid part is extended by one
    day on both sides, so that it joins the dotted curve and single days outside stay visible.
    Returns the share of days outside the band."""
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=1)
    ax.plot(x, lo, color=color, linewidth=0.5, alpha=0.8, zorder=1.5)
    ax.plot(x, hi, color=color, linewidth=0.5, alpha=0.8, zorder=1.5)
    ok = np.isfinite(observed) & np.isfinite(lo)
    outside = ok & ((observed < lo) | (observed > hi))
    solid = outside | np.r_[outside[1:], False] | np.r_[False, outside[:-1]]
    ax.plot(x, np.where(ok & ~outside, observed, np.nan), color=color, linewidth=lw, linestyle=":", zorder=2)
    ax.plot(x, np.where(solid, observed, np.nan), color=color, linewidth=lw, solid_capstyle="butt", zorder=2.5)
    return outside.sum() / max(ok.sum(), 1)


def log_size_classes(s0, chamber, n_groups=None):
    """Class of every bill from its size on the day of introduction: n_groups log-spaced classes
    between 1 and the largest attainable size of the chamber (CHAMBER_MAX_SIZE). Edges:
    round(geomspace(1, max, n + 1)); each class is closed on the right and the first includes size 1,
    e.g. House, 3 classes: 1–8, 9–57, 58–435; Senate: 1–5, 6–22, 23–100. Returns (class index per bill, list of
    (first size, last size) per class); the number of bills of every class is printed (a class can
    hold few or no bills)."""
    n_groups = N_SIZE_CLASSES if n_groups is None else n_groups
    s0 = np.asarray(s0, dtype=int)
    edges = np.unique(np.round(np.geomspace(1, CHAMBER_MAX_SIZE[chamber], n_groups + 1)).astype(int))
    bounds = [(int(edges[0]), int(edges[1]))] + [(int(edges[i]) + 1, int(edges[i + 1])) for i in range(1, len(edges) - 1)]
    cls = np.clip(np.searchsorted(edges[1:], s0, side='left'), 0, len(bounds) - 1)
    counts = np.bincount(cls, minlength=len(bounds))
    print("Size classes: " + ", ".join(f"{a}–{b}: {n:,} bills" for (a, b), n in zip(bounds, counts)))
    if (counts == 0).any():
        print("Note: some size classes have no bills; their curves are left empty.")
    return cls, bounds


def size_classes(s0, chamber, n_groups=None):
    """Size classes of SIZE_CLASS_RULE ('log': log_size_classes, 'quantile': tertile_classes)."""
    if SIZE_CLASS_RULE == 'log':
        return log_size_classes(s0, chamber, n_groups)
    return tertile_classes(s0, n_groups)


# =============================================================================
# Co-sponsorship speed (bottom row of the main figure and its SI figures)
# =============================================================================

# Bills with no growth after the introduction day (every member joined on that day, solo bills
# included; lifetime = 1): True leaves them out of the speed panels, False keeps them (their speed
# is then their size, gathered in one day). The size classes are always those of all bills.
SPEED_IGNORE_NO_GROWTH = True
SPEED_N_BOOT = 1000                  # bootstrap resamples of the bills, CI of the median speed
SPEED_N_NULL_SAMPLES = 1000          # shuffles of the speed null model
SPEED_NULL_CI = (2.5, 97.5)          # band of the speed null model
SPEED_SEED = 42
SPEED_NULL_WITHIN_CONGRESS = True    # shuffle the introduction days within each Congress (False: across Congresses)
ALPHA_BOUNDS = (-2, 2)               # search interval of alpha


def speed_table(bills, ignore_no_growth=SPEED_IGNORE_NO_GROWTH):
    """Bills of bill_table (with their size class 'cls') with their co-sponsorship speed:
    final size / lifetime (members per day; lifetime counts the introduction day)."""
    d = bills.copy()
    d['speed'] = d['size'] / d['lifetime']
    if ignore_no_growth:
        d = d[d['lifetime'] > 1]
    return d.reset_index(drop=True)


# ---- medians over the centred window of every day (same windows as the top row) -------------
def centred_windows(L):
    """First and last-plus-one day of the centred window of every day t: days t - L//2 to
    t - L//2 + L - 1, cut at the edges of the Congress (as rolling(L, center=True, min_periods=1))."""
    t = np.arange(T)
    return np.maximum(t - L // 2, 0), np.minimum(t - L // 2 + L, T)


def window_medians_between(sv, day_of_rank, cum, starts, ends, bsize):
    """Median of the values of the bills introduced in each window [starts, ends): the method of
    speed_data.window_medians (exact medians from cumulative counts of rank buckets), for windows
    of any start and end. sv: values sorted increasingly; day_of_rank: their days."""
    n = len(sv)
    cwc = np.cumsum(cum[ends] - cum[starts], axis=1)        # bills per window up to each bucket
    tot = cwc[:, -1]
    rows = np.arange(len(starts))
    offs = np.arange(bsize)

    def kth(k):                                             # value of rank k (0-based) in each window
        j = (cwc > k[:, None]).argmax(axis=1)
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


def centred_rolling_medians(values, days, L):
    """Median of `values` over the bills introduced in the centred window of every day (NaN where
    a window has no bills)."""
    values = np.asarray(values, float)
    order = np.argsort(values, kind='stable')
    sv, d = values[order], np.asarray(days)[order]
    bsize = max(1, int(np.sqrt(len(sv))))
    starts, ends = centred_windows(L)
    return window_medians_between(sv, d, rank_cumcounts(d, bsize), starts, ends, bsize)


def speed_median_ci(values, days, L, n_boot, rng):
    """Median per centred window and its 95% bootstrap CI (bills resampled with replacement;
    no CI for windows with fewer than 3 bills)."""
    values, days = np.asarray(values, float), np.asarray(days)
    med = centred_rolling_medians(values, days, L)
    boots = np.array([centred_rolling_medians(values[i], days[i], L)
                      for i in (rng.integers(0, len(values), len(values)) for _ in range(n_boot))])
    with warnings.catch_warnings():                          # windows without bills
        warnings.simplefilter('ignore', RuntimeWarning)
        ci = np.nanquantile(boots, [0.025, 0.975], axis=0).T
    counts = centred_window_sums(np.bincount(days, minlength=T).reshape(T, 1), L)[:, 0]
    ci[counts < 3] = np.nan
    return med, ci


def optimal_alpha_centred(speed_df, L, bounds=ALPHA_BOUNDS, size_col='s0'):
    """alpha that makes speed / size**alpha as similar as possible across the size classes
    ('cls'): minimises the mean, over the centred windows, of the variance across classes of
    the log median of speed / size**alpha (as speed_data.optimal_alpha, with these windows)."""
    groups = [(g['speed'].to_numpy(float), g[size_col].to_numpy(float), g['day'].to_numpy())
              for _, g in speed_df.groupby('cls') if len(g)]

    def loss(alpha):
        log_med = np.log(np.array([centred_rolling_medians(v / s ** alpha, t, L) for v, s, t in groups]))
        valid = np.isfinite(log_med).sum(axis=0) >= 2
        if not valid.any():
            return np.inf
        return np.nanvar(log_med[:, valid], axis=0, ddof=1).mean()

    return minimize_scalar(loss, bounds=bounds, method='bounded').x


# ---- speed null model -------------------------------------------------------------------
def speed_class_shuffles(speed_df, num_cats, n_samples, rng, within_congress=SPEED_NULL_WITHIN_CONGRESS):
    """Null model of the speed panels: within each size class (and, by default, within each
    Congress), the introduction days are shuffled among the bills, each bill only to days that
    leave its whole lifetime inside the Congress (constrained_shuffle_days). Every bill keeps its
    speed. Returns, per class: (speeds sorted increasingly, their observed days, list of n_samples
    arrays of shuffled days in the same order)."""
    out = {}
    for k in range(num_cats):
        sub = speed_df[speed_df['cls'] == k]
        if sub.empty:
            continue
        vals, days = sub['speed'].to_numpy(float), sub['day'].to_numpy()
        life, cong = sub['lifetime'].to_numpy(), sub['congress'].to_numpy()
        order = np.argsort(vals, kind='stable')
        groups = [np.flatnonzero(cong == c) for c in np.unique(cong)] if within_congress else [np.arange(len(days))]
        shuffled = []
        for _ in range(n_samples):
            s = days.copy()
            for g in groups:
                s[g] = constrained_shuffle_days(days[g], life[g], rng, T=T)
            shuffled.append(s[order].astype(np.int16))
        out[k] = (vals[order], days[order], shuffled)
    return out


def speed_ratio(sv, obs_days, shuffled, L, ci=SPEED_NULL_CI):
    """Observed median speed per centred window divided by the median of the null medians, and
    the ci band of null / that median."""
    starts, ends = centred_windows(L)
    bsize = max(1, int(np.sqrt(len(sv))))
    obs = window_medians_between(sv, obs_days, rank_cumcounts(obs_days, bsize), starts, ends, bsize)
    null = np.array([window_medians_between(sv, s, rank_cumcounts(s, bsize), starts, ends, bsize)
                     for s in shuffled])
    with warnings.catch_warnings():                          # windows without bills
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = np.nanmedian(null, axis=0)
        lo, hi = np.nanpercentile(null / ref, ci, axis=0)
    return obs / ref, lo, hi


FAN_QUANTILES = (2.5, 10, 25, 50, 75, 90, 97.5)    # 95%, 80% and 50% bands, and the median


def speed_fan(sv, obs_days, shuffled, L, n_boot, rng, quantiles=FAN_QUANTILES):
    """Panel (f): for the centred window of every day,
      obs   - observed median speed of the bills of the window;
      obs_q - quantiles of that median over n_boot bootstrap resamples of the bills (no values
              for windows with fewer than 3 bills);
      null_q- quantiles of the median over the shuffles of the speed null model (the expected
              median speed).
    sv: speeds sorted increasingly; obs_days: their days; shuffled: shuffled days (speed_class_shuffles)."""
    starts, ends = centred_windows(L)
    bsize = max(1, int(np.sqrt(len(sv))))
    medians = lambda values, days: window_medians_between(values, days, rank_cumcounts(days, bsize), starts, ends, bsize)
    obs = medians(sv, obs_days)
    null = np.array([medians(sv, s) for s in shuffled])
    boots = []
    for _ in range(n_boot):
        i = np.sort(rng.integers(0, len(sv), len(sv)))   # sorted indices keep the speeds sorted
        boots.append(medians(sv[i], obs_days[i]))
    with warnings.catch_warnings():                       # windows without bills
        warnings.simplefilter('ignore', RuntimeWarning)
        obs_q = np.nanpercentile(np.array(boots), quantiles, axis=0)
        null_q = np.nanpercentile(null, quantiles, axis=0)
    counts = centred_window_sums(np.bincount(obs_days, minlength=T).reshape(T, 1), L)[:, 0]
    obs_q[:, counts < 3] = np.nan
    return obs, obs_q, null_q


# =============================================================================
# Window-length checks: settings
# =============================================================================
# Window lengths, as in the window-length check of the speed curves (MAIN_recruitment.ipynb)
# top row, left to right (shortest to longest): window lengths, in days
WINDOW_LENGTHS = {'7-day windows': 7, '15-day windows': 15, '30-day windows': 30,
                  '90-day windows': 90, '180-day windows': 180}
# bottom panel: window lengths, in days (about 50 log-spaced values from 1 to 182)
LENGTH_GRID = np.unique(np.round(np.geomspace(1, 182, 60)).astype(int))

SWEEP_CONGRESSES = range(97, 119)    # same bills as the main figure
SWEEP_N_NULL_SAMPLES = 500           # shuffles of the batch null (the same shuffles for every window length)
SWEEP_SEED = 0
SWEEP_CI = 95                        # null band: central 95% of the shuffles
SWEEP_N_BOOT = 200                   # bootstrap resamples of the observed median (speed check, kept lengths)


# =============================================================================
# Sweep over window lengths
# =============================================================================
def window_length_sweep(chamber, congress_range=SWEEP_CONGRESSES, lengths=LENGTH_GRID,
                        kept_lengths=tuple(WINDOW_LENGTHS.values()), n_samples=SWEEP_N_NULL_SAMPLES,
                        seed=SWEEP_SEED, ci_level=SWEEP_CI, null='batch'):
    """For each size class and window length: observed R_s(t), its null band, and the share of
    days whose R_s(t) is outside the band. Same bills, size classes, smoothing and null model
    as panel (d) of the main figure (null: 'batch' by default); the same shuffles are used for
    every window length.
    Full curves are kept for kept_lengths (panels a-d)."""
    bills = bill_table(chamber, congress_range).copy()
    bills['cls'], bounds = size_classes(bills['s0'], chamber)
    num_cats = len(bounds)
    labels = size_class_labels(bounds)

    observed_daily = daily_class_counts(bills['day'], bills['cls'], num_cats)
    baselines = observed_daily.sum(axis=0) / observed_daily.sum()
    null_daily = null_daily_counts(bills, num_cats, n_samples, np.random.default_rng(seed), null)

    grid = np.array(sorted(set(int(L) for L in lengths) | set(kept_lengths)))
    q = [(100 - ci_level) / 2, 100 - (100 - ci_level) / 2]
    share = np.full((num_cats, len(grid)), np.nan)
    kept = {}
    for gi, L in enumerate(grid):
        observed = class_ratios(observed_daily, L, baselines)            # (730, classes)
        null_ratios = class_ratios(null_daily, L, baselines)             # (shuffles, 730, classes)
        with warnings.catch_warnings():                                  # days without bills
            warnings.simplefilter('ignore', RuntimeWarning)
            lo, hi = np.nanpercentile(null_ratios, q, axis=0)
        ok = np.isfinite(observed) & np.isfinite(lo)
        outside = ok & ((observed < lo) | (observed > hi))
        share[:, gi] = outside.sum(axis=0) / np.maximum(ok.sum(axis=0), 1)
        if L in kept_lengths:
            kept[L] = dict(observed=observed, lo=lo, hi=hi)
    print(f"{CHAMBER_NAMES[chamber]}: {len(grid)} window lengths done; classes {labels}")
    return dict(grid=grid, labels=labels, share=share, kept=kept, ci_level=ci_level, null=null)

# =============================================================================
# Speed vs. its null model at several window lengths (layout of the R_s(t) check, panels like (f))
# =============================================================================
def speed_window_length_sweep(chamber, congress_range=SWEEP_CONGRESSES, lengths=LENGTH_GRID,
                              kept_lengths=tuple(WINDOW_LENGTHS.values()), n_samples=SWEEP_N_NULL_SAMPLES,
                              n_boot=SWEEP_N_BOOT, seed=SPEED_SEED, ignore_no_growth=SPEED_IGNORE_NO_GROWTH,
                              within_congress=SPEED_NULL_WITHIN_CONGRESS):
    """For each size class and window length: the share of days whose observed median speed is
    outside the 95% band of the null medians; for kept_lengths, also the curves of panel (f):
    observed median, its bootstrap quantiles (n_boot resamples) and the quantiles of the null
    medians (speed_fan). Same bills, size classes, windows and speed null model as panel (f);
    the same shuffles are used for every window length."""
    bills = bill_table(chamber, congress_range).copy()
    bills['cls'], bounds = size_classes(bills['s0'], chamber)
    num_cats = len(bounds)
    labels = size_class_labels(bounds)
    speed_df = speed_table(bills, ignore_no_growth)
    rng = np.random.default_rng(seed)
    shuffles = speed_class_shuffles(speed_df, num_cats, n_samples, rng, within_congress)

    grid = np.array(sorted(set(int(L) for L in lengths) | set(kept_lengths)))
    share = np.full((num_cats, len(grid)), np.nan)
    kept = {L: {} for L in kept_lengths}
    for k, (sv, obs_days, shuffled) in shuffles.items():
        bsize = max(1, int(np.sqrt(len(sv))))
        for gi, L in enumerate(grid):
            if L in kept:
                obs, obs_q, null_q = speed_fan(sv, obs_days, shuffled, L, n_boot, rng)
                lo, hi = null_q[0], null_q[-1]
                kept[L][k] = dict(obs=obs, obs_q=obs_q, null_q=null_q)
            else:
                starts, ends = centred_windows(L)
                obs = window_medians_between(sv, obs_days, rank_cumcounts(obs_days, bsize), starts, ends, bsize)
                null = np.array([window_medians_between(sv, s, rank_cumcounts(s, bsize), starts, ends, bsize)
                                 for s in shuffled])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    lo, hi = np.nanpercentile(null, SPEED_NULL_CI, axis=0)
            ok = np.isfinite(obs) & np.isfinite(lo) & np.isfinite(hi)
            outside = ok & ((obs < lo) | (obs > hi))
            share[k, gi] = outside.sum() / max(ok.sum(), 1)
        print(f"{CHAMBER_NAMES[chamber]}, {labels[k]}: {len(sv):,} bills, {len(grid)} window lengths done")
    ci_level = round(SPEED_NULL_CI[1] - SPEED_NULL_CI[0])
    return dict(kind='speed', grid=grid, labels=labels, share=share, kept=kept, ci_level=ci_level, null='speed',
                ylabel='Median cosponsor\njoining speed')


# =============================================================================
# The three null models of R_s(t) side by side
# =============================================================================
def three_null_data(chamber, congress_range=range(97, 119), window=90, n_permutations=1000, seed=0,
                    ci_level=95, nulls=('lifetime', 'free', 'batch')):
    """Observed R_s(t) (730 x classes) and the band (lower, upper) of each null model, with the
    same bills, classes, window, shuffles and band as panel (d) of the main figure."""
    bills = bill_table(chamber, congress_range).copy()
    bills['cls'], bounds = size_classes(bills['s0'], chamber)
    num_cats = len(bounds)
    observed_daily = daily_class_counts(bills['day'], bills['cls'], num_cats)
    baselines = observed_daily.sum(axis=0) / observed_daily.sum()
    bands = {null: null_band(bills, num_cats, window, n_permutations, seed, ci_level, null) for null in nulls}
    return dict(bounds=bounds, labels=size_class_labels(bounds),
                observed=class_ratios(observed_daily, window, baselines), bands=bands)


# =============================================================================
# alpha matrix: the alpha of panel (e) for several numbers of size classes and window lengths
# =============================================================================
def alpha_matrix_centred(chamber, n_time_bins_list, n_size_bins_list, congress_range=SWEEP_CONGRESSES,
                         ignore_no_growth=SPEED_IGNORE_NO_GROWTH, alpha_bounds=ALPHA_BOUNDS):
    """Optimal alpha (optimal_alpha_centred) for every pair (number of size classes, number of
    time bins). Size classes: n quantile classes of the size on the day of introduction, over all
    bills (tertile_classes with n_groups = n). n time bins = centred windows of round(730 / n)
    days. Returns (alpha, actual number of classes), shape (len(n_size_bins_list), len(n_time_bins_list))."""
    bills = bill_table(chamber, congress_range).copy()
    alpha = np.full((len(n_size_bins_list), len(n_time_bins_list)), np.nan)
    actual = np.zeros_like(alpha, dtype=int)
    for i, n_sb in enumerate(n_size_bins_list):
        bills['cls'], bounds = size_classes(bills['s0'], chamber, n_groups=n_sb)
        speed_df = speed_table(bills, ignore_no_growth)
        actual[i, :] = len(bounds)
        for j, n_tb in enumerate(n_time_bins_list):
            alpha[i, j] = optimal_alpha_centred(speed_df, max(1, int(round(T / n_tb))), alpha_bounds)
    return alpha, actual


# =============================================================================
# Data of the main figure
# =============================================================================
def compute_main_data(chamber, congress_range=range(97, 119), window=90, n_permutations=1000, seed=0,
                      null_model='batch', ci_level=95, with_speed=True, speed_window=None,
                      speed_ignore_no_growth=SPEED_IGNORE_NO_GROWTH, speed_n_boot=SPEED_N_BOOT,
                      speed_n_null=SPEED_N_NULL_SAMPLES, speed_seed=SPEED_SEED,
                      speed_within_congress=SPEED_NULL_WITHIN_CONGRESS):
    """The slow parts of the main figure: the bill table with its size classes, the null band of
    R_s(t) (panel d), and the speed panels (alpha, panel (e) medians with bootstrap CIs, panel (f)
    observed and null medians). Same computations, in the same order (so with the same random
    draws), as master_temporal_plot does when it is given no data."""
    params = dict(chamber=chamber, congress_range=(congress_range[0], congress_range[-1]), window=window,
                  n_permutations=n_permutations, seed=seed, null_model=null_model, ci_level=ci_level,
                  size_class_rule=SIZE_CLASS_RULE, n_size_classes=N_SIZE_CLASSES, with_speed=with_speed)
    bills = bill_table(chamber, congress_range).copy()
    bills['cls'], bounds = size_classes(bills['s0'], chamber)
    num_cats = len(bounds)
    describe_batches(bills)
    null_lower, null_upper = null_band(bills, num_cats, window, n_permutations, seed, ci_level, null_model)
    out = dict(params=params, bills=bills, bounds=bounds, null_lower=null_lower, null_upper=null_upper)

    if with_speed:
        L = window if speed_window is None else speed_window
        speed_df = speed_table(bills, speed_ignore_no_growth)
        rng = np.random.default_rng(speed_seed)
        alpha = optimal_alpha_centred(speed_df, L)
        e = {}
        for k in range(num_cats):
            sub = speed_df[speed_df['cls'] == k]
            if sub.empty:
                continue
            values = sub['speed'].to_numpy(float) * sub['s0'].to_numpy(float) ** -alpha
            e[k] = speed_median_ci(values, sub['day'].to_numpy(), L, speed_n_boot, rng)
        shuffles = speed_class_shuffles(speed_df, num_cats, speed_n_null, rng, speed_within_congress)
        f = {k: speed_fan(*shuffles[k], L, speed_n_boot, rng) for k in shuffles}
        out['speed'] = dict(window=L, n_bills=len(speed_df), n_left_out=len(bills) - len(speed_df),
                            alpha=alpha, e=e, f=f)
        params.update(speed_window=L, speed_ignore_no_growth=speed_ignore_no_growth, speed_n_boot=speed_n_boot,
                      speed_n_null=speed_n_null, speed_seed=speed_seed, speed_within_congress=speed_within_congress)
    return out


# =============================================================================
# Files of precompute_temporality.py
# =============================================================================
def check_settings(stored, expected):
    """Raise an error if precomputed data were made with other settings than the ones asked for
    (only the keys of `expected` are compared)."""
    diff = {k: (stored.get(k), v) for k, v in expected.items() if stored.get(k) != v}
    if diff:
        raise ValueError("The precomputed data were made with other settings (stored, asked): "
                         + "; ".join(f"{k}: {a!r} vs {b!r}" for k, (a, b) in diff.items())
                         + ". Run precompute_temporality.py again with these settings, or pass data=None.")


def precomputed_path(chamber, part):
    """precomputed_data/{chamber}_temporality_{part}.pkl; part: 'main', 'rs_sweep', 'speed_sweep',
    'three_nulls' or 'alpha_matrix'."""
    return os.path.join(PRECOMPUTED_DIR, f"{chamber}_temporality_{part}.pkl")


def save_precomputed(obj, chamber, part):
    os.makedirs(PRECOMPUTED_DIR, exist_ok=True)
    with open(precomputed_path(chamber, part), 'wb') as f:
        pickle.dump(obj, f)
    print(f"Saved {precomputed_path(chamber, part)}")


def load_precomputed(chamber, part):
    """The data saved by precompute_temporality.py, or None if the file does not exist yet."""
    path = precomputed_path(chamber, part)
    if not os.path.exists(path):
        print(f"{path} not found: run precompute_temporality.py first (or compute it in the notebook).")
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)
