"""
precompute_recruitment_models.py

Precomputations for panels (f)-(g) of the fig5 notebook: a conditional-logit
model of which legislator joins a bill's coalition next, given their prior
ties with the sponsor and with the current coalition.

For each chamber it saves, in precomputed_data/ (TAG as below):
  {chamber}_recruitment_df_events__{TAG}.pkl         choice-event dataset
  {chamber}_recruitment_results__{TAG}.pkl           fitted coefficients (panel f)
  {chamber}_lr_stats__{TAG}_SEQUENTIAL.json          likelihood-ratio statistics, blocks added cumulatively
  {chamber}_lr_stats__{TAG}_PARALLEL.json            likelihood-ratio statistics, each block added alone (panel g)

Inputs: only the hypergraphs without singletons (create_hypergraphs.py, built
from ../data/final_dataset/), with all parties, territories and
reintroductions (BILLS below):
  - the hypergraph of each Congress 97-118: the legislators who can join
    (risk set), their party, state, gender and DW-NOMINATE score
    (NominateDim1) in that Congress, and the bills that produce choice events;
  - the pooled hypergraph of Congresses 93-118: the history of prior
    collaborations.
The join date of every member of a bill is the edge attribute join_dates
({legislator: 'YYYY-MM-DD'}, the sponsor on the introduction date); the
cosponsors of Congresses 93-96 have none (None).

Run once from the project folder:  python precompute_recruitment_models.py
The script can be stopped and run again: every step is skipped if its output
file exists (the choice events, the full model, the LR statistics). Delete a
file to recompute it. The LR fits run one at a time by default
(lr_num_workers = 1), since each parallel fit needs its own copy of the data.

Choice events: every bill of Congresses 97-118 whose members all have a join
date (all bill types, all parties, territories and reintroductions); each
cosponsor who joined after the introduction day is one event.

History ("memory") of prior collaborations: every bill of the pooled
hypergraph (Congresses 93-118) with at least one cosponsor (solo bills are not
in it, so they count neither as collaborations nor as prior activity). Bills
whose members all have a join date (Congresses 97-118) use those dates; the
other bills (all bills of Congresses 93-96, which have no cosponsor join
dates) count every member as joining on the introduction date.

Randomness: the controls of each Congress are drawn with random.Random(seed +
congress) and the triad pairs of each event with a hash of the bill and date,
so a run is fully reproducible from `seed`, with any number of workers.

DW-NOMINATE scores: Lewis, Jeffrey B., Keith Poole, Howard Rosenthal, Adam
Boche, Aaron Rudkin, and Luke Sonnet (2026). Voteview: Congressional
Roll-Call Votes Database. https://voteview.com/
"""
import os
import time
import sys
import json
import pickle
import bisect
import math
import hashlib
import random
import multiprocessing
import pandas as pd
import numpy as np
from statsmodels.discrete.conditional_models import ConditionalLogit


# =============================================================================
# MULTIPROCESSING HELPER FUNCTIONS (MODULE-LEVEL FOR PICKLE COMPATIBILITY)
# =============================================================================

def _extract_bill_type_static(bill_id, edge_data=None):
    """
    Extracts canonical bill type string (e.g., 'hr', 's', 'hres', 'sres', 'hjres', 'sjres').
    Checks edge_data dictionary attributes first, falling back to splitting bill_id by '-'.
    """
    if edge_data and isinstance(edge_data, dict):
        if 'BillType' in edge_data and edge_data['BillType']:
            return str(edge_data['BillType']).lower().strip()
        if 'type' in edge_data and edge_data['type']:
            return str(edge_data['type']).lower().strip()
    parts = str(bill_id).split('-')
    if len(parts) >= 2:
        return parts[1].lower().strip()
    return 'unknown'


def _get_deterministic_pairs_static(S_list, bill_id, date_str, max_triad_pairs):
    """
    Deterministic pair sampling from the coalition using hashes of bill and date.
    """
    sorted_S = sorted(list(S_list))
    pairs = []
    n = len(sorted_S)
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((sorted_S[i], sorted_S[j]))

    if len(pairs) <= max_triad_pairs:
        return pairs

    seed_str = f"{bill_id}_{date_str}"
    seed_hash = int(hashlib.md5(seed_str.encode('utf-8')).hexdigest(), 16) % (2**32)
    rng = random.Random(seed_hash)
    return rng.sample(pairs, max_triad_pairs)


def _get_dyad_count_static(dyad_collabs, i, j, t):
    """
    Fast lookup of prior dyadic collaborations strictly before t (cumulative).
    """
    pair = (min(i, j), max(i, j))
    dates = dyad_collabs.get(pair, [])
    return bisect.bisect_left(dates, t)


def _get_triad_count_static(triad_legislator_bills, c, j, k, t):
    """
    Number of earlier bills shared by c, j and k, i.e. bills of all three whose latest join date
    (the date the three were first together on it) is strictly before t (cumulative).
    Uses triad_legislator_bills (which respects the use_original_coalitions_only toggle).

    Walks through the bills of the legislator with the shortest history and looks each one up in
    the other two histories, keeping it only if all three join dates are before t (the same as
    the latest of them being before t). Same counts as intersecting the three sets of bills, without
    building those sets at every call (the slow part for long careers).
    """
    bills_c = triad_legislator_bills.get(c)
    bills_j = triad_legislator_bills.get(j)
    bills_k = triad_legislator_bills.get(k)

    if not bills_c or not bills_j or not bills_k:
        return 0

    shortest, second, third = sorted((bills_c, bills_j, bills_k), key=len)
    count = 0
    for b_id, date_1 in shortest.items():
        if date_1 >= t:
            continue
        date_2 = second.get(b_id)
        if date_2 is None or date_2 >= t:
            continue
        date_3 = third.get(b_id)
        if date_3 is not None and date_3 < t:
            count += 1
    return count


# History shared by the event workers, set once per process (_init_events_worker) instead of being
# sent again with every Congress: sorted join dates of every legislator (prior activity), triadic
# history and dyadic collaborations.
_EV_ACTIVITY_DATES = None
_EV_TRIAD_BILLS = None
_EV_DYADS = None


def _init_events_worker(activity_dates, triad_legislator_bills, dyad_collabs):
    global _EV_ACTIVITY_DATES, _EV_TRIAD_BILLS, _EV_DYADS
    _EV_ACTIVITY_DATES = activity_dates
    _EV_TRIAD_BILLS = triad_legislator_bills
    _EV_DYADS = dyad_collabs


def _process_congress_events_worker(args):
    """
    Worker process to generate choice events and compute candidate features for a single Congress.
    Uses bill_sponsorship_dict exclusively for event generation (the bills whose members all have
    join dates) and hg_dict[cong] exclusively for establishing the active legislator risk pool (V_cong).
    """
    (
        cong,
        hg_cong_nodes,
        hg_cong_edges,
        cong_bills,
        med_nom,
        dw_nominate_lookup_cong,
        node_party_cong,
        node_state_cong,
        node_gender_cong,
        risk_set_size,
        max_triad_pairs,
        seed
    ) = args
    activity_dates, triad_legislator_bills, dyad_collabs = _EV_ACTIVITY_DATES, _EV_TRIAD_BILLS, _EV_DYADS

    rng_sampling = random.Random(seed + cong)
    candidate_rows = []
    event_counter = 0

    V_cong = set(hg_cong_nodes.keys())

    for bill_id, sponsors_dates in cong_bills:
        sponsor = None
        if bill_id in hg_cong_edges:
            sponsor = hg_cong_edges[bill_id].get('Sponsor', None)
        if not sponsor:
            sponsor = min(sponsors_dates.items(), key=lambda x: x[1])[0]

        intro_date = None
        if bill_id in hg_cong_edges:
            intro_date = hg_cong_edges[bill_id].get('IntroducedDate', None)
        if intro_date:
            intro_date = str(intro_date)[:10]       # dates are compared as 'YYYY-MM-DD' strings
        if not intro_date:
            intro_date = min(sponsors_dates.values())

        date_to_joiners = {}
        for leg_id, join_date in sponsors_dates.items():
            if leg_id == sponsor:
                continue
            if join_date not in date_to_joiners:
                date_to_joiners[join_date] = []
            date_to_joiners[join_date].append(leg_id)

        sorted_dates = sorted(list(date_to_joiners.keys()))

        pre_coalition = {sponsor}
        original_cosponsors = []
        for date in sorted_dates:
            if date <= intro_date:
                original_cosponsors.extend(date_to_joiners[date])
        pre_coalition.update(original_cosponsors)

        for date in sorted_dates:
            if date <= intro_date:
                continue

            actual_joiners = date_to_joiners[date]
            # sorted, so that the draw of the risk set depends only on the seed (the order of a set of
            # names changes from one Python process to the next)
            eligible_pool = sorted(V_cong - pre_coalition - set(actual_joiners))

            if not eligible_pool:
                continue

            for joiner in actual_joiners:
                event_id = f"{bill_id}_{date}_{joiner}"

                num_controls = min(risk_set_size, len(eligible_pool))
                sampled_controls = rng_sampling.sample(eligible_pool, num_controls)

                candidates = [(joiner, 1)] + [(c, 0) for c in sampled_controls]

                coalition_nominate_scores = [dw_nominate_lookup_cong.get(m, med_nom) for m in pre_coalition]
                mean_coal_nominate = np.mean(coalition_nominate_scores) if coalition_nominate_scores else 0.0

                sampled_pairs = _get_deterministic_pairs_static(pre_coalition, bill_id, date, max_triad_pairs)
                num_pairs = len(sampled_pairs)

                for candidate, label in candidates:
                    c_party = node_party_cong.get(candidate, 'Unknown')
                    c_state = node_state_cong.get(candidate, 'Unknown')
                    c_gender = node_gender_cong.get(candidate, 'Unknown')
                    c_nominate = dw_nominate_lookup_cong.get(candidate, med_nom)

                    s_party = node_party_cong.get(sponsor, 'Unknown')
                    s_state = node_state_cong.get(sponsor, 'Unknown')
                    s_gender = node_gender_cong.get(sponsor, 'Unknown')
                    s_nominate = dw_nominate_lookup_cong.get(sponsor, med_nom)

                    same_party = 1 if c_party == s_party and c_party != 'Unknown' else 0
                    same_state = 1 if c_state == s_state and c_state != 'Unknown' else 0
                    same_gender = 1 if c_gender == s_gender and c_gender != 'Unknown' else 0

                    log_coal_size = math.log(1 + len(pre_coalition))
                    same_party_x_size = same_party * log_coal_size
                    same_gender_x_size = same_gender * log_coal_size

                    ideol_dist_sponsor = abs(c_nominate - s_nominate)
                    ideol_dist_coalition = abs(c_nominate - mean_coal_nominate)
                    ideol_dist_sponsor_x_size = ideol_dist_sponsor * log_coal_size

                    # bills the candidate joined before this date (bisect on their sorted join dates)
                    activity_count = bisect.bisect_left(activity_dates.get(candidate, ()), date)
                    prior_activity = math.log(1 + activity_count)

                    sponsor_ties_count = _get_dyad_count_static(dyad_collabs, candidate, sponsor, date)
                    prior_sponsor_ties = math.log(1 + sponsor_ties_count)

                    coal_ties_sum = 0
                    for m in pre_coalition:
                        coal_ties_sum += _get_dyad_count_static(dyad_collabs, candidate, m, date)
                    mean_coalition_ties = math.log(1 + (coal_ties_sum / len(pre_coalition)))

                    xtriad_mean = 0.0
                    xtriad_share = 0.0
                    if num_pairs > 0:
                        triad_counts = []
                        for j, k in sampled_pairs:
                            triad_counts.append(_get_triad_count_static(triad_legislator_bills, candidate, j, k, date))

                        mean_triads = sum(triad_counts) / num_pairs
                        xtriad_mean = math.log(1 + mean_triads)
                        xtriad_share = sum(1 for q in triad_counts if q > 0) / num_pairs

                    # A further feature could be added here: prior_exact_coalition, i.e. log(1 + number of
                    # earlier bills whose coalition was exactly pre_coalition | {candidate}).

                    candidate_rows.append({
                        'event_id': event_id,
                        'congress': cong,
                        'bill_id': bill_id,
                        'date': date,
                        'candidate_id': candidate,
                        'joined': label,
                        'prior_activity': prior_activity,
                        'same_state': same_state,
                        'same_party': same_party,
                        'same_party_x_size': same_party_x_size,
                        'same_gender': same_gender,
                        'same_gender_x_size': same_gender_x_size,
                        'ideol_dist_sponsor': ideol_dist_sponsor,
                        'ideol_dist_coalition': ideol_dist_coalition,
                        'ideol_dist_sponsor_x_size': ideol_dist_sponsor_x_size,
                        'prior_sponsor_ties': prior_sponsor_ties,
                        'mean_coalition_ties': mean_coalition_ties,
                        'xtriad_mean': xtriad_mean,
                        'xtriad_share': xtriad_share
                    })

                event_counter += 1

            pre_coalition.update(actual_joiners)

    sys.stdout.flush()
    return cong, candidate_rows, event_counter


_LR_DF = None   # slim choice-event frame shared by the likelihood-ratio fits (one copy per process)


def _init_lr_worker(df):
    global _LR_DF
    _LR_DF = df


def _fit_single_nested_model_worker(args):
    """
    Fits one ConditionalLogit model for the likelihood-ratio blocks, on the shared
    frame _LR_DF (columns: group_idx, joined and the features).
    """
    order_idx, block_name, feature_cols, df_added, color = args
    df = _LR_DF
    valid_cols = [c for c in feature_cols if c in df.columns and df[c].nunique() > 1]

    model = ConditionalLogit(
        endog=df['joined'],
        exog=df[valid_cols],
        groups=df['group_idx']
    )

    try:
        results = model.fit(method='bfgs', maxiter=200, disp=0)
    except Exception:
        results = model.fit(method='nm', maxiter=200, disp=0)

    return {
        'order_idx': order_idx,
        'block_name': block_name,
        'llf': float(results.llf),
        'aic': float(results.aic) if hasattr(results, 'aic') else float('nan'),
        'df_added': df_added,
        'color': color,
        'num_params': len(valid_cols)
    }


# =============================================================================
# MAIN PIPELINE CLASS
# =============================================================================

class LegislativeRecruitmentPipeline:
    """
    Highly optimized and parameterized data pipeline to model sequential recruitment
    of legislators into bill coalitions using conditional choice (logit) models.

    1. Parameterized Bill Types Control (`bill_types` or `bill_types_mode`):
       - 'all': Uses all available bills in hg_giant across all bill types.
       - 'only_bills': Filters historical memory and event generation to use ONLY 's' bills
         if chamber is Senate ('S'), or 'hr' bills if chamber is House of Representatives ('H').
    2. Strict Separation of Input Roles:
       - `hg_dict` (individual term hypergraphs): used ONLY to gather active legislator sets (V_cong) per term.
       - `hg_giant` (all-bill hypergraph 93-118): used ONLY to compute historical memory features.
       - `bill_sponsorship_dict`: used ONLY to retrieve choice events.
    3. `print_results_table` accepts fitted results or the saved results dict.
    4. Likelihood-ratio statistics of the relational blocks of predictors, added
       cumulatively (SEQUENTIAL) or one at a time (PARALLEL), see
       `compute_likelihood_ratio_blocks`.
    """

    def __init__(self, chamber='H', congress_num=None, congress_range=None, risk_set_size=10, max_triad_pairs=200, use_original_coalitions_only=True, bill_types='all', bill_types_mode=None, seed=42):
        self.chamber = chamber

        if congress_range is not None:
            self.congress_range = list(congress_range)
            self.congress_num = self.congress_range[0]
        elif congress_num is not None:
            self.congress_num = congress_num
            self.congress_range = [congress_num]
        else:
            self.congress_num = 93
            self.congress_range = [93]

        self.risk_set_size = risk_set_size
        self.max_triad_pairs = max_triad_pairs
        self.use_original_coalitions_only = use_original_coalitions_only

        if bill_types_mode is not None:
            bill_types = bill_types_mode
        self.bill_types = str(bill_types).lower().strip()

        self.seed = seed

        self.hg_dict = {}
        self.hg_giant = None
        self.bill_sponsorship_dict = None
        self.dw_nominate_dict = None

        self.legislator_bills = {}          # All bill memberships (for dyadic/activity)
        self.triad_legislator_bills = {}    # Original or all bill memberships (for triadic lookup)
        self.dyad_collabs = {}

        self.dw_nominate_lookup = {}
        self.median_nominate = {}
        self.node_party = {}
        self.node_state = {}
        self.node_gender = {}

    def set_data(self, hg=None, bill_sponsorship_dict=None, dw_nominate_dict=None, congress_num=None, hg_giant=None, H=None, H_giant=None):
        if hg is None and H is not None:
            hg = H
        if hg_giant is None and H_giant is not None:
            hg_giant = H_giant

        if isinstance(hg, dict):
            self.hg_dict = hg
        elif hg is not None:
            c_num = congress_num if congress_num is not None else self.congress_num
            self.hg_dict[c_num] = hg
            self.congress_num = c_num
            if c_num not in self.congress_range:
                self.congress_range = [c_num]

        self.hg_giant = hg_giant
        self.bill_sponsorship_dict = bill_sponsorship_dict
        self.dw_nominate_dict = dw_nominate_dict

    def build_indices(self):
        target_type = 's' if str(self.chamber).upper() == 'S' else 'hr'
        mode_str = "ORIGINAL COALITIONS ONLY (day-1 sponsors)" if self.use_original_coalitions_only else "COMPLETED COALITIONS (all cosponsors)"
        bt_str = f"ONLY '{target_type.upper()}' BILLS" if self.bill_types == 'only_bills' else "ALL BILL TYPES"
        print(f"Building indices for Congresses {self.congress_range} [Higher-Order Mode: {mode_str} | Bill Types: {bt_str}]...")

        self.legislator_bills = {}
        self.triad_legislator_bills = {}
        self.dyad_collabs = {}

        self.dw_nominate_lookup = {}
        self.median_nominate = {}
        self.node_party = {}
        self.node_state = {}
        self.node_gender = {}

        global_party = {}
        global_state = {}
        global_gender = {}
        global_nominate = {}
        if self.hg_giant is not None:
            print("Extracting global attribute map from Giant hypergraph (hg_giant)...")
            for node_id, attrs in self.hg_giant.nodes.items():
                global_party[node_id] = attrs.get('Party', 'Unknown')
                global_state[node_id] = attrs.get('State', 'Unknown')
                global_gender[node_id] = attrs.get('Gender', 'Unknown')
                if attrs.get('NominateDim1') is not None:          # DW-NOMINATE, 1st dimension
                    global_nominate[node_id] = attrs['NominateDim1']

        sorted_congress_range = sorted(self.congress_range)
        raw_dyads = {}

        for cong in sorted_congress_range:
            hg_cong = self.hg_dict.get(cong, None)

            self.dw_nominate_lookup[cong] = {}
            self.node_party[cong] = {}
            self.node_state[cong] = {}
            self.node_gender[cong] = {}

            if hg_cong is not None:
                for node_id, attrs in hg_cong.nodes.items():
                    self.node_party[cong][node_id] = attrs.get('Party', global_party.get(node_id, 'Unknown'))
                    self.node_state[cong][node_id] = attrs.get('State', global_state.get(node_id, 'Unknown'))
                    self.node_gender[cong][node_id] = attrs.get('Gender', global_gender.get(node_id, 'Unknown'))
            elif self.hg_giant is not None:
                for node_id in self.hg_giant.nodes.keys():
                    self.node_party[cong][node_id] = global_party.get(node_id, 'Unknown')
                    self.node_state[cong][node_id] = global_state.get(node_id, 'Unknown')
                    self.node_gender[cong][node_id] = global_gender.get(node_id, 'Unknown')

            nominates = []
            cong_nominate = self.dw_nominate_dict.get(cong, {}) if self.dw_nominate_dict else {}

            nodes_to_check = []
            if hg_cong is not None:
                nodes_to_check = list(hg_cong.nodes.keys())
            elif self.hg_giant is not None:
                nodes_to_check = list(self.hg_giant.nodes.keys())

            for node_id in nodes_to_check:
                score = None
                if node_id in cong_nominate:
                    score = cong_nominate[node_id].get('nominate_dim1', None)
                if score is None and hg_cong is not None and node_id in hg_cong.nodes:
                    score = hg_cong.nodes[node_id].get('NominateDim1', None)
                if score is None:
                    score = global_nominate.get(node_id, None)

                if score is not None and not math.isnan(score):
                    self.dw_nominate_lookup[cong][node_id] = score
                    nominates.append(score)
            self.median_nominate[cong] = np.median(nominates) if nominates else 0.0

            # --- INDEXING ALL BILL HISTORIES FOR MEMORY (USING HG_GIANT IF AVAILABLE) ---
            all_bills_for_cong = []
            n_undated = 0

            if self.hg_giant is not None:
                for bill_id in self.hg_giant.edges:
                    try:
                        bill_cong = int(str(bill_id).split('-')[0])
                    except (ValueError, IndexError):
                        continue

                    if bill_cong != cong:
                        continue

                    b_type = _extract_bill_type_static(bill_id, None)
                    if self.bill_types == 'only_bills' and b_type != target_type:
                        continue

                    if self.bill_sponsorship_dict and bill_id in self.bill_sponsorship_dict:
                        # exact join dates (Congresses 97-118)
                        sponsors_dates = self.bill_sponsorship_dict[bill_id]
                    else:
                        # no join dates (e.g. bills before Congress 97): every member joins on the
                        # introduction date; bills without one are left out of the history
                        intro_d = self.hg_giant.edges[bill_id].get('IntroducedDate', None)
                        if not isinstance(intro_d, str) or not intro_d:
                            n_undated += 1
                            continue
                        sponsors_dates = {leg_id: intro_d[:10] for leg_id in self.hg_giant.edges.members(bill_id)}

                    all_bills_for_cong.append((bill_id, sponsors_dates))
            else:
                # Fallback to bill_sponsorship_dict if hg_giant is not present
                for bill_id, sponsors_dates in self.bill_sponsorship_dict.items():
                    try:
                        bill_cong = int(str(bill_id).split('-')[0])
                    except (ValueError, IndexError):
                        continue
                    if bill_cong != cong:
                        continue

                    b_type = _extract_bill_type_static(bill_id, None)
                    if self.bill_types == 'only_bills' and b_type != target_type:
                        continue

                    all_bills_for_cong.append((bill_id, sponsors_dates))

            cong_bills_found = len(all_bills_for_cong)

            for bill_id, sponsors_dates in all_bills_for_cong:
                intro_date = None
                if hg_cong is not None and hasattr(hg_cong, 'edges') and bill_id in hg_cong.edges:
                    edge_val = hg_cong.edges[bill_id]
                    if isinstance(edge_val, dict):
                        intro_date = edge_val.get('IntroducedDate', None)
                if intro_date:
                    intro_date = str(intro_date)[:10]       # dates are compared as 'YYYY-MM-DD' strings
                if not intro_date:
                    intro_date = min(sponsors_dates.values())

                for leg_id, join_date in sponsors_dates.items():
                    if leg_id not in self.legislator_bills:
                        self.legislator_bills[leg_id] = {}
                    self.legislator_bills[leg_id][bill_id] = join_date

                    if self.use_original_coalitions_only:
                        if join_date <= intro_date:
                            if leg_id not in self.triad_legislator_bills:
                                self.triad_legislator_bills[leg_id] = {}
                            self.triad_legislator_bills[leg_id][bill_id] = join_date
                    else:
                        if leg_id not in self.triad_legislator_bills:
                            self.triad_legislator_bills[leg_id] = {}
                        self.triad_legislator_bills[leg_id][bill_id] = join_date

                legs = sorted(list(sponsors_dates.keys()))
                n = len(legs)

                for i in range(n):
                    for j in range(i + 1, n):
                        leg_a, leg_b = legs[i], legs[j]
                        collab_date = max(sponsors_dates[leg_a], sponsors_dates[leg_b])
                        pair = (leg_a, leg_b)
                        if pair not in raw_dyads:
                            raw_dyads[pair] = []
                        raw_dyads[pair].append(collab_date)

            print(f"  Congress {cong}: Indexed {cong_bills_found} bills for historical memory"
                  + (f" ({n_undated} without an introduction date left out)." if n_undated else "."))

        for pair, dates in raw_dyads.items():
            self.dyad_collabs[pair] = sorted(dates)

        print(f"Indices built: {len(self.legislator_bills)} legislators, {len(self.dyad_collabs)} collaborating dyads.")

    def generate_events_dataset(self, event_congress_range=None, num_workers=1):
        if event_congress_range is None:
            event_congress_range = [cong for cong in sorted(self.congress_range) if self.hg_dict.get(cong, None) is not None]
            if not event_congress_range:
                event_congress_range = self.congress_range
        else:
            event_congress_range = list(event_congress_range)

        sorted_event_congress_range = sorted(event_congress_range)
        target_type = 's' if str(self.chamber).upper() == 'S' else 'hr'
        print(f"Generating choice events and computing features for Congresses: {sorted_event_congress_range}...")

        tasks = []
        for cong in sorted_event_congress_range:
            hg_cong = self.hg_dict.get(cong, None)
            if hg_cong is None:
                print(f"Warning: Hypergraph hg_cong for Congress {cong} is not provided/loaded. Skipping event generation for Congress {cong}.")
                continue

            hg_cong_nodes = dict(hg_cong.nodes)
            hg_cong_edges = dict(hg_cong.edges)

            cong_bills = []
            for bill_id, sponsors_dates in self.bill_sponsorship_dict.items():
                try:
                    bill_cong = int(str(bill_id).split('-')[0])
                except (ValueError, IndexError):
                    continue
                if bill_cong == cong:
                    b_type = _extract_bill_type_static(bill_id, None)
                    if self.bill_types == 'only_bills' and b_type != target_type:
                        continue
                    cong_bills.append((bill_id, sponsors_dates))

            med_nom = self.median_nominate.get(cong, 0.0)

            task_arg = (
                cong,
                hg_cong_nodes,
                hg_cong_edges,
                cong_bills,
                med_nom,
                self.dw_nominate_lookup.get(cong, {}),
                self.node_party.get(cong, {}),
                self.node_state.get(cong, {}),
                self.node_gender.get(cong, {}),
                self.risk_set_size,
                self.max_triad_pairs,
                self.seed
            )
            tasks.append(task_arg)

        all_candidate_rows = []
        total_events = 0

        if num_workers == -1:
            actual_workers = max(1, os.cpu_count() or 1)
        else:
            actual_workers = max(1, int(num_workers))

        # history shared by the workers, built once: sorted join dates per legislator (prior activity)
        activity_dates = {leg: sorted(bills.values()) for leg, bills in self.legislator_bills.items()}
        shared = (activity_dates, self.triad_legislator_bills, self.dyad_collabs)

        # largest Congresses first, so the slowest ones do not start last
        tasks.sort(key=lambda task: len(task[3]), reverse=True)
        start = time.time()
        results_list = []

        def report(cong, evt_cnt):
            done = len(results_list)
            print(f"  Processed Congress {cong}: {evt_cnt} events generated "
                  f"({done}/{len(tasks)} Congresses, {(time.time() - start) / 60:.1f} min).", flush=True)

        if actual_workers > 1 and len(tasks) > 1:
            print(f"  Executing event generation in parallel across {actual_workers} CPU workers "
                  f"(progress printed as each Congress finishes)...", flush=True)
            with multiprocessing.Pool(processes=actual_workers, initializer=_init_events_worker,
                                      initargs=shared) as pool:
                for cong, rows, evt_cnt in pool.imap_unordered(_process_congress_events_worker, tasks, chunksize=1):
                    results_list.append((cong, rows, evt_cnt))
                    report(cong, evt_cnt)
        else:
            print("  Executing event generation sequentially...", flush=True)
            _init_events_worker(*shared)
            for task in tasks:
                cong, rows, evt_cnt = _process_congress_events_worker(task)
                results_list.append((cong, rows, evt_cnt))
                report(cong, evt_cnt)

        results_list.sort(key=lambda x: x[0])        # rows in Congress order, as before
        for cong, rows, evt_cnt in results_list:
            all_candidate_rows.extend(rows)
            total_events += evt_cnt

        df_events = pd.DataFrame(all_candidate_rows)
        print(f"Dataset generated successfully! Created {total_events} events containing {len(df_events)} candidate rows.")
        return df_events

    def fit_model(self, df_events, feature_cols):
        print(f"Fitting conditional choice model with {len(feature_cols)} features...")

        available_cols = set(df_events.columns)
        valid_feature_cols = [c for c in feature_cols if c in available_cols and df_events[c].nunique() > 1]

        dropped_cols = set(feature_cols) - set(valid_feature_cols)
        if dropped_cols:
            print(f"  Note: Dropped {len(dropped_cols)} zero-variance feature(s) from model fit: {dropped_cols}")

        df_events = df_events.copy()
        df_events['group_idx'] = df_events['event_id'].astype('category').cat.codes

        model = ConditionalLogit(
            endog=df_events['joined'],
            exog=df_events[valid_feature_cols],
            groups=df_events['group_idx']
        )

        try:
            results = model.fit(method='bfgs', maxiter=200, disp=0)
        except Exception as e:
            print(f"BFGS fit raised: {e}. Trying Nelder-Mead optimization...")
            results = model.fit(method='nm', maxiter=200, disp=0)
        return results

    def print_results_table(self, results):
        try:
            if isinstance(results, dict):
                params = results["params"]
                bse = results["bse"]
                pvalues = results["pvalues"]
                conf_int = results["conf_int"]
            else:
                params = results.params
                bse = results.bse
                pvalues = results.pvalues
                conf_int = results.conf_int()
            has_cov = True
        except Exception:
            bse = [np.nan] * len(params)
            pvalues = [np.nan] * len(params)
            conf_int = pd.DataFrame([[np.nan, np.nan]] * len(params), index=params.index)
            has_cov = False
            print("WARNING: Standard errors and confidence intervals could not be computed (singular Hessian matrix).")

        ci_lower = conf_int[0] if 0 in conf_int.columns else conf_int.iloc[:, 0]
        ci_upper = conf_int[1] if 1 in conf_int.columns else conf_int.iloc[:, 1]

        summary_df = pd.DataFrame({
            'Log-Odds Coeff': params,
            'Std Error': bse,
            'P-Value': pvalues,
            'Odds Ratio (OR)': np.exp(params),
            'OR 95% CI Lower': np.exp(ci_lower),
            'OR 95% CI Upper': np.exp(ci_upper)
        })

        print("\n" + "="*80)
        print("                  SEQUENTIAL RECRUITMENT CHOICE MODEL SUMMARY")
        print("="*80)
        print(summary_df.to_string(formatters={
            'Log-Odds Coeff': '{:,.4f}'.format,
            'Std Error': '{:,.4f}'.format if has_cov else lambda x: "N/A",
            'P-Value': '{:,.4f}'.format if has_cov else lambda x: "N/A",
            'Odds Ratio (OR)': '{:,.4f}'.format,
            'OR 95% CI Lower': '{:,.4f}'.format if has_cov else lambda x: "N/A",
            'OR 95% CI Upper': '{:,.4f}'.format if has_cov else lambda x: "N/A",
        }))
        print("="*80)
        return summary_df

    def compute_likelihood_ratio_blocks(self, df_events, output_json_prefix=None, num_workers=1):
        """
        Likelihood-ratio (LR) statistics of the relational blocks of predictors,
        on top of the baseline (control) features, in two designs:

          SEQUENTIAL  blocks added cumulatively:
                        baseline -> + sponsor ties -> + dyadic ties -> + triadic ties
                      LR of each block = 2 * (llf of the model with it - llf of the previous model)
          PARALLEL    each block added alone to the baseline (three separate models)
                      LR of each block = 2 * (llf of baseline + block - llf of baseline)

        The baseline is fitted once and shared, so 7 models are fitted (1 + 3 + 3).
        If output_json_prefix is given, the two designs are saved to
        '{output_json_prefix}_SEQUENTIAL.json' and '{output_json_prefix}_PARALLEL.json'.
        Returns {'SEQUENTIAL': DataFrame, 'PARALLEL': DataFrame}, one row per block.

        Memory: every process holds one copy of the (slimmed) choice-event frame
        plus the model being fitted, so num_workers > 1 multiplies the memory
        needed. Keep it at 1 or 2 for the House.
        """
        print("\nCalculating Likelihood-Ratio (LR) statistics (SEQUENTIAL and PARALLEL)...")
        baseline_features = [
            'prior_activity',
            'same_state',
            'same_party',
            'same_party_x_size',
            'same_gender',
            'same_gender_x_size',
            'ideol_dist_sponsor', 'ideol_dist_coalition', 'ideol_dist_sponsor_x_size'
        ]
        available_cols = set(df_events.columns)
        baseline_features = [c for c in baseline_features if c in available_cols and df_events[c].nunique() > 1]

        # (name, features, number of parameters, colour)
        blocks = [
            ("Sponsor ties", ['prior_sponsor_ties'], 1, '#9B72C4'),
            ("Coalition ties", ['mean_coalition_ties'], 1, '#4A85B8'),
            ("Triadic history", ['xtriad_mean', 'xtriad_share'], 2, '#8FA33E'),
            # ("Exact coalition", ['prior_exact_coalition'], 1, '#E07A5F'),  # could be added (see the events worker)
        ]

        # models: (order_idx, name, features, df_added, colour)
        specifications = [(0, "Baseline", baseline_features, 0, '#4A4A4A')]
        cumulative = list(baseline_features)
        for i, (name, cols, df_added, color) in enumerate(blocks, start=1):
            cumulative = cumulative + cols
            specifications.append((i, f"SEQUENTIAL:{name}", list(cumulative), df_added, color))
        for i, (name, cols, df_added, color) in enumerate(blocks, start=len(blocks) + 1):
            specifications.append((i, f"PARALLEL:{name}", baseline_features + cols, df_added, color))

        # only the columns the fits need, with the event groups coded once
        feature_cols = sorted({c for _, _, cols, _, _ in specifications for c in cols})
        df_lr = df_events[['joined'] + feature_cols].copy()
        df_lr['group_idx'] = df_events['event_id'].astype('category').cat.codes

        tasks = [(order_idx, name, cols, df_added, color)
                 for order_idx, name, cols, df_added, color in specifications]
        actual_workers = max(1, min(num_workers if num_workers > 0 else (os.cpu_count() or 1), len(tasks)))

        if actual_workers > 1:
            print(f" Fitting all {len(tasks)} models in parallel across {actual_workers} CPU workers...")
            with multiprocessing.Pool(processes=actual_workers, initializer=_init_lr_worker,
                                      initargs=(df_lr,)) as pool:
                fitted = pool.map(_fit_single_nested_model_worker, tasks)
        else:
            print(f" Fitting {len(tasks)} models one after the other...")
            _init_lr_worker(df_lr)
            fitted = []
            for t in tasks:
                fitted.append(_fit_single_nested_model_worker(t))
                print(f"  fitted {t[1]}")
            _init_lr_worker(None)
        fitted.sort(key=lambda x: x['order_idx'])

        baseline = fitted[0]
        designs = {'SEQUENTIAL': [], 'PARALLEL': []}
        previous_llf = {'SEQUENTIAL': baseline['llf'], 'PARALLEL': baseline['llf']}
        for res, (_, name, cols, _, _) in zip(fitted[1:], specifications[1:]):
            design, block = res['block_name'].split(':', 1)
            lr_stat = 2 * (res['llf'] - previous_llf[design])
            designs[design].append({
                'block': block,
                'lr_stat': float(max(0.0, lr_stat)),
                'df': int(res['df_added']),
                'color': res['color'],
                'llf': float(res['llf']),
                'features': cols,
            })
            if design == 'SEQUENTIAL':
                previous_llf[design] = res['llf']   # next block is compared with this model

        if output_json_prefix is not None:
            dir_name = os.path.dirname(output_json_prefix)
            if dir_name:
                os.makedirs(dir_name, exist_ok=True)
            for design, lr_results in designs.items():
                path = f"{output_json_prefix}_{design}.json"
                with open(path, 'w') as f:
                    json.dump({
                        'chamber': self.chamber,
                        'design': design,
                        'num_events': int(df_events['event_id'].nunique()),
                        'num_candidate_rows': int(len(df_events)),
                        'baseline_features': baseline_features,
                        'baseline_llf': float(baseline['llf']),
                        'lr_stats': lr_results,
                    }, f, indent=2)
                print(f" Saved {design} LR statistics to '{path}'.")

        return {design: pd.DataFrame(rows) for design, rows in designs.items()}

if __name__ == '__main__':

    from load_hypergraphs import load_congress_hypergraph, load_congress_hypergraph_giant

    # -------------------------------------------------------------------------
    # Parameters
    # -------------------------------------------------------------------------
    memory_start_congress = 93              # build memory from Congress 93
    start_congress = 97                     # choice events from Congress 97 (first with join dates)
    end_congress = 118
    risk_set_size = 10                      # control sample size per event
    max_triad_pairs = 50                    # max sampled current-coalition pairs
    use_original_coalitions_only = False    # True: day-1 original coalitions only for higher-order history
    bill_types = 'all'                      # for the history, either 'all' or 'only_bills'
    num_workers = 8                         # parallel CPU cores for the choice events (-1 for all cores)
    lr_num_workers = 2                      # parallel fits for the LR blocks (each needs a copy of the data)
    seed = 42                               # random seed for reproducibility

    # Bills of the hypergraphs: no solo bills (they create no collaborations, and prior activity does
    # not count them); all parties, territorial delegates and reintroductions
    BILLS = dict(include_singleton_edges=False, include_extra_parties=True,
                 include_extra_territories=True, include_reintroductions=True)

    coalition_suffix = "only_original" if use_original_coalitions_only else "any"
    bill_type_suffix = "all" if bill_types == 'all' else "only"
    tag = (f"bill_types={bill_type_suffix}__coalitions={coalition_suffix}"
           f"__risk_set_size={risk_set_size}__max_triad_pairs={max_triad_pairs}")

    memory_range = list(range(memory_start_congress, end_congress + 1))
    event_range = list(range(start_congress, end_congress + 1))

    full_feature_cols = [
        'prior_activity',
        'same_state',
        'same_party',
        'same_party_x_size',
        'same_gender',
        'same_gender_x_size',
        'ideol_dist_sponsor',
        'ideol_dist_coalition',
        'ideol_dist_sponsor_x_size',
        'prior_sponsor_ties',
        'mean_coalition_ties',
        'xtriad_mean',
        'xtriad_share',
    ]

    os.makedirs('precomputed_data', exist_ok=True)

    for chamber in ['S', 'H']:
        print(f'\n############# CHAMBER: {chamber.upper()} #############\n')
        events_path = f'precomputed_data/{chamber}_recruitment_df_events__{tag}.pkl'
        results_path = f'precomputed_data/{chamber}_recruitment_results__{tag}.pkl'
        lr_prefix = f'precomputed_data/{chamber}_lr_stats__{tag}'     # + _SEQUENTIAL.json / _PARALLEL.json

        pipeline = LegislativeRecruitmentPipeline(
            chamber=chamber,
            congress_range=memory_range,
            risk_set_size=risk_set_size,
            max_triad_pairs=max_triad_pairs,
            use_original_coalitions_only=use_original_coalitions_only,
            bill_types=bill_types,
            seed=seed
        )

        # ---- 1. choice-event dataset (slow; cached) --------------------------
        if os.path.exists(events_path):
            print(f"Loading choice events from {events_path}...")
            with open(events_path, 'rb') as f:
                df_events = pickle.load(f)
        else:
            print(f"Loading giant hypergraph for Congresses {memory_start_congress} to {end_congress}...")
            hg_giant = load_congress_hypergraph_giant(chamber, memory_start_congress, end_congress, **BILLS)
            hg_dict = {cong: load_congress_hypergraph(chamber, cong, **BILLS) for cong in event_range}

            # join dates of the bills that produce choice events: every bill of Congresses 97-118
            # whose members all have a join date ({legislator: 'YYYY-MM-DD'})
            bill_sponsorship_dict = {}
            n_missing = 0
            for cong in event_range:
                for bill_id in hg_dict[cong].edges:
                    join_dates = hg_dict[cong].edges[bill_id].get('join_dates') or {}
                    if join_dates and all(d is not None for d in join_dates.values()):
                        bill_sponsorship_dict[bill_id] = {m: str(d)[:10] for m, d in join_dates.items()}
                    else:
                        n_missing += 1
            print(f"{len(bill_sponsorship_dict):,} bills of Congresses {start_congress}-{end_congress} with join dates"
                  + (f" ({n_missing} without join dates for every member left out of the choice events)." if n_missing else "."))

            pipeline.set_data(
                hg=hg_dict,
                bill_sponsorship_dict=bill_sponsorship_dict,
                dw_nominate_dict=None,          # scores are the NominateDim1 attribute of the hypergraphs
                hg_giant=hg_giant
            )
            pipeline.build_indices()
            df_events = pipeline.generate_events_dataset(event_congress_range=event_range,
                                                         num_workers=num_workers)
            with open(events_path, 'wb') as f:
                pickle.dump(df_events, f)

        # ---- 2. full model (panel f; skipped if saved) ------------------------
        if os.path.exists(results_path):
            print(f"Full model already saved in {results_path}; skipping.")
        else:
            results = pipeline.fit_model(df_events, full_feature_cols)
            saved_results = {
                "params": results.params,
                "pvalues": results.pvalues,
                "conf_int": results.conf_int(),
                "bse": results.bse,
            }
            with open(results_path, 'wb') as f:
                pickle.dump(saved_results, f)
            pipeline.print_results_table(results)
            del results

        # ---- 3. likelihood-ratio statistics per block (panel g; skipped if saved)
        if all(os.path.exists(f'{lr_prefix}_{design}.json') for design in ['SEQUENTIAL', 'PARALLEL']):
            print(f"LR statistics already saved in {lr_prefix}_*.json; skipping.")
        else:
            pipeline.compute_likelihood_ratio_blocks(df_events, output_json_prefix=lr_prefix,
                                                     num_workers=lr_num_workers)
        del df_events
