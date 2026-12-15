"""
create_hypergraphs.py

Builds the co-sponsorship hypergraphs from the final merged dataset written by
03_impute_and_flag.ipynb (../data/final_dataset/: bills.csv, bill_members.csv,
legislators.csv) and saves them as HIF files in ../hypergraphs/, where
load_hypergraphs.py reads them. Run once from the project folder:

    python create_hypergraphs.py

Nodes are legislators (bioguideId) with their attributes (Name, Party, Gender,
State, District, BirthYear, NominateDim1); hyperedges are bills (BillId, e.g.
'100-hconres-1') = sponsor + cosponsors, with the bill's attributes (BillType,
PolicyArea, Title, PassH, PassS, PLaw, Sponsor, IntroducedDate), plus
  reintroduction : True if an earlier Congress has a bill with the same members,
                   bill type and title (03_impute_and_flag.ipynb)
  join_dates     : {bioguideId: join date 'YYYY-MM-DD'} for the sponsor and every
                   cosponsor (None where unknown: cosponsors of Congresses 93-96)

For each chamber ('H', 'S') it writes one hypergraph per Congress (93-118) and
two pooling several Congresses (93-118, and 96-118, the Congresses with policy
areas), each in every combination of the options listed in VERSIONS below.

Options:
  include_singleton_edges   keep bills with a sponsor and no cosponsors
  include_extra_parties     keep legislators who are neither Democrats nor Republicans
  include_extra_territories keep the delegates of DC, GU, VI, AS, MP and PR
  include_reintroductions   keep the bills flagged as reintroductions (the first
                            version of a bill is always kept)

Removing a legislator (other party, territory) also removes every bill they
took part in (strong=True).
"""
import xgi
import pandas as pd
import os

FINAL_DATASET = '../data/final_dataset'
EXTRA_TERRITORIES = {'DC', 'GU', 'VI', 'AS', 'MP', 'PR'}

_tables = None


def load_tables():
    """The three tables of the final dataset, read once and kept in memory."""
    global _tables
    if _tables is None:
        bills = pd.read_csv(f'{FINAL_DATASET}/bills.csv', low_memory=False)
        members = pd.read_csv(f'{FINAL_DATASET}/bill_members.csv', low_memory=False)
        legislators = pd.read_csv(f'{FINAL_DATASET}/legislators.csv', low_memory=False)
        _tables = (bills, members, legislators)
    return _tables


def clean(value):
    """NaN becomes None, so that the value can be written to a HIF (JSON) file."""
    return None if pd.isna(value) else value


def create_congress_hypergraph(chamber, nr, include_singleton_edges=False, include_extra_parties=False,
                               include_extra_territories=False, include_reintroductions=True) -> xgi.Hypergraph:
    """
    Hypergraph of Congress `nr` only (it calls create_congress_hypergraph_giant
    with the one-element list [nr]). Parameters as in create_congress_hypergraph_giant.
    """
    return create_congress_hypergraph_giant(chamber, [nr], include_singleton_edges=include_singleton_edges,
                                            include_extra_parties=include_extra_parties,
                                            include_extra_territories=include_extra_territories,
                                            include_reintroductions=include_reintroductions)


def create_congress_hypergraph_giant(chamber, congress_nrs, include_singleton_edges=False, include_extra_parties=False,
                                     include_extra_territories=False, include_reintroductions=True) -> xgi.Hypergraph:
    """
    Hypergraph containing the bills of several Congresses (and chambers).

    Parameters
    ----------
    chamber : str
        'H' (House), 'S' (Senate), or 'A' (both).
    congress_nrs : range | list | tuple
        Congress numbers to include.
    include_singleton_edges : bool
        Keep bills with a sponsor and no cosponsors.
    include_extra_parties : bool
        Keep legislators who are neither Democrats nor Republicans (and their bills).
    include_extra_territories : bool
        Keep the delegates of DC, GU, VI, AS, MP and PR (and their bills).
    include_reintroductions : bool
        Keep the bills flagged as reintroductions of a bill of an earlier Congress.

    Returns
    -------
    H : xgi.Hypergraph
    """

    # -----------------------------
    # Normalize inputs
    # -----------------------------
    if chamber == 'A':
        chambers = ['H', 'S']
    elif chamber in {'H', 'S'}:
        chambers = [chamber]
    else:
        raise ValueError("chamber must be 'H', 'S', or 'A'")

    if isinstance(congress_nrs, (range, list, tuple)):
        congress_nums = list(congress_nrs)
    else:
        raise ValueError("congress must be a range, list, or tuple")

    bills, members, legislators = load_tables()

    # -----------------------------
    # Initialize hypergraph
    # -----------------------------
    H = xgi.Hypergraph()

    # -------- Nodes --------
    # One row per legislator, Congress and chamber; Congresses are added in order,
    # so a legislator who served in several Congresses keeps the attributes
    # (party, state, ...) of the last Congress loaded.
    df_nodes = legislators[legislators['chamber'].isin(chambers) & legislators['congress'].isin(congress_nums)]
    node_attrs = {}
    for _, row in df_nodes.sort_values('congress').iterrows():
        node_attrs[row['bioguide_id']] = {
            'Name': f"{row['first_name']} {row['last_name']}" if pd.notna(row['last_name']) else None,
            'Party': clean(row['party']),
            'Gender': clean(row['gender']),
            'State': clean(row['state']),
            'District': clean(row['district']),
            'BirthYear': clean(row['birth_year']),
            'NominateDim1': clean(row['nominate_dim1']),
        }
    H.add_nodes_from(node_attrs.keys())
    H.set_node_attributes(node_attrs)

    # -------- Hyperedges --------
    df_edges = bills[bills['chamber'].isin(chambers) & bills['congress'].isin(congress_nums)]
    if not include_reintroductions:
        df_edges = df_edges[~df_edges['reintroduction'].astype(bool)]

    # join dates of each bill's members (sponsor and cosponsors)
    df_members = members[members['bill_id'].isin(df_edges['bill_id'])]
    join_dates = {bill_id: {m: clean(d) for m, d in zip(g['bioguide_id'], g['join_date'])}
                  for bill_id, g in df_members.groupby('bill_id')}

    edges = []
    for _, row in df_edges.iterrows():
        bill_id = row['bill_id']
        dates = join_dates.get(bill_id, {})
        hyperedge_list = list(dates.keys())
        attrs = {
            'BillType': row['bill_type'],
            'PolicyArea': clean(row['policy_area']),
            'Title': clean(row['title']),
            'PassH': clean(row['pass_house']),
            'PassS': clean(row['pass_senate']),
            'PLaw': clean(row['pass_law']),
            'Sponsor': row['sponsor_id'],
            'IntroducedDate': clean(row['introduced_date']),
            'reintroduction': bool(row['reintroduction']),
            'join_dates': dates,
        }
        if len(hyperedge_list) == 1:
            if include_singleton_edges:
                edges.append((hyperedge_list, bill_id, attrs))
        else:
            edges.append((hyperedge_list, bill_id, attrs))

    H.add_edges_from(edges)

    if not include_extra_parties:
        # Remove Non-D and Non-R Nodes
        nodes_to_remove = [n for n, attrs in H.nodes.items() if attrs.get("Party") not in {'D', 'R'}]
        # strong=True to remove also all the hyperedges where the eliminated nodes participated
        H.remove_nodes_from(nodes_to_remove, strong=True, remove_empty=True)

    if not include_extra_territories:
        # Remove Non-States Nodes
        nodes_to_remove = [n for n, attrs in H.nodes.items() if attrs.get("State") in EXTRA_TERRITORIES]
        H.remove_nodes_from(nodes_to_remove, strong=True, remove_empty=True)

    return H


def file_name(ch, period, include_singleton_edges, include_extra_parties, include_extra_territories,
              include_reintroductions):
    """
    File name of a hypergraph, e.g. 'H_93-118_only_main_parties_with_singletons.hif'. The
    default versions keep the names used so far (all territories, reintroductions included);
    the other versions add '_without_territories' and/or '_without_reintroductions'.
    """
    name = f'{ch}_{period}'
    if not include_extra_parties:
        name += '_only_main_parties'
    name += '_with_singletons' if include_singleton_edges else '_without_singletons'
    if not include_extra_territories:
        name += '_without_territories'
    if not include_reintroductions:
        name += '_without_reintroductions'
    return f'../hypergraphs/{name}.hif'


# The versions written for every hypergraph: every combination of these values
VERSIONS = {
    'include_singleton_edges': [True, False],
    'include_extra_parties': [True, False],
    'include_extra_territories': [True],          # add False to also write the versions without territories
    'include_reintroductions': [True, False],
}

# Pooled hypergraphs: name -> Congresses
PERIODS = {'93-118': range(93, 119), '96-118': range(96, 119)}


if __name__ == '__main__':

    os.makedirs('../hypergraphs', exist_ok=True)

    options = [dict(include_singleton_edges=s, include_extra_parties=p, include_extra_territories=t,
                    include_reintroductions=r)
               for s in VERSIONS['include_singleton_edges']
               for p in VERSIONS['include_extra_parties']
               for t in VERSIONS['include_extra_territories']
               for r in VERSIONS['include_reintroductions']]

    for ch in ['H', 'S']:

        ###### POOLED HYPERGRAPHS ######
        for period, congresses in PERIODS.items():
            print(f'{ch}_{period}')
            for opts in options:
                giant_hypergraph = create_congress_hypergraph_giant(ch, congresses, **opts)
                xgi.write_hif(giant_hypergraph, file_name(ch, period, **opts))

        ###### TERM HYPERGRAPHS ######
        for nr in range(93, 119):
            print(f'{ch}_{nr}')
            for opts in options:
                term_hypergraph = create_congress_hypergraph(ch, nr, **opts)
                xgi.write_hif(term_hypergraph, file_name(ch, nr, **opts))
