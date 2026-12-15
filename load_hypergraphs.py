"""
load_hypergraphs.py

Loads the HIF hypergraphs written by create_hypergraphs.py (and the
randomised samples written by precompute_random_samples.py) from ../hypergraphs/.

    include_singleton_edges   : keep bills with a sponsor and no cosponsors
    include_extra_parties     : keep legislators who are neither D nor R (and their bills)
    include_extra_territories : keep the delegates of DC, GU, VI, AS, MP and PR (and their bills)
    include_reintroductions   : keep the bills flagged as reintroductions

The defaults load the hypergraphs with everything included. A version must have been
written by create_hypergraphs.py (see VERSIONS there) to be loaded.
"""
import xgi


def _suffix(include_singleton_edges, include_extra_parties, include_extra_territories, include_reintroductions):
    """The part of the file name that says which version it is (as in create_hypergraphs.file_name)."""
    suffix = '' if include_extra_parties else 'only_main_parties_'
    suffix += 'with_singletons' if include_singleton_edges else 'without_singletons'
    if not include_extra_territories:
        suffix += '_without_territories'
    if not include_reintroductions:
        suffix += '_without_reintroductions'
    return suffix


def load_congress_hypergraph(ch, nr, include_singleton_edges=True, include_extra_parties=True,
                             include_extra_territories=True, include_reintroductions=True) -> xgi.Hypergraph:
    """Hypergraph of Congress `nr` of chamber `ch` ('H' or 'S')."""
    suffix = _suffix(include_singleton_edges, include_extra_parties, include_extra_territories, include_reintroductions)
    return xgi.read_hif(f'../hypergraphs/{ch}_{nr}_{suffix}.hif')


def load_congress_hypergraph_giant(ch, initial, final, include_singleton_edges=True, include_extra_parties=True,
                                   include_extra_territories=True, include_reintroductions=True) -> xgi.Hypergraph:
    """Hypergraph pooling Congresses `initial` to `final` of chamber `ch` (93-118 or 96-118)."""
    suffix = _suffix(include_singleton_edges, include_extra_parties, include_extra_territories, include_reintroductions)
    return xgi.read_hif(f'../hypergraphs/{ch}_{initial}-{final}_{suffix}.hif')


def samples_folder(ch, initial, final, include_singleton_edges=True, include_extra_parties=True,
                   include_extra_territories=True, include_reintroductions=True) -> str:
    """Folder with the randomised samples of a pooled hypergraph (written by precompute_random_samples.py)."""
    suffix = _suffix(include_singleton_edges, include_extra_parties, include_extra_territories, include_reintroductions)
    return f'../hypergraphs/{ch}_{initial}-{final}_{suffix}_samples'


def load_congress_hypergraph_giant_random_sample(ch, initial, final, sample_nr, include_singleton_edges=True,
                                                 include_extra_parties=True, include_extra_territories=True,
                                                 include_reintroductions=True) -> xgi.Hypergraph:
    """Randomised sample `sample_nr` of a pooled hypergraph (by default: with singletons, all parties,
    territories and reintroductions). Its nodes are integer ids, not bioguideIds, and it has no node
    or edge attributes."""
    folder = samples_folder(ch, initial, final, include_singleton_edges, include_extra_parties,
                            include_extra_territories, include_reintroductions)
    return xgi.read_hif(f'{folder}/sample_{sample_nr}.hif')
