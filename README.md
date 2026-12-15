# Co-sponsorship hypergraphs of the U.S. Congress (1973–2025)

Code for the paper *How coalition size shapes bill cosponsorship in the U.S. Congress*: building the House and Senate co-sponsorship hypergraphs from the raw data, the precomputations, and every figure and table.

## Folder layout

Scripts and notebooks live in one code folder and are run **from that folder**. They read and write:

```
../data/initial_dataset/        raw input 1: the Zenodo record (Congresses 93–118)
../data/join_events_dataset/    raw input 2: dated cosponsorships (Congresses 97–118) and Voteview's DW-NOMINATE scores
../data/merged_dataset/         step 2
../data/final_dataset/          step 3: the tables the hypergraphs are built from
../hypergraphs/                 HIF hypergraphs and their randomised samples (steps 4–5)
../figs/                        figures; ../figs/input_pdfs/ holds the schematics the figures embed
<code folder>/
    precomputed_data/           pickles and JSON files of steps 6–7
    *.py, *.ipynb
```

## Pipeline

Run the steps in this order. Each step only needs to run again when its inputs change. Steps 5–7 skip any output that already exists, so delete a file to recompute it.

| Step | File | Reads | Writes |
|---|---|---|---|
| 1 | `01_raw_datasets_comparison.ipynb` | both raw datasets | nothing: checks that the two datasets agree on the bills they share |
| 2 | `02_merge_datasets.ipynb` | both raw datasets | `../data/merged_dataset/` |
| 3 | `03_impute_and_flag.ipynb` | step 2, Congress.gov API (key needed, or reuse the saved download) | `../data/final_dataset/`: `bills.csv`, `bill_members.csv`, `legislators.csv` |
| 4 | `create_hypergraphs.py` | step 3 | `../hypergraphs/*.hif`: per chamber, one hypergraph per Congress (93–118) and two pooled ones (93–118 and 96–118), in every combination of the bill options (below) |
| 5 | `precompute_random_samples.py` | step 4 | `../hypergraphs/{H,S}_93-118_with_singletons_samples/`: 100 degree- and size-preserving randomised hypergraphs per chamber (hyperedges swapped within each Congress), and `convergence.pdf` |
| 6 | `precompute_simpliciality_multiplicity.py` | steps 4–5 | `precomputed_data/{H,S}_duplicate_stats.pkl`, `{H,S}_simpliciality_counts.pkl`, `{H,S}_simpliciality_multiplicity_stats.pkl` |
| 7 | `precompute_recruitment_models.py` | step 4 | `precomputed_data/{H,S}_recruitment_df_events__{TAG}.pkl` (choice events), `{H,S}_recruitment_results__{TAG}.pkl` (full model), `{H,S}_lr_stats__{TAG}_SEQUENTIAL.json` and `_PARALLEL.json` (likelihood-ratio statistics) |
| 8 | the `MAIN_*` and `EXTRA_*` notebooks | the above | figures and tables |

Steps 1–3 are described in `README_preprocessing.md`. `TAG` records the settings of step 7, e.g. `bill_types=all__coalitions=any__risk_set_size=10__max_triad_pairs=50`; the recruitment notebook reads the files of the `TAG` set in its parameters cell. Step 7 can take hours for the House. It prints a line as each Congress finishes, and its random draws are reproducible (`seed`).

## Bill options

Every hypergraph is loaded with four options (`load_hypergraphs.py`), and each notebook states the ones it uses:

| Option | `True` | `False` |
|---|---|---|
| `include_singleton_edges` | bills without cosponsors are kept | left out |
| `include_extra_parties` | all parties | only Democrats and Republicans; other legislators are removed with every bill they took part in |
| `include_extra_territories` | delegates of DC and the territories kept | removed with their bills (versions not written by default) |
| `include_reintroductions` | reintroduced bills kept | left out (the first version of a bill is always kept) |

## Figure notebooks

Each notebook starts with a description of the data it uses and the decisions it makes, and has a markdown explanation before every figure.

| Notebook | Contents | Bills | Needs |
|---|---|---|---|
| `MAIN_dataset_overview.ipynb` | Fig. 1: network representations, data schema, hyperedges per Congress, degree and size distributions | all | step 4, `../figs/input_pdfs/representations.pdf`, `../figs/input_pdfs/bill_legislator_info.pdf` |
| `MAIN_homophily.ipynb` | Fig. 2: representativity deviation Δ vs. size by sponsor party and gender, against random recruitment. Extras: pooled count distributions, party × gender subclasses, Δ per Congress, tables of Δ with a LaTeX export | no solo bills; Democrats and Republicans only | step 4 |
| `MAIN_simpliciality_multiplicity.ipynb` | Fig. 3: layer schematics, career trajectories, repeated hyperedges, lower-order simpliciality, and when sub-coalitions appear before a bill | all | steps 4–6, `../figs/input_pdfs/building_blocks_g283.svg` |
| `MAIN_temporality_and_speed.ipynb` | Fig. 4: when bills of each size (on the day of introduction) are introduced, against a null model that shuffles batches of bills (same sponsor, same day) within each Congress; and how fast coalitions grow (co-sponsor joining speed against a lifetime-constrained null). SI: both at several window lengths, three null models side by side, and the α matrix | all, Congresses 97–118 | step 4 |
| `MAIN_recruitment_model_only.ipynb` | Fig. 5: schematics, coefficients and likelihood-ratio statistics of the recruitment model. SI: likelihood-ratio statistics of the sequential models | as in step 7 | step 7 |
| `EXTRA_size_and_success_by_demographic.ipynb` | mean sponsored bill size per Congress by gender and party; probability of passing by size, gender and party | all | step 4 |
| `EXTRA_bill_type_analyis.ipynb` | hyperedge sizes by bill type | all | step 4 |
| `EXTRA_policy_area_analysis.ipynb` | hyperedge sizes by policy area (Congresses 96–118) | all | step 4 |

## Shared modules

- `create_hypergraphs.py`: also importable, to build a hypergraph in memory instead of loading it.
- `load_hypergraphs.py`: loads the HIF files of steps 4 and 5 from `../hypergraphs/`.
- `plot_configs.py`: figure style (`set_style`), panel labels, party, gender and chamber colours, and the solo / small / medium / large bill classes of the EXTRA notebooks (`CHAMBER_SIZE_CLASS_STARTS`, computed from the data when first needed, with the rule chosen in `hyperedge_size_bands.ipynb`).
- `speed_data.py`: the lifetime-constrained null-model shuffle and rolling-window helpers used by `MAIN_temporality_and_speed.ipynb`, and a bill table (introduction day, initial and final size, lifetime, speed) read from the hypergraphs.

## Conventions

- **Sizes** count the sponsor: a solo bill has size 1. Intervals are written `[first–last]`, both sizes included, or `[n]` for a single size.
- **Congresses:** 93–118 for the hypergraphs; 97–118 for everything that needs join dates (temporality, speed, recruitment model).
- **Days of a Congress** are counted from 3 January of its first year (0–729); 29 February is merged with 28 February.

## Data

- Initial dataset: https://doi.org/10.5281/zenodo.18337053
- Join-events dataset: [DOI]
- DW-NOMINATE scores: Lewis, Poole, Rosenthal, Boche, Rudkin and Sonnet, *Voteview: Congressional Roll-Call Votes Database*, https://voteview.com/

## Other files

- `README_preprocessing.md`: the raw inputs and the decisions of steps 1–3.
- `hyperedge_size_bands.ipynb`: compares ways to split bills into size classes; the chosen rule is the one in `plot_configs.py`.
- `dataset_checks.ipynb`: reference counts of each chamber's members on the first day of every Congress, by party (Brookings, *Vital Statistics on Congress*) and gender (CRS R43244), for checking the data. The party counts are also the figure backgrounds in `MAIN_homophily.ipynb` and `EXTRA_size_and_success_by_demographic.ipynb`.

### No longer used

Built from the earlier data, or replaced by the notebooks above:

- `preprocessing.ipynb` and `recruitment_preprocessing.ipynb`: replaced by steps 1–3, as the hypergraphs now carry the join dates and DW-NOMINATE scores.
- `MAIN_temporality.ipynb`, `MAIN_temporality_null_models.ipynb`, `MAIN_recruitment.ipynb`, `EXTRAS_recruitment_speed.ipynb`, `EXTRA_recruitment_LR_sequential.ipynb`: replaced by `MAIN_temporality_and_speed.ipynb` and `MAIN_recruitment_model_only.ipynb`.
- `EXTRA_homophily.ipynb`, `EXTRA_homophily_distribution_views.ipynb`, `EXTRA_homophily_u_histograms.ipynb`: not updated to the final dataset.
# congress-coalition-size
