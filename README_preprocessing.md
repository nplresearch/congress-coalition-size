# Preprocessing: from the two raw datasets to the final dataset

The hypergraphs are built from one **final dataset**, made from two raw datasets in three notebooks. Each notebook starts with its inputs, outputs and a table of every decision it makes, and records what each step changed in a `change_log.csv`.

## Raw inputs (`../data/`)

| Folder | Contents | Congresses |
|---|---|---|
| `initial_dataset/` | The first collection (Zenodo record https://doi.org/10.5281/zenodo.18337053): bills, sponsors and cosponsors (without join dates), passage and enactment, legislator attributes (party and district histories, gender, birth year). | 93–118 |
| `join_events_dataset/` | A second collection from the Congress.gov API, built with the code and README in `join_events_dataset/` (`collect.py`, `build_cosponsorship_data.py`, `retry_failed_bills.py`): every cosponsorship with its join date, original-cosponsor flag and withdrawal date; bills; members per Congress. Nothing is excluded there: possible problems are listed in a `data_issues` column. Its `release/` folder also holds `dw_nominate_raw.csv`, downloaded by hand from Voteview (https://voteview.com/). | 97–118 |

Congresses 93–96 have no join dates, because Congress.gov does not record cosponsorship dates for them.

## The three notebooks

Run them in this order, from the code folder.

| Notebook | Reads | Writes | What it does |
|---|---|---|---|
| `01_raw_datasets_comparison.ipynb` | both raw datasets | nothing (checks only) | Compares the two datasets on the bills they share: bill lists, sponsors, titles, introduction dates, cosponsor sets, legislator attributes and DW-NOMINATE coverage. |
| `02_merge_datasets.ipynb` | both raw datasets, `dw_nominate_raw.csv` | `../data/merged_dataset/`: `bills.csv`, `bill_members.csv`, `legislators.csv`, `dropped_bills.csv`, `change_log.csv` | Merges the two datasets (rules below). |
| `03_impute_and_flag.ipynb` | `../data/merged_dataset/`, Congress.gov (bill actions; needs an API key, or `DOWNLOAD = False` to reuse the saved file) | `../data/final_dataset/`: the three tables, plus `congress_gov_actions.jsonl`, `passage_from_congress_gov.csv`, `identical_bills_same_congress.csv`, `change_log.csv` | Fills missing passage values and flags reintroductions. |

`create_hypergraphs.py` then reads `../data/final_dataset/`.

## Main decisions

**Merging (`02_merge_datasets.ipynb`)**

- **Bills left out** (listed in `dropped_bills.csv`): bills with more than one sponsor in the initial dataset, bills with a reserved placeholder number ("Reserved for the Speaker" and similar), bills without a sponsor (automatic or procedural measures, e.g. debt-limit resolutions), private bills, and bills outside Congresses 93–118.
- **Bill attributes:** sponsor, title (lower case), introduction date and policy area from the join-events dataset when it has a value, otherwise from the initial dataset. Passage in each chamber from the initial dataset; enactment from the initial dataset, or the join-events dataset for bills absent from the initial one. Every value records its source (`…_source` columns).
- **Cosponsors, Congresses 97–118:** from the join-events dataset. A legislator is kept if they joined more times than they withdrew, with their last join as join date. Join dates before the introduction are set to the introduction date.
- **Cosponsors, Congresses 93–96:** from the initial dataset, without join dates. Withdrawn cosponsors are not marked there, so they cannot be removed. Sponsors listed among their own cosponsors (they appear on Congress.gov too, e.g. 93-hr-8417, 94-hr-4009, 95-hr-11932) are removed from the cosponsors.
- **Sponsor rows:** every bill has one member row for its sponsor, with the introduction date as join date. `original` is true for members who joined on the day of introduction.
- **Legislators:** one row per legislator, Congress and chamber. Party: the party held at the start of the stay in that chamber and Congress. State, district, names, gender (`M` / `F`) and birth year from the initial dataset, completed from the join-events dataset.
- **DW-NOMINATE** (first dimension): matched on Congress, chamber and Bioguide ID; after a party switch, Voteview has several rows, and the one matching the party at the start of the stay is used.

**Imputing and flagging (`03_impute_and_flag.ipynb`)**

- **Passage:** only missing values are filled, for Congresses 97–118, from Congress.gov's bill actions (passage codes 8000 House, 17000 Senate; law codes 36000 and E40000; or the action text). Existing values are never changed.
- **Policy areas:** not imputed. Congress.gov assigns them only from the 96th Congress on.
- **Reintroductions:** a bill is flagged if an earlier Congress has a bill with exactly the same members (sponsor and cosponsors, any role), the same bill type and the same title, ignoring years, punctuation and spacing. `previous_version` is the most recent such bill. The rule is strict, so the counts are lower bounds.
- **Identical bills in the same Congress:** bills of one Congress, chamber and type with the same title and different sponsors are listed in `identical_bills_same_congress.csv`, for inspection only.

## Changes from the earlier preprocessing (`preprocessing.ipynb`)

The earlier hypergraphs were built from the initial dataset alone by `preprocessing.ipynb`, which is no longer used. Its manual fixes are now handled by the rules above:

- **95-s-2605** listed an extra sponsor (S000847, Rep. William Steiger) who did not sponsor the bill. It was fixed by hand before; now, as a bill with more than one sponsor, it is left out with the others.
- **Missing passage values** of a few bills (e.g. 97-hconres-42, 100-sjres-51, 104-sres-36) were filled by hand from Congress.gov; they are now filled from the bill actions in `03_impute_and_flag.ipynb`.
- **Sponsors among their own cosponsors** (Congresses 93–96): removed in `02_merge_datasets.ipynb`, as before.
- **Reserved bills** (no sponsor, passage or policy area; House, Congresses 107 and 112–116): left out, as before.

## Notes

- Before the 96th Congress the House limited the number of cosponsors per bill. The literature gives the limit as 25 cosponsors, but the size distribution of those Congresses peaks at size 25, i.e. 24 cosponsors and the sponsor. Groups of identical bills introduced by different sponsors, e.g. to get around the limit, can be inspected in `identical_bills_same_congress.csv`.

## Useful links

- Sponsorship and Cosponsorship of House Bills: https://www.congress.gov/crs-product/RS22477
- Sponsorship and Cosponsorship of Senate Bills: https://www.congress.gov/crs-product/98-279
- Private Bills: Procedure in the House: https://www.congress.gov/crs-product/R45287
- The Amending Process in the House of Representatives: https://www.congress.gov/crs-product/98-995
