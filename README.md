# Do political trade ruptures leave scars? Replication package

Code for: Benghalem, A., *Do political trade ruptures leave scars? Product-level recovery after Algeria's freeze on Spain and seven other disputes* (submitted to *Revista de Métodos Cuantitativos para la Economía y la Empresa*, 2026).

All data are public. The repository holds code only; the download scripts fetch the data.

## Software

Python 3.13 with pandas 3.0, numpy 2.5, pyfixest 0.70, statsmodels 0.15, scikit-learn 1.9, econml 0.17, matplotlib 3.11 and pyarrow 26. Install with `pip install -r requirements.txt`. Run every script from the repository root.

## 1. Data

| Step | Script | Source | Output |
|---|---|---|---|
| 1a | `code/download/get_comext.py` | Eurostat Comext DS-045409, monthly totals (no key) | `data/algeria/comext_monthly.csv` |
| 1b | `code/download/get_comext_detail.py` | Eurostat Comext DS-045409, HS6 monthly, 8 exporters x 13 destinations (no key) | `data/algeria/detail/*.csv.gz` |
| 1c | `code/download/build_panel.py` | step 1b | `data/algeria/hs6.parquet` |
| 1d | `code/download/get_baci_episodes.py` | CEPII BACI HS02 V202601 (about 2 GB zip) | `data/episodes/ep_*.csv.gz` |
| 1e | `code/download/get_2025_topup.py` | UN Comtrade API, annual HS6 2024-2025 (needs a free Comtrade key) | `data/episodes/annual_2024_2025.csv` |

Step 1e reads the key from `comtrade_key.txt` in the repository root. That file is listed in `.gitignore`; never commit it.

## 2. Algeria-Spain (Sections 2.1, 3.1-3.2, 4 and 6)

| Script | Produces |
|---|---|
| `code/algeria/panel_qc.py` | Section 2.1 panel statistics; `data/algeria/main_sample_hs6.csv` (955 products) |
| `code/algeria/s10_aggregate.py` | Eq. (1), Figure 1 data, Section 4.1 permutation p-values (103 placebo pairs) |
| `code/algeria/fig1_event_study.py` | Figure 1 |
| `code/algeria/s11_cells.py` | exporter-destination-product cells, window means |
| `code/algeria/s11_spain.py` | Table 2, Eqs. (2)-(3), 89 placebo pairs; best linear projections and causal forest (Section 4.3) |
| `code/algeria/s11_competitors.py` | Section 4.2: competitors' growth, Spain's market share, unit values |
| `code/algeria/s11_validate.py` | Section 4.3: zero-shipment rates, out-of-sample R2 |
| `code/algeria/s12_robust.py` | Table 6 |

## 3. Seven further episodes (Sections 2.2, 3.3-3.4, 5 and 6)

| Script | Produces |
|---|---|
| `code/episodes/p2_table3.py <episode> [base|p30|shift]` | Table 3 (Eq. 4), 30-placebo variant, reference period shifted one year |
| `code/episodes/p2_return.py` | supplier-product units; return regressions (Eq. 5) |
| `code/episodes/p2_return_tables.py` | Table 4, Figure 2, episode-level sign-flip and permutation tests, robustness |
| `code/episodes/p2_mechanisms.py` | Section 5.4 moderator regression |
| `code/episodes/p2_targeted.py` | Section 5.3: targeted products against placebo HS4 headings |
| `code/episodes/p2_fig_targeted.py` | Figure 3 |

Episodes: Kuwait and Saudi Arabia-Denmark (2006), Saudi Arabia-Türkiye (2020-2022), Saudi Arabia and UAE-Qatar (2017-2020), Russia-Türkiye (2016-2017), China-Norway (2010-2016), China-Australia (2020-2023), Japan-Korea (2019-2022).

## Note on the pre-specified test

The hypothesis that state measures reverse while consumer or informal boycotts persist was written down on 18 November 2026, and the episode labels on 27-28 November 2026, before the return analysis was run. `p2_return_tables.py` reports the test on those labels (`PRE`) and, as exploratory, on the alternative labels discussed in Section 5.2.

## Licence

Code: MIT. Data: see the licences of Eurostat, CEPII and UN Comtrade.

## Results files

`results/` holds the outputs behind the reported numbers (logs, JSON and CSV), so each number in the paper can be checked without re-running the code.

## Version

The manuscript submitted on 17 December 2026 corresponds to commit 8de880a of this repository.
