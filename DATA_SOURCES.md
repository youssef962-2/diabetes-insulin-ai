# Data sets used — sources and links

The raw data file is **1.4 GB**, too large to attach, and its terms of use say that anyone who receives the data must accept those terms.
So the project gives the **links** below. Anyone can download the same file for free and reproduce every result.

## The file used

| File | Size | Where to get it | Put it in |
|---|---|---|---|
| `metabonet_public.parquet` (MetaboNet **v1.2**, "Download Full Dataset") | 1.4 GB | https://metabo-net.org/data — free account, accept the terms, click *Download Full Dataset* | `data/raw/` |

Then run **step 00** in `notebooks/all_steps.ipynb`. It builds the two small tables used by every other step in `data/processed/`.

## Studies inside the file, and which task uses them

| Study | Used for | Reference / original link |
|---|---|---|
| **ReplaceBG** (208 adults, insulin pumps with manual boluses) | Task 1 — regression | Aleppo G. et al. *Diabetes Care* 2017;40(4):538–545. Original data: Jaeb Center, https://public.jaeb.org/datasets/diabetes |
| **T1D-UOM** (14 adults, mostly pens) | Task 1 — regression | Included in MetaboNet (Wolff et al., 2026) |
| **HUPA-UCM** (25 people, FreeStyle Libre 2) | Task 2 — SVM | Hidalgo J.I. et al. *Data in Brief* 2024;55:110559. Original data: https://data.mendeley.com/datasets/3hbcscwz44 (doi:10.17632/3hbcscwz44.1, CC BY 4.0) |
| **OhioT1DM** (12 people, insulin pumps) | Task 2 — SVM | Marling C., Bunescu R. CEUR Workshop Proceedings 2020;2675:71–74 |

**The collection:** Wolff M.K., Calhoun P., Aiello E.M., Qin Y., Royston S.F. *MetaboNet: The Largest Publicly Available Consolidated Data Set for
Type 1 Diabetes Management.* Journal of Diabetes Science and Technology, 2026. doi:10.1177/19322968261441637.

The two tasks use **different studies**, as the assignment requires:
- **Regression** needs doses with a clean 4-hour outcome, from people who dose by hand.
- **SVM** needs meals labelled low / in range / high, from other people.
