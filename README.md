# Diabetes Insulin AI

Classical machine learning on real type 1 diabetes data, answering two questions:

1. **How much insulin would have been right for this meal?** (regression)
2. **After this meal and dose, will glucose go low, stay in range, or go high within 2 hours?** (SVM classification)

> [!WARNING]
> **This is a university study project, not a medical device.** Do not use it to choose an insulin dose. Its errors are large enough to be dangerous. Dosing decisions belong with a diabetes care team.

Built by **Youssef Nour Elseidy**.

## The idea

The obvious approach is to train a model on the doses people took. It fails, and seeing why is the core of this project.

People inject more *because* they are eating more or are already high. Big doses and big meals arrive together, so the model cannot separate their effects. In the first attempt, one extra unit of insulin appeared to lower glucose by only 0.04 mmol/L, when the real effect is roughly 1.5 to 2.5. Predicting the dose people took would also just copy their mistakes.

So the target was changed to the **ideal dose**: the dose that would have landed on 6.0 mmol/L four hours later.

$$\text{ideal dose} = \text{dose taken} + \frac{G_{4h} - 6.0}{K / \text{TDD}}$$

`TDD` is the person's total daily insulin. `K` describes how strongly insulin lowers glucose. It is measured from 6,912 correction doses taken without food, a cleaner setting because no meal is involved. The data gives **K ≈ 69**, against 100 in the usual clinical rule.

## Results

All test scores are on **people the models never saw** in training.

### Task 1: ideal dose (regression)

61,454 doses from 222 people, 45 of them held out for testing.

| Model | Test RMSE (U) | Test MAE (U) | Test R² | CV RMSE (U) |
|---|---|---|---|---|
| Linear, 12 basic features | 3.175 | 2.186 | 0.561 | 3.205 |
| Polynomial, degree 2 | 3.502 | 2.333 | 0.466 | 3.219 |
| Linear + 2 interactions | 3.104 | 2.138 | 0.581 | 3.171 |
| **PCR, 13 components (chosen by CV)** | **3.103** | **2.138** | **0.581** | **3.160** |
| Ridge | 3.110 | 2.139 | 0.579 | 3.166 |
| Lasso | 3.113 | 2.141 | 0.578 | 3.166 |

The linear variants are practically tied. The larger gains came from the new target and two medically motivated interactions (carbs × TDD, glucose above target × TDD). Only **63% of test doses are within ±2 units**, which is why this is not a dosing tool.

![Residuals of the chosen regression model](figures/fig6_residuals.png)

### Task 2: low, in range or high after a meal (SVM)

419 test meals from 8 held-out people.

| Model | Accuracy | Macro F1 | Recall on lows | ROC-AUC |
|---|---|---|---|---|
| Linear SVM | 0.578 | 0.554 | 0.692 | 0.750 |
| **RBF SVM** (C = 1000, γ = 0.003) | **0.652** | **0.633** | **0.692** | **0.817** |

![Confusion matrices of both SVMs](figures/fig8_confusion.png)

**Is it better than a trivial rule?** The rule "you will stay where you are now" was used as a check:

| Test meals | Trivial rule, macro F1 | RBF SVM, macro F1 |
|---|---|---|
| All meals | 0.624 | 0.633 |
| Meals starting in range | 0.246 | 0.495 |

Overall the SVM barely wins, because many people were already low or high when they ate. Its value shows on meals that start in range, where it catches half of the lows that develop. Most of its low alarms there are false (precision 0.28).

## What the project shows

- **Choosing the target mattered more than choosing the model.**
- **Split by person, not by row.** Random folds put the same people on both sides and made the overfitting polynomial look best. Splitting by person exposed it.
- **Regularisation has little to fix when the baseline does not overfit.** PCA, Ridge and Lasso barely moved the score.
- **Compare with a trivial baseline.** Without one, the SVM would look better than it is.

## Limitations

- The ideal dose is an estimate, not an observed truth. It assumes the glucose drop per unit follows `K / TDD`.
- Carbs are self-reported, and exercise, illness and stress are not modelled.
- Task 2 is tested on only 8 people, so its scores are uncertain.
- Only isolated doses and meals are used, so stacked doses and snacking are not covered.

## Repository

| Path | Contents |
|---|---|
| `notebooks/all_steps.ipynb` | The full analysis in 15 steps, each runnable on its own |
| `src/meal_tables.py` | Turns 5-minute sensor data into one row per dose or meal |
| `figures/` | Result figures |
| `DATA_SOURCES.md` | The studies used, with references and links |

The data, processed tables and trained models are **not included**, because the dataset has its own terms of use. Notebook outputs that listed individual participants' records were removed.

## Run it

Written with Python 3.12.

1. Clone the repository and install the requirements:

   ```bash
   git clone https://github.com/youssef962-2/diabetes-insulin-ai.git
   cd diabetes-insulin-ai
   python -m venv .venv
   .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download `metabonet_public.parquet` (v1.2, about 1.4 GB) from [metabo-net.org](https://metabo-net.org/data) after accepting its terms, and put it in `data/raw/`.
3. Open `notebooks/all_steps.ipynb` with `jupyter notebook` and run step 00 first. It builds the two tables the other steps use. The whole notebook takes about 5 minutes.

## Data

The project uses four studies (ReplaceBG, T1D-UOM, HUPA-UCM and OhioT1DM) from **MetaboNet**:

> Wolff M.K., Calhoun P., Aiello E.M., Qin Y., Royston S.F. *MetaboNet: The Largest Publicly Available Consolidated Data Set for Type 1 Diabetes Management.* Journal of Diabetes Science and Technology, 2026. doi:10.1177/19322968261441637

See [DATA_SOURCES.md](DATA_SOURCES.md) for each study's reference.
