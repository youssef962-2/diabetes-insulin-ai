"""
Build the event tables used by the notebook and the app.

Raw data: MetaboNet, one row per person per 5 minutes (glucose, carbs, bolus, basal ...).

TASK 1  (dose regression, MetaboNet: ReplaceBG + T1D-UOM)  ->  data/processed/task1_doses.parquet
    One row per INSULIN DOSE that had a clean 4-hour window after it
    (no more food, no more insulin), so the glucose 4 h later shows what that dose did.
      * meal doses        : food logged within 15 min of the dose
      * correction doses  : no food from 2 h before to 4 h after, glucose >= 10 mmol/L
    The notebook turns each row into the "ideal dose" (the dose that would have landed on target).

TASK 2  (SVM, MetaboNet: HUPA-UCM + OhioT1DM)  ->  data/processed/task2_meals.parquet
    One row per isolated MEAL with the class of what happened in the next 2 hours:
      low (any reading < 3.9) / high (any reading > 10.0) / in_range.

Run from the project folder:   .venv/Scripts/python src/meal_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# ---- unit conversions (MetaboNet stores mg/dL, pounds and feet) ----
MGDL_PER_MMOL = 18.0          # 1 mmol/L glucose = 18 mg/dL
KG_PER_LB = 0.45359237
CM_PER_FT = 30.48

# ---- time windows, counted in 5-minute steps ----
STEP_MIN = 5
WIN15 = 3      # 15 minutes: food or insulin this close together count as one event
M30 = 6        # 30 minutes
H1 = 12        # 1 hour
H2 = 24        # 2 hours
H4 = 48        # 4 hours: how long rapid insulin (NovoRapid, Humalog ...) keeps working

# ---- glucose thresholds (mmol/L) ----
LOW = 3.9
HIGH = 10.0
CORRECTION_MIN_GLUCOSE = 10.0

COLUMNS = ["source_file", "id", "date", "CGM", "carbs", "bolus", "basal", "age", "weight",
           "height", "gender", "age_of_diagnosis", "insulin_delivery_modality", "steps", "heartrate"]


def load_sources(path, sources):
    """Read only the rows of the chosen studies and only the columns we need."""
    table = pq.read_table(path, columns=COLUMNS, filters=[("source_file", "in", sources)])
    return table.to_pandas()


def active_insulin(bolus, t):
    """Insulin on board at step t: a dose k steps ago still has (1 - k/48) of its effect (linear decay over 4 h)."""
    past = bolus[max(t - H4, 0):t][::-1]                 # most recent first
    weights = 1 - np.arange(1, len(past) + 1) / H4
    return float(np.dot(past, weights))


def person_info(src, sid, first):
    """Profile values that the app also asks the user for."""
    return {
        "study": src,
        "subject": f"{src}_{sid}",                                      # ids repeat across studies
        "age": first["age"],
        "weight_kg": first["weight"] * KG_PER_LB,
        "height_cm": first["height"] * CM_PER_FT,
        "sex_male": float(first["gender"] == "Male"),
        "years_diabetes": first["age"] - first["age_of_diagnosis"],
        "is_mdi": float(first["insulin_delivery_modality"] == "MDI"),   # pens (MDI) vs pump
    }


def on_grid(d):
    """Put one person's series on a complete 5-minute grid so 'k steps later' always means k*5 minutes."""
    d = d.sort_values("date").drop_duplicates("date")
    n_days = len(d) / (24 * 60 / STEP_MIN)
    tdd = (d["bolus"].fillna(0).sum() + d["basal"].fillna(0).sum()) / n_days       # total daily dose
    basal_daily = d["basal"].fillna(0).sum() / n_days
    grid = pd.date_range(d["date"].iloc[0], d["date"].iloc[-1], freq=f"{STEP_MIN}min")
    s = d.set_index("date").reindex(grid)
    series = {
        "g": s["CGM"].interpolate(limit=2, limit_area="inside").to_numpy() / MGDL_PER_MMOL,  # fill gaps <= 10 min
        "carbs": s["carbs"].fillna(0).to_numpy(),
        "bolus": s["bolus"].fillna(0).to_numpy(),
        "steps": s["steps"].to_numpy(),
        "hr": s["heartrate"].to_numpy(),
        "time": s.index,
    }
    return series, tdd, basal_daily


def hour_features(ts):
    hour = ts.hour + ts.minute / 60
    return {"hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24)}


def dose_events(series):
    """TASK 1: one row per dose with a clean 4-hour window after it."""
    g, carbs, bolus = series["g"], series["carbs"], series["bolus"]
    n = len(g)
    rows = []
    for t in np.flatnonzero(bolus > 0):
        if t < H4 or t + H4 >= n:
            continue
        if bolus[t - WIN15:t].sum() > 0:                      # only the first dose of a cluster
            continue
        dose = bolus[t:t + WIN15].sum()
        if dose < 0.5:
            continue
        if bolus[t + WIN15:t + H4 + 1].sum() > 0.1:           # no extra insulin in the next 4 h
            continue
        meal = carbs[t - WIN15:t + WIN15 + 1].sum()
        if carbs[t + WIN15 + 1:t + H4 + 1].sum() > 0:         # no more food in the next 4 h
            continue
        if carbs[t - H2:t - WIN15].sum() > 0:                 # no food in the 2 h before (clean start)
            continue
        g0, g30, g4 = g[t], g[t - M30], g[t + H4]
        window = g[t:t + H4 + 1]
        if np.isnan([g0, g30, g4]).any() or np.isnan(window).mean() > 0.25:
            continue
        if meal == 0 and g0 < CORRECTION_MIN_GLUCOSE:          # a dose without food at normal glucose
            continue                                          # is probably an unlogged meal -> skip
        rows.append({
            "event": "meal" if meal > 0 else "correction",
            "carbs_g": meal,
            "bolus_u": dose,
            "glucose_now": g0,
            "trend_30min": g0 - g30,
            "iob_u": active_insulin(bolus, t - WIN15),
            "glucose_4h": g4,
            "glucose_min_4h": np.nanmin(window),
            "time": series["time"][t],
            **hour_features(series["time"][t]),
        })
    return rows


def meal_events_2h(series):
    """TASK 2: one row per isolated meal with what happened in the next 2 hours."""
    g, carbs, bolus = series["g"], series["carbs"], series["bolus"]
    steps, hr = series["steps"], series["hr"]
    n = len(g)
    rows = []
    for t in np.flatnonzero(carbs > 0):
        if t < H4 or t + H2 >= n:
            continue
        if carbs[t - WIN15:t].sum() > 0:                      # first carb entry of a cluster
            continue
        if carbs[t + WIN15:t + H2 + 1].sum() > 0:             # no more food in the next 2 h
            continue
        if bolus[t + WIN15 + 1:t + H2 + 1].sum() > 0.1:       # no extra insulin in the next 2 h
            continue
        g0, g30 = g[t], g[t - M30]
        future = g[t + 1:t + H2 + 1]
        if np.isnan([g0, g30]).any() or np.isnan(future).mean() > 0.25:
            continue
        g_min, g_max = np.nanmin(future), np.nanmax(future)
        label = "low" if g_min < LOW else ("high" if g_max > HIGH else "in_range")
        last_hour = slice(t - H1, t)
        rows.append({
            "carbs_g": carbs[t:t + WIN15].sum(),
            "bolus_u": bolus[t - WIN15:t + WIN15 + 1].sum(),
            "glucose_now": g0,
            "trend_30min": g0 - g30,
            "iob_u": active_insulin(bolus, t - WIN15),
            "carbs_prev_3h": carbs[t - 36:t - WIN15].sum(),
            "steps_prev_1h": np.nansum(steps[last_hour]),
            "hr_prev_1h": np.nanmean(hr[last_hour]) if not np.isnan(hr[last_hour]).all() else np.nan,
            "glucose_min_2h": g_min,
            "glucose_max_2h": g_max,
            "label_2h": label,
            "time": series["time"][t],
            **hour_features(series["time"][t]),
        })
    return rows


def build(path, sources, event_fn):
    df = load_sources(path, sources)
    out = []
    for (src, sid), d in df.groupby(["source_file", "id"], sort=False):
        series, tdd, basal_daily = on_grid(d)
        person = person_info(src, sid, d.iloc[0])
        person.update({"tdd_u": tdd, "basal_daily_u": basal_daily})
        out += [{**person, **r} for r in event_fn(series)]
    t = pd.DataFrame(out)
    return t[(t.carbs_g <= 250) & (t.bolus_u <= 30)].reset_index(drop=True)   # plausible values only


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    t1 = build(RAW / "metabonet_public.parquet", ["ReplaceBG", "T1D-UOM"], dose_events)
    t1.to_parquet(PROCESSED / "task1_doses.parquet", index=False)
    print("Task 1:", len(t1), "doses from", t1.subject.nunique(), "people")
    print(t1.event.value_counts().to_string())
    t2 = build(RAW / "metabonet_public.parquet", ["HUPA-UCM", "OhioT1DM"], meal_events_2h)
    t2 = t2[t2.carbs_g >= 5].reset_index(drop=True)
    t2.to_parquet(PROCESSED / "task2_meals.parquet", index=False)
    print("Task 2:", len(t2), "meals from", t2.subject.nunique(), "people")
    print(t2.label_2h.value_counts().to_string())
