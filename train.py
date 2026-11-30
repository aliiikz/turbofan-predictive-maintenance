"""Predictive maintenance for jet engines (NASA C-MAPSS, subset FD001).

Run:  python train.py

What it does:
  1. Load the NASA files from data/
  2. Add the target: RUL (remaining useful life, in cycles)
  3. Drop sensors that never change and smooth the others (rolling mean)
  4. Train a Random Forest and score it (RMSE)
  5. Detect when each engine starts to degrade
  6. Write results/predictions.json, results/metrics.json and two plots

One row of the data files is one engine cycle (one flight):

  1 1 -0.0007 -0.0004 100.0 518.67 641.82 1589.70 ... 39.06 23.4190
  unit, cycle, 3 operational settings, then 21 sensors
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files, no screen needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "setting_1", "setting_2", "setting_3"] + SENSORS

RUL_CAP = 125         # early in life nothing changes, so cap the target here
WINDOW = 10           # rolling mean over the last 10 cycles
BASELINE_CYCLES = 20  # every engine is healthy during its first 20 cycles
Z_LIMIT = 3.0         # how far from its own baseline counts as degrading
CRITICAL_RUL = 30
WARNING_RUL = 60


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / name, sep=r"\s+", header=None)
    df = df.iloc[:, : len(COLUMNS)]  # the files end with empty columns
    df.columns = COLUMNS
    return df


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """In training data every engine runs until it fails, so
    RUL = last cycle of that engine minus the current cycle."""
    df = df.copy()
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (last_cycle - df["cycle"]).clip(upper=RUL_CAP)
    return df


def useful_sensors(df: pd.DataFrame) -> list[str]:
    """Several sensors stay flat for the whole life of every engine."""
    return [s for s in SENSORS if df[s].std() > 0.01]


def add_rolling_mean(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Single readings are noisy, the mean of the last cycles shows the trend.
    groupby("unit") makes sure one engine never mixes with another."""
    df = df.sort_values(["unit", "cycle"]).copy()
    for s in sensors:
        df[f"{s}_mean"] = df.groupby("unit")[s].transform(lambda x: x.rolling(WINDOW, min_periods=1).mean())
    return df


def degradation_start(engine: pd.DataFrame, sensors: list[str]):
    """First cycle where the engine clearly drifts away from its own healthy start.

    For each sensor: how many standard deviations is the rolling mean away
    from the engine's first 20 cycles (a z-score)? The engine is degrading
    when the average z-score of all sensors goes above Z_LIMIT.
    """
    engine = engine.sort_values("cycle")
    baseline = engine.head(BASELINE_CYCLES)
    means = engine[[f"{s}_mean" for s in sensors]].to_numpy()
    z = np.abs(means - baseline[sensors].mean().to_numpy()) / baseline[sensors].std().to_numpy()
    drifting = z.mean(axis=1) > Z_LIMIT
    if not drifting.any():
        return None
    return int(engine["cycle"].to_numpy()[drifting.argmax()])


def engine_status(rul: float, degrading: bool) -> str:
    if rul < CRITICAL_RUL:
        return "critical"
    if rul < WARNING_RUL or degrading:
        return "warning"
    return "healthy"


def rmse(true, pred) -> float:
    return float(np.sqrt(mean_squared_error(true, pred)))


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    train = add_rul(load("train_FD001.txt"))
    test = load("test_FD001.txt")
    true_rul = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None)[0].to_numpy()

    sensors = useful_sensors(train)
    train = add_rolling_mean(train, sensors)
    test = add_rolling_mean(test, sensors)
    features = sensors + [f"{s}_mean" for s in sensors]
    print(f"Using {len(sensors)} of 21 sensors")

    # Validation: hold out 20% of the engines. Split by engine, not by row,
    # otherwise the model sees parts of the same engine it is tested on.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    fit_idx, val_idx = next(split.split(train, groups=train["unit"]))
    fit, val = train.iloc[fit_idx], train.iloc[val_idx]

    model = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                  random_state=42, n_jobs=-1)
    model.fit(fit[features], fit["rul"])
    baseline_rmse = rmse(val["rul"], np.full(len(val), fit["rul"].mean()))
    val_rmse = rmse(val["rul"], model.predict(val[features]))

    # Final model on all training engines, scored on NASA's test set.
    # Test engines stop before failure: predict at their last cycle.
    model.fit(train[features], train["rul"])
    last = test.sort_values("cycle").groupby("unit").tail(1).sort_values("unit")
    predicted = model.predict(last[features])
    test_rmse = rmse(np.minimum(true_rul, RUL_CAP), predicted)

    engines = []
    for (unit, engine), rul, true in zip(test.groupby("unit"), predicted, true_rul):
        start = degradation_start(engine, sensors)
        engines.append({
            "engine_id": int(unit),
            "last_cycle": int(engine["cycle"].max()),
            "predicted_rul": round(float(rul), 1),
            "true_rul": int(true),
            "degrading": start is not None,
            "degradation_start_cycle": start,
            "status": engine_status(rul, start is not None),
        })

    # How early does the detector warn? Check it on the training engines,
    # where we know when each engine failed.
    warnings = []
    for _, engine in train.groupby("unit"):
        start = degradation_start(engine, sensors)
        if start is not None:
            warnings.append(int(engine["cycle"].max()) - start)

    metrics = {
        "validation_rmse_baseline": round(baseline_rmse, 1),
        "validation_rmse_random_forest": round(val_rmse, 1),
        "test_rmse_random_forest": round(test_rmse, 1),
        "train_engines_with_degradation_detected": len(warnings),
        "median_warning_cycles_before_failure": float(np.median(warnings)),
        "test_engines_by_status": pd.Series([e["status"] for e in engines]).value_counts().to_dict(),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS_DIR / "predictions.json").write_text(json.dumps({"engines": engines}, indent=2))
    print(json.dumps(metrics, indent=2))

    # Plot 1: predicted vs true RUL on the test engines
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(np.minimum(true_rul, RUL_CAP), predicted, s=15)
    ax.plot([0, 130], [0, 130], "--", color="grey", label="perfect prediction")
    ax.set_xlabel("true RUL (capped at 125)")
    ax.set_ylabel("predicted RUL")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "rul_predictions.png", dpi=110)

    # Plot 2: one sensor of 10 engines, aligned on their failure
    fig, ax = plt.subplots(figsize=(9, 4))
    for unit in range(1, 11):
        engine = train[train["unit"] == unit]
        ax.plot(engine["cycle"] - engine["cycle"].max(), engine[f"{sensors[0]}_mean"], linewidth=1)
    ax.set_xlabel("cycles before failure")
    ax.set_ylabel(f"{sensors[0]} (rolling mean)")
    ax.set_title("A sensor drifting as engines get close to failure")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sensor_trend.png", dpi=110)


if __name__ == "__main__":
    main()
