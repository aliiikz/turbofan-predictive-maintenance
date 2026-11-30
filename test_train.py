import numpy as np
import pandas as pd

from train import SENSORS, add_rolling_mean, add_rul, degradation_start, engine_status, useful_sensors


def two_engines():
    # Engine 1 lives 3 cycles, engine 2 lives 5 cycles, all sensors flat
    rows = [(1, c) for c in range(1, 4)] + [(2, c) for c in range(1, 6)]
    df = pd.DataFrame(rows, columns=["unit", "cycle"])
    for s in SENSORS:
        df[s] = 1.0
    return df


def test_rul_counts_down_to_zero():
    df = add_rul(two_engines())
    assert df[df["unit"] == 2]["rul"].tolist() == [4, 3, 2, 1, 0]


def test_flat_sensors_are_dropped():
    df = two_engines()
    df["sensor_2"] = range(len(df))
    assert useful_sensors(df) == ["sensor_2"]


def test_degradation_found_only_after_drift():
    # 100 healthy cycles with small noise, then a sensor rises
    rng = np.random.default_rng(0)
    cycles = np.arange(1, 131)
    values = 10 + rng.normal(0, 0.1, len(cycles)) + np.where(cycles > 100, (cycles - 100) * 0.2, 0)
    engine = add_rolling_mean(pd.DataFrame({"unit": 1, "cycle": cycles, "sensor_2": values}), ["sensor_2"])
    start = degradation_start(engine, ["sensor_2"])
    assert start is not None and start > 100


def test_engine_status():
    assert engine_status(10, degrading=False) == "critical"
    assert engine_status(100, degrading=True) == "warning"
    assert engine_status(100, degrading=False) == "healthy"
