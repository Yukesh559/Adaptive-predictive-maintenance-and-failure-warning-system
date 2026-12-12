"""
data_loader.py
--------------
Loads any C-MAPSS subset (FD001-FD004) and computes RUL labels.
"""

from pathlib import Path
import pandas as pd

COL_NAMES = (
    ["unit_number", "time_cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
SENSOR_COLS = [c for c in COL_NAMES if c.startswith("sensor_")]
OP_SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]

# FD001 / FD003: one operating condition.  FD002 / FD004: six operating conditions.
N_REGIMES = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

RUL_CAP = 125  # early-life RUL is not predictable, so labels are capped here

# Physical meaning of each sensor column (standard C-MAPSS documentation, Saxena et al. 2008).
# Verify against the readme that comes with the dataset before quoting these in a report.
SENSOR_NAMES = {
    "sensor_1": "T2 - fan inlet temperature",
    "sensor_2": "T24 - LPC outlet temperature",
    "sensor_3": "T30 - HPC outlet temperature",
    "sensor_4": "T50 - LPT outlet temperature",
    "sensor_5": "P2 - fan inlet pressure",
    "sensor_6": "P15 - bypass-duct pressure",
    "sensor_7": "P30 - HPC outlet pressure",
    "sensor_8": "Nf - physical fan speed",
    "sensor_9": "Nc - physical core speed",
    "sensor_10": "epr - engine pressure ratio",
    "sensor_11": "Ps30 - HPC outlet static pressure",
    "sensor_12": "phi - fuel flow / Ps30",
    "sensor_13": "NRf - corrected fan speed",
    "sensor_14": "NRc - corrected core speed",
    "sensor_15": "BPR - bypass ratio",
    "sensor_16": "farB - burner fuel-air ratio",
    "sensor_17": "htBleed - bleed enthalpy",
    "sensor_18": "Nf_dmd - demanded fan speed",
    "sensor_19": "PCNfR_dmd - demanded corrected fan speed",
    "sensor_20": "W31 - HPT coolant bleed",
    "sensor_21": "W32 - LPT coolant bleed",
}


def sensor_label(sensor):
    return f"{sensor} ({SENSOR_NAMES.get(sensor, '')})" if sensor in SENSOR_NAMES else sensor


def _read_raw(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(COL_NAMES)]  # some exports have trailing empty columns
    df.columns = COL_NAMES
    return df


def compute_rul(train_df, cap=RUL_CAP):
    """RUL = (last cycle of that engine) - (current cycle), capped."""
    max_cycle = train_df.groupby("unit_number")["time_cycle"].max()
    out = train_df.copy()
    out["RUL"] = out["unit_number"].map(max_cycle) - out["time_cycle"]
    out["RUL"] = out["RUL"].clip(upper=cap)
    return out


def load_dataset(subset, data_dir="data", rul_cap=RUL_CAP):
    """Returns (train_df with RUL column, test_df, true_rul DataFrame)."""
    data_dir = Path(data_dir)
    train_df = _read_raw(data_dir / f"train_{subset}.txt")
    test_df = _read_raw(data_dir / f"test_{subset}.txt")
    true_rul = pd.read_csv(data_dir / f"RUL_{subset}.txt", header=None, names=["RUL"])
    return compute_rul(train_df, cap=rul_cap), test_df, true_rul


def last_cycle(df):
    """One row per engine: its most recent cycle (indexed by unit_number, sorted)."""
    return (
        df.sort_values(["unit_number", "time_cycle"])
        .groupby("unit_number")
        .tail(1)
        .set_index("unit_number")
    )
