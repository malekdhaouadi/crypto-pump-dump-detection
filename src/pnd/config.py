"""Project-wide paths and constants."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW       = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM   = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

RESULTS        = PROJECT_ROOT / "results"
RESULTS_TABLES = RESULTS / "tables"
RESULTS_FIGS   = RESULTS / "figures"
RESULTS_TMP    = RESULTS / "tmp"

for _p in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED,
           RESULTS_TABLES, RESULTS_FIGS, RESULTS_TMP):
    _p.mkdir(parents=True, exist_ok=True)

SPLIT_VALID_START = "2021-01-19"
SPLIT_TEST_START  = "2021-05-10"

PREDICTION_HORIZON = "1h"
FEATURE_LOOKBACK_DAYS = 3

COORD_BIN = "30min"
EDGE_QUANTILE = 0.995
MIN_CHANNEL_SUPPORT = 3

SEEDS = [0, 1, 2, 3, 4]
TOP_K = [1, 10, 30]