# -*- coding: utf-8 -*-
"""Portable default paths for the experiment scripts.

The original scripts were written on a Windows machine with absolute paths.
These defaults keep the data inside the repository's ignored ``datasets/``
directory. Every path can still be overridden with an environment variable.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("THESIS_DATA_ROOT", REPO_ROOT / "datasets")).expanduser()

CICIDS2017_RAW = Path(
    os.environ.get(
        "CICIDS2017_RAW",
        DATA_ROOT / "raw" / "CICIDS2017" / "extracted" / "TrafficLabelling",
    )
).expanduser()
CICIDS2017_CLEAN = Path(
    os.environ.get("CICIDS2017_CLEAN", DATA_ROOT / "CICIDS2017_clean")
).expanduser()
EXPERIMENTS = Path(
    os.environ.get("THESIS_EXPERIMENTS", DATA_ROOT / "experiments")
).expanduser()

UNSW_PARQUET = Path(
    os.environ.get(
        "UNSW_PARQUET",
        DATA_ROOT / "raw" / "UNSW-NB15" / "UNSW_Flow.parquet",
    )
).expanduser()
CICIDS2018_CSV = Path(
    os.environ.get(
        "CICIDS2018_CSV",
        DATA_ROOT
        / "raw"
        / "CICIDS2018"
        / "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
    )
).expanduser()
NSL_KDD = Path(
    os.environ.get("NSL_KDD", DATA_ROOT / "raw" / "NSL-KDD")
).expanduser()
