"""Paths and input checks shared by the offline experiments."""

from pathlib import Path
import csv
import json
import os
import sys

DATA = Path(__file__).resolve().parents[1]
ROOT = DATA.parent
SOURCE = DATA / "01_source"
DETECTION = DATA / "02_detection"
DEPTH = DATA / "03_depth"
ARCHIVE = DATA / "04_intermediate"
FRESH = os.environ.get("DIP_REINFER") == "1"
OUT = DATA / ("rerun_models" if FRESH else "rerun")
OUT.mkdir(exist_ok=True)
INPUT = OUT / "observations" if FRESH else ARCHIVE
sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f, delimiter="\t"))


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(rows)


INDEX = {int(r[0]): r for r in tsv(DEPTH / "frame_index.tsv")[1:]}
if (
    len(INDEX) != 37
    or sum(r[1] == "校准" for r in INDEX.values()) != 16
    or sum(r[1] == "留出验收" for r in INDEX.values()) != 21
):
    raise ValueError("Expected 16 calibration and 21 validation images.")
