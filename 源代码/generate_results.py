# -*- coding: utf-8 -*-
"""批量生成实验截图与指标，供实验报告和 Demo 视频使用。

用法：
    python generate_results.py                      # 仅传统方法
    python generate_results.py --models             # SAM2 + Depth Anything V2
    python generate_results.py --detector yolo_world --segmenter sam2 --depth metric3d
    python generate_results.py --tag yolo           # 结果写到 train_set/results/<样例>_yolo/
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
RESULTS = ROOT / "train_set" / "results"

CASES = [
    ("red_cup", "red cup", None),
    ("person", "the person", None),
]


def imread_unicode(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    ap = argparse.ArgumentParser(description="批量生成实验截图与指标")
    ap.add_argument("--models", action="store_true",
                    help="等价于 --segmenter sam2 --depth depth_anything_v2")
    ap.add_argument("--detector", default="traditional", help="traditional/yolo_world/grounding_dino")
    ap.add_argument("--segmenter", default=None, help="traditional/sam2/grounded_sam")
    ap.add_argument("--depth", default=None, help="traditional/depth_anything_v2/metric3d/zoedepth")
    ap.add_argument("--tag", default="", help="结果目录后缀，便于保存多组对比")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for stem, prompt, rh in CASES:
        img = imread_unicode(SAMPLES / f"{stem}.jpg")
        out = run_pipeline(
            img, prompt, real_height=rh, use_models=args.models,
            detector=args.detector,
            segmenter=args.segmenter,
            depth_mode=args.depth,
        )
        folder = RESULTS / (f"{stem}_{args.tag}" if args.tag else stem)
        folder.mkdir(exist_ok=True)
        for name, arr in out["images"].items():
            cv2.imencode(".png", arr)[1].tofile(str(folder / f"{name}.png"))
        meta = {k: v for k, v in out.items() if k != "images"}
        (folder / "metrics.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[stem] = meta
        print(stem, {k: meta[k] for k in ("confidence", "distance_m", "bbox")})
    (RESULTS / (f"summary_{args.tag}.json" if args.tag else "summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
