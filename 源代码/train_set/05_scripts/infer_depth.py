"""Recreate raw observations without replacing any archived table or model."""

import os

os.environ["DIP_REINFER"] = "1"
from common import ROOT, OUT, SOURCE, INPUT, INDEX, ARCHIVE, read_json
from radar_matching import match
import argparse, json, math
from unittest.mock import patch
import cv2
import numpy as np
import torch
import model_assist as assist
import model_zoo as zoo
from pipeline import run_pipeline, _scale_to_limit


def save_records(name, records):
    INPUT.mkdir(exist_ok=True)
    (INPUT / name).write_text(json.dumps(records, ensure_ascii=False, allow_nan=False), encoding="utf8")


def image(i):
    path = OUT / "frames" / INDEX[i][2]
    if not path.is_file():
        raise FileNotFoundError("Run run_all.py --reinfer to extract frames first")
    return cv2.imdecode(np.fromfile(str(path), np.uint8), 1)


def center(depth, x, y):
    return float(np.median(depth[y - 4 : y + 5, x - 4 : x + 5]))


def pipeline(img, model):
    result = run_pipeline(
        img,
        "car",
        scene="driving",
        speed_kmh=50,
        detector="grounding_dino",
        segmenter="sam2",
        depth_mode=model,
    )
    status = result["model_status"]
    if status["detector"] != "grounding_dino" or status["depth"] != model:
        raise RuntimeError(result["model_notes"])
    return result


def inverse(ids, points):
    tracks = match()
    sess = assist._session(assist.DEPTH_MODEL, "depth")
    if sess is None:
        raise RuntimeError("Depth Anything V2 unavailable")

    class Capture:
        def get_inputs(self):
            return sess.get_inputs()

        def run(self, *args, **kwargs):
            out = sess.run(*args, **kwargs)
            self.raw = out[0].squeeze()
            return out

    records = []
    manual = {}
    for i in ids:
        img = image(i)
        captured = Capture()
        with patch.object(assist, "_DEPTH_SESSION", captured):
            result = pipeline(img, "depth_anything_v2")
        mask = result["images"]["grabcut"][:, :, 0] > 127
        raw = cv2.resize(captured.raw, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
        v = float(np.median(raw[mask])) if mask.any() else None
        manual[i] = center(raw, *points[str(i)])
        r = INDEX[i]
        records.append(
            [
                i,
                "train" if r[1] == "校准" else "test",
                float(r[3]),
                tracks[i],
                result["bbox_original"],
                result["selected_detection_bbox_original"],
                v,
                result["model_status"],
            ]
        )
        print("Depth Anything V2", i, v, flush=True)
    save_records("depth_recal_raw.json", records)
    save_records("depth_recal_manual.json", manual)


def metric(ids, points, model):
    previous = {a[0]: a for a in read_json(INPUT / "depth_recal_raw.json")}
    fx = json.loads((SOURCE / "camera_intrinsics.txt").read_text(encoding="utf8"))[0][0]
    fn = "_depth_" + model
    original = getattr(zoo, fn)
    records = []
    for i in ids:
        img = image(i)
        small, scale = _scale_to_limit(img)
        r = INDEX[i]
        box, selected, _, status = previous[i][4:]
        x, y = points[str(i)]
        bx, by, bw, bh = box
        matched = bool(
            selected
            and bx <= x <= bx + bw
            and by <= y <= by + bh
            and status["segmenter"] == "sam2"
            and previous[i][6] is not None
        )
        # Reuse the selected DINO rectangle to isolate depth model changes.
        maps = []

        def capture(frame):
            maps.append(original(frame))
            return maps[-1]

        site = canonical = None
        if matched:
            replay = {
                "ok": True,
                "bbox": tuple(math.ceil(z * scale) for z in selected),
                "conf": 0.5,
                "label": "car",
                "candidates": [],
                "note": "replayed DINO box",
            }
            with patch.object(zoo, "detect", return_value=replay), patch.object(zoo, fn, capture):
                result = pipeline(img, model)
            if result["model_status"]["segmenter"] != "sam2" or result["distance_model_m"] is None:
                raise RuntimeError((i, result["model_notes"]))
            if result["bbox_original"] != box:
                print("Mask box changed:", i, flush=True)
            site = result["distance_model_m"]
            canonical = site * 1000 if model == "metric3d" and np.median(maps[-1]) > 50 else site
        else:
            capture(cv2.bilateralFilter(small, 5, 40, 40))
        if maps[-1] is None:
            raise RuntimeError(f"{model} unavailable")
        h, w = small.shape[:2]
        factor = (
            fx * round(w * 616 / min(h, w) / 14) * 14 / img.shape[1] / 1000
            if model == "metric3d"
            else 1.0
        )
        manual = center(maps[-1], round(x * scale), round(y * scale))
        records.append(
            [
                i,
                r[1],
                float(r[8]),
                matched,
                site,
                canonical * factor if canonical is not None else None,
                manual * factor,
                factor,
            ]
        )
        print(model, i, site, flush=True)
    save_records(model + "_records.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["depth_anything", "metric3d", "zoedepth"])
    p.add_argument("--smoke", action="store_true", help="Test the first frame with separate output")
    args = p.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(4 if args.model == "depth_anything" else 5)
    points = read_json(ARCHIVE / "recal_points.json")
    ids = sorted(INDEX)
    if args.smoke:
        INPUT = OUT / "smoke"
        ids = ids[:1]
    if args.model == "depth_anything":
        inverse(ids, points)
    else:
        metric(ids, points, args.model)
