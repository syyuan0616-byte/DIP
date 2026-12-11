"""用人工中心拟合逆深度，另在配对有效的校准帧上融合车框宽度。"""

import json, csv, collections
import numpy as np
from common import OUT, INPUT, ARCHIVE, INDEX

rows = json.loads((INPUT / "depth_recal_raw.json").read_text(encoding="utf8"))
pts = json.loads((ARCHIVE / "recal_points.json").read_text(encoding="utf8"))
audit = []
for i, split, t, radar, box, selected, raw, status in rows:
    if ("校准" if split == "train" else "留出验收") != INDEX[i][1]:
        raise ValueError("Frame split mismatch")
    x, y, w, h = box
    px, py = pts[str(i)]
    candidate = str(530 if i <= 90 else 535)
    if candidate not in radar:
        candidate = {"530": "536", "535": "540"}[candidate]
    rad = radar.get(candidate)
    if not rad or candidate != INDEX[i][5] or abs(rad[0] - float(INDEX[i][8])) > 0.001:
        raise ValueError("Radar mismatch")
    hit = selected and x <= px <= x + w and y <= py <= y + h
    accepted = bool(hit and rad and raw is not None and status["segmenter"] == "sam2")
    range_m = rad[0] if rad else None
    band = (
        "0–30 m"
        if range_m is not None and range_m <= 30
        else "30–60 m" if range_m is not None and range_m <= 60 else ">60 m" if rad else ""
    )
    audit.append(
        dict(
            i=i,
            split=split,
            t=t,
            band=band,
            box=box,
            selected=selected,
            raw=raw,
            addr=candidate if rad else None,
            rad=rad,
            ok=accepted,
            reason=(
                "选中前车，暂定配对" if accepted else "框未覆盖前车中心" if not hit else "缺少有效匹配"
            ),
            width=w,
        )
    )
    if not accepted:
        print("unpaired", i, box, selected, pts[str(i)], band, status)
if len(rows) != 37 or {a[0] for a in rows} != set(INDEX):
    print("Partial", len(rows))
    raise ValueError("Incomplete frame set")
manual = json.loads((INPUT / "depth_recal_manual.json").read_text(encoding="utf8"))
train = [r for r in audit if r["rad"] and r["split"] == "train"]
auto_train = [r for r in train if r["ok"]]
test = [r for r in audit if r["ok"] and r["split"] == "test"]
if len(train) != 16 or len(test) != 21:
    raise ValueError("Need 16 calibration and 21 matched validation frames")
vals = np.array([[manual[str(r["i"])], 0, r["rad"][0]] for r in train])
x, w, y = vals.T
fit = np.linalg.lstsq(np.stack([x, np.ones_like(x)], axis=1), 1 / y, rcond=None)[0]
# Match the prior model's raw inverse-depth feature. Fusion adds apparent width as an additional inverse-distance signal.
x, w, y = np.array([[r["raw"], r["width"] / 100, r["rad"][0]] for r in auto_train]).T
fusion = np.linalg.lstsq(np.stack([x, w], axis=1), 1 / y, rcond=None)[0]
if np.min(fusion) < 0:
    candidates = [
        np.array([max(0, float(x @ (1 / y) / (x @ x))), 0]),
        np.array([0, max(0, float(w @ (1 / y) / (w @ w)))]),
    ]
    fusion = min(candidates, key=lambda c: np.linalg.norm(c[0] * x + c[1] * w - 1 / y))
print("fit", fit, "fusion", fusion)
methods = ("原校准", "扩样逆深度校准", "扩样逆深度与车框宽度融合")


def predict(r):
    x, w = r["raw"], r["width"] / 100
    ds = (
        0.011046621169992884 * x + 0.01968585648265751,
        fit[0] * x + fit[1],
        fusion[0] * x + fusion[1] * w,
    )
    return [float(1 / d) if d > 0 else None for d in ds]


o = OUT / "depth_anything_v2_recalibrated"
o.mkdir(exist_ok=True)
with (o / "frame_results.tsv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(
        [
            "原始帧号",
            "用途",
            "视频时间戳（秒）",
            "分段",
            "配对判定",
            "雷达轨迹地址",
            "雷达时间戳（秒）",
            "时间差（毫秒）",
            "雷达候选前向距离（米）",
            "横向距离（米）",
            "网站最终框",
            "原始逆深度",
            "人工前车中心逆深度",
            "原校准（米）",
            "扩样校准（米）",
            "融合试验（米）",
            "扩样校准绝对误差（米）",
            "扩样校准绝对相对误差",
            "扩样校准单帧达标",
            "人工指定前车校准距离（米）",
        ]
    )
    for r in audit:
        d, l, t = r["rad"] if r["rad"] else (None, None, None)
        p = predict(r) if r["ok"] else [None] * 3
        err = abs(p[1] - d) if p[1] is not None else None
        rel = err / d if err is not None else None
        passed = (
            (err <= 1 if d <= 30 else err <= 2 if d <= 60 else rel <= 0.1) if err is not None else None
        )
        manual_pred = 1 / (fit[0] * manual[str(r["i"])] + fit[1])
        writer.writerow(
            [
                r["i"],
                "校准" if r["split"] == "train" else "留出验收",
                r["t"],
                r["band"],
                r["reason"],
                r["addr"],
                t,
                round(abs(t - r["t"]) * 1000, 3) if t is not None else None,
                d,
                l,
                r["box"],
                r["raw"],
                manual.get(str(r["i"])),
                *(round(v, 4) if v is not None else None for v in p),
                round(err, 4) if err is not None else None,
                round(rel, 6) if rel is not None else None,
                passed,
                round(manual_pred, 4),
            ]
        )
print("manual independent-depth diagnostics:")
manual_test = [r for r in audit if r["rad"] and r["split"] == "test"]
for band in ("0–30 m", "30–60 m", ">60 m"):
    e = [
        (abs(1 / (fit[0] * manual[str(r["i"])] + fit[1]) - r["rad"][0]), r["rad"][0])
        for r in manual_test
        if r["band"] == band and fit[0] * manual[str(r["i"])] + fit[1] > 0
    ]
    if e:
        print(band, len(e), np.mean([a for a, d in e]), np.mean([a / d for a, d in e]))
print(
    "train",
    collections.Counter(r["band"] for r in train),
    "test",
    collections.Counter(r["band"] for r in test),
)
with (o / "acceptance_summary.tsv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(
        [
            "方法",
            "距离段",
            "样本数",
            "单帧达标数",
            "平均绝对误差（米）",
            "最大绝对误差（米）",
            "平均绝对相对误差",
            "最大绝对相对误差",
            "分段达标",
        ]
    )
    bands = ["0–30 m", "30–60 m", ">60 m"]
    for j, method in enumerate(methods):
        for band in bands + ["全部"]:
            subset = [r for r in test if band in (r["band"], "全部")]
            e = []
            percentages = []
            passes = []
            for r in subset:
                measured = r["rad"][0]
                p = predict(r)[j]
                if p is None:
                    continue
                error = abs(p - measured)
                relative = error / measured
                e.append(error)
                percentages.append(relative)
                passes.append(
                    error <= 1
                    if r["band"] == bands[0]
                    else error <= 2 if r["band"] == bands[1] else relative <= 0.1
                )
            group_pass = (
                bool(all(passes) and np.mean(percentages) <= [0.05, 0.08, 0.10][bands.index(band)])
                if len(e) == len(subset) and e and band in bands
                else None
            )
            row = [
                method,
                band,
                len(subset),
                sum(passes),
                round(float(np.mean(e)), 4) if e else None,
                round(max(e), 4) if e else None,
                round(float(np.mean(percentages)), 6) if e else None,
                round(max(percentages), 6) if e else None,
                group_pass,
            ]
            writer.writerow(row)
            if row[1] == "全部":
                print(row)
(o / "calibration_parameters.txt").write_text(
    json.dumps(
        {"inverse_depth_fit": fit.tolist(), "inverse_depth_width_fit": fusion.tolist()}, indent=2
    ),
    encoding="utf8",
)
