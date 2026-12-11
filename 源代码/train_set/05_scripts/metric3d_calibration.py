"""按人工中心的焦距修正值拟合比例与直线，用自动掩膜验收。"""

import csv, json
import numpy as np
from common import OUT, INPUT, INDEX

rows = json.loads((INPUT / "metric3d_records.json").read_text(encoding="utf8"))
records = rows
if (
    len(records) != 37
    or {a[0] for a in records} != set(INDEX)
    or any(a[1] != INDEX[a[0]][1] or abs(a[2] - float(INDEX[a[0]][8])) > 0.001 for a in records)
):
    raise ValueError("Frame split or radar mismatch")
fit = np.array([[r[6], r[2]] for r in rows if r[1] == "校准"])
x, y = fit.T
gain = float(np.median(y / x))
a, c = (float(v) for v in np.polyfit(x, y, 1))
assert a > 0
methods = ["现有网站", "焦距修正", "雷达比例校准", "雷达线性校准"]
bands = ["0–30 m", "30–60 m", ">60 m"]


def band(d):
    return 0 if d <= 30 else 1 if d <= 60 else 2


def pred(r):
    return [r[4], r[5], r[5] * gain, a * r[5] + c] if r[3] else [None] * 4


def passed(error, d):
    return error <= 1 if band(d) == 0 else error <= 2 if band(d) == 1 else error / d <= 0.10


o = OUT / "metric3d_recalibrated"
o.mkdir(exist_ok=True)
with (o / "frame_results.tsv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(
        [
            "原始帧号",
            "用途",
            "雷达暂定距离（米）",
            "距离段",
            "网站选中同一辆前车",
            "人工区域焦距修正距离（米）",
            "焦距换算系数",
        ]
        + methods
        + ["线性校准绝对误差（米）", "线性校准绝对相对误差", "线性校准单帧达标"]
    )
    for r in rows:
        d = r[2]
        p = pred(r)
        err = abs(p[-1] - d) if p[-1] is not None else None
        w.writerow(
            [
                r[0],
                r[1],
                d,
                bands[band(d)],
                r[3],
                round(r[6], 4),
                round(r[7], 6),
                *[round(v, 4) if v is not None else None for v in p],
                round(err, 4) if err is not None else None,
                round(err / d, 6) if err is not None else None,
                passed(err, d) if err is not None else None,
            ]
        )
valid = [r for r in rows if r[1] == "留出验收" and r[3]]
assert len(valid) == 21, len(valid)
with (o / "acceptance_summary.tsv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(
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
    for j, name in enumerate(methods):
        for k, label in enumerate(bands + ["全部"]):
            selection = [r for r in valid if band(r[2]) == k or k == 3]
            d = np.array([r[2] for r in selection])
            p = np.array([pred(r)[j] for r in selection])
            e = abs(p - d)
            count = sum(passed(q, t) for q, t in zip(e, d))
            rel = e / d
            ok = bool(count == len(d) and np.mean(rel) <= [0.05, 0.08, 0.10][k]) if k < 3 else None
            row = [
                name,
                label,
                len(d),
                count,
                round(float(np.mean(e)), 4),
                round(float(np.max(e)), 4),
                round(float(np.mean(rel)), 6),
                round(float(np.max(rel)), 6),
                ok,
            ]
            w.writerow(row)
            if row[1] == "全部":
                print(row)
(o / "calibration_parameters.txt").write_text(
    json.dumps(
        {
            "camera_fx_native_px": 910,
            "canonical_fx_px": 1000,
            "proportional_fit_gain": gain,
            "linear_fit_slope": a,
            "linear_fit_offset_m": c,
        },
        indent=2,
    ),
    encoding="utf8",
)
print("fit", gain, a, c)
