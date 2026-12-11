"""比较比例、线性和掩膜偏移校正，偏移量仅从校准集估计。"""

import csv, json
import numpy as np
from common import OUT, INPUT, INDEX

r = json.loads((INPUT / "zoedepth_records.json").read_text(encoding="utf8"))
records = r
if (
    len(records) != 37
    or {a[0] for a in records} != set(INDEX)
    or any(a[1] != INDEX[a[0]][1] or abs(a[2] - float(INDEX[a[0]][8])) > 0.001 for a in records)
):
    raise ValueError("Frame split or radar mismatch")
train = [e for e in r if e[1] == "校准"]
test = [e for e in r if e[1] == "留出验收" and e[3]]
assert len(train) == 16 and len(test) == 21
x, y = np.array([[e[6], e[2]] for e in train]).T
assert (x > 0).all()
gain = float(np.median(y / x))
a, c = map(float, np.polyfit(x, y, 1))
assert gain > 0 and a > 0
paired_shift = float(np.median([e[4] - e[6] for e in train if e[3]]))
mask_train = [e[4] if e[3] else e[6] + paired_shift for e in train]
ma, mc = map(float, np.polyfit(mask_train, y, 1))
assert ma > 0
preds = ("原网站 ZoeDepth", "雷达比例校准", "雷达线性校准", "按掩膜校正的雷达线性校准")
bands = ("0–30 m", "30–60 m", ">60 m", "全部")


def band(d):
    return 0 if d <= 30 else 1 if d <= 60 else 2


def passed(e, d):
    return e <= 1 if d <= 30 else e <= 2 if d <= 60 else e / d <= 0.10


def predict(e):
    v = e[4]
    return [v, v * gain, a * v + c, ma * v + mc] if v is not None else [None] * 4


o = OUT / "zoedepth_recalibrated"
o.mkdir(exist_ok=True)
headers = [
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
summary = {}
with (o / "frame_results.tsv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(
        [
            "原始帧号",
            "用途",
            "雷达暂定距离（米）",
            "距离段",
            "网站选中同一辆前车",
            "人工前车中心原始米数",
        ]
        + list(preds)
        + [
            "比例校准绝对误差（米）",
            "比例校准绝对相对误差",
            "比例校准单帧达标",
            "线性校准绝对误差（米）",
            "线性校准绝对相对误差",
            "线性校准单帧达标",
            "掩膜校正绝对误差（米）",
            "掩膜校正绝对相对误差",
            "掩膜校正单帧达标",
        ]
    )
    for e in r:
        d = e[2]
        p = predict(e)
        errors = []
        for q in p[1:]:
            error = abs(q - d) if q is not None else None
            errors.extend(
                [round(error, 4), round(error / d, 6), passed(error, d)]
                if error is not None
                else [None] * 3
            )
        w.writerow(
            [
                e[0],
                e[1],
                d,
                bands[band(d)],
                e[3],
                round(e[6], 4),
                *[round(q, 4) if q is not None else None for q in p],
                *errors,
            ]
        )
with (o / "acceptance_summary.tsv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(headers)
    for j, n in enumerate(preds):
        summary[n] = []
        for k, lab in enumerate(bands):
            sub = [e for e in test if band(e[2]) == k or k == 3]
            d = np.array([e[2] for e in sub])
            p = np.array([predict(e)[j] for e in sub])
            err = abs(p - d)
            rel = err / d
            count = sum(passed(q, t) for q, t in zip(err, d))
            ok = bool(count == len(d) and np.mean(rel) <= [0.05, 0.08, 0.10][k]) if k < 3 else None
            row = [
                n,
                lab,
                len(d),
                count,
                round(float(np.mean(err)), 4),
                round(float(np.max(err)), 4),
                round(float(np.mean(rel)), 6),
                round(float(np.max(rel)), 6),
                ok,
            ]
            summary[n].append(row)
            w.writerow(row)
            if row[1] == "全部":
                print(row)
(o / "calibration_parameters.txt").write_text(
    json.dumps(
        {
            "proportion_gain": gain,
            "linear_slope": a,
            "linear_offset_m": c,
            "mask_shift_m": paired_shift,
            "mask_aware_slope": ma,
            "mask_aware_offset_m": mc,
            "calibration_frames": [e[0] for e in train],
            "validation_frames": [e[0] for e in test],
        },
        indent=2,
    ),
    encoding="utf8",
)
print("calibration parameters", gain, a, c, paired_shift, ma, mc)
