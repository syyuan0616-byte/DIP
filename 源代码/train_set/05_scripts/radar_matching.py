"""Recreate radar candidates from CAN and the reviewed track choices for segment 40."""

import numpy as np
from common import SOURCE, OUT, INDEX, save
import json


def match():
    times = np.load(SOURCE / "global_pose/frame_times")
    radar = SOURCE / "processed_log/CAN/radar"
    rt = np.load(radar / "t")
    rv = np.load(radar / "value")
    candidates = {}
    out = [
        ["帧号", "用途", "帧时间", "轨迹地址", "雷达时间", "时间差(ms)", "前向距离(m)", "横向位置(m)"]
    ]
    for i, r in INDEX.items():
        t = float(times[i])
        ix = np.flatnonzero((abs(rt - t) <= 0.055) & (abs(rv[:, 1]) <= 1.45) & (rv[:, 0] > 0))
        tracks = {}
        for j in sorted(ix, key=lambda j: abs(rt[j] - t)):
            tracks.setdefault(str(int(rv[j, 5])), [float(rv[j, 0]), float(rv[j, 1]), float(rt[j])])
        # These track IDs were reviewed for this specific clip only.
        ids = ("530", "536") if i <= 90 else ("535", "540")
        key = next((k for k in ids if k in tracks), None)
        if key is None:
            raise ValueError(f"No reviewed track for frame {i}")
        d, l, stamp = tracks[key]
        if key != r[5] or abs(stamp - float(r[6])) > 1e-5 or abs(d - float(r[8])) > 0.001:
            raise ValueError(f"Pair mismatch at frame {i}")
        candidates[i] = tracks
        out.append([i, r[1], t, key, stamp, round(abs(stamp - t) * 1000, 3), d, l])
    save(OUT / "radar_pairs.tsv", out)
    (OUT / "radar_candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf8")
    print("Radar pairs checked:", len(candidates))
    return candidates


if __name__ == "__main__":
    match()
