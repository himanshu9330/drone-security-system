"""Phase 6 evaluation of Florence-2-base across 40 labeled frames vs cloud baseline."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard import queries
from droneguard.config import load_rules, load_zones_config
from droneguard.db import connect, init_schema
from droneguard.pipeline import process_observations
from droneguard.video.florence import FlorenceVlm
from droneguard.video.mapper import load_video_vocab, map_frame


def _peak_rss_mb() -> float:
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC(cb=ctypes.sizeof(_PMC))
        h = ctypes.windll.kernel32.GetCurrentProcess()
        psapi = ctypes.WinDLL("psapi")
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def run_eval(
    labels_path: Path = Path("tests/eval_florence_labels.json"),
    out_md: Path = Path("reports/florence_eval.md"),
) -> dict[str, Any]:
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    zones_cfg = load_zones_config("config/zones_footage1_florence.yaml")
    rules_cfg = load_rules("config/rules.yaml", "config/rules_video.yaml")
    vocab = load_video_vocab()

    florence = FlorenceVlm(zones_config=zones_cfg)

    tp = fp = fn = 0
    attr_total = attr_correct = 0
    frame_times: list[float] = []
    failures: list[str] = []
    group_rows: list[dict[str, Any]] = []

    demo_conn = connect("data/demo.db", read_only=True) if Path("data/demo.db").exists() else None

    for grp in data["groups"]:
        gid = grp["group_id"]
        florence.tracker = type(florence.tracker)()  # fresh tracker per clip
        obs_list = []
        grp_tp = grp_fp = grp_fn = 0

        for item in grp["frames"]:
            img_bytes = Path(item["path"]).read_bytes()
            t0 = time.perf_counter()
            res = florence.describe(img_bytes)
            dt = time.perf_counter() - t0
            frame_times.append(dt)

            if res.frame_state is None:
                failures.append(f"{gid}/{item['frame_id']}: VLM error={res.error}")
                continue

            pred_labels = {o.label for o in res.frame_state.objects}
            exp_labels = set(item["objects"])
            # Treat truck/car/bus interchangeably only for emergency vehicles? Keep exact first, note in failures
            cur_tp = len(pred_labels & exp_labels)
            cur_fp = len(pred_labels - exp_labels)
            cur_fn = len(exp_labels - pred_labels)
            tp += cur_tp
            fp += cur_fp
            fn += cur_fn
            grp_tp += cur_tp
            grp_fp += cur_fp
            grp_fn += cur_fn

            if cur_fp or cur_fn:
                failures.append(
                    f"{gid}/{item['frame_id']}: pred={sorted(pred_labels)} vs exp={sorted(exp_labels)}"
                )

            # Attribute accuracy: carried items + posture on person
            persons = [o for o in res.frame_state.objects if o.label == "person"]
            if item["carried"]:
                attr_total += 1
                pred_carried = {c for p in persons for c in p.carried_items}
                if set(item["carried"]).issubset(pred_carried):
                    attr_correct += 1
                else:
                    failures.append(
                        f"{gid}/{item['frame_id']} carried: pred={sorted(pred_carried)} exp={item['carried']}"
                    )
            if item["posture"]:
                attr_total += 1
                pred_postures = {p.posture for p in persons}
                if item["posture"] in pred_postures:
                    attr_correct += 1
                else:
                    failures.append(
                        f"{gid}/{item['frame_id']} posture: pred={sorted(pred_postures)} exp={item['posture']}"
                    )

            obs_list.append(
                map_frame(
                    res.frame_state,
                    session_id=f"eval_{gid}",
                    frame_id=item["frame_id"],
                    timestamp=item["ts"],
                    zones_config=zones_cfg,
                    vocab=vocab,
                )
            )

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            tmp_db = Path(tf.name)
        try:
            c = connect(tmp_db)
            init_schema(c)
            pipe_res = process_observations(c, f"eval_{gid}", obs_list, rules_cfg, zones_cfg)
            c.close()
        finally:
            tmp_db.unlink(missing_ok=True)

        fired_rules = [a.rule_id for a in pipe_res.alerts]
        hits = [r for r in grp["expected_alerts"] if r in fired_rules]
        false_al = [r for r in fired_rules if r in grp["forbidden_alerts"]]

        cloud_alerts: list[str] = []
        if demo_conn is not None and grp.get("session_match"):
            cloud_alerts = [a["rule_id"] for a in queries.alerts(demo_conn, grp["session_match"])]

        group_rows.append(
            {
                "group": gid,
                "frames": len(grp["frames"]),
                "prec": round(grp_tp / max(1, grp_tp + grp_fp), 3),
                "rec": round(grp_tp / max(1, grp_tp + grp_fn), 3),
                "fired": fired_rules,
                "hits": hits,
                "expected": grp["expected_alerts"],
                "false_alerts": false_al,
                "cloud_alerts": cloud_alerts,
            }
        )

    if demo_conn is not None:
        demo_conn.close()

    prec = round(tp / max(1, tp + fp), 3)
    rec = round(tp / max(1, tp + fn), 3)
    attr_acc = round(attr_correct / max(1, attr_total), 3)
    avg_s = round(sum(frame_times) / max(1, len(frame_times)), 3)
    peak_mb = _peak_rss_mb()

    md = [
        "# Florence-2-base 40-Frame Evaluation Report (Phase 6)",
        "",
        f"- **Frames evaluated**: `{len(frame_times)}`",
        f"- **Object Precision**: `{prec}` (`TP={tp}, FP={fp}`)",
        f"- **Object Recall**: `{rec}` (`TP={tp}, FN={fn}`)",
        f"- **Attribute Accuracy** (`carried_items` + `posture`): `{attr_acc}` (`{attr_correct}/{attr_total}`)",
        f"- **Seconds per frame (avg)**: `{avg_s}s` (includes cache hits where cached)",
        f"- **Peak Memory**: `{peak_mb} MB`",
        "",
        "## Per-Scenario Breakdown & Cloud Comparison",
        "",
        "| Group | Frames | Obj Prec | Obj Rec | Fired Rules | Expected Hits | False Alerts | Cloud (`demo.db`) Alerts |",
        "| --- | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for gr in group_rows:
        md.append(
            f"| {gr['group']} | {gr['frames']} | {gr['prec']} | {gr['rec']} | `{gr['fired']}` | `{len(gr['hits'])}/{len(gr['expected'])}` | `{gr['false_alerts']}` | `{gr['cloud_alerts']}` |"
        )

    md.extend(["", "## Failures & Discrepancies", ""])
    for fl in failures[:40]:
        md.append(f"- {fl}")
    if not failures:
        md.append("- None.")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out_md}: prec={prec} rec={rec} attr={attr_acc} avg_s={avg_s}s peak={peak_mb}MB")
    return {"precision": prec, "recall": rec, "attr_acc": attr_acc, "avg_s": avg_s, "peak_mb": peak_mb}


if __name__ == "__main__":
    run_eval()
