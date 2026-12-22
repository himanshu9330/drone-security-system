"""Phase 1 smoke test for local Florence-2-base / Florence-2-base-ft perception."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import time
from typing import Any

from PIL import Image, ImageDraw
import torch
from transformers import AutoProcessor, Florence2ForConditionalGeneration


DEFAULT_FRAMES = [
    "data/frames/video_footage1/F002.jpg",
    "data/frames/video_footage1/F004.jpg",
    "data/frames/video_footage1/F007.jpg",
    "data/frames/video_footage2/F009.jpg",
    "data/frames/video_footage4/F015.jpg",
]
OVD_TARGETS = ["backpack", "crowbar", "fire", "smoke"]


def _peak_rss_mb() -> float:
    """Return process peak working set in MB on Windows (or 0.0 fallback)."""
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


def _run_task(
    model: Florence2ForConditionalGeneration,
    processor: AutoProcessor,
    img: Image.Image,
    device: str,
    dtype: torch.dtype,
    task: str,
    extra: str = "",
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    inputs = processor(text=task + extra, images=img, return_tensors="pt").to(device, dtype)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=1024, num_beams=3, do_sample=False)
    raw = processor.batch_decode(ids, skip_special_tokens=False)[0]
    out = processor.post_process_generation(raw, task=task, image_size=img.size)
    return out, round(time.perf_counter() - t0, 3)


def _draw_annotations(
    img: Image.Image,
    od_out: dict[str, Any],
    drc_out: dict[str, Any],
    ovd_outs: dict[str, dict[str, Any]],
) -> Image.Image:
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)

    def _draw_group(bboxes: list[list[float]], labels: list[str], color: str, prefix: str = "") -> None:
        for box, lbl in zip(bboxes, labels):
            x1, y1, x2, y2 = [float(v) for v in box]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            txt = f"{prefix}{lbl}"
            draw.text((max(0.0, x1 + 2), max(0.0, y1 + 2)), txt, fill=color)

    od_data = od_out.get("<OD>") or {}
    _draw_group(od_data.get("bboxes") or [], od_data.get("labels") or [], "#3B82F6", "[OD] ")

    drc_data = drc_out.get("<DENSE_REGION_CAPTION>") or {}
    _draw_group(drc_data.get("bboxes") or [], drc_data.get("labels") or [], "#22C55E", "[DRC] ")

    for tgt, res in ovd_outs.items():
        ovd_data = res.get("<OPEN_VOCABULARY_DETECTION>") or {}
        _draw_group(ovd_data.get("bboxes") or [], ovd_data.get("bboxes_labels") or [], "#FF4D5E", f"[{tgt}] ")

    return canvas


def run_smoke(model_id: str, frame_paths: list[str], out_dir: Path) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {model_id} on device={device} dtype={dtype}...")
    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = Florence2ForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    load_s = round(time.perf_counter() - t_load0, 3)

    slug = model_id.split("/")[-1]
    model_out = out_dir / slug
    model_out.mkdir(parents=True, exist_ok=True)

    task_totals: dict[str, list[float]] = {
        "<MORE_DETAILED_CAPTION>": [],
        "<OD>": [],
        "<DENSE_REGION_CAPTION>": [],
        **{f"<OPEN_VOCABULARY_DETECTION>:{t}": [] for t in OVD_TARGETS},
    }
    records: list[dict[str, Any]] = []

    for fpath_str in frame_paths:
        fpath = Path(fpath_str)
        img = Image.open(fpath).convert("RGB")
        tag = f"{fpath.parent.name}_{fpath.stem}"

        cap_out, cap_s = _run_task(model, processor, img, device, dtype, "<MORE_DETAILED_CAPTION>")
        od_out, od_s = _run_task(model, processor, img, device, dtype, "<OD>")
        drc_out, drc_s = _run_task(model, processor, img, device, dtype, "<DENSE_REGION_CAPTION>")
        ovd_outs: dict[str, dict[str, Any]] = {}
        ovd_timings: dict[str, float] = {}
        for tgt in OVD_TARGETS:
            res_t, dt_t = _run_task(
                model, processor, img, device, dtype, "<OPEN_VOCABULARY_DETECTION>", extra=tgt
            )
            ovd_outs[tgt] = res_t
            ovd_timings[tgt] = dt_t
            task_totals[f"<OPEN_VOCABULARY_DETECTION>:{tgt}"].append(dt_t)

        task_totals["<MORE_DETAILED_CAPTION>"].append(cap_s)
        task_totals["<OD>"].append(od_s)
        task_totals["<DENSE_REGION_CAPTION>"].append(drc_s)

        ann_img = _draw_annotations(img, od_out, drc_out, ovd_outs)
        ann_path = model_out / f"{tag}.jpg"
        ann_img.save(ann_path, quality=85)

        rec = {
            "frame": fpath_str,
            "image_size": list(img.size),
            "annotated_image": str(ann_path),
            "timings_s": {
                "<MORE_DETAILED_CAPTION>": cap_s,
                "<OD>": od_s,
                "<DENSE_REGION_CAPTION>": drc_s,
                **{f"ovd_{t}": ovd_timings[t] for t in OVD_TARGETS},
            },
            "outputs": {
                "<MORE_DETAILED_CAPTION>": cap_out,
                "<OD>": od_out,
                "<DENSE_REGION_CAPTION>": drc_out,
                "ovd": ovd_outs,
            },
        }
        (model_out / f"{tag}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)
        print(f"  {tag}: cap={cap_s}s od={od_s}s drc={drc_s}s ovd={ovd_timings}")

    peak_mb = _peak_rss_mb()
    if device == "cuda":
        peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1))

    summary = {
        "model_id": model_id,
        "device": device,
        "dtype": str(dtype),
        "load_s": load_s,
        "peak_memory_mb": peak_mb,
        "avg_seconds_per_task": {
            k: round(sum(v) / max(1, len(v)), 3) for k, v in task_totals.items()
        },
        "frames": records,
    }
    (model_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done {model_id}: load={load_s}s peak_mem={peak_mb} MB avg_s={summary['avg_seconds_per_task']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Florence-2-base local smoke test.")
    parser.add_argument("--model", default="florence-community/Florence-2-base")
    parser.add_argument("--out-dir", default="reports/florence_smoke")
    parser.add_argument("--frames", nargs="*", default=DEFAULT_FRAMES)
    args = parser.parse_args()
    run_smoke(args.model, args.frames, Path(args.out_dir))


if __name__ == "__main__":
    main()
