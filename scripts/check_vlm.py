"""CLI diagnostic script to verify OpenRouter VLM model capabilities and live inference."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droneguard.video.vlm import (
    VlmClient,
    clean_env_value,
    load_dotenv_if_available,
    load_vlm_config,
    validate_model,
)
import os


def _make_synthetic_test_image() -> Image.Image:
    img = Image.new("RGB", (320, 240), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 60, 260, 180], fill=(220, 30, 30))
    draw.text((135, 115), "TEST", fill=(255, 255, 255))
    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify VLM configuration and response.")
    parser.add_argument("--image", default=None, help="Optional path to a real frame JPEG/PNG")
    parser.add_argument("--backend", default=None, help="florence (default) or openrouter")
    args = parser.parse_args(argv)

    load_dotenv_if_available()
    backend = clean_env_value(args.backend or os.environ.get("VLM_BACKEND", "florence")).lower() or "florence"
    if backend == "florence":
        from io import BytesIO
        from droneguard.video.vlm import create_vlm_client, florence_available

        installed, has_cache = florence_available()
        print(f"Backend:              florence (installed={installed}, has_cache={has_cache})")
        if not installed and not has_cache:
            print("FAIL: Florence-2 dependencies/cache not available.")
            return 1
        img = Image.open(args.image).convert("RGB") if args.image else _make_synthetic_test_image()
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        client = create_vlm_client(backend="florence")
        res = client.describe(buf.getvalue())
        print(f"Model:                {res.model_used}")
        print(f"Latency:              {res.latency_s:.2f}s (from_cache={res.from_cache})")
        print(f"Error:                {res.error}")
        print(f"Scene:                {res.frame_state.scene if res.frame_state else None}")
        return 0 if res.error is None else 1
    cfg = load_vlm_config()
    model_id = clean_env_value(
        os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    )

    mcheck = validate_model(model_id, base_url=cfg.base_url)
    print(f"Model ID:             {model_id}")
    print(f"Supports images:      {mcheck.supports_images}")
    print(f"Supports JSON schema: {mcheck.supports_json_schema}")
    print(f"Model check:          {mcheck.message}")

    if args.image:
        img = Image.open(args.image).convert("RGB")
        prompt = "Describe this security-camera frame in JSON."
    else:
        img = _make_synthetic_test_image()
        prompt = "Describe what you see in this test image in JSON."

    client = VlmClient(max_calls=1, config=cfg, verify_model=False)
    # Bypass cache for diagnostic check by using a unique prompt or reading directly
    res = client.describe_frame(img, frame_id="CHECK", user_prompt=prompt)
    print(f"HTTP status:          {res.http_status}")
    print(f"Latency:              {res.latency_s:.2f}s")
    print(f"Error type:           {res.error_type}")
    print(f"Parsed result:        {res.data.model_dump() if res.data else None}")

    if res.ok:
        print("RESULT: PASS")
        return 0
    print(f"RESULT: FAIL ({res.message})")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
