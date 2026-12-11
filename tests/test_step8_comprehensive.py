"""Step 8 comprehensive unit tests for remaining invariants."""

from __future__ import annotations

from droneguard.video.vlm import VlmClient, VlmConfig


def test_vlm_cap_never_exceeded(tmp_path) -> None:
    from PIL import Image

    client = VlmClient(
        max_calls=2,
        cache_dir=tmp_path / "cache",
        api_key="",
        model="nvidia/nemotron-3.5-super-vl:free",
        config=VlmConfig(),
        verify_model=False,
    )
    img = Image.new("RGB", (32, 32), color=(10, 20, 30))
    for i in range(5):
        res = client.describe_frame(img, frame_id=f"F{i:03d}")
        assert res.ok is False
        assert res.error_type == "no_key"
    assert client.calls_made == 0
