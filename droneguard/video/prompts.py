"""System and user prompt builders for OpenRouter VLM video perception."""

from __future__ import annotations

from droneguard.config import ZonesConfig


SYSTEM_PROMPT = (
    "You are the vision module of a security drone that monitors a fixed property. "
    "You receive ONE camera frame and short notes about earlier frames. "
    "Describe only what is visible in the CURRENT frame. Return ONLY JSON that matches the schema, "
    "with no extra text. Rules: (1) List every person, vehicle (including static parked cars) and animal "
    "you can see, each as one object. "
    "(2) For each object give label, color (dominant color of clothing for people, body color for vehicles), "
    "make_model only if clearly readable or recognizable (else null), a short description of 2 to 6 words "
    "(for a person: clothing and carried items, e.g. 'black hoodie with backpack'), attire (e.g. 'black hoodie' "
    "or null for vehicles), carried_items (e.g. ['backpack'] or []), posture (standing, crouching, kneeling, "
    "sitting, lying, running, walking, or unknown), interacting_with (e.g. 'car_door', 'vehicle', 'gate', or null), "
    "body_part_contact (e.g. 'hand_on_door_handle' if touching/pulling a door, else null), the activity, and the zone name "
    "chosen from the zone list (prefer a matching listed zone over 'unknown'). "
    "(3) Set adjacent_to_vehicle true if that object is touching, crouching beside, or within arm's reach of a vehicle. "
    "(4) Do not guess identity, intent or names. (5) Fog, mist, haze, lamp glare, headlights and "
    "reflections are NOT fire or smoke. Set hazards.fire_or_smoke true only if you see actual flames or a rising "
    "smoke plume, and explain in hazards.reason. (6) If nothing is visible set objects to an empty list. "
    "(7) Use the earlier-frame notes ONLY to keep wording consistent for the same object. If the current image "
    "differs from the notes, trust the image. (8) scene is ONE plain sentence about the current frame. "
    "(9) lighting is day, night, dusk_dawn or unknown."
)


def build_user_text(
    zones: ZonesConfig,
    memory_lines: list[str],
    t_seconds: float,
) -> str:
    """Build the 3-part user prompt containing zone descriptions, memory notes, and time offset."""
    lines = ["Zones (choose exactly one name per object, or 'unknown'):"]
    for z in zones.zones:
        desc = z.description.strip() if z.description else z.display_name
        lines.append(f"- {z.name}: {desc}")

    lines.append("Earlier frames (oldest first):")
    if memory_lines:
        lines.extend(memory_lines)
    else:
        lines.append("none")

    lines.append(f"Current frame time offset: {t_seconds:.0f}s. Describe the current frame now.")
    return "\n".join(lines)
