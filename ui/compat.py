# Tested with streamlit==1.52.2
"""Streamlit version compatibility flags and safe UI wrappers."""

from __future__ import annotations

from typing import Any, Callable, Optional

import streamlit as st


HAS_PILLS = hasattr(st, "pills")
HAS_SEGMENTED = hasattr(st, "segmented_control")
HAS_FRAGMENT = hasattr(st, "fragment")
HAS_DIALOG = hasattr(st, "dialog")


def _st_minor_version() -> tuple[int, int]:
    try:
        parts = str(getattr(st, "__version__", "1.0")).split(".")
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return (1, 0)


def stretch() -> dict[str, Any]:
    """Return kwargs for full-width widgets in the installed Streamlit version."""
    major, minor = _st_minor_version()
    if (major, minor) >= (1, 50):
        return {"width": "stretch"}
    return {"use_container_width": True}


def choice_filter(
    label: str,
    options: list[str],
    default: list[str],
    key: str,
    help: Optional[str] = None,
) -> list[str]:
    """Multi-select filter using st.pills when available, else st.multiselect."""
    if hasattr(st, "pills"):
        try:
            selected = st.pills(
                label,
                options=options,
                default=default,
                selection_mode="multi",
                key=key,
                help=help,
            )
            return list(selected) if selected is not None else []
        except TypeError:
            pass
    selected_ms = st.multiselect(
        label,
        options=options,
        default=default,
        key=key,
        help=help,
    )
    return list(selected_ms)


def metric_card(
    label: str,
    value: Any,
    help: Optional[str] = None,
    delta: Optional[str] = None,
) -> None:
    """Render st.metric with border=True, falling back if border is unsupported."""
    try:
        st.metric(label=label, value=value, delta=delta, help=help, border=True)
    except TypeError:
        st.metric(label=label, value=value, delta=delta, help=help)


def container(height: Optional[int] = None) -> Any:
    """Return st.container(border=True, height=height), dropping height on TypeError."""
    if height is not None:
        try:
            return st.container(border=True, height=height)
        except TypeError:
            pass
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def safe_bar_chart(data: Any, **kw: Any) -> None:
    """Call st.bar_chart, retrying without optional styling kwargs on error."""
    try:
        st.bar_chart(data, **kw)
    except Exception:
        trimmed = {k: v for k, v in kw.items() if k not in {"horizontal", "color", "stack", "sort"}}
        try:
            st.bar_chart(data, **trimmed)
        except Exception:
            st.bar_chart(data)


def safe_line_chart(data: Any, **kw: Any) -> None:
    """Call st.line_chart, retrying without optional styling kwargs on error."""
    try:
        st.line_chart(data, **kw)
    except Exception:
        trimmed = {k: v for k, v in kw.items() if k not in {"color", "height"}}
        try:
            st.line_chart(data, **trimmed)
        except Exception:
            st.line_chart(data)


def _identity_decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
    return fn


fragment_if_available = st.fragment if HAS_FRAGMENT else _identity_decorator
