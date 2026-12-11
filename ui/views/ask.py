"""Ask tab view: persistent grounded chat with example & follow-up buttons."""

from __future__ import annotations

from typing import Any

import streamlit as st

from droneguard.agent import ask
from droneguard.chat_store import DEFAULT_CHAT_DB_PATH, add_message, create_chat, get_messages
from ui.compat import stretch
from ui.data import SessionContext, get_conn
from ui.native import md_safe, section
from ui.sidebar_chats import resolve_active_chat_id


_EXAMPLE_QUESTIONS = [
    "What happened in the video?",
    "What objects were in the video?",
    "Show all truck events",
    "Any alerts at night?",
]


def _followup_suggestions(last_intent: str) -> list[str]:
    if last_intent in {"object_search", "count", "zone"}:
        return ["When was the first one?", "Were there any alerts?", "What happened next?"]
    if last_intent == "alerts":
        return ["And at night?", "What objects were in the video?", "What happened in the video?"]
    return ["When was the first one?", "Any alerts?", "What objects were in the video?"]


def _render_evidence_media(
    cited_frames: list[str],
    images: dict[str, str],
    frames_df: Any,
) -> None:
    if not cited_frames:
        return
    st.caption("Cited frames: " + " ".join(f"`{md_safe(fid)}`" for fid in cited_frames))
    shown = cited_frames[:3]
    cols = st.columns(min(2, len(shown))) if len(shown) == 2 else (st.columns(len(shown)) if len(shown) <= 2 else st.columns(3))
    desc_map: dict[str, str] = {}
    if not frames_df.empty:
        desc_map = dict(zip(frames_df["frame_id"].astype(str), frames_df["description"].astype(str)))
    for col, fid in zip(cols, shown):
        with col:
            if fid in images:
                st.image(images[fid], caption=fid, **stretch())
            else:
                st.code(f"{fid}: {desc_map.get(fid, 'Frame text unavailable')}", language=None)


def _submit_question(question: str, ctx: SessionContext, active_cid: str | None) -> None:
    db_path = DEFAULT_CHAT_DB_PATH
    state_key = f"chat_id_{ctx.session_id}"
    lazy_key = f"lazy_new_{ctx.session_id}"

    if not active_cid:
        active_cid = create_chat(ctx.session_id, db_path=db_path)
        st.session_state[state_key] = active_cid
        st.session_state[lazy_key] = False
        st.query_params["chat"] = active_cid

    add_message(active_cid, "user", question, db_path=db_path)
    rewrites: dict[int, str] = st.session_state.setdefault("msg_rewrites", {})
    meta_map: dict[int, str] = st.session_state.setdefault("msg_meta", {})

    with st.spinner("Looking through the video data..."):
        try:
            ans = ask(
                question,
                ctx.session_id,
                context={"chat_id": active_cid, "chat_db_path": db_path},
                conn=get_conn(),
            )
            msg_id = add_message(
                active_cid,
                "assistant",
                ans.text,
                cited_frames=ans.cited_frames,
                intent=ans.intent,
                db_path=db_path,
            )
            if ans.rewritten_question and ans.rewritten_question != ans.original_question:
                rewrites[msg_id] = ans.rewritten_question
            meta_map[msg_id] = f"Based on {ans.rows_count} records" if ans.used_llm else "Answered without AI"
        except Exception:
            add_message(
                active_cid,
                "assistant",
                "Something went wrong. Try rephrasing your question.",
                db_path=db_path,
            )
    st.rerun()


def _is_basic_only(ctx: SessionContext) -> bool:
    if ctx.source_type != "video" or ctx.frames.empty:
        return False
    n = len(ctx.frames)
    warns = ctx.frames["warnings"].astype(str).str.lower().tolist() if "warnings" in ctx.frames.columns else [""] * n
    descs = ctx.frames["description"].astype(str).str.lower().tolist() if "description" in ctx.frames.columns else [""] * n
    return all(("vlm_unavailable" in w or "basic:" in d or not d.strip()) for w, d in zip(warns, descs))


def render(ctx: SessionContext) -> None:
    """Render the Ask tab backed by data/chat.db."""
    section("Ask about this session")
    if _is_basic_only(ctx):
        st.warning("Basic analysis only, vision model did not run.")
    active_cid = resolve_active_chat_id(ctx.session_id)
    history = get_messages(active_cid, db_path=DEFAULT_CHAT_DB_PATH) if active_cid else []

    rewrites: dict[int, str] = st.session_state.get("msg_rewrites", {})
    meta_map: dict[int, str] = st.session_state.get("msg_meta", {})

    for msg in history:
        avatar = "🧑" if msg["role"] == "user" else "🛰️"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(md_safe(msg["content"]))
            if msg["role"] == "assistant":
                mid = int(msg["id"])
                if mid in rewrites:
                    st.caption(md_safe(f"Understood as: {rewrites[mid]}"))
                _render_evidence_media(list(msg.get("cited_frames") or []), ctx.images, ctx.frames)
                st.caption(meta_map.get(mid, "Answered without AI"))

    triggered_q: str | None = None
    if not history:
        btn_cols = st.columns(2)
        for idx, ex_q in enumerate(_EXAMPLE_QUESTIONS):
            if btn_cols[idx % 2].button(
                ex_q, icon="💬", key=f"ask_ex_{ctx.session_id}_{idx}", help="Ask this example question."
            ):
                triggered_q = ex_q
    else:
        last_intent = next(
            (str(m.get("intent") or "") for m in reversed(history) if m["role"] == "assistant"),
            "summary",
        )
        fups = _followup_suggestions(last_intent)[:3]
        f_cols = st.columns(2)
        for idx, fq in enumerate(fups):
            if f_cols[idx % 2].button(
                fq, icon="↩️", key=f"ask_fu_{ctx.session_id}_{len(history)}_{idx}", help="Ask follow-up."
            ):
                triggered_q = fq

    typed_q = st.chat_input("Ask about objects, times, alerts, or zones", key=f"ask_input_{ctx.session_id}")
    prompt = triggered_q or typed_q
    if prompt and prompt.strip():
        _submit_question(prompt.strip(), ctx, active_cid)
