"""Sidebar Chats manager and 'What the agent remembers' facts expander."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from droneguard.chat_store import (
    DEFAULT_CHAT_DB_PATH,
    clear_all_chats,
    clear_facts,
    delete_chat,
    delete_fact,
    export_markdown,
    get_chat,
    list_chats,
    list_facts,
    pin_chat,
    rename_chat,
)
from ui.compat import container
from ui.native import empty_state, fmt_clock, md_safe


def resolve_active_chat_id(session_id: str) -> Optional[str]:
    """Determine active chat ID for session_id from query_params, session_state, or DB."""
    db_path = DEFAULT_CHAT_DB_PATH
    state_key = f"chat_id_{session_id}"
    lazy_key = f"lazy_new_{session_id}"

    if st.session_state.get(lazy_key):
        return None

    qp_chat = st.query_params.get("chat")
    for cand in (qp_chat, st.session_state.get(state_key)):
        if cand:
            c = get_chat(str(cand), db_path=db_path)
            if c is not None and c["session_id"] == session_id:
                st.session_state[state_key] = str(c["id"])
                return str(c["id"])

    chats = list_chats(session_id, limit=1, db_path=db_path)
    if chats:
        cid = str(chats[0]["id"])
        st.session_state[state_key] = cid
        st.query_params["chat"] = cid
        return cid

    st.session_state.pop(state_key, None)
    return None


def render_chats_sidebar(session_id: str) -> Optional[str]:
    """Render the sidebar Chats list, Manage chat popover, Clear all, and Remembered facts."""
    db_path = DEFAULT_CHAT_DB_PATH
    state_key = f"chat_id_{session_id}"
    lazy_key = f"lazy_new_{session_id}"
    active_cid = resolve_active_chat_id(session_id)

    st.divider()
    st.caption("Chats")
    if st.button("New chat", icon="➕", type="primary", key=f"sb_new_chat_{session_id}"):
        st.session_state[lazy_key] = True
        st.session_state.pop(state_key, None)
        if "chat" in st.query_params:
            del st.query_params["chat"]
        st.rerun()

    chats = list_chats(session_id, limit=50, db_path=db_path)
    if not chats:
        empty_state("💬", "No chats yet", "Ask a question to start one")
    else:
        with container(height=260):
            for c in chats:
                cid = str(c["id"])
                prefix = "▶ " if cid == active_cid else ""
                pin_tag = "📌 " if c.get("pinned") else ""
                hhmm = fmt_clock(str(c.get("updated_at") or ""))[:5]
                lbl = f"{prefix}{pin_tag}{c['title']} · {hhmm}"
                if st.button(lbl, key=f"sb_chat_{session_id}_{cid}"):
                    st.session_state[lazy_key] = False
                    st.session_state[state_key] = cid
                    st.query_params["chat"] = cid
                    st.rerun()

    if active_cid:
        active_chat = get_chat(active_cid, db_path=db_path)
        if active_chat is not None:
            with st.popover("Manage chat", help="Rename, pin, export, or delete this chat."):
                new_title = st.text_input(
                    "Title", value=str(active_chat["title"]), key=f"mg_title_{active_cid}"
                )
                if st.button("Save", key=f"mg_save_{active_cid}"):
                    rename_chat(active_cid, new_title, db_path=db_path)
                    st.toast("Chat renamed")
                    st.rerun()

                pinned_now = bool(active_chat.get("pinned"))
                new_pin = st.toggle("Pin chat", value=pinned_now, key=f"mg_pin_{active_cid}")
                if new_pin != pinned_now:
                    pin_chat(active_cid, new_pin, db_path=db_path)
                    st.rerun()

                md_data = export_markdown(active_cid, db_path=db_path)
                st.download_button(
                    "Export Markdown",
                    data=md_data.encode("utf-8"),
                    file_name=f"{active_cid}.md",
                    mime="text/markdown",
                    key=f"mg_exp_{active_cid}",
                )

                del_flag = f"confirm_del_{active_cid}"
                if not st.session_state.get(del_flag):
                    if st.button("Delete chat", icon="🗑️", key=f"mg_del1_{active_cid}"):
                        st.session_state[del_flag] = True
                        st.rerun()
                else:
                    if st.button("Confirm delete", icon="⚠️", key=f"mg_del2_{active_cid}"):
                        delete_chat(active_cid, db_path=db_path)
                        st.session_state.pop(del_flag, None)
                        st.session_state.pop(state_key, None)
                        if "chat" in st.query_params:
                            del st.query_params["chat"]
                        st.toast("Chat deleted")
                        st.rerun()

    if chats:
        clr_flag = f"confirm_clr_all_{session_id}"
        if not st.session_state.get(clr_flag):
            if st.button("Clear all chats for this video", key=f"sb_clr1_{session_id}"):
                st.session_state[clr_flag] = True
                st.rerun()
        else:
            if st.button("Confirm clear all", icon="⚠️", key=f"sb_clr2_{session_id}"):
                clear_all_chats(session_id, db_path=db_path)
                st.session_state.pop(clr_flag, None)
                st.session_state.pop(state_key, None)
                if "chat" in st.query_params:
                    del st.query_params["chat"]
                st.toast("All chats cleared")
                st.rerun()

    st.caption("Chats are saved on this device in data/chat.db")

    with st.expander("What the agent remembers", expanded=False):
        facts = list_facts(session_id, db_path=db_path)
        if not facts:
            st.caption("Nothing remembered yet")
        else:
            for f in facts:
                c_txt, c_del = st.columns([4, 1])
                with c_txt:
                    st.caption(md_safe(f"{f['key']}: {f['value']}"))
                with c_del:
                    if st.button("🗑️", key=f"del_fact_{session_id}_{f['id']}", help="Forget this fact."):
                        delete_fact(int(f["id"]), db_path=db_path)
                        st.rerun()
            f_clr = f"confirm_forget_{session_id}"
            if not st.session_state.get(f_clr):
                if st.button("Forget everything for this video", key=f"fg1_{session_id}"):
                    st.session_state[f_clr] = True
                    st.rerun()
            else:
                if st.button("Confirm forget all", icon="⚠️", key=f"fg2_{session_id}"):
                    clear_facts(session_id, db_path=db_path)
                    st.session_state.pop(f_clr, None)
                    st.rerun()

    return active_cid
