"""Streamlit chat UI for Sidekick-VN.

    uv run streamlit run apps/ui/app.py        (API at http://localhost:8000)

The confirmation card is the important part. This UI plays the user's phone: it holds a private
key, and pressing "Xác nhận chuyển" signs the details shown on the card. The wallet only commits
with that signature, so the assistant itself can never complete a transfer.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st

from sidekick.wallet.approval import DeviceKey, approval_message

API_URL = os.environ.get("API_URL", "http://localhost:8000")
RISK_STYLE = {
    "green": ("🟢", "Người nhận quen thuộc"),
    "yellow": ("🟡", "Người nhận mới"),
    "red": ("🔴", "Cảnh báo: tài khoản bị báo cáo lừa đảo"),
}

st.set_page_config(page_title="Ví Demo · Trợ lý AI", page_icon="💬", layout="centered")
# user messages sit on the right: avatar on the right edge, text right-aligned, indented from left
st.markdown(
    """<style>
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse; margin-left: 15%; text-align: right;
    }
    </style>""",
    unsafe_allow_html=True,
)


def api(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any] | list[Any]:
    headers = {"X-User-Id": st.session_state.user_id}
    with httpx.Client(base_url=API_URL, timeout=120) as client:
        response = (
            client.post(path, json=payload, headers=headers)
            if payload is not None
            else client.get(path, headers=headers)
        )
    if response.status_code >= 400:
        raise RuntimeError(f"{response.status_code}: {response.text}")
    return response.json()


def device() -> tuple[DeviceKey, str]:
    """This browser session's key pair for the current user, registered with the wallet once."""
    devices = st.session_state.setdefault("devices", {})
    if st.session_state.user_id not in devices:
        key = DeviceKey()
        registered = api("/devices", {"public_key": key.public_key_hex})
        devices[st.session_state.user_id] = (key, registered["device_id"])
    return devices[st.session_state.user_id]


def new_thread() -> None:
    st.session_state.thread_id = uuid.uuid4().hex[:12]
    st.session_state.messages = []
    st.session_state.pending = None


def handle(result: dict[str, Any]) -> None:
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["reply"],
            "citations": result.get("citations", []),
            "meta": {
                "intent": result.get("intent"),
                "tools": result.get("tools"),
                "latency_ms": result.get("latency_ms"),
                "guard": result.get("guard"),
            },
        }
    )
    st.session_state.pending = result.get("pending_confirmation")


# --- sidebar -----------------------------------------------------------------------------------
if "user_id" not in st.session_state:
    st.session_state.user_id = "u001"
    new_thread()

with st.sidebar:
    st.header("Ví Demo")
    try:
        users = api("/users")
        labels = {u["user_id"]: f"{u['name']} · {u['balance_text'] or '?'}" for u in users}
        chosen = st.selectbox(
            "Người dùng demo",
            list(labels),
            format_func=labels.get,
            index=list(labels).index(st.session_state.user_id),
        )
        if chosen != st.session_state.user_id:
            st.session_state.user_id = chosen
            new_thread()
            st.rerun()
        health = api("/health")
        st.caption(f"Model: {health.get('model')} · Retrieval: {health.get('retrieval_mode')}")
    except Exception as exc:
        st.error(f"Không kết nối được API tại {API_URL}: {exc}")
    st.button("Cuộc trò chuyện mới", on_click=new_thread)
    show_debug = st.toggle("Hiện thông tin kỹ thuật", value=False)

st.title("💬 Trợ lý AI · Ví Demo")
st.caption("Dự án demo. Ví, người dùng và giao dịch đều là giả lập.")

# --- conversation ------------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            with st.expander("Nguồn"):
                for c in message["citations"]:
                    st.markdown(f"- **{c['title']}** › {c['section']} `{c['chunk_id']}`")
        if show_debug and message.get("meta"):
            st.json(message["meta"], expanded=False)

# --- confirmation card -------------------------------------------------------------------------
pending = st.session_state.pending
if pending:
    draft, risk = pending["draft"], pending.get("risk") or {}
    icon, label = RISK_STYLE.get(risk.get("level", "yellow"), RISK_STYLE["yellow"])
    with st.container(border=True):
        st.subheader("Xác nhận chuyển tiền")
        st.markdown(
            f"**Người nhận:** {draft['recipient_name']} · {draft['bank']} "
            f"••••{draft['account_last4']}"
            f"  \n**Số tiền:** {draft['amount_text']}"
            + (f"  \n**Lời nhắn:** {draft['note']}" if draft.get("note") else "")
        )
        st.markdown(f"{icon} **{label}.** {risk.get('reason', '')}")
        acknowledge = False
        if risk.get("level") == "red":
            acknowledge = st.checkbox("Tôi hiểu rủi ro và vẫn muốn chuyển cho người nhận này")
        col_ok, col_cancel = st.columns(2)
        if col_ok.button(
            "Xác nhận chuyển",
            type="primary",
            disabled=risk.get("level") == "red" and not acknowledge,
        ):
            key, device_id = device()
            handle(
                api(
                    "/confirm",
                    {
                        "thread_id": st.session_state.thread_id,
                        "draft_id": draft["draft_id"],
                        "approve": True,
                        "acknowledge_risk": acknowledge,
                        "device_id": device_id,
                        "signature": key.sign(approval_message(st.session_state.user_id, draft)),
                    },
                )
            )
            st.rerun()
        if col_cancel.button("Hủy"):
            handle(
                api(
                    "/confirm",
                    {
                        "thread_id": st.session_state.thread_id,
                        "draft_id": draft["draft_id"],
                        "approve": False,
                    },
                )
            )
            st.rerun()

# --- input -------------------------------------------------------------------------------------
if prompt := st.chat_input("Hỏi về phí, hạn mức, chi tiêu, hoặc nhờ chuyển tiền…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):  # show the prompt now, not after the reply arrives
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("Đang xử lý…"):
        try:
            handle(api("/chat", {"thread_id": st.session_state.thread_id, "message": prompt}))
        except Exception as exc:
            st.session_state.messages.append({"role": "assistant", "content": f"Lỗi: {exc}"})
    st.rerun()
