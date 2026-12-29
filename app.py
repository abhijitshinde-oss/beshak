"""ClaimAssist custom frontend bridge. Keep engine.py next to this file."""
from pathlib import Path
import base64
import time
from collections import deque
from threading import Lock

import streamlit as st
from streamlit.components.v1 import declare_component
import pymupdf
from engine import analyse_claim

st.set_page_config(page_title="ClaimAssist — Claim clarity", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
[data-testid="stHeader"] {display:none;}
[data-testid="stMainBlockContainer"], .block-container {padding:0!important;max-width:none!important;}
[data-testid="stAppViewContainer"] {background:#f5f7fa;}
iframe[title*="claimassist"] {display:block;border:0;}
</style>""", unsafe_allow_html=True)

component = declare_component("claimassist", path=str(Path(__file__).parent / "frontend"))

@st.cache_resource
def capacity():
    return Lock(), deque()

for key, default in {"report":None, "error":"", "completed_id":"", "attempts":[]}.items():
    if key not in st.session_state:
        st.session_state[key] = default

def extract_letter(event):
    if event.get("confirmed") is not True:
        raise ValueError("Confirm that the letter has been anonymised.")
    if event.get("mode") == "pdf":
        encoded = event.get("pdf", "")
        if not isinstance(encoded, str) or len(encoded) > 14_000_000:
            raise ValueError("Use a PDF smaller than 10 MB.")
        try:
            data = base64.b64decode(encoded, validate=True)
            if len(data) > 10_000_000 or not data.startswith(b"%PDF"):
                raise ValueError()
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                if len(doc) > 50:
                    raise ValueError()
                text = "\n".join(page.get_text() for page in doc)
        except Exception:
            raise ValueError("This PDF could not be read. Try a text-based PDF under 50 pages, or paste its text.") from None
    else:
        text = event.get("text", "")
    if not isinstance(text, str) or not 50 <= len(text.strip()) <= 25_000:
        raise ValueError("Provide a readable rejection letter of 50 to 25,000 characters.")
    return text.strip()

def admit_request():
    now = time.monotonic()
    recent = [t for t in st.session_state.attempts if now-t < 60]
    if len(recent) >= 3:
        raise ValueError("Please wait a minute before starting another review.")
    lock, timestamps = capacity()
    with lock:
        while timestamps and now-timestamps[0] > 600:
            timestamps.popleft()
        if len(timestamps) >= 20:
            raise ValueError("The free review service is busy. Please try again in a few minutes.")
        timestamps.append(now)
    st.session_state.attempts = recent + [now]

event = component(report=st.session_state.report, error=st.session_state.error,
                  completed_id=st.session_state.completed_id, key="claimassist_ui", default=None)

if isinstance(event, dict) and isinstance(event.get("id"), str) and event["id"] != st.session_state.completed_id:
    st.session_state.completed_id = event["id"]
    st.session_state.error = ""
    st.session_state.report = None
    if event.get("action") == "review":
        try:
            text = extract_letter(event)
            admit_request()
            report = analyse_claim(text)
            if not isinstance(report, dict) or not isinstance(report.get("verdict"), str):
                raise RuntimeError("Invalid response")
            st.session_state.report = report
        except ValueError as exc:
            # Input validation messages only; provider errors are not exposed.
            known = ("Confirm that", "Use a PDF", "This PDF", "Provide a readable", "Please wait", "The free review")
            st.session_state.error = str(exc) if str(exc).startswith(known) else "The review could not be completed. Please try again."
        except Exception:
            st.session_state.error = "The review could not be completed. The free AI quota or policy source may be temporarily unavailable. Please try again later."
    st.rerun()
