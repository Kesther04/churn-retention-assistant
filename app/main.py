import logging
import re
import sys
import threading
import time
from collections import deque
from html import escape
from pathlib import Path

# Add project root directory to python path for modular imports
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import streamlit as st

from src.models.predict import predict_churn_risk

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000
MAX_STORED_MESSAGES = 40
SESSION_LIMIT = 8  # questions per minute, per browser session
GLOBAL_LIMIT = 30  # questions per minute, across all sessions

DEFAULT_PROFILE = {
    "tenure": 2,
    "Contract": "Month-to-month",
    "MonthlyCharges": 89.85,
    "TotalCharges": 179.70,
    "PaymentMethod": "Electronic check",
    "InternetService": "Fiber optic",
    "TechSupport": "No",
    "OnlineSecurity": "No",
}

SUGGESTIONS = [
    "Why is this customer at risk?",
    "What offer should I make?",
    "Write me a call script",
]


# ==========================================
# 1. Shared resources & helpers
# ==========================================

class RateLimiter:
    """Allows a fixed number of calls in any 60-second window."""

    def __init__(self, limit: int):
        self.limit = limit
        self.calls = deque()
        self.lock = threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self.lock:
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
            if len(self.calls) >= self.limit:
                return False
            self.calls.append(now)
            return True


@st.cache_resource(show_spinner=False)
def get_agent():
    # Imported here because LangChain is slow to load and the page does not need it.
    from src.agent.agent import get_retention_agent

    return get_retention_agent()


@st.cache_resource(show_spinner=False)
def get_global_limiter() -> RateLimiter:
    return RateLimiter(GLOBAL_LIMIT)


@st.cache_resource(show_spinner=False)
def warm_up() -> None:
    """Loads the retrieval stack in the background so the first question is fast."""

    def load():
        try:
            from src.rag.rag_pipeline import query_retention_playbooks

            query_retention_playbooks("retention offer", k=1)
        except Exception:
            logger.exception("Playbook warm-up failed")

    # Not a daemon: killing it mid-load at shutdown can crash the native libraries.
    threading.Thread(target=load).start()


@st.cache_data(show_spinner=False)
def load_css() -> str:
    return (APP_DIR / "styles.css").read_text(encoding="utf-8")


def html(markup: str) -> None:
    """Renders trusted markup. Escape any dynamic value before passing it in."""
    st.markdown(re.sub(r"\s*\n\s*", " ", markup).strip(), unsafe_allow_html=True)


def safe_markdown(text: str) -> str:
    """Makes model output safe to render as Markdown.

    Images are turned into plain links, because a browser loads them automatically
    and a crafted URL could leak chat data. Dollar signs are escaped so that prices
    are not rendered as LaTeX.
    """
    text = text.replace("![", "[")
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def playbook_title(filename: str) -> str:
    return Path(filename).stem.replace("_", " ").capitalize()


def render_message(message: dict) -> None:
    avatar = ":material/person:" if message["role"] == "user" else ":material/bolt:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(safe_markdown(message["content"]))
        if message.get("sources"):
            tags = "".join(
                f'<span class="tag">{escape(playbook_title(s))}</span>'
                for s in message["sources"]
            )
            html(f'<div class="sources">Playbooks consulted {tags}</div>')


def ask_agent(question: str, profile: dict) -> dict:
    if not st.session_state.limiter.allow() or not get_global_limiter().allow():
        return {"output": "Too many questions in the last minute. Please wait a moment.", "sources": []}
    try:
        agent = get_agent()
    except Exception:
        logger.exception("Agent could not be created")
        return {"output": "Assistant unavailable. Check that GROQ_API_KEY is set in .env.", "sources": []}

    details = ", ".join(f"{key}={value!r}" for key, value in profile.items())
    return agent.invoke({
        "input": f"[ACTIVE CUSTOMER PROFILE DATA]: {details}\n\nUSER REQUEST: {question}"
    })


# ==========================================
# 2. Page setup
# ==========================================

st.set_page_config(
    page_title="Churn Retention Assistant",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("profile", DEFAULT_PROFILE)
if "limiter" not in st.session_state:
    st.session_state.limiter = RateLimiter(SESSION_LIMIT)

html("""
<div class="nav">
    <div class="nav-brand">
        <svg viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true">
            <path d="M13 2 4 14h7l-1 8 10-13h-7l1-7z"/>
        </svg>
        Retention Assistant
    </div>
    <div class="nav-links">
        <a href="#risk" target="_self">Risk score</a>
        <a href="#assistant" target="_self">Assistant</a>
        <a class="nav-cta" href="#risk" target="_self">Score a customer</a>
    </div>
</div>
<div class="hero">
    <div class="pill"><span class="dot"></span>AI RETENTION CONTROL</div>
    <div class="hero-title" role="heading" aria-level="1">Predict customer risk.<em>Keep the ones who matter.</em></div>
    <div class="hero-text">
        Score a telecom subscriber's churn risk, see what is driving it,
        and get a retention plan drawn from your playbooks.
    </div>
    <div class="chip chip-left"><span class="dot green"></span><b>Churn model</b> 81% test accuracy</div>
    <div class="chip chip-right"><span class="dot"></span><b>Assistant</b> searches your playbooks</div>
</div>
""")


# ==========================================
# 3. Customer form & risk score
# ==========================================

html('<div id="risk"></div>')
form_col, risk_col = st.columns(2, gap="medium")

with form_col, st.container(key="profile_card", height="stretch"):
    html("""
    <div class="eyebrow">Customer details</div>
    <div class="card-title">Who are you <em>trying to keep?</em></div>
    """)
    with st.form("customer_profile_form"):
        left, right = st.columns(2)
        with left:
            tenure = st.number_input("Tenure (months)", 0, 120, DEFAULT_PROFILE["tenure"])
            monthly_charges = st.number_input("Monthly charges ($)", 0.0, 300.0, DEFAULT_PROFILE["MonthlyCharges"])
            internet_service = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        with right:
            contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
            total_charges = st.number_input("Total charges ($)", 0.0, 36000.0, DEFAULT_PROFILE["TotalCharges"])
            payment_method = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        submitted = st.form_submit_button("Predict churn risk", width="stretch")

if submitted:
    st.session_state.profile = {
        "tenure": tenure,
        "Contract": contract,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "PaymentMethod": payment_method,
        "InternetService": internet_service,
        "TechSupport": tech_support,
        "OnlineSecurity": online_security,
    }
    st.session_state.pop("prediction", None)
    try:
        st.session_state.prediction = predict_churn_risk(st.session_state.profile)
    except ValueError as e:
        st.error(str(e))
    except Exception:
        logger.exception("Prediction failed")
        st.error("The risk score could not be calculated. Check the server log for details.")

with risk_col, st.container(key="risk_card", height="stretch"):
    prediction = st.session_state.get("prediction")
    if prediction is None:
        html("""
        <div class="eyebrow">Risk diagnosis</div>
        <div class="card-title">Know the risk, <em>and the reason.</em></div>
        <div class="card-text">
            Fill in the customer's details and select Predict churn risk.
            The score and its main drivers will appear here.
        </div>
        """)
    else:
        level = prediction["risk_level"]
        percent = prediction["churn_probability"] * 100
        headline = {
            "High": "Act now, <em>before they leave.</em>",
            "Medium": "Worth a call <em>this week.</em>",
            "Low": "Looking steady. <em>Keep it up.</em>",
        }[level]
        drivers = prediction["risk_drivers"][:5]
        largest = max((d["impact"] for d in drivers), default=1)
        rows = "".join(
            f"""
            <div class="driver">
                <div class="driver-row"><span>{escape(d['factor'])}</span><span>+{d['impact'] * 100:.0f} pts</span></div>
                <div class="track"><span style="width:{d['impact'] / largest * 100:.0f}%"></span></div>
            </div>
            """
            for d in drivers
        )
        note = (
            "Points each factor adds compared with a lower-risk or average value. "
            "Factors overlap, so they do not sum to the score."
            if drivers
            else "No major risk drivers for this customer."
        )
        html(f"""
        <div class="eyebrow">Risk diagnosis</div>
        <div class="card-title">{headline}</div>
        <div class="score">
            <div class="score-value">{percent:.1f}%</div>
            <div class="badge {level.lower()}">{level} risk</div>
        </div>
        <div class="track"><span style="width:{percent:.1f}%"></span></div>
        <div class="panel">
            <div class="panel-label">What is driving it</div>
            {rows}
            <div class="panel-note">{note}</div>
        </div>
        """)


# ==========================================
# 4. Retention assistant
# ==========================================

html('<div id="assistant"></div>')
with st.container(key="chat_card"):
    profile = st.session_state.profile
    internet = "No internet" if profile["InternetService"] == "No" else profile["InternetService"]
    tags = "".join(
        f'<span class="tag">{escape(text)}</span>'
        for text in (
            f"{profile['tenure']} mo tenure",
            profile["Contract"],
            f"${profile['MonthlyCharges']:.2f}/mo",
            internet,
        )
    )
    html(f"""
    <div class="eyebrow">Retention assistant</div>
    <div class="card-title">Ask what to do <em>next.</em></div>
    <div class="card-text">Answers use this customer's details:</div>
    <div class="context">{tags}</div>
    """)

    history = st.container()
    with history:
        for message in st.session_state.messages:
            render_message(message)

    suggestion = None
    if not st.session_state.messages:
        for column, text in zip(st.columns(len(SUGGESTIONS)), SUGGESTIONS):
            if column.button(text, width="stretch"):
                suggestion = text

    typed = st.chat_input(
        "Ask about offers, strategies or call scripts", max_chars=MAX_QUESTION_CHARS
    )

    if question := (typed or suggestion):
        user_message = {"role": "user", "content": question}
        with history:
            render_message(user_message)
            with st.spinner("Checking the playbooks..."):
                reply = ask_agent(question, profile)
        st.session_state.messages += [
            user_message,
            {"role": "assistant", "content": reply["output"], "sources": reply["sources"]},
        ]
        st.session_state.messages = st.session_state.messages[-MAX_STORED_MESSAGES:]
        st.rerun()

warm_up()
