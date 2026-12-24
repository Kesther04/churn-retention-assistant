"""Dashboard: portfolio overview, single-customer scoring and the retention assistant."""

import logging
import re
import threading
import time
from collections import deque
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.models.portfolio import load_scored_customers
from src.models.predict import predict_churn_risk
from ui import BRAND, DASHBOARD_PAGE, LANDING_PAGE, html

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
CONTRACTS = ["Month-to-month", "One year", "Two year"]
ALL_CONTRACTS = "All contracts"

TENURE_BINS = [-1, 6, 12, 24, 48, 120]
TENURE_LABELS = ["0–6", "7–12", "13–24", "25–48", "49+"]

SUGGESTIONS = [
    "Why is this customer at risk?",
    "What offer should I make?",
    "Write me a call script",
]


# ==========================================
# 1. Assistant resources & helpers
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

@st.cache_data(show_spinner="Scoring customers...")
def get_customers() -> pd.DataFrame:
    return load_scored_customers()


def bar_chart(data: pd.DataFrame, x: alt.X, y: alt.Y, label: alt.Text, tooltip: list, horizontal: bool):
    """Single-series bars with a value label on each bar and a tooltip."""
    dark = st.context.theme.type == "dark"
    ink, muted, line = ("#F1F5F9", "#A9B0C3", "#352B57") if dark else ("#0F172A", "#475569", "#E9D5FF")
    corners = (
        {"cornerRadiusTopRight": 4, "cornerRadiusBottomRight": 4}
        if horizontal
        else {"cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4}
    )
    offset = {"align": "left", "dx": 6} if horizontal else {"baseline": "bottom", "dy": -5}
    base = alt.Chart(data).encode(x=x, y=y, tooltip=tooltip)
    chart = (
        (base.mark_bar(size=24, color="#8B5CF6", **corners) + base.mark_text(color=ink, fontSize=13, font="Plus Jakarta Sans", **offset).encode(text=label))
        .properties(height=260, background="transparent")
        .configure_axis(labelColor=muted, titleColor=muted, domainColor=line, labelFontSize=12, labelLimit=200, labelPadding=8, titleFontWeight="normal", grid=False, ticks=False)
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch", theme=None)


# ==========================================
# 2. Session state & sidebar
# ==========================================

st.session_state.setdefault("messages", [])
st.session_state.setdefault("profile", DEFAULT_PROFILE)
if "limiter" not in st.session_state:
    st.session_state.limiter = RateLimiter(SESSION_LIMIT)

with st.sidebar:
    html(BRAND)
    st.page_link(DASHBOARD_PAGE, label="Dashboard", icon=":material/dashboard:")
    st.page_link(LANDING_PAGE, label="Home", icon=":material/home:")
    html("""
    <div class="side-label">On this page</div>
    <div class="side-links">
        <a href="#overview" target="_self">Overview</a>
        <a href="#customers" target="_self">Customers to call</a>
        <a href="#risk" target="_self">Score a customer</a>
        <a href="#assistant" target="_self">Assistant</a>
    </div>
    """)


# ==========================================
# 3. Portfolio overview
# ==========================================

title_col, filter_col = st.columns([3, 1], vertical_alignment="bottom")
with title_col:
    html("""
    <div id="overview" class="page-title" role="heading" aria-level="1">Churn <em>intelligence</em></div>
    <div class="card-text">Risk across your active customers, from the sample telecom dataset.</div>
    """)
contract_filter = filter_col.selectbox("Contract", [ALL_CONTRACTS, *CONTRACTS])

try:
    customers = get_customers()
except Exception:
    logger.exception("Customer data could not be scored")
    customers = None
    st.error("The overview could not be loaded. Check the server log for details.")

if customers is not None:
    if contract_filter != ALL_CONTRACTS:
        customers = customers[customers["Contract"] == contract_filter]
    active = customers[customers["Churn"] == "No"]

    revenue = active["MonthlyCharges"].sum()
    at_risk = active["revenue_at_risk"].sum()
    high = int((active["risk_level"] == "High").sum())
    medium = int((active["risk_level"] == "Medium").sum())

    html(f"""
    <div class="grid four">
        <div class="kpi lead"><div class="kpi-value">${at_risk:,.0f}</div><div class="kpi-label">Monthly revenue at risk</div><div class="kpi-note">{at_risk / revenue:.0%} of ${revenue:,.0f} billed</div></div>
        <div class="kpi"><div class="kpi-value">{high:,}</div><div class="kpi-label">High risk</div><div class="kpi-note">60% churn risk or more</div></div>
        <div class="kpi"><div class="kpi-value">{medium:,}</div><div class="kpi-label">Medium risk</div><div class="kpi-note">30% to 60% churn risk</div></div>
        <div class="kpi"><div class="kpi-value">{len(active):,}</div><div class="kpi-label">Active customers</div><div class="kpi-note">{active['churn_probability'].mean():.0%} average churn risk</div></div>
    </div>
    """)

    by_tenure = (
        active.assign(band=pd.cut(active["tenure"], TENURE_BINS, labels=TENURE_LABELS).astype(str))
        .groupby("band")
        .agg(at_risk=("revenue_at_risk", "sum"), customers=("tenure", "size"))
        .reindex(TENURE_LABELS, fill_value=0)
        .rename_axis("band")
        .reset_index()
    )
    by_payment = (
        customers.assign(left=customers["Churn"] == "Yes")
        .groupby("PaymentMethod")
        .agg(rate=("left", "mean"), customers=("left", "size"))
        .reset_index()
    )
    top_band = by_tenure.loc[by_tenure["at_risk"].idxmax()]
    top_payment = by_payment.loc[by_payment["rate"].idxmax()]

    with st.container(key="summary_card"):
        html(f"""
        <div class="eyebrow">Your churn risk, in plain words</div>
        <div class="summary">
            About ${at_risk:,.0f} of your ${revenue:,.0f} monthly billing is at risk.
            {f"{high:,} customers are high risk, so start with them." if high else "No customers here are high risk."}
            The largest share, ${top_band['at_risk']:,.0f}, sits with customers {top_band['band']} months in.
            In the past, customers paying by {escape(top_payment['PaymentMethod'].lower())} left most often ({top_payment['rate']:.0%}).
        </div>
        <div class="panel-note">Revenue at risk is each customer's monthly charge multiplied by their churn risk.</div>
        """)

    tenure_col, payment_col = st.columns(2, gap="medium")
    with tenure_col, st.container(key="tenure_card", height="stretch"):
        html("""
        <div class="chart-title" role="heading" aria-level="2">Revenue at risk by tenure</div>
        <div class="card-text">Monthly, by months as a customer</div>
        """)
        bar_chart(
            by_tenure,
            x=alt.X("band:N", sort=TENURE_LABELS, title="Months", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("at_risk:Q", axis=None),
            label=alt.Text("at_risk:Q", format="$,.0f"),
            tooltip=[
                alt.Tooltip("band:N", title="Months"),
                alt.Tooltip("at_risk:Q", title="Revenue at risk", format="$,.0f"),
                alt.Tooltip("customers:Q", title="Active customers", format=","),
            ],
            horizontal=False,
        )
    with payment_col, st.container(key="payment_card", height="stretch"):
        html("""
        <div class="chart-title" role="heading" aria-level="2">Past churn by payment method</div>
        <div class="card-text">Share of all customers who have already left</div>
        """)
        bar_chart(
            by_payment,
            x=alt.X("rate:Q", axis=None, scale=alt.Scale(domain=[0, by_payment["rate"].max() * 1.3 or 1])),
            y=alt.Y("PaymentMethod:N", sort="-x", title=None),
            label=alt.Text("rate:Q", format=".0%"),
            tooltip=[
                alt.Tooltip("PaymentMethod:N", title="Payment method"),
                alt.Tooltip("rate:Q", title="Left", format=".1%"),
                alt.Tooltip("customers:Q", title="Customers", format=","),
            ],
            horizontal=True,
        )


    # ==========================================
    # 4. Customers to call
    # ==========================================

    with st.container(key="table_card"):
        html("""
        <div id="customers" class="chart-title" role="heading" aria-level="2">Customers to call first</div>
        <div class="card-text">The 10 active customers with the highest churn risk</div>
        """)
        st.dataframe(
            active.nlargest(10, "churn_probability").assign(churn_probability=lambda d: d["churn_probability"] * 100)[
                ["customerID", "churn_probability", "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges"]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "customerID": "Customer",
                "churn_probability": st.column_config.ProgressColumn("Churn risk", format="%.0f%%", min_value=0, max_value=100),
                "tenure": "Months",
                "InternetService": "Internet",
                "PaymentMethod": "Payment",
                "MonthlyCharges": st.column_config.NumberColumn("Monthly", format="$%.2f"),
            },
        )


# ==========================================
# 5. Customer form & risk score
# ==========================================

html('<div id="risk"></div>')
form_col, risk_col = st.columns(2, gap="medium")

with form_col, st.container(key="profile_card", height="stretch"):
    html("""
    <div class="eyebrow">Customer details</div>
    <div class="card-title">Who are you <em>trying to keep?</em></div>
    """)
    # Streamlit drops widget values when you leave the page, so refill from the saved profile.
    for field, value in st.session_state.profile.items():
        st.session_state.setdefault(f"form_{field}", value)
    with st.form("customer_profile_form"):
        left, right = st.columns(2)
        with left:
            tenure = st.number_input("Tenure (months)", 0, 120, key="form_tenure")
            monthly_charges = st.number_input("Monthly charges ($)", 0.0, 300.0, key="form_MonthlyCharges")
            internet_service = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key="form_InternetService")
            tech_support = st.selectbox(
                "Tech support", ["No", "Yes", "No internet service"], key="form_TechSupport"
            )
        with right:
            contract = st.selectbox("Contract type", CONTRACTS, key="form_Contract")
            total_charges = st.number_input("Total charges ($)", 0.0, 36000.0, key="form_TotalCharges")
            payment_method = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                key="form_PaymentMethod",
            )
            online_security = st.selectbox(
                "Online security", ["No", "Yes", "No internet service"], key="form_OnlineSecurity"
            )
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
# 6. Retention assistant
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
