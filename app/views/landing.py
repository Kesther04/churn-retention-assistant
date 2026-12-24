"""Landing page: what the assistant does, with links into the dashboard."""

import streamlit as st

from ui import BRAND, DASHBOARD_PAGE, html

with st.container(
    key="landing_nav", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
):
    html(f"""
    <div class="nav">
        {BRAND}
        <div class="nav-links">
            <a href="#features" target="_self">Features</a>
            <a href="#how" target="_self">How it works</a>
        </div>
    </div>
    """)
    with st.container(key="cta_nav", width="content"):
        st.page_link(DASHBOARD_PAGE, label="Open dashboard")

html("""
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
with st.container(key="cta_hero", horizontal=True, horizontal_alignment="center"):
    st.page_link(DASHBOARD_PAGE, label="Open the dashboard", icon=":material/arrow_forward:", icon_position="right")

html("""
<div id="features" class="section">
    <div class="eyebrow">Features</div>
    <div class="section-title" role="heading" aria-level="2">From risk score <em>to next step.</em></div>
    <div class="grid three">
        <div class="tile">
            <div class="card-title" role="heading" aria-level="3">See who is at risk</div>
            <div class="card-text">The dashboard scores every active customer and shows how much monthly revenue is at risk.</div>
        </div>
        <div class="tile dark">
            <div class="card-title" role="heading" aria-level="3">Know the reason</div>
            <div class="card-text">Each score lists its main drivers, such as contract type, tenure or price.</div>
        </div>
        <div class="tile">
            <div class="card-title" role="heading" aria-level="3">Get a plan</div>
            <div class="card-text">Ask for an offer or a call script. Answers name the playbooks they came from.</div>
        </div>
    </div>
</div>
<div id="how" class="section">
    <div class="eyebrow">How it works</div>
    <div class="section-title" role="heading" aria-level="2">Three steps <em>per customer.</em></div>
    <div class="grid three">
        <div class="step"><span>1</span><div><b>Enter their details</b><div class="card-text">Tenure, contract, charges and services.</div></div></div>
        <div class="step"><span>2</span><div><b>Read the risk score</b><div class="card-text">A churn probability and what is pushing it up.</div></div></div>
        <div class="step"><span>3</span><div><b>Ask what to do</b><div class="card-text">The assistant searches your playbooks for an answer.</div></div></div>
    </div>
</div>
""")

with st.container(key="closing_card", horizontal_alignment="center"):
    html("""
    <div class="closing">
        <div class="section-title" role="heading" aria-level="2">Find out who <em>needs a call.</em></div>
        <div class="card-text">Start with the overview, then score a customer of your own.</div>
    </div>
    """)
    with st.container(key="cta_closing", width="content"):
        st.page_link(DASHBOARD_PAGE, label="Open the dashboard")
