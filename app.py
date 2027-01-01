"""
Simplified Streamlit Frontend for the Loan Approval Prediction & AI Advisor.
Uses Scikit-Learn for prediction and LangChain + Google Gemini (gemini-3.5-flash-lite)
for plain-language decision analysis and improvement steps in INR.
"""

import os
import streamlit as st
from dotenv import load_dotenv

from model import LoanApprovalModel
from llm_analyzer import analyze_loan_decision

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="Loan Approval & AI Advisor",
    page_icon="💰",
    layout="centered",
)


@st.cache_resource
def load_ml_model() -> LoanApprovalModel:
    return LoanApprovalModel("loan_data.csv")


ml_model = load_ml_model()

# --- Header ---
st.title("💰 Loan Approval Prediction & AI Advisor")
st.caption("Developed by Sanjana Bhowmick | Powered by Scikit-Learn & Google Gemini")
st.write(
    "Enter your details below to check if your loan is likely to be approved, "
    "see why in simple words, and get easy next steps."
)

# --- API Key (only shown if not already set in .env) ---
api_key = os.getenv("GOOGLE_API_KEY", "").strip()
if not api_key:
    api_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="Paste your Gemini API key here (or set GOOGLE_API_KEY in .env)",
    ).strip()

# --- Applicant Input Form with Inline Definitions ---
with st.form("loan_form"):
    st.subheader("Your Financial Details")

    col1, col2 = st.columns([2, 3], vertical_alignment="center")
    with col1:
        income = st.number_input(
            "Annual Income (₹)",
            min_value=0.0,
            value=45000.0,
            step=1000.0,
        )
    with col2:
        st.markdown(
            "**Annual Income** — Total money you earn in a year (in INR) before taxes."
        )

    col1, col2 = st.columns([2, 3], vertical_alignment="center")
    with col1:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=660,
            step=5,
        )
    with col2:
        st.markdown(
            "**Credit Score** — A 300–850 score showing how reliably you pay bills and EMIs on time. Higher is better."
        )

    col1, col2 = st.columns([2, 3], vertical_alignment="center")
    with col1:
        debt_ratio = st.number_input(
            "Debt-to-Income (DTI) Ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.32,
            step=0.01,
            format="%.2f",
        )
    with col2:
        st.markdown(
            "**Debt-to-Income Ratio** — Part of your income already going to EMIs or debts "
            "(e.g., `0.30` = 30% of income). Lower is better."
        )

    col1, col2 = st.columns([2, 3], vertical_alignment="center")
    with col1:
        employment_years = st.number_input(
            "Employment Years",
            min_value=0,
            max_value=50,
            value=3,
            step=1,
        )
    with col2:
        st.markdown(
            "**Employment Years** — Total years you have been working continuously. More years show steady income."
        )

    submitted = st.form_submit_button(
        "Check Eligibility & Get Advice", use_container_width=True
    )

# --- Prediction & AI Analysis Output ---
if submitted:
    result = ml_model.predict(
        income=income,
        credit_score=int(credit_score),
        debt_ratio=debt_ratio,
        employment_years=int(employment_years),
    )

    st.divider()
    st.subheader("1. Loan Result")

    if result.approved:
        st.success(f"✅ **Approved** (Certainty: {result.confidence:.0%})")
    else:
        st.error(f"❌ **Not Approved** (Certainty: {result.confidence:.0%})")

    st.caption(
        "**Certainty** — How sure the system is based on past loan records."
    )

    # Simple Benchmark Comparison
    st.markdown("**How Your Numbers Compare to Approved Applicants**")
    st.caption(
        "Green arrows mean your number is stronger than the typical approved applicant; red arrows show where you fall short."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Annual Income",
        f"₹{income:,.0f}",
        delta=f"₹{income - result.approved_benchmarks['Income']:+,.0f}",
    )
    k2.metric(
        "Credit Score",
        f"{int(credit_score)}",
        delta=f"{credit_score - result.approved_benchmarks['CreditScore']:+.0f}",
    )
    k3.metric(
        "Debt Share (DTI)",
        f"{debt_ratio:.2f}",
        delta=f"{debt_ratio - result.approved_benchmarks['DebtToIncome']:+.2f}",
        delta_color="inverse",
    )
    k4.metric(
        "Work Years",
        f"{int(employment_years)} yrs",
        delta=f"{employment_years - result.approved_benchmarks['EmploymentYears']:+.1f} yrs",
    )

    # --- Gemini AI Explanation & Next Steps ---
    st.divider()
    st.subheader("2. Why This Happened & What To Do Next")

    if not api_key:
        st.warning(
            "Please add your **Google Gemini API Key** above (or set `GOOGLE_API_KEY` in `.env`) "
            "to see the simple explanation and next steps."
        )
    else:
        with st.spinner("Writing your simple explanation and action plan..."):
            try:
                report = analyze_loan_decision(
                    result=result,
                    api_key=api_key,
                    model_name=MODEL_NAME,
                )

                st.markdown("#### 📋 In Short")
                st.info(report.decision_summary)

                st.markdown("#### 🔎 What Helped & What Hurt")
                impact_badge = {
                    "Positive": "🟢 Helped",
                    "Negative": "🔴 Hurt",
                    "Neutral": "🟡 Neutral",
                }
                for item in report.key_factors:
                    badge = impact_badge.get(item.impact, item.impact)
                    with st.container(border=True):
                        c1, c2 = st.columns([3, 1])
                        c1.markdown(f"**{item.factor}** (`{item.applicant_value}`)")
                        c2.markdown(f"**{badge}**")
                        st.write(item.explanation)

                st.markdown("#### 🏦 How a Bank Sees Your Profile")
                st.write(report.overall_view)

                if result.approved:
                    st.markdown("#### 🚀 Tips to Keep Things Strong")
                else:
                    st.markdown("#### 🛠️ Step-by-Step Plan to Get Approved")

                priority_icon = {"High": "🔥", "Medium": "⚡", "Low": "📌"}
                for idx, step in enumerate(report.action_plan, 1):
                    icon = priority_icon.get(step.priority, "•")
                    with st.container(border=True):
                        st.markdown(
                            f"**{idx}. {icon} [{step.priority} Priority] {step.action_title}**  \n"
                            f"*Time needed: {step.expected_timeline}*"
                        )
                        st.write(step.details)

                st.markdown("#### 🎯 Simple Goals to Aim For")
                for goal in report.target_goals:
                    st.markdown(f"- {goal}")

            except Exception as exc:
                st.error(f"Could not generate AI explanation: {exc}")
