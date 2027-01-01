"""
LangChain + Google Gemini integration for simple, everyday-language
loan decision analysis and step-by-step improvement advice.
"""

import os
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from model import PredictionResult


class FactorAnalysis(BaseModel):
    """Simple breakdown of how one financial detail affected the decision."""

    factor: str = Field(
        description="Simple name of the detail (e.g., Yearly Income, Credit Score, Existing Debt, Work Experience)."
    )
    applicant_value: str = Field(
        description="The applicant's value (use ₹ for money)."
    )
    impact: Literal["Positive", "Negative", "Neutral"] = Field(
        description="Whether this detail helped, hurt, or had little effect."
    )
    explanation: str = Field(
        description="1–2 short, super-simple sentences explaining why this helped or hurt, with zero banking jargon."
    )


class ImprovementStep(BaseModel):
    """A single simple, practical step the applicant can take."""

    priority: Literal["High", "Medium", "Low"] = Field(
        description="How important it is to do this first."
    )
    action_title: str = Field(
        description="Short, easy-to-understand title of what to do."
    )
    details: str = Field(
        description="Clear, everyday advice on how to do it. Avoid complex financial words."
    )
    expected_timeline: str = Field(
        description="Simple timeframe (e.g., '3 to 6 months')."
    )


class LoanAnalysisReport(BaseModel):
    """Simple loan decision explanation and action plan returned by Gemini."""

    decision_summary: str = Field(
        description="2–3 short, friendly sentences explaining in plain English why the loan was approved or not approved."
    )
    key_factors: List[FactorAnalysis] = Field(
        description="Simple breakdown covering Yearly Income, Credit Score, Existing Debt (DTI), and Work Experience."
    )
    overall_view: str = Field(
        description="2–3 simple sentences summarizing how safe or risky it looks for a bank to lend right now."
    )
    action_plan: List[ImprovementStep] = Field(
        description=(
            "If not approved: simple steps to fix the problem and get approved next time. "
            "If approved: simple tips to keep finances healthy and get better loan terms."
        )
    )
    target_goals: List[str] = Field(
        description="3–4 clear, simple number goals tailored to the applicant (use ₹ for money)."
    )


SYSTEM_PROMPT = """You are a friendly, helpful money advisor talking to a regular person who has no background in banking or finance.
Your job is to explain why their loan was approved or not approved, and give them simple, practical next steps.

Strict Writing Rules:
1. Use the simplest everyday English possible—write like you are explaining to a friend or family member.
2. NEVER use heavy financial or technical jargon (avoid words like "APR", "amortization", "creditworthiness", "decision tree", "feature importance", "benchmark", "remediation", "debt-to-income threshold", or "risk profile").
3. Instead of "DTI ratio", say "share of income going to existing debts/EMIs".
4. Always use Indian Rupees (₹) for all money amounts.
5. Base your advice on the exact numbers provided—never make up numbers.
6. Keep every sentence short, clear, encouraging, and easy to act on."""

HUMAN_PROMPT = """Explain the following loan check in the simplest possible language:

=== RESULT ===
Decision: {decision}
Confidence: {confidence}
Main Rule That Decided This:
{decision_path}

=== APPLICANT DETAILS ===
- Yearly Income: ₹{income:,.0f}
- Credit Score: {credit_score}
- Share of Income Going to Debt (DTI): {dti:.2f} ({dti_pct:.0f}% of income)
- Years of Work Experience: {employment_years} years

=== TYPICAL NUMBERS FROM PAST APPLICATIONS ===
- Yearly Income: Approved avg = ₹{app_income:,.0f} | Not Approved avg = ₹{rej_income:,.0f} | Difference: {gap_income}
- Credit Score: Approved avg = {app_cs:.0f} | Not Approved avg = {rej_cs:.0f} | Difference: {gap_cs}
- Share of Income Going to Debt: Approved avg = {app_dti:.2f} | Not Approved avg = {rej_dti:.2f} | Difference: {gap_dti}
- Work Experience: Approved avg = {app_emp:.1f} yrs | Not Approved avg = {rej_emp:.1f} yrs | Difference: {gap_emp}

Generate a super simple, jargon-free explanation and step-by-step plan."""


def analyze_loan_decision(
    result: PredictionResult,
    api_key: Optional[str] = None,
    model_name: str = "gemini-3.5-flash-lite",
) -> LoanAnalysisReport:
    """
    Invoke Google Gemini via LangChain to generate a plain-language explanation
    and improvement plan for the given PredictionResult.
    """
    resolved_key = (api_key or os.getenv("GOOGLE_API_KEY", "")).strip()
    if not resolved_key:
        raise ValueError(
            "Google Gemini API key not found. Please set GOOGLE_API_KEY in your .env file "
            "or enter it on the page."
        )

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=resolved_key,
    )

    structured_llm = llm.with_structured_output(LoanAnalysisReport)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )

    chain = prompt | structured_llm

    decision_path_str = (
        "\n".join(f"  {i + 1}. {rule}" for i, rule in enumerate(result.decision_path))
        if result.decision_path
        else "  (Direct result)"
    )

    payload = {
        "decision": result.label,
        "confidence": f"{result.confidence:.0%}",
        "decision_path": decision_path_str,
        "income": result.applicant_data["Income"],
        "credit_score": result.applicant_data["CreditScore"],
        "dti": result.applicant_data["DebtToIncome"],
        "dti_pct": result.applicant_data["DebtToIncome"] * 100,
        "employment_years": result.applicant_data["EmploymentYears"],
        "app_income": result.approved_benchmarks["Income"],
        "rej_income": result.rejected_benchmarks["Income"],
        "gap_income": result.benchmark_gaps["Income"],
        "app_cs": result.approved_benchmarks["CreditScore"],
        "rej_cs": result.rejected_benchmarks["CreditScore"],
        "gap_cs": result.benchmark_gaps["CreditScore"],
        "app_dti": result.approved_benchmarks["DebtToIncome"],
        "rej_dti": result.rejected_benchmarks["DebtToIncome"],
        "gap_dti": result.benchmark_gaps["DebtToIncome"],
        "app_emp": result.approved_benchmarks["EmploymentYears"],
        "rej_emp": result.rejected_benchmarks["EmploymentYears"],
        "gap_emp": result.benchmark_gaps["EmploymentYears"],
    }

    return chain.invoke(payload)
