# 💰 Loan Approval Prediction & AI Advisor

A Streamlit app that predicts whether a loan is likely to be approved, then uses Google Gemini to explain the result in simple language and suggest next steps, with amounts in ₹.

Developed by **Sanjana Bhowmick**.

> **Note:** This is a learning/demo project trained on 30 records. Do not use it for real lending or financial decisions.

## Features

- Approve / not-approve prediction using a scikit-learn Decision Tree
- Comparison of your numbers with the average approved applicant
- Plain-language explanation of what helped and what hurt (Gemini via LangChain)
- Prioritised action plan with timelines and target goals
- Structured AI output validated with Pydantic schemas

## How it works

1. You enter annual income, credit score, debt-to-income (DTI) ratio and years of employment.
2. `model.py` predicts the outcome and extracts the decision path and averages.
3. `llm_analyzer.py` sends these to Gemini, which returns a structured report.
4. `app.py` displays the result.

The prediction comes from the Decision Tree. Gemini only explains it.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `model.py` | Training, prediction, decision path and averages |
| `llm_analyzer.py` | Gemini prompt and response schemas |
| `prediction.ipynb` | Notebook version of the basic model |
| `loan_data.csv` | Training data (30 rows: 19 approved, 11 rejected) |
| `requirements.txt` | Python dependencies |

## Getting started

You need Python 3 and a Google Gemini API key for the AI explanation. The prediction works without a key.

```bash
git clone https://github.com/sanjanabhowmick/Loan-Approval-Prediction-System.git
cd Loan-Approval-Prediction-System

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder (do not commit it):

```
GOOGLE_API_KEY=your_api_key_here
```

You can also paste the key into the app. Then run:

```bash
streamlit run app.py
```

## Input fields

| Field | Range in app | Meaning |
|---|---|---|
| Annual Income (₹) | 0 or more | Yearly income before tax |
| Credit Score | 300–850 | Repayment reliability |
| Debt-to-Income Ratio | 0.00–1.00 | Share of income going to debts/EMIs |
| Employment Years | 0–50 | Years of continuous work |

## Model and limitations

- The model is a `DecisionTreeClassifier` (entropy, `random_state=42`) with an 80/20 train-test split.
- Test accuracy is 100%, but the test set has only 6 rows, so this says little about real-world performance.
- The trained tree has a single rule: **DTI of about 0.30 or lower is approved, otherwise rejected**. Income, credit score and employment years do not affect the prediction.
- The "Certainty" shown reflects the purity of the tree's leaf, not a calibrated probability. With this data it is always 100%.
- The AI explanation may discuss factors that did not affect the decision.
- When AI analysis is used, the entered financial details are sent to Google's Gemini API.

## Future improvements

- Train on a larger, documented dataset
- Use cross-validation and report precision, recall and a confusion matrix
- Limit tree depth and compare with other models
- Add tests and pin dependency versions
