"""
Machine Learning module for the Loan Approval Prediction System.
Handles data loading, Decision Tree training, benchmark computation,
and decision-path extraction for explainable AI analysis.
"""

from dataclasses import dataclass
from typing import Dict, List
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

FEATURE_COLUMNS = ["Income", "CreditScore", "DebtToIncome", "EmploymentYears"]


@dataclass
class PredictionResult:
    approved: bool
    label: str
    confidence: float
    applicant_data: Dict[str, float]
    decision_path: List[str]
    feature_importances: Dict[str, float]
    approved_benchmarks: Dict[str, float]
    rejected_benchmarks: Dict[str, float]
    benchmark_gaps: Dict[str, str]


class LoanApprovalModel:
    """Encapsulates the Decision Tree classifier and explainability utilities."""

    def __init__(self, data_path: str = "loan_data.csv"):
        self.data_path = data_path
        self.df = pd.read_csv(self.data_path)
        self.model = DecisionTreeClassifier(criterion="entropy", random_state=42)
        self.accuracy: float = 0.0
        self.approved_benchmarks: Dict[str, float] = {}
        self.rejected_benchmarks: Dict[str, float] = {}
        self._train()

    def _train(self) -> None:
        X = self.df[FEATURE_COLUMNS]
        y = self.df["Approved"].map({"No": 0, "Yes": 1})

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        self.accuracy = float(accuracy_score(y_test, y_pred))

        approved_df = self.df[self.df["Approved"] == "Yes"][FEATURE_COLUMNS]
        rejected_df = self.df[self.df["Approved"] == "No"][FEATURE_COLUMNS]

        self.approved_benchmarks = {
            col: round(float(approved_df[col].mean()), 4) for col in FEATURE_COLUMNS
        }
        self.rejected_benchmarks = {
            col: round(float(rejected_df[col].mean()), 4) for col in FEATURE_COLUMNS
        }

    def get_feature_importances(self) -> Dict[str, float]:
        return {
            col: round(float(imp), 4)
            for col, imp in zip(FEATURE_COLUMNS, self.model.feature_importances_)
        }

    def _extract_decision_path(self, sample_df: pd.DataFrame) -> List[str]:
        """Extract human-readable split rules traversed by this applicant."""
        tree = self.model.tree_
        node_indicator = self.model.decision_path(sample_df)
        node_indices = node_indicator.indices[
            node_indicator.indptr[0] : node_indicator.indptr[1]
        ]

        rules: List[str] = []
        for node_id in node_indices:
            if tree.children_left[node_id] == tree.children_right[node_id]:
                continue  # Leaf node
            feature_idx = tree.feature[node_id]
            feature_name = FEATURE_COLUMNS[feature_idx]
            threshold = tree.threshold[node_id]
            val = float(sample_df.iloc[0, feature_idx])
            if val <= threshold:
                rules.append(f"{feature_name} ({val}) <= {threshold:.3f}")
            else:
                rules.append(f"{feature_name} ({val}) > {threshold:.3f}")
        return rules

    def _compute_benchmark_gaps(self, applicant_data: Dict[str, float]) -> Dict[str, str]:
        """Compare applicant metrics against the average of approved applicants."""
        gaps: Dict[str, str] = {}

        inc_diff = applicant_data["Income"] - self.approved_benchmarks["Income"]
        gaps["Income"] = (
            f"₹{abs(inc_diff):,.0f} {'above' if inc_diff >= 0 else 'below'} approved avg "
            f"(₹{self.approved_benchmarks['Income']:,.0f})"
        )

        cs_diff = applicant_data["CreditScore"] - self.approved_benchmarks["CreditScore"]
        gaps["CreditScore"] = (
            f"{abs(cs_diff):.0f} pts {'above' if cs_diff >= 0 else 'below'} approved avg "
            f"({self.approved_benchmarks['CreditScore']:.0f})"
        )

        dti_diff = applicant_data["DebtToIncome"] - self.approved_benchmarks["DebtToIncome"]
        gaps["DebtToIncome"] = (
            f"{abs(dti_diff):.2f} {'higher (riskier)' if dti_diff > 0 else 'lower (better)'} "
            f"than approved avg ({self.approved_benchmarks['DebtToIncome']:.2f})"
        )

        emp_diff = applicant_data["EmploymentYears"] - self.approved_benchmarks["EmploymentYears"]
        gaps["EmploymentYears"] = (
            f"{abs(emp_diff):.1f} yrs {'above' if emp_diff >= 0 else 'below'} approved avg "
            f"({self.approved_benchmarks['EmploymentYears']:.1f} yrs)"
        )

        return gaps

    def predict(
        self,
        income: float,
        credit_score: int,
        debt_ratio: float,
        employment_years: int,
    ) -> PredictionResult:
        applicant_data = {
            "Income": float(income),
            "CreditScore": int(credit_score),
            "DebtToIncome": float(debt_ratio),
            "EmploymentYears": int(employment_years),
        }
        sample_df = pd.DataFrame([applicant_data], columns=FEATURE_COLUMNS)
        pred_class = int(self.model.predict(sample_df)[0])
        confidence = float(self.model.predict_proba(sample_df)[0][pred_class])
        approved = pred_class == 1

        return PredictionResult(
            approved=approved,
            label="Approved" if approved else "Not Approved",
            confidence=confidence,
            applicant_data=applicant_data,
            decision_path=self._extract_decision_path(sample_df),
            feature_importances=self.get_feature_importances(),
            approved_benchmarks=self.approved_benchmarks,
            rejected_benchmarks=self.rejected_benchmarks,
            benchmark_gaps=self._compute_benchmark_gaps(applicant_data),
        )
