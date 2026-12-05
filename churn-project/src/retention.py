"""
Step 11: Retention strategies.
Model ki probability + customer ki profile dekh kar rule-based actions suggest karta hai.
"""
import pandas as pd


def risk_level(p: float, threshold: float) -> str:
    """Calibrated churn probability -> Low / Medium / High."""
    if p >= 0.5:
        return "High"
    if p >= threshold:
        return "Medium"
    return "Low"


def recommend_actions(row) -> list:
    """Ek customer (dict / Series) ke liye retention actions ki list."""
    actions = []
    contract = row["Contract"]
    internet = row["InternetService"]

    if contract == "Month-to-month":
        actions.append("Offer 1-year / 2-year contract with a discount (e.g. 10-15% off)")
    if row["tenure"] <= 12:
        actions.append("Onboarding call + welcome offer in the first year")
    if internet == "Fiber optic" and row["MonthlyCharges"] >= 80:
        actions.append("Price review: bundle or loyalty discount on the fiber plan")
    if row["PaymentMethod"] == "Electronic check":
        actions.append("Offer a small bill credit for switching to auto-pay")
    if internet != "No" and row["TechSupport"] == "No":
        actions.append("Free 3-month Tech Support trial")
    if internet != "No" and row["OnlineSecurity"] == "No":
        actions.append("Free 3-month Online Security add-on")
    if row["SeniorCitizen"] == "Yes":
        actions.append("Senior-friendly plan + dedicated support line")

    if not actions:
        actions.append("Loyalty reward / thank-you message to keep engagement high")
    return actions


def primary_action(row) -> str:
    return recommend_actions(row)[0]


SEGMENT_PLAYBOOK = pd.DataFrame(
    [
        ("Month-to-month contract", "Sabse zyada churn", "Long-term contract + discount (1-2 saal)"),
        ("Naye customers (0-12 months)", "Early-life churn", "Onboarding calls, welcome offers, 90-day check-in"),
        ("Fiber optic + high bill", "Price-sensitive", "Loyalty discount, bundle pricing, speed/price review"),
        ("Electronic check payers", "Payment friction", "Auto-pay incentive (bill credit)"),
        ("No Tech Support / Online Security", "Low engagement with services", "Free 3-month trial of add-ons"),
        ("Senior citizens", "Support needs", "Simple plan, dedicated helpline"),
    ],
    columns=["Segment", "Problem", "Retention strategy"],
)
