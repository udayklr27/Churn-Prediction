"""
Step 10 + 11: Customer Churn Prediction & Retention Dashboard (Streamlit)

Run:  streamlit run app/app.py
(Pehle ek baar `python src/train.py` chalana zaruri hai)
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import add_features, get_Xy  # noqa: E402
from src.retention import SEGMENT_PLAYBOOK, recommend_actions, risk_level  # noqa: E402

st.set_page_config(page_title="Churn Prediction & Retention", page_icon="📉", layout="wide")

BLUE, RED, GREEN, ORANGE = "#4C78A8", "#E45756", "#54A24B", "#F58518"
RISK_COLORS = {"Low": GREEN, "Medium": ORANGE, "High": RED}
TENURE_ORDER = ["0-12m", "13-24m", "25-48m", "49-72m", "73m+"]


# ------------------------------------------------------------------ loading
@st.cache_data
def load_scored():
    return pd.read_csv(ROOT / "data" / "scored_customers.csv")


@st.cache_data
def load_meta():
    return json.loads((ROOT / "models" / "metadata.json").read_text())


@st.cache_data
def load_shap():
    return (
        pd.read_csv(ROOT / "reports" / "shap_grouped_importance.csv"),
        pd.read_csv(ROOT / "reports" / "shap_feature_importance.csv"),
    )


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "churn_model.pkl")


if not (ROOT / "models" / "churn_model.pkl").exists() or not (ROOT / "data" / "scored_customers.csv").exists():
    st.error("Model nahi mila. Pehle terminal me `python src/train.py` chalao, phir dashboard dobara kholo.")
    st.stop()

df_all = load_scored()
meta = load_meta()
THR = meta["threshold"]


def pct(x):
    return f"{x:.1%}"


def churn_rate_by(df, col, order=None):
    s = df.groupby(col)["Churn"].mean().mul(100).rename("Churn rate (%)").reset_index()
    if order:
        s[col] = pd.Categorical(s[col], categories=order, ordered=True)
        s = s.sort_values(col)
    return s


# ------------------------------------------------------------------ sidebar
st.sidebar.title("📉 Churn Dashboard")
page = st.sidebar.radio(
    "Page",
    ["Overview", "Explore Data", "Churn Factors", "Predict a Customer", "High-Risk Customers", "Retention Playbook"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
contracts = st.sidebar.multiselect("Contract", sorted(df_all["Contract"].unique()), default=sorted(df_all["Contract"].unique()))
internet = st.sidebar.multiselect("Internet service", sorted(df_all["InternetService"].unique()), default=sorted(df_all["InternetService"].unique()))
payments = st.sidebar.multiselect("Payment method", sorted(df_all["PaymentMethod"].unique()), default=sorted(df_all["PaymentMethod"].unique()))
t_min, t_max = int(df_all["tenure"].min()), int(df_all["tenure"].max())
tenure_range = st.sidebar.slider("Tenure (months)", t_min, t_max, (t_min, t_max))

df = df_all[
    df_all["Contract"].isin(contracts)
    & df_all["InternetService"].isin(internet)
    & df_all["PaymentMethod"].isin(payments)
    & df_all["tenure"].between(*tenure_range)
]
st.sidebar.caption(f"{len(df):,} of {len(df_all):,} customers selected")
st.sidebar.markdown("---")
st.sidebar.caption(f"Model: **{meta['best_model']}** (calibrated)  \nROC-AUC: **{meta['test_metrics_tuned_threshold']['roc_auc']:.3f}**")

pages_needing_data = {"Overview", "Explore Data", "High-Risk Customers", "Retention Playbook"}
if page in pages_needing_data and df.empty:
    st.warning("Selected filters ke liye koi customer nahi mila. Sidebar ke filters badlo.")
    st.stop()

# ------------------------------------------------------------------ pages
if page == "Overview":
    st.title("Customer Churn Prediction & Retention Dashboard")
    st.caption("Kaun customer chhod ke ja sakta hai, kyun, aur ise rokne ke liye kya karein.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Actual churn rate", pct(df["Churn"].mean()))
    c3.metric("Avg monthly bill", f"${df['MonthlyCharges'].mean():,.2f}")
    c4.metric("High-risk customers", f"{(df['risk_level'] == 'High').sum():,}")
    c5.metric("Expected monthly revenue loss", f"${df['revenue_at_risk'].sum():,.0f}")

    left, right = st.columns(2)
    with left:
        fig = px.bar(churn_rate_by(df, "Contract"), x="Contract", y="Churn rate (%)", text_auto=".1f",
                     title="Churn rate by contract type", color_discrete_sequence=[BLUE])
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(churn_rate_by(df, "tenure_group", TENURE_ORDER), x="tenure_group", y="Churn rate (%)",
                     text_auto=".1f", title="Churn rate by tenure group", color_discrete_sequence=[BLUE])
        fig.update_xaxes(title="Tenure group")
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        rc = df["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).reset_index()
        rc.columns = ["Risk level", "Customers"]
        fig = px.bar(rc, x="Risk level", y="Customers", color="Risk level", text_auto=True,
                     color_discrete_map=RISK_COLORS, title="Customers by predicted risk level")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(churn_rate_by(df, "InternetService"), x="InternetService", y="Churn rate (%)",
                     text_auto=".1f", title="Churn rate by internet service", color_discrete_sequence=[BLUE])
        st.plotly_chart(fig, width="stretch")

    with st.expander("Model performance (test set)"):
        t = meta["test_metrics_tuned_threshold"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
        m2.metric("Recall", pct(t["recall"]))
        m3.metric("Precision", pct(t["precision"]))
        m4.metric("F1", f"{t['f1']:.3f}")
        m5.metric("Decision threshold", f"{t['threshold']:.2f}")
        st.caption(
            "Accuracy ki jagah Recall/ROC-AUC dekhte hain kyunki data imbalanced hai. Threshold ko recall ki taraf "
            "tune kiya gaya hai: churner ko miss karna, ek extra retention offer dene se zyada mehenga padta hai."
        )
        comp = pd.DataFrame(meta["model_comparison"])[["model", "cv_roc_auc", "roc_auc", "recall", "precision", "f1"]]
        comp.columns = ["Model", "CV ROC-AUC", "Test ROC-AUC", "Recall@0.5", "Precision@0.5", "F1@0.5"]
        st.dataframe(comp.round(3), width="stretch", hide_index=True)
        st.image(str(ROOT / "reports" / "confusion_pr.png"))

elif page == "Explore Data":
    st.title("Explore Data")
    cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling",
                "SeniorCitizen", "Partner", "Dependents", "StreamingTV", "is_autopay", "tenure_group"]
    col = st.selectbox("Kis feature ke hisaab se churn dekhna hai?", cat_cols)
    order = TENURE_ORDER if col == "tenure_group" else None
    data = churn_rate_by(df, col, order)
    fig = px.bar(data, x=col, y="Churn rate (%)", text_auto=".1f", color_discrete_sequence=[BLUE],
                 title=f"Churn rate by {col}")
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        d = df.assign(Status=df["Churn"].map({0: "Stay", 1: "Churn"}))
        fig = px.histogram(d, x="tenure", color="Status", nbins=36, barmode="stack",
                           color_discrete_map={"Stay": BLUE, "Churn": RED}, title="Tenure distribution")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.box(d, x="Status", y="MonthlyCharges", color="Status",
                     color_discrete_map={"Stay": BLUE, "Churn": RED}, title="Monthly charges: Stay vs Churn")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

    heat = df.pivot_table(index="Contract", columns="tenure_group", values="Churn", aggfunc="mean")
    heat = heat.reindex(columns=[c for c in TENURE_ORDER if c in heat.columns]) * 100
    fig = px.imshow(heat, text_auto=".0f", color_continuous_scale="Reds", aspect="auto",
                    title="Churn rate (%) - Contract x Tenure group")
    st.plotly_chart(fig, width="stretch")

elif page == "Churn Factors":
    st.title("Key Churn Factors")
    st.caption("SHAP values se pata chalta hai ki model ke hisaab se kaun se features churn ko sabse zyada affect karte hain.")
    grouped, detail = load_shap()

    left, right = st.columns([3, 2])
    with left:
        top = grouped.head(12).iloc[::-1]
        fig = px.bar(top, x="mean_abs_shap", y="original_feature", orientation="h",
                     title="Top churn drivers (mean |SHAP|)", color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Importance", yaxis_title="")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Sabse strong signals")
        d = detail.head(10)[["feature", "direction"]].copy()
        d["icon"] = d["direction"].map({"increases churn": "🔺", "reduces churn": "🔻"})
        for _, r in d.iterrows():
            st.markdown(f"{r['icon']} **{r['feature']}** - {r['direction']}")
    with st.expander("SHAP summary plot (detailed)"):
        st.image(str(ROOT / "reports" / "shap_summary.png"))
        st.caption("Laal = feature ki value high, neela = low. Dot jitna right me, churn utna zyada likely.")

    st.subheader("Data ke hisaab se numbers")
    a = df_all
    m2m = a.loc[a["Contract"] == "Month-to-month", "Churn"].mean()
    two = a.loc[a["Contract"] == "Two year", "Churn"].mean()
    new = a.loc[a["tenure"] <= 12, "Churn"].mean()
    fib = a.loc[a["InternetService"] == "Fiber optic", "Churn"].mean()
    ech = a.loc[a["PaymentMethod"] == "Electronic check", "Churn"].mean()
    nts = a.loc[(a["InternetService"] != "No") & (a["TechSupport"] == "No"), "Churn"].mean()
    ts = a.loc[a["TechSupport"] == "Yes", "Churn"].mean()
    st.markdown(
        f"- Month-to-month churn **{pct(m2m)}** vs two-year contract **{pct(two)}**\n"
        f"- Pehle 12 mahine ke customers ka churn **{pct(new)}**\n"
        f"- Fiber optic customers ka churn **{pct(fib)}**\n"
        f"- Electronic check payers ka churn **{pct(ech)}**\n"
        f"- Tech Support na lene walo ka churn **{pct(nts)}** vs lene walo ka **{pct(ts)}**"
    )

elif page == "Predict a Customer":
    st.title("Predict a Customer")
    st.caption("Customer ki details bharo, model churn probability aur retention actions batayega.")
    model = load_model()

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 0, 72, 6)
        with c2:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                      "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 75.0, 0.5)
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multi = st.selectbox("Multiple lines", ["No", "Yes"])
        with c3:
            net = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            sec = st.selectbox("Online security", ["No", "Yes"])
            backup = st.selectbox("Online backup", ["No", "Yes"])
            prot = st.selectbox("Device protection", ["No", "Yes"])
            tech = st.selectbox("Tech support", ["No", "Yes"])
            tv = st.selectbox("Streaming TV", ["No", "Yes"])
            movies = st.selectbox("Streaming movies", ["No", "Yes"])
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        no_net = net == "No"
        row = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone,
            "MultipleLines": "No phone service" if phone == "No" else multi,
            "InternetService": net,
            "OnlineSecurity": "No internet service" if no_net else sec,
            "OnlineBackup": "No internet service" if no_net else backup,
            "DeviceProtection": "No internet service" if no_net else prot,
            "TechSupport": "No internet service" if no_net else tech,
            "StreamingTV": "No internet service" if no_net else tv,
            "StreamingMovies": "No internet service" if no_net else movies,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
        }
        X, _ = get_Xy(add_features(pd.DataFrame([row])))
        proba = float(model.predict_proba(X)[0, 1])
        level = risk_level(proba, THR)

        left, right = st.columns([1, 1])
        with left:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=proba * 100, number={"suffix": "%"},
                title={"text": f"Churn probability - {level} risk"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": RISK_COLORS[level]},
                       "steps": [{"range": [0, THR * 100], "color": "#E8F4E8"},
                                 {"range": [THR * 100, 50], "color": "#FDF0DC"},
                                 {"range": [50, 100], "color": "#FBE3E3"}]},
            ))
            fig.update_layout(height=320, margin=dict(t=60, b=10))
            st.plotly_chart(fig, width="stretch")
            st.metric("Expected monthly revenue loss", f"${proba * monthly:,.2f}")
        with right:
            st.subheader("Recommended retention actions")
            if level == "Low":
                st.success("Low risk customer. Sirf loyalty / engagement maintain karo.")
            for a in recommend_actions(row):
                st.markdown(f"- {a}")
            if level != "Low":
                st.info("Actions rule-based hain (Retention Playbook page dekho), model sirf risk batata hai.")

elif page == "High-Risk Customers":
    st.title("High-Risk Customers")
    c1, c2, c3 = st.columns(3)
    levels = c1.multiselect("Risk level", ["High", "Medium", "Low"], default=["High"])
    min_p = c2.slider("Minimum churn probability", 0.0, 1.0, 0.5, 0.05)
    top_n = c3.number_input("Show top N", min_value=10, max_value=5000, value=200, step=10)

    sel = df[df["risk_level"].isin(levels) & (df["churn_proba"] >= min_p)]
    sel = sel.sort_values("revenue_at_risk", ascending=False).head(int(top_n))
    k1, k2, k3 = st.columns(3)
    k1.metric("Customers listed", f"{len(sel):,}")
    k2.metric("Monthly revenue at risk", f"${sel['revenue_at_risk'].sum():,.0f}")
    k3.metric("Avg churn probability", pct(sel["churn_proba"].mean()) if len(sel) else "-")

    cols = ["customerID", "tenure", "Contract", "InternetService", "PaymentMethod", "MonthlyCharges",
            "churn_proba", "risk_level", "revenue_at_risk", "recommended_action"]
    st.dataframe(
        sel[cols], width="stretch", hide_index=True,
        column_config={
            "churn_proba": st.column_config.ProgressColumn("Churn probability", min_value=0.0, max_value=1.0, format="%.2f"),
            "MonthlyCharges": st.column_config.NumberColumn("Monthly bill", format="$%.2f"),
            "revenue_at_risk": st.column_config.NumberColumn("Revenue at risk", format="$%.2f"),
            "recommended_action": "Suggested first action",
        },
    )
    st.download_button("Download as CSV", sel[cols].to_csv(index=False).encode(), "high_risk_customers.csv", "text/csv")
    st.caption("Probabilities out-of-fold hain (har customer ka score us model se aaya jisne use training me nahi dekha).")

else:  # Retention Playbook
    st.title("Retention Playbook")
    st.caption("Insights ko actions me badlo: kis segment ke liye kya strategy.")

    masks = {
        "Month-to-month contract": df["Contract"] == "Month-to-month",
        "Naye customers (0-12 months)": df["tenure"] <= 12,
        "Fiber optic + high bill": (df["InternetService"] == "Fiber optic") & (df["MonthlyCharges"] >= 80),
        "Electronic check payers": df["PaymentMethod"] == "Electronic check",
        "No Tech Support / Online Security": (df["InternetService"] != "No")
        & ((df["TechSupport"] == "No") | (df["OnlineSecurity"] == "No")),
        "Senior citizens": df["SeniorCitizen"] == "Yes",
    }
    rows = []
    for seg, m in masks.items():
        s = df[m]
        rows.append({
            "Segment": seg, "Customers": len(s),
            "Churn rate": s["Churn"].mean() if len(s) else float("nan"),
            "Expected monthly loss ($)": s["revenue_at_risk"].sum(),
        })
    seg = pd.DataFrame(rows).merge(SEGMENT_PLAYBOOK[["Segment", "Retention strategy"]], on="Segment")
    st.dataframe(
        seg, width="stretch", hide_index=True,
        column_config={
            "Churn rate": st.column_config.NumberColumn(format="percent"),
            "Expected monthly loss ($)": st.column_config.NumberColumn(format="$%.0f"),
        },
    )

    st.subheader("Campaign ROI simulator")
    st.caption("Maan lo hum risky customers ko offer dete hain. Neeche ke assumptions badal ke dekho kitna fayda hoga.")
    c1, c2, c3, c4 = st.columns(4)
    target = c1.selectbox("Target group", ["High risk only", "Medium + High risk"])
    success = c2.slider("Offer success rate", 5, 60, 25, 5, format="%d%%") / 100
    cost = c3.number_input("Cost per customer ($)", min_value=0.0, value=15.0, step=1.0)
    months = c4.slider("Months of revenue saved", 1, 24, 12)

    lv = ["High"] if target == "High risk only" else ["High", "Medium"]
    t = df[df["risk_level"].isin(lv)]
    exp_churners = t["churn_proba"].sum()
    saved_customers = exp_churners * success
    revenue_saved = (t["churn_proba"] * t["MonthlyCharges"]).sum() * success * months
    campaign_cost = len(t) * cost
    net = revenue_saved - campaign_cost

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers targeted", f"{len(t):,}")
    k2.metric("Customers saved (expected)", f"{saved_customers:,.0f}")
    k3.metric("Revenue saved", f"${revenue_saved:,.0f}")
    k4.metric("Net benefit", f"${net:,.0f}", delta=f"ROI {net / campaign_cost:.0%}" if campaign_cost else None)
    st.caption("Ye ek estimate hai: success rate, cost aur months aapke assumptions hain, model ki prediction nahi.")
