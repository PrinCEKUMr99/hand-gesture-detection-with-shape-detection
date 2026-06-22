import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Tender Risk Detection System",
    layout="wide"
)

# Load data
uploaded_file = st.file_uploader(
    "Upload Tender CSV",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("data/tenders.csv")

# Winner frequency
winner_count = df["winner"].value_counts()

# Risk calculation
risk_scores = []

for _, row in df.iterrows():

    risk = 0

    # Low competition
    if row["bidders"] <= 1:
        risk += 40

    # Repeated winner
    if winner_count[row["winner"]] >= 3:
        risk += 30

    # Award very close to estimate
    diff = abs(
        row["estimated_cost"] -
        row["awarded_cost"]
    ) / row["estimated_cost"]

    if diff < 0.02:
        risk += 30

    risk_scores.append(risk)

df["risk_score"] = risk_scores

# Risk level
def risk_label(score):
    if score >= 80:
        return "🔴 High"
    elif score >= 40:
        return "🟡 Medium"
    else:
        return "🟢 Low"

df["risk_level"] = df["risk_score"].apply(risk_label)

# Header
st.title("🚨 Tender Risk Detection System")

# KPIs
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Tenders", len(df))
col2.metric("Departments", df["department"].nunique())
col3.metric("Companies", df["winner"].nunique())
col4.metric(
    "High Risk Tenders",
    len(df[df["risk_score"] >= 80])
)

st.divider()

# Winner chart
st.subheader("Winner Concentration")

fig, ax = plt.subplots()
winner_count.plot(kind="bar", ax=ax)

st.pyplot(fig)

st.divider()

# High Risk Alerts
st.subheader("🚨 High Risk Tenders")

high_risk = df[df["risk_score"] >= 80]

st.dataframe(
    high_risk[
        [
            "tender_id",
            "winner",
            "bidders",
            "risk_score",
            "risk_level"
        ]
    ]
)

st.divider()

# Full dataset
st.subheader("All Tender Records")

st.dataframe(df)