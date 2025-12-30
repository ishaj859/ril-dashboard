import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Reliance RPT Dashboard", layout="wide")

data = {
    "Year": [2020, 2021, 2022, 2023, 2024],
    "RPT_Sales": [105200, 110500, 115300, 120800, 210800],
    "PAT": [39000, 46000, 61000, 74000, 79000],
    "CFO": [58000, 52000, 48000, 51000, 46000],
    "Receivables": [78000, 92000, 110000, 145000, 190000],
    "Revenue": [659000, 720000, 792000, 875000, 925000],
    "COGS": [510000, 570000, 645000, 730000, 800000]
}

df = pd.DataFrame(data)

df["CFO_PAT"] = df["CFO"] / df["PAT"]
df["Receivable_Days"] = (df["Receivables"] / df["Revenue"]) * 365
df["Gross_Margin"] = (df["Revenue"] - df["COGS"]) / df["Revenue"]

df["Z"] = (df["RPT_Sales"] - df["RPT_Sales"].mean()) / df["RPT_Sales"].std()

model = IsolationForest(contamination=0.2)
df["Anomaly"] = model.fit_predict(df[["RPT_Sales"]])

def risk(row):
    score = 0
    if row["CFO_PAT"] < 0.8: score += 3
    if row["Receivable_Days"] > 90: score += 2
    if row["Gross_Margin"] < df["Gross_Margin"].mean(): score += 2
    if row["Z"] > 2 or row["Anomaly"] == -1: score += 3
    return score

df["Risk_Score"] = df.apply(risk, axis=1)
df["Risk_Level"] = df["Risk_Score"].apply(
    lambda x: "High" if x >= 7 else "Medium" if x >= 4 else "Low"
)

st.title("AI-Based Forensic Dashboard")
st.subheader("Reliance Industries Limited")

st.dataframe(df)

st.subheader("RPT Trend")
st.line_chart(df.set_index("Year")["RPT_Sales"])

st.subheader("High Risk Years")
st.dataframe(df[df["Risk_Level"] == "High"])
