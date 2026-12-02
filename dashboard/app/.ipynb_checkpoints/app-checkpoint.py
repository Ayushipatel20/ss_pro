import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Retail Forecasting")
path = Path(__file__).resolve().parents[2]

df = pd.read_pickle(path / "models/daily_sales.pkl")
model = joblib.load(path / "models/random_forest.pkl")
features = joblib.load(path / "models/feature_columns.pkl")

st.sidebar.title("Retail Dashboard")
page = st.sidebar.selectbox("Select Page", ["Home", "Prediction", "Analysis"])

if page == "Home":
    st.title("Seasonal Retail Sales Forecasting")
    st.metric("Total Sales", int(df["units_sold"].sum()))
    st.metric("Total Products", df["sku"].nunique())
    st.subheader("Daily Sales")
    st.line_chart(df.groupby("date")["units_sold"].sum())


elif page == "Prediction":
    st.title("Sales Prediction")
    category = st.selectbox("Category", df["category"].unique())
    data = df[df["category"] == category]
    sku = st.selectbox("Product", data["sku"].unique())

    if st.button("Predict"):
        product = data[data["sku"] == sku].tail(1)

        X = product.drop(["date", "units_sold"], axis=1)
        X = pd.get_dummies(X, columns=["sku", "category"], drop_first=True)
        X = X.reindex(columns=features, fill_value=0)

        prediction = model.predict(X)
        st.success(f"Predicted Sales: {prediction[0]:.2f} units")

else:

    st.title("Sales Analysis")

    st.subheader("Category Sales")
    st.bar_chart(df.groupby("category")["units_sold"].sum())

    st.subheader("Monthly Sales")
    st.bar_chart(df.groupby("month")["units_sold"].sum())

    st.subheader("Product Sales")
    st.bar_chart(df.groupby("sku")["units_sold"].sum())
