import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="DemandCast",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# LOAD MODEL AND DATA
# -----------------------------

@st.cache_resource
def load_model():
    return joblib.load("xgb_model.pkl")

@st.cache_data
def load_inventory():
    return pd.read_csv("inventory_recommendations.csv")

try:
    model = load_model()
    inventory_df = load_inventory()
except FileNotFoundError as e:
    st.error(f"Required file not found: {e}")
    st.info("Check that your model and CSV files are in the same folder as app.py.")
    st.stop()

# -----------------------------
# HEADER
# -----------------------------

st.title("📊 DemandCast")
st.subheader("Sales Forecasting & Inventory Recommendation System")

st.write(
    "DemandCast uses machine learning to help businesses "
    "understand product demand and plan inventory."
)

st.divider()

# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.header("Dashboard Filters")

stores = sorted(inventory_df["store_nbr"].unique())
families = sorted(inventory_df["family"].unique())

selected_store = st.sidebar.selectbox(
    "Select Store",
    stores
)

selected_family = st.sidebar.selectbox(
    "Select Product Family",
    families
)

# -----------------------------
# FILTER DATA
# -----------------------------

filtered_df = inventory_df[
    (inventory_df["store_nbr"] == selected_store) &
    (inventory_df["family"] == selected_family)
]

if filtered_df.empty:
    st.warning("No data available for this selection.")
    st.stop()

# -----------------------------
# KEY METRICS
# -----------------------------

avg_demand = filtered_df["avg_daily_demand"].iloc[0]
total_demand = filtered_df["total_predicted_demand"].iloc[0]
recommended_stock = filtered_df["recommended_stock"].iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Daily Demand",
    f"{avg_demand:,.0f}"
)

col2.metric(
    "Total Predicted Demand (30 Days)",
    f"{total_demand:,.0f}"
)

col3.metric(
    "Recommended Stock (7 Days)",
    f"{recommended_stock:,.0f}"
)

st.divider()

# -----------------------------
# INVENTORY RECOMMENDATION
# -----------------------------

st.header("📦 Inventory Recommendation")

st.success(
    f"Recommended stock for Store {selected_store} "
    f"and {selected_family}: {recommended_stock:,.0f} units"
)

st.write(
    "This recommendation uses average daily predicted demand "
    "for 7 days, with an additional 10% safety stock."
)

# -----------------------------
# INVENTORY TABLE
# -----------------------------

st.header("Inventory Details")

st.dataframe(
    filtered_df,
    use_container_width=True
)

# -----------------------------
# ALL STORE INVENTORY
# -----------------------------

st.header("📋 Complete Inventory Summary")

st.dataframe(
    inventory_df,
    use_container_width=True
)

# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "DemandCast | Machine Learning Sales Forecasting Project"
)

st.caption(
    "Developed using Python, XGBoost, Pandas and Streamlit"
)
