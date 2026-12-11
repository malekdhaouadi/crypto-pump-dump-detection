"""Replay demo. Run: streamlit run app/streamlit_app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pump-and-dump replay", layout="wide")
st.title("Pump-and-dump replay")

ranking_path = Path("results/tables/ranking_demo.csv")
prices_path  = Path("results/tables/replay_demo_prices.csv")

if not ranking_path.exists():
    st.warning("No demo file yet: results/tables/ranking_demo.csv")
    st.stop()

ranking = pd.read_csv(ranking_path).sort_values("score", ascending=False)
st.subheader("Candidate ranking at tau - 1h")
st.dataframe(ranking.head(30), use_container_width=True)

if prices_path.exists():
    prices = pd.read_csv(prices_path, parse_dates=["ts"])
    st.subheader("Price path")
    st.line_chart(prices.set_index("ts")[["price"]])