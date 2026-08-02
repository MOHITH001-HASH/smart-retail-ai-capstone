"""Run with: streamlit run dashboard.py

Set SMART_RETAIL_DB_PATH to the SQLite database created by the FastAPI service.
"""
import os
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Smart Retail Dashboard", layout="wide")
st.title("Smart Retail AI Dashboard")

db_path = Path(os.getenv("SMART_RETAIL_DB_PATH", "data/retail.db"))
if not db_path.exists():
    st.warning("No event database found. Send requests to the FastAPI API first.")
    st.stop()

with sqlite3.connect(db_path) as conn:
    events = pd.read_sql_query("SELECT kind, label, confidence, created_at FROM events", conn)
    feedback = pd.read_sql_query("SELECT session_id, variant, rating, created_at FROM chatbot_feedback", conn)

if events.empty:
    st.info("No predictions logged yet.")
    st.stop()

events["created_at"] = pd.to_datetime(events["created_at"])
col1, col2, col3 = st.columns(3)
col1.metric("Total AI events", len(events))
col2.metric("Average confidence", f"{events.confidence.mean():.1%}")
col3.metric("Negative reviews", int(((events.kind == "sentiment") & (events.label == "negative")).sum()))

left, right = st.columns(2)
with left:
    st.plotly_chart(px.bar(events.groupby(["kind", "label"]).size().reset_index(name="count"), x="label", y="count", color="kind", barmode="group", title="Predictions by module"), use_container_width=True)
with right:
    daily = events.groupby([events.created_at.dt.date, "kind"]).size().reset_index(name="count")
    st.plotly_chart(px.line(daily, x="created_at", y="count", color="kind", markers=True, title="Daily event trend"), use_container_width=True)

st.subheader("Monitoring: low-confidence predictions")
st.dataframe(events[events.confidence < 0.60].sort_values("created_at", ascending=False), use_container_width=True)

st.subheader("Chatbot A/B feedback")
if feedback.empty:
    st.info("No chatbot ratings logged yet.")
else:
    st.plotly_chart(px.bar(feedback.groupby("variant").rating.mean().reset_index(), x="variant", y="rating", range_y=[0, 5], title="Average rating by response variant"), use_container_width=True)
