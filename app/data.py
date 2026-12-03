"""data.py - every file the app reads, cached so pages load instantly."""
import json, os, sys
import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import history  # noqa: E402


def _json(name, default=None):
    p = os.path.join(DATA, name)
    return json.load(open(p)) if os.path.exists(p) else default


def _mtime(name):
    p = os.path.join(DATA, name)
    return os.path.getmtime(p) if os.path.exists(p) else 0


@st.cache_data
def meta(_t=None):
    return _json("meta.json", {})


@st.cache_data
def all_predictions(_t=None):
    return history.predictions(latest_only=False)


@st.cache_data
def latest_predictions(_t=None):
    return history.predictions(latest_only=True)


@st.cache_data
def graded(_t=None):
    return history.graded()


@st.cache_data
def features(_t=None):
    return pd.read_parquet(os.path.join(DATA, "features.parquet"))


@st.cache_data
def ratings_weekly(_t=None):
    return pd.read_csv(os.path.join(DATA, "team_ratings_weekly.csv"))


@st.cache_data
def experiments(_t=None):
    return _json("experiments.json", {"rows": []})


@st.cache_data
def backtest(_t=None):
    return _json("backtest_summary.json", {})


@st.cache_data
def thresholds(_t=None):
    return _json("threshold_results.json", {})


@st.cache_data
def win_rate_by_price(_t=None):
    p = os.path.join(DATA, "win_rate_by_price.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


@st.cache_data
def optional_csv(name, _t=None):
    p = os.path.join(DATA, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def stamp():
    """Changes whenever the pipeline writes new data, so cached results refresh automatically."""
    return max(_mtime(n) for n in ["history.db", "meta.json", "features.parquet", "backtest_summary.json"])
