"""Shared Streamlit UI helpers and cached data access."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import ROOT

CSS_PATH = ROOT / "assets" / "styles.css"


def load_css() -> None:
    """Inject the project design system."""
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def kpi_card(label: str, value: str, help_text: str = "", accent: str = "#1F4E79") -> None:
    """Render a compact KPI card with an optional native tooltip."""
    st.markdown(
        f'''
        <div class="kpi-card" title="{help_text}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{accent}">{value}</div>
        </div>
        ''',
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section-title">{title}</div>'
        + (f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""),
        unsafe_allow_html=True,
    )


def insight(text: str) -> None:
    st.markdown(f'<div class="insight-box"><b>Automated insight</b><br>{text}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note-box">{text}</div>', unsafe_allow_html=True)


def risk_badge(risk: str) -> str:
    color = {"High Risk": "#D64550", "Medium Risk": "#E8A33D", "Low Risk": "#2E9E7B"}.get(
        risk, "#5C6B73"
    )
    return f'<span class="badge" style="background:{color}20;color:{color};border-color:{color}55">{risk}</span>'


def plot(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def empty_state(message: str = "No customers match the current filters.") -> None:
    st.markdown(f'<div class="empty-state">{message}</div>', unsafe_allow_html=True)


def download_csv(df: pd.DataFrame, filename: str, label: str = "Download filtered results") -> None:
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        width="stretch",
    )


@st.cache_data(show_spinner=False)
def get_scored() -> pd.DataFrame:
    from src.prediction import load_scored_data

    return load_scored_data()


@st.cache_data(show_spinner=False)
def get_clean() -> pd.DataFrame:
    from src.data_preprocessing import load_clean_data

    return load_clean_data()


@st.cache_data(show_spinner=False)
def get_metadata() -> dict:
    from config import METADATA_PATH

    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_evaluation() -> dict:
    from src.evaluate_model import load_evaluation_results

    return load_evaluation_results()
