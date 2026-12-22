"""
Utility Functions for Premium AI Dashboard
"""

import streamlit as st
import logging
import io
import sys
from contextlib import contextmanager


class StreamlitLogger:
    """Logger that streams to Streamlit"""
    def __init__(self):
        self.log_buffer = io.StringIO()
        self.handler = logging.StreamHandler(self.log_buffer)
        self.handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%H:%M:%S'))

    def get_logger(self, name):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(self.handler)
        return logger

    def get_logs(self):
        return self.log_buffer.getvalue()

    def clear_logs(self):
        self.log_buffer.truncate(0)
        self.log_buffer.seek(0)


@contextmanager
def capture_output():
    """Capture stdout and stderr"""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    try:
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        yield sys.stdout, sys.stderr
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def load_code(filepath):
    """Load and return code from file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"Error loading code: {str(e)}"


def format_metric(value, metric_type='r2'):
    if metric_type == 'r2':
        return f"{value:.4f} ({value*100:.2f}%)"
    elif metric_type in ('rmse', 'mae'):
        return f"{value:.4f}"
    elif metric_type == 'percent':
        return f"{value:.2f}%"
    return f"{value:.4f}"


def get_status_emoji(r2_score):
    if r2_score > 0.90:
        return "🟢"
    elif r2_score > 0.85:
        return "🟡"
    elif r2_score > 0.80:
        return "🟠"
    return "🔴"


def get_status_text(r2_score):
    if r2_score > 0.90:
        return "Excellent"
    elif r2_score > 0.85:
        return "Very Good"
    elif r2_score > 0.80:
        return "Good"
    return "Needs Work"


def plotly_layout(**kw):
    """Standard dark Plotly layout"""
    base = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'Inter', sans-serif", color="#94a3b8"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.07)", zerolinecolor="rgba(148,163,184,0.1)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.07)", zerolinecolor="rgba(148,163,184,0.1)"),
        margin=dict(l=40, r=20, t=50, b=40),
        hoverlabel=dict(bgcolor="#1e293b", font_color="#f1f5f9", bordercolor="rgba(148,163,184,0.2)"),
    )
    base.update(kw)
    return base
