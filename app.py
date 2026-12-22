"""
AI Pipeline Dashboard — Complete Redesign
Premium, intuitive, easy-to-understand interface
"""

import streamlit as st
import pandas as pd
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import time
import re

from PIL import Image
import os
from utils import (
    load_code, format_metric, get_status_emoji, get_status_text, plotly_layout
)
from data_preparation import AdvancedDataPreparation
from model_linear_regression import AdvancedLinearRegression
from model_polynomial_regression import AdvancedPolynomialRegression
try:
    from model_neural_network import AdvancedNeuralNetwork, KERAS_AVAILABLE
except ImportError:
    KERAS_AVAILABLE = False

# ───── Config ─────
st.set_page_config(page_title="AI Pipeline", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

# ───── Premium CSS ─────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif !important; }

.stApp {
  background: #0b0f1a !important;
  color: #cbd5e1 !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
  background: #0f1629 !important;
  border-right: 1px solid rgba(99,102,241,0.1);
}
section[data-testid="stSidebar"] * { color: #94a3b8 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] h5 { color: #e2e8f0 !important; }

/* ── Typography ── */
h1 { color: #f1f5f9 !important; font-weight: 800 !important; letter-spacing: -0.02em; }
h2, h3 { color: #e2e8f0 !important; font-weight: 700 !important; letter-spacing: -0.01em; }
h4, h5 { color: #cbd5e1 !important; font-weight: 600 !important; }
p, li, span, div, label { color: #94a3b8; }
a { color: #818cf8 !important; }
hr { border-color: rgba(99,102,241,0.08) !important; }

/* ── Tabs — pill style ── */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  background: rgba(15,22,41,0.8);
  border: 1px solid rgba(99,102,241,0.1);
  border-radius: 14px;
  padding: 5px;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 10px !important;
  padding: 10px 20px !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  color: #64748b !important;
  background: transparent !important;
  border: none !important;
  transition: all 0.3s cubic-bezier(0.4,0,0.2,1);
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(139,92,246,0.15)) !important;
  color: #a5b4fc !important;
  box-shadow: 0 0 24px rgba(99,102,241,0.12);
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ── Card System ── */
.card {
  background: linear-gradient(145deg, rgba(15,23,42,0.9), rgba(15,23,42,0.6));
  border: 1px solid rgba(99,102,241,0.08);
  border-radius: 20px;
  padding: 28px;
  margin-bottom: 16px;
  backdrop-filter: blur(20px);
  transition: all 0.35s cubic-bezier(0.4,0,0.2,1);
}
.card:hover {
  border-color: rgba(99,102,241,0.2);
  box-shadow: 0 8px 40px rgba(99,102,241,0.06);
  transform: translateY(-1px);
}
.card-sm {
  background: linear-gradient(145deg, rgba(15,23,42,0.8), rgba(15,23,42,0.5));
  border: 1px solid rgba(99,102,241,0.06);
  border-radius: 16px;
  padding: 20px 22px;
  margin-bottom: 12px;
}

/* ── KPI Tiles ── */
.kpi {
  border-radius: 18px;
  padding: 24px;
  margin-bottom: 12px;
  position: relative;
  overflow: hidden;
}
.kpi::before {
  content: '';
  position: absolute;
  inset: 0;
  opacity: 0.07;
  border-radius: 18px;
}
.kpi-indigo  { background: linear-gradient(135deg, #312e81 0%, #1e1b4b 100%); border: 1px solid rgba(99,102,241,0.2); }
.kpi-emerald { background: linear-gradient(135deg, #064e3b 0%, #022c22 100%); border: 1px solid rgba(16,185,129,0.2); }
.kpi-rose    { background: linear-gradient(135deg, #4c0519 0%, #1c0008 100%); border: 1px solid rgba(244,63,94,0.2); }
.kpi-amber   { background: linear-gradient(135deg, #451a03 0%, #1c0a00 100%); border: 1px solid rgba(245,158,11,0.2); }
.kpi-cyan    { background: linear-gradient(135deg, #083344 0%, #021a25 100%); border: 1px solid rgba(6,182,212,0.2); }
.kpi-violet  { background: linear-gradient(135deg, #2e1065 0%, #120338 100%); border: 1px solid rgba(139,92,246,0.2); }

.kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1.8px; color: rgba(255,255,255,0.5); font-weight: 600; }
.kpi-value { font-size: 2rem; font-weight: 800; color: #f1f5f9; margin: 6px 0 4px; line-height: 1.1; }
.kpi-sub   { font-size: 0.78rem; color: rgba(255,255,255,0.4); }

/* ── Badge ── */
.badge { display:inline-flex; align-items:center; gap:5px; padding:4px 14px; border-radius:100px; font-size:0.72rem; font-weight:700; letter-spacing:0.5px; }
.badge-success { background:rgba(16,185,129,0.12); color:#34d399; border:1px solid rgba(16,185,129,0.2); }
.badge-warning { background:rgba(245,158,11,0.12); color:#fbbf24; border:1px solid rgba(245,158,11,0.2); }
.badge-info    { background:rgba(99,102,241,0.12); color:#a5b4fc; border:1px solid rgba(99,102,241,0.2); }

/* ── Streamlit overrides ── */
/* ── Aggressive Button Unification (Purple Gradient) ── */
/* Target Streamlit's base button components across all versions */
div.stButton > button, 
[data-testid^="stBaseButton"], 
button[kind="secondary"], 
button[kind="primary"] {
  background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
  border: none !important;
  border-radius: 12px !important;
  padding: 12px 24px !important;
  font-weight: 700 !important;
  color: #ffffff !important;
  box-shadow: 0 4px 20px rgba(99,102,241,0.2) !important;
  transition: all 0.3s cubic-bezier(0.4,0,0.2,1) !important;
  letter-spacing: 0.3px !important;
  width: 100% !important;
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
}

/* Force hover state */
div.stButton > button:hover, 
[data-testid^="stBaseButton"]:hover,
button[kind="secondary"]:hover,
button[kind="primary"]:hover {
  background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 30px rgba(99,102,241,0.4) !important;
  color: #ffffff !important;
}

/* Force active/click state */
div.stButton > button:active, 
[data-testid^="stBaseButton"]:active {
  transform: translateY(0) !important;
}

/* Target the text inside the button specifically to ensure it's white */
div.stButton > button p,
[data-testid^="stBaseButton"] p {
  color: white !important;
  font-weight: 700 !important;
}

[data-testid="stMetric"] {
  background: rgba(15,23,42,0.6);
  border: 1px solid rgba(99,102,241,0.08);
  border-radius: 16px;
  padding: 16px 20px;
}
[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-weight: 800 !important; }
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 1px; }

.stSelectbox > div > div,
.stMultiSelect > div > div {
  background: rgba(15,23,42,0.8) !important;
  border: 1px solid rgba(99,102,241,0.12) !important;
  border-radius: 12px !important;
}

.streamlit-expanderHeader {
  background: rgba(15,23,42,0.6) !important;
  border: 1px solid rgba(99,102,241,0.08) !important;
  border-radius: 12px !important;
  font-weight: 600 !important;
  color: #94a3b8 !important;
}

.stSuccess, .stInfo, .stWarning, .stError {
  background: rgba(15,23,42,0.6) !important;
  border: 1px solid rgba(99,102,241,0.08) !important;
  border-radius: 14px !important;
  color: #94a3b8 !important;
}

pre, code, .stCodeBlock {
  font-family: 'JetBrains Mono', monospace !important;
  background: rgba(2,6,23,0.8) !important;
  border: 1px solid rgba(99,102,241,0.08) !important;
  border-radius: 14px !important;
}

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.2); border-radius: 10px; }

/* ── Checkbox toggles ── */
section[data-testid="stSidebar"] .stCheckbox label {
  background: rgba(99,102,241,0.06);
  border: 1px solid rgba(99,102,241,0.1);
  border-radius: 10px;
  padding: 8px 14px;
  margin-bottom: 4px;
  transition: all 0.2s ease;
  cursor: pointer;
  display: flex;
  gap: 8px;
}
section[data-testid="stSidebar"] .stCheckbox label:hover {
  background: rgba(99,102,241,0.12);
  border-color: rgba(99,102,241,0.25);
}

/* ── Code editor textarea ── */
.stTextArea textarea {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.82rem !important;
  line-height: 1.7 !important;
  background: #020617 !important;
  color: #e2e8f0 !important;
  border: 1px solid rgba(99,102,241,0.1) !important;
  border-radius: 14px !important;
  padding: 16px !important;
}
.stTextArea textarea:focus {
  border-color: rgba(99,102,241,0.3) !important;
  box-shadow: 0 0 20px rgba(99,102,241,0.08) !important;
}

/* ── Arch flow ── */
.arch-flow {
  display: flex; align-items: center; gap: 8px;
  flex-wrap: wrap; padding: 8px 0;
}
.arch-node {
  padding: 8px 18px;
  border-radius: 10px;
  font-size: 0.8rem;
  font-weight: 600;
  white-space: nowrap;
}
.arch-arrow { color: #334155; font-size: 1.2rem; }

/* ── Section title ── */
.section-title {
  display: flex; align-items: center; gap: 12px;
  margin-bottom: 6px;
}
.section-title .icon {
  width: 36px; height: 36px;
  border-radius: 10px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.1rem;
}
.section-title h3 { margin: 0 !important; font-size: 1.15rem !important; }
.section-title p  { margin: 0; font-size: 0.82rem; color: #64748b; }
</style>
""", unsafe_allow_html=True)


# ───── Helpers ─────
def kpi(label, value, sub="", style="indigo"):
    st.markdown(f"""
    <div class="kpi kpi-{style}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def section(icon, title, desc=""):
    bg_colors = {"📊": "#312e81", "🔧": "#064e3b", "📈": "#1e3a5f", "📉": "#3b1a45", "🧠": "#1a1a4e", "🎯": "#4a1a1a", "💻": "#1a3a3a"}
    bg = bg_colors.get(icon, "#1e1e3e")
    st.markdown(f"""
    <div class="section-title">
        <div class="icon" style="background:{bg};">{icon}</div>
        <div><h3>{title}</h3><p>{desc}</p></div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
#  ANALYSIS LOGIC
# ─────────────────────────────────────────────────────────
def _get_scalar(val):
    if hasattr(val, 'item'): return val.item() # Numpy
    if isinstance(val, (list, tuple)): return val[0]
    return float(val)

def analyze_rankings(results):
    if not results: return []
    
    # Sort models by R2
    ranked = sorted(results.items(), key=lambda x: _get_scalar(x[1]['r2']), reverse=True)
    best_name, best_res = ranked[0]
    worst_name, worst_res = ranked[-1]
    
    analysis = []
    
    # 1. Performance Summary
    best_r2_val = _get_scalar(best_res['r2'])
    worst_r2_val = _get_scalar(worst_res['r2'])
    r2_gap = (best_r2_val - worst_r2_val) * 100
    
    analysis.append(f"**Best Performer:** The **{best_name}** model is the clear winner with an accuracy of **{best_r2_val*100:.1f}%**.") # Assuming previously logged as 0.85, but wait, r2 is usually 0.x. 
    # Wait, my previous code said {best_res['r2']:.1f}%. If r2 is 0.85, formatting :.1f gives 0.8%. 
    # Actually if r2 is 0.85, user probably expects 85.0%.
    # But previous code printed value directly.
    # Let's fix percentage display too.
    
    if len(results) > 1:
        analysis.append(f"It outperforms the baseline ({worst_name}) by **{r2_gap:.1f}%**, ensuring significantly more reliable predictions.")
    
    # 2. Financial Impact (Error in Dollars)
    # MEDV is in $1000s. MAE * 1000 = Average Dollar Error
    mae_val = _get_scalar(best_res.get('mae', 0))
    avg_error_dollars = mae_val * 1000
    analysis.append(f"**Real-World Impact:** On average, this model's price predictions are off by only **${avg_error_dollars:,.0f}**. ")
    if len(results) > 1:
        worst_mae_val = _get_scalar(worst_res.get('mae', 0))
        worst_error_dollars = worst_mae_val * 1000
        saved_dollars = worst_error_dollars - avg_error_dollars
        analysis.append(f"This is **${saved_dollars:,.0f}** more accurate per house than the worst model.")
    
    # 3. Trade-off Analysis
    fastest_model = min(results.items(), key=lambda x: _get_scalar(x[1].get('execution_time', 999)))
    if fastest_model[0] != best_name:
        best_time = _get_scalar(best_res.get('execution_time', 0))
        fastest_time = _get_scalar(fastest_model[1].get('execution_time', 0))
        speed_diff = best_time - fastest_time
        analysis.append(f"**Trade-off:** While **{best_name}** is the most accurate, **{fastest_model[0]}** is faster (by {abs(speed_diff):.2f}s). "
                        "However, the accuracy gain justifies the slight delay.")
    
    # 4. Complexity & Overfitting Check
    if "Polynomial" in best_name:
        analysis.append("**Complexity Note:** The Polynomial model won, suggesting the data has non-linear patterns (curves) that a straight line cannot capture.")
    elif "Neural" in best_name:
        analysis.append("**Complexity Note:** The Neural Network won, indicating complex, deep relationships in the data.")
    elif "Linear" in best_name:
         analysis.append("**Simplicity Note:** The Linear model won, implying the data is relatively simple and follows a straight trend. Simpler is often better!")

    # 5. Recommendation (Use scalar comparison)
    if best_r2_val > 0.85:
        analysis.append(f"✅ **Recommendation:** The **{best_name}** is highly recommended for deployment.")
    elif best_r2_val > 0.70:
        analysis.append(f"⚠️ **Recommendation:** The **{best_name}** is decent but could be improved. Consider adding more data features.")
    else:
        analysis.append(f"❌ **Recommendation:** Even the best model has low accuracy (<70%). Requires major data re-engineering.")
        
    return analysis

# ───── Session state ─────
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False

# ───── Demo data ─────
if 'results' not in st.session_state:
    st.session_state.results = {}

def run_training(selected_models, tuning_params=None):
    """Execute the training pipeline"""
    results = {}
    
    if tuning_params is None:
        tuning_params = {'linear': None, 'poly': None, 'neural': None}
    
    
    # Fullscreen Container
    placeholder = st.empty()
    
    with placeholder.container():
        # Hero Section for Status
        status_area = st.empty()
        
        def update_status(icon, title, subtitle):
            status_area.markdown(f"""
            <div style='background: #1e293b; border-radius: 12px; padding: 24px; text-align: center; border: 1px solid #334155; margin-bottom: 20px;'>
                <div style='font-size: 3rem; margin-bottom: 12px;'>{icon}</div>
                <h2 style='color: #fff; margin: 0 0 8px 0; font-weight: 700;'>{title}</h2>
                <p style='color: #94a3b8; font-size: 1.1rem; margin: 0;'>{subtitle}</p>
            </div>
            """, unsafe_allow_html=True)
        
        
        # Timeline Display
        # Timeline Display
        col_log = st.empty()
        
        # CSS for Timeline (Run once)
        st.markdown("""
        <style>
            .timeline-item {
                display: flex;
                gap: 12px;
                margin-bottom: 16px;
                font-family: 'Segoe UI', sans-serif;
            }
            .timeline-marker {
                display: flex;
                flex-direction: column;
                align-items: center;
                width: 20px;
            }
            .timeline-dot {
                width: 10px;
                height: 10px;
                border-radius: 50%;
                background: #334155;
                font-size: 0;
                margin-top: 5px;
                border: 2px solid #475569;
            }
            .timeline-dot.active {
                background: #6366f1;
                border-color: #818cf8;
                box-shadow: 0 0 8px rgba(99, 102, 241, 0.6);
                animation: pulse 1.5s infinite;
            }
            .timeline-dot.done {
                background: #10b981;
                border-color: #34d399;
            }
            .timeline-dot.error {
                background: #ef4444;
                border-color: #fca5a5;
            }
            .timeline-line {
                width: 2px;
                flex-grow: 1;
                background: #1e293b;
                margin-top: 4px;
                min-height: 20px;
            }
            .timeline-content {
                flex: 1;
            }
            .timeline-time {
                font-size: 0.7rem;
                color: #64748b;
                margin-bottom: 2px;
            }
            .timeline-title {
                font-size: 0.9rem;
                font-weight: 600;
                color: #e2e8f0;
                margin-bottom: 4px;
            }
            .timeline-title.active {
                color: #818cf8;
            }
            .timeline-detail {
                font-size: 0.8rem;
                color: #94a3b8;
                margin-left: 0;
                line-height: 1.4;
                background: #1e293b;
                padding: 6px 10px;
                border-radius: 6px;
                margin-top: 4px;
            }
            @keyframes pulse {
                0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.7); }
                70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(99, 102, 241, 0); }
                100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(99, 102, 241, 0); }
            }
        </style>
        """, unsafe_allow_html=True)
        # CSS for Timeline (Run once)
        st.markdown("""
        <style>
            .timeline-item {
                display: flex;
                gap: 12px;
                margin-bottom: 16px;
                font-family: 'Segoe UI', sans-serif;
            }
            .timeline-marker {
                display: flex;
                flex-direction: column;
                align-items: center;
                width: 20px;
            }
            .timeline-dot {
                width: 10px;
                height: 10px;
                border-radius: 50%;
                background: #334155;
                font-size: 0;
                margin-top: 5px;
                border: 2px solid #475569;
            }
            .timeline-dot.active {
                background: #6366f1;
                border-color: #818cf8;
                box-shadow: 0 0 8px rgba(99, 102, 241, 0.6);
                animation: pulse 1.5s infinite;
            }
            .timeline-dot.done {
                background: #10b981;
                border-color: #34d399;
            }
            .timeline-dot.error {
                background: #ef4444;
                border-color: #fca5a5;
            }
            .timeline-line {
                width: 2px;
                flex-grow: 1;
                background: #1e293b;
                margin-top: 4px;
                min-height: 20px;
            }
            .timeline-content {
                flex: 1;
            }
            .timeline-time {
                font-size: 0.7rem;
                color: #64748b;
                margin-bottom: 2px;
            }
            .timeline-title {
                font-size: 0.9rem;
                font-weight: 600;
                color: #e2e8f0;
                margin-bottom: 4px;
            }
            .timeline-title.active {
                color: #818cf8;
            }
            .timeline-detail {
                font-size: 0.8rem;
                color: #94a3b8;
                margin-left: 0;
                line-height: 1.4;
                background: #1e293b;
                padding: 6px 10px;
                border-radius: 6px;
                margin-top: 4px;
            }
            @keyframes pulse {
                0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.7); }
                70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(99, 102, 241, 0); }
                100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(99, 102, 241, 0); }
            }
        </style>
        """, unsafe_allow_html=True)
        
        # State Management for Timeline
        timestamp_now = time.strftime("%H:%M:%S")
        timeline = [{
            "time": timestamp_now,
            "title": "System Ready",
            "details": [],
            "status": "done"
        }]
        current_step_index = 0
        
        def render_timeline():
            html = "<div style='height: 400px; overflow-y: auto; padding: 4px;'>"
            
            for i, item in enumerate(timeline):
                status_class = item['status']
                is_last = i == len(timeline) - 1
                
                dot_class = "timeline-dot " + status_class
                title_class = "timeline-title " + ("active" if status_class == "active" else "")
                
                
                details_html = ""
                if item['details']:
                    details_str = "".join([f"<div style='margin-top:2px;'>• {d}</div>" for d in item['details'][-5:]])
                    details_html = f"<div class='timeline-detail'>{details_str}</div>"
                
                # Create HTML without indentation to avoid Markdown code block interpretation
                html += f"<div class='timeline-item'>"
                html += f"<div class='timeline-marker'><div class='{dot_class}'></div>"
                if not is_last:
                    html += "<div class='timeline-line'></div>"
                html += "</div>" # End marker
                html += f"<div class='timeline-content'><div class='timeline-time'>{item['time']}</div>"
                html += f"<div class='{title_class}'>{item['title']}</div>{details_html}</div></div>"
                
            html += "</div>"
            
            # Reverse order: Newest first
            html = "<div style='display: flex; flex-direction: column; padding: 4px;'>"
            for i, item in enumerate(reversed(timeline)):
                # Determine if this is the last item in the *reversed* list (which is the oldest item)
                # The oldest item should NOT have a line going down.
                # In reversed list: Index 0 is newest. Index N is oldest.
                is_oldest = (i == len(timeline) - 1)
                
                status_class = item['status']
                if status_class == "active":
                    icon = "Running"
                elif status_class == "done":
                    icon = "Done"
                elif status_class == "error":
                    icon = "Error"
                
                dot_class = "timeline-dot " + status_class
                title_class = "timeline-title " + ("active" if status_class == "active" else "")
                
                details_html = ""
                if item['details']:
                    details_str = "".join([f"<div style='margin-top:2px;'>• {d}</div>" for d in item['details'][-5:]])
                    details_html = f"<div class='timeline-detail'>{details_str}</div>"
                
                # Create HTML without indentation to avoid Markdown code block interpretation
                html += f"<div class='timeline-item'>"
                html += f"<div class='timeline-marker'><div class='{dot_class}'></div>"
                if not is_oldest:
                    html += "<div class='timeline-line'></div>"
                html += "</div>" # End marker
                html += f"<div class='timeline-content'><div class='timeline-time'>{item['time']}</div>"
                html += f"<div class='{title_class}'>{item['title']}</div>{details_html}</div></div>"
                
            html += "</div>"
            
            # Use standard markdown
            col_log.markdown(html, unsafe_allow_html=True)

        def log_step(msg):
            nonlocal current_step_index
            timestamp = time.strftime("%H:%M:%S")

            # --- Progress Bar Sync ---
            # Extract (50%) from logs
            match = re.search(r"\((\d+)%\)", msg)
            if match:
                try:
                   p = int(match.group(1))
                   # Map Neural Network Progress (0-100) -> Global Progress (50-95)
                   # We assume the user is training NN if we see these logs.
                   global_p = 50 + int(p * 0.45)
                   progress_bar.progress(min(global_p, 95))
                except:
                   pass
            
            # --- Humanize & Translate Technical Logs ---
            def humanize_log(m):
                m = m.replace("R²", "Accuracy Score")
                m = m.replace("RMSE", "Avg Error")
                m = m.replace("CV", "Reliability")
                m = m.replace("MAE", "Avg Error")
                
                if "Linear Regression" in m: m = m.replace("Linear Regression", "Basic Trend Analysis")
                if "Polynomial Regression" in m: m = m.replace("Polynomial Regression", "Complex Curve Analysis")
                if "Neural Network" in m: m = m.replace("Neural Network", "Deep Learning Brain")
                
                if "Isolation Forest" in m: return "Running Anomaly Detection (Isolation Forest)..."
                if "GridSearchCV" in m: return "Searching for the best mathematical formula..."
                if "KMeans" in m: return "Grouping similar neighborhoods together..."
                if "PowerTransformer" in m: return "Adjusting data skewness for better learning..."
                
                if "Created Feature" in m: 
                    # Extract feature name if possible
                    if "rm_lstat" in m: return "Found relationship: Room Size vs. Status"
                    if "dis_nox" in m: return "Found relationship: Distance vs. Pollution"
                    if "tax_per_pupil" in m: return "Found relationship: Tax vs. School Quality"
                    return "AI discovered a new meaningful pattern in data."
                    
                if "Loading Data" in m: return "Reading dataset from file..."
                if "Advanced Cleaning" in m: return "Scanning for errors and missing data..."
                if "Advanced Feature Engineering" in m: return "Creating new meaningful features..."
                if "Saving Enhanced Data" in m: return "Saving processed data for training..."
                
                # Clean up prefixes
                m = m.replace("[Step 1]", "").replace("[Step 2]", "").replace("[Step 3]", "").replace("[Step 4]", "").strip()
                
                return m

            friendly_msg = humanize_log(msg)
            
            # Heuristic to detect Main Step vs Detail
            # Main steps usually have "Initializing", "Step", "Starting" or specific icons
            is_main_step = any(x in friendly_msg for x in ["Initializing", "Starting", "Step", "🚀", "📈", "📉", "🧠", "🔍", "📂", "Evaluation", "Reading", "Scanning", "Creating", "Saving"])
            is_done = any(x in friendly_msg for x in ["Success", "Desc: Done", "Finished", "Complete", "✅", "✨", "🏆"])
            is_error = "Error" in friendly_msg
            
            # Allow logic to override heuristic: Indented logs from DataPrep are always details
            if msg.startswith("   ") or msg.startswith("\t"): 
                is_main_step = False
            
            if is_main_step:
                # Mark previous as done if running
                if current_step_index >= 0 and timeline[current_step_index]['status'] == 'active':
                    timeline[current_step_index]['status'] = 'done'
                
                # Create new step
                clean_msg = friendly_msg.replace("Initializing", "").replace("Starting", "").replace("Step", "").strip()
                if "🚀" in friendly_msg: clean_msg = "Pipeline Initialization"
                
                # Prevent duplicate consecutive titles
                if current_step_index >= 0 and timeline[current_step_index]['title'] == clean_msg:
                    return

                timeline.append({
                    "time": timestamp,
                    "title": clean_msg, 
                    "details": [],
                    "status": "active"
                })
                current_step_index = len(timeline) - 1
                
            elif current_step_index >= 0:
                # Add to details
                if is_done:
                    timeline[current_step_index]['status'] = 'done'
                    if "✅" not in friendly_msg and "✨" not in friendly_msg:
                        timeline[current_step_index]['details'].append(f"{friendly_msg}")
                elif is_error:
                     timeline[current_step_index]['status'] = 'error'
                     timeline[current_step_index]['details'].append(f"❌ {friendly_msg}")
                else:
                    # Clean up details
                    clean_detail = friendly_msg.replace("✓", "").replace("→", "").strip()
                    if clean_detail:
                        timeline[current_step_index]['details'].append(clean_detail)
            
            render_timeline()
            time.sleep(0.02)

        # Main Progress Bar
        progress_bar = st.progress(0)
        
        # 1. Data Prep
        update_status("🔍", "Step 1: Analyzing Data", "AI is scanning the dataset for patterns and anomalies...")
        log_step("🚀 System Initialized. Starting AI Pipeline...")
        progress_bar.progress(10)
        time.sleep(0.5)
        
        prep = AdvancedDataPreparation(callback=log_step)
        prep.prepare()
        
        log_step(f"✅ Data Ready! Final Shape: {prep.df.shape}")
        time.sleep(1)

        # 2. Linear Regression
        if "Linear Regression" in selected_models:
            update_status("📈", "Step 2: Training Linear AI", "Teaching the AI to understand basic linear trends...")
            progress_bar.progress(30)
            log_step("🤖 Initializing Linear Regression Model...")
            time.sleep(0.5)
            
            log_step("📊 Finding the best line of fit...")
            mlr = AdvancedLinearRegression(callback=log_step)
            # Pass manual params if available
            l_params = tuning_params.get('linear')
            mlr_df, mlr_logs, mlr_time = mlr.run(params=l_params)
            best_mlr = mlr_df.iloc[0]
            
            # Extract Feature Importance (Lasso)
            feat_imp = {}
            lasso = next((m for name, m in mlr.models.items() if name.startswith('Lasso')), None)
            if lasso is not None:
                try:
                    coefs = lasso.coef_
                    for f, c in zip(mlr.feature_names, coefs):
                        if abs(c) > 0.001:
                            feat_imp[f] = abs(c)
                    feat_imp = dict(sorted(feat_imp.items(), key=lambda item: item[1], reverse=True)[:10])
                except:
                    pass

            try:
                chart_len = len(prep.df.columns)
            except:
                chart_len = 0
                
            results["Linear Regression"] = {
                "r2": _get_scalar(best_mlr['R² Test']),
                "rmse": _get_scalar(best_mlr['RMSE']),
                "mae": _get_scalar(best_mlr['MAE']),
                "cv": f"{_get_scalar(best_mlr['CV R² (Mean)']):.4f}",
                "params": chart_len,
                "chart_data": mlr.get_chart_data(),
                "execution_time": mlr_time,
                "training_log": mlr_logs,
                "best_model_name": best_mlr['Model'],
                **({} if l_params else {"comparison_df": mlr_df}),
                "best_alpha": None, 
                "feature_importance": feat_imp,
                "n_features": chart_len, # Added n_features
                "n_features": chart_len, # Added n_features
                "config": l_params if l_params else mlr.best_config.get(best_mlr['Model'], "Auto-Tuned")
            }
            log_step(f"🏆 Linear AI Trained! Accuracy (R²): {best_mlr['R² Test']:.4f}")
            time.sleep(1)

        
        # 3. Polynomial Regression
        if "Polynomial Regression" in selected_models:
            update_status("📉", "Step 3: Training Polynomial AI", "Capturing complex curves and patterns...")
            progress_bar.progress(50)
            log_step("📐 Generating polynomial features...")
            time.sleep(0.5)
            
            poly = AdvancedPolynomialRegression(callback=log_step) # Ensure correct class usage
            # Pass manual params
            p_params = tuning_params.get('poly')
            poly_df, poly_logs, poly_time = poly.run(params=p_params) 
            
            if not poly_df.empty:
                best_poly = poly_df.iloc[0]
                
                results["Polynomial Regression"] = {
                    "r2": _get_scalar(best_poly['r2']),
                    "rmse": _get_scalar(best_poly['rmse']),
                    "mae": _get_scalar(best_poly['mae']),
                    "cv": f"{_get_scalar(best_poly['cv_score']):.4f}",
                    "params": int(best_poly['degree']) * len(prep.df.columns), # Approx
                    "chart_data": poly.get_chart_data(),
                    "execution_time": poly_time,
                    "training_log": poly_logs,
                    "best_model_name": f"Degree {best_poly['degree']}",
                    "best_alpha": _get_scalar(best_poly['alpha']),
                    "best_degree": int(best_poly['degree']),
                    "feature_importance": {}, # Poly doesn't provide easy feature importance
                    "n_features": int(best_poly['n_features']) if 'n_features' in best_poly else int(best_poly['degree']) * len(prep.df.columns), # Added n_features
                    "degree_comparison": poly_df, # Added full comparison df
                    "degree_comparison": poly_df, # Added full comparison df
                    "config": p_params if p_params else best_poly.get('config', "Auto-Tuned")
                }
                log_step(f"✨ Polynomial AI Optimized! Best Degree: {best_poly['degree']}")
            else:
                log_step("⚠️ Polynomial Regression returned no results. Skipping...")

            time.sleep(1)

        # 4. Neural Network
        if "Neural Network" in selected_models:
            update_status("🧠", "Step 4: Training Neural Network", "Simulating brain-like learning for deep patterns...")
            log_step("🕸️ Building deep learning architecture...")
            time.sleep(0.5)
            
            nn = AdvancedNeuralNetwork(callback=log_step)
            # Pass manual params
            n_params = tuning_params.get('neural')
            nn_res, nn_logs, nn_time = nn.run(params=n_params)
            
            # Capture plotting data
            y_pred_nn = nn.model.predict(nn.X_test_scaled, verbose=0).flatten()
            
            chart_data_nn = {
                "y_actual": nn.y_test.iloc[:50].tolist(),
                "y_pred": y_pred_nn[:50].tolist()
            }

            results["Neural Network"] = {
                "r2": _get_scalar(nn_res['R2']),
                "rmse": _get_scalar(nn_res['RMSE']),
                "mae": _get_scalar(nn_res['MAE']),
                "mape": _get_scalar(nn_res.get('MAPE', 0)), # Added MAPE
                "cv": f"{_get_scalar(nn_res.get('CV_R2_mean', 0)):.4f}",
                "params": nn.model.count_params() if nn.model else 0,
                "chart_data": chart_data_nn,
                "execution_time": nn_time,
                "training_log": nn_logs,
                "best_model_name": "Deep Learning (MLP)",
                "best_alpha": None,
                "feature_importance": {},
                "n_features": nn.X_train_scaled.shape[1] if hasattr(nn, 'X_train_scaled') else 0, # Added n_features
                "n_features": nn.X_train_scaled.shape[1] if hasattr(nn, 'X_train_scaled') else 0, # Added n_features
                "config": n_params if n_params else nn_res.get('config', "Auto-Tuned")
            }
            log_step(f"✨ Neural Network Trained! Accuracy: {nn_res['R2']:.4f}")
            time.sleep(1)
        
        progress_bar.progress(100)
        update_status("✨", "Mission Accomplished!", "All models trained and ready for comparison.")
        log_step("🎉 AI Pipeline Finished Successfully.")
        time.sleep(1.5)
        
        # Clear UI
        placeholder.empty()
        
        st.session_state.results = results
        st.session_state.models_trained = True

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:20px 0 8px;">
        <div style="font-size:1.6rem; font-weight:900; letter-spacing:-0.03em; color:#e2e8f0;">✦ AI Pipeline</div>
        <div style="font-size:0.72rem; letter-spacing:2px; text-transform:uppercase; color:#475569; margin-top:4px;">Control Center</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("##### เลือกโมเดล")
    m_linear = st.checkbox("📈  Linear Regression", value=True, key="m_lr")
    m_poly   = st.checkbox("📉  Polynomial Regression", value=True, key="m_poly")
    m_nn     = st.checkbox("🧠  Neural Network", value=True, key="m_nn")
    selected_models = []
    if m_linear: selected_models.append("Linear Regression")
    if m_poly:   selected_models.append("Polynomial Regression")
    if m_nn:     selected_models.append("Neural Network")

    st.markdown("---")

    st.markdown("---")
    
    st.markdown("##### 🎛️ Hyperparameters")
    auto_tune = st.toggle("🤖 Auto-Tune (AI Recommended)", value=True)
    
    # Capture params for manual mode
    current_tuning = {
        'linear': None,
        'poly': None,
        'neural': None
    }
    
    if not auto_tune:
        # === LINEAR REGRESSION CONFIG ===
        if "Linear Regression" in selected_models:
             with st.expander("📈 Linear Config", expanded=True):
                 
                 # --- AI Preset Button (Linear) ---
                 def apply_linear_preset():
                     # Expert Configuration for Linear Models
                     st.session_state.l_sol = "ElasticNet"  # Best general purpose (L1+L2)
                     st.session_state.l_alp = 0.5           # Moderate regularization
                     st.session_state.l_l1 = 0.5            # Balanced L1/L2
                     st.session_state.l_fi = True           # Always fit intercept
                     st.session_state.l_pos = False         # Allow negative coefficients
                     st.session_state.l_mi = 5000           # Sufficient iterations
                     st.session_state.l_tol = 0.0001        # High precision
                     st.session_state.l_sel = "random"      # Faster convergence for ElasticNet
                 
                 if st.button("✨ Apply AI Recommendations", key="btn_apply_linear", help="Set to expert-recommended configuration", use_container_width=True):
                     apply_linear_preset()
                     st.rerun()
                 # ---------------------------------

                 # --- Initialize Default state ---
                 if 'l_alp' not in st.session_state: st.session_state.l_alp = 1.0
                 if 'l_fi' not in st.session_state: st.session_state.l_fi = True
                 if 'l_pos' not in st.session_state: st.session_state.l_pos = False

                 st.markdown("**Core Parameters**")
                 c1, c2 = st.columns(2)
                 with c1:
                     l_solver = st.selectbox("Solver Type", ["Ridge", "Lasso", "ElasticNet", "LinearRegression"], key="l_sol", help="Algorithm to solve the regression problem.")
                 with c2:
                     l_alpha = st.number_input("Alpha (Reg)", 0.0, 100.0, step=0.1, key="l_alp", help="Regularization strength (higher = simpler model).")
                 
                 # Full width toggles to fix UI squashing
                 l_fit_int = st.toggle("Fit Intercept (Calculate Bias)", key="l_fi", help="Whether to calculate the intercept for this model.")
                 l_pos = st.toggle("Positive Coefficients Only", key="l_pos", help="Force all coefficients to be positive.")
                 
                 st.markdown("---")
                 st.markdown("**Advanced Convergence**")
                 c3, c4 = st.columns(2)
                 with c3:
                     l_max_iter = st.number_input("Max Iterations", 100, 10000, 1000, 100, key="l_mi", help="Maximum number of iterations for solvers to converge.")
                 with c4:
                     l_tol = st.number_input("Tolerance", 1e-5, 1e-1, 1e-3, format="%.5f", key="l_tol", help="Precision tolerance for stopping criteria.")
                 
                 # Solver Specifics
                 l_ridge_solver = 'auto'
                 l_selection = 'cyclic'
                 l1_ratio = 0.5
                 
                 if l_solver == "Ridge":
                     l_ridge_solver = st.selectbox("Ridge Solver Algo", ['auto', 'svd', 'cholesky', 'lsqr', 'sag', 'saga'], key="l_rs", help="Specific algorithm for Ridge optimization.")
                 elif l_solver == "Lasso" or l_solver == "ElasticNet":
                     l_selection = st.selectbox("Feature Selection", ['cyclic', 'random'], key="l_sel", help="How coefficients are updated (cyclic=sequential, random=faster).")
                     if l_solver == "ElasticNet":
                         l1_ratio = st.slider("L1 Ratio", 0.0, 1.0, 0.5, key="l_l1", help="Mix between L1 (Lasso) and L2 (Ridge) penalty.")
                 
                 l_rand = st.number_input("Random State", 0, 100, 42, key="l_rand", help="Seed for reproducibility.")
                 
                 current_tuning['linear'] = {
                     'solver': l_solver, 'alpha': l_alpha, 
                     'fit_intercept': l_fit_int, 'max_iter': l_max_iter, 
                     'tol': l_tol, 'l1_ratio': l1_ratio,
                     'positive': l_pos, 'random_state': l_rand,
                     'ridge_solver': l_ridge_solver, 'selection': l_selection
                 }
       
       # === POLYNOMIAL REGRESSION CONFIG ===
        if "Polynomial Regression" in selected_models:
             with st.expander("📉 Polynomial Config", expanded=True):
                 
                 # --- AI Preset Button ---
                 def apply_poly_preset():
                     # Expert Configuration for Polynomial Models
                     st.session_state.p_deg = 2             # Degree 2 is usually sufficient and stable
                     st.session_state.p_model = "ElasticNet" # Best for preventing overfitting in high dimensions
                     st.session_state.p_alp = 1.0           # Standard regularization
                     st.session_state.p_l1 = 0.5            # Balanced L1/L2
                     st.session_state.p_int = False         # Capture all interactions
                     st.session_state.p_bias = True         # Include bias
                     st.session_state.p_iter = 5000         # Sufficient iterations
                     st.session_state.p_tol = 0.0001        # High precision

                     # Check if we have previous Auto-Tune results to override
                     if "Polynomial Regression" in st.session_state.results:
                         cfg = st.session_state.results["Polynomial Regression"].get('config', {})
                         if isinstance(cfg, dict) and 'degree' in cfg:
                             # If we have auto-tuned results, use them but keep the robust ElasticNet settings
                             st.session_state.p_deg = int(cfg.get('degree', 2))
                             if 'alpha' in cfg: st.session_state.p_alp = float(cfg['alpha'])


                 if st.button("✨ Apply AI Recommendations", key="btn_apply_poly", help="Set parameters to Auto-Tune values", use_container_width=True):
                     apply_poly_preset()
                     st.rerun()
                 # ------------------------

                 # --- Initialize Default state ---
                 if 'p_deg' not in st.session_state: st.session_state.p_deg = 2
                 if 'p_alp' not in st.session_state: st.session_state.p_alp = 1.0
                 if 'p_bias' not in st.session_state: st.session_state.p_bias = False
                 if 'p_int' not in st.session_state: st.session_state.p_int = False
                 if 'p_model' not in st.session_state: st.session_state.p_model = 'Ridge'
                 if 'p_l1' not in st.session_state: st.session_state.p_l1 = 0.5
                 if 'p_iter' not in st.session_state: st.session_state.p_iter = 1000
                 if 'p_tol' not in st.session_state: st.session_state.p_tol = 0.001

                 c1, c2, c3 = st.columns([1,1,1])
                 with c1:
                     p_degree = st.slider("Degree", 1, 5, key="p_deg", help="Complexity of the curve.")
                 with c2:
                     p_model = st.selectbox("Model Type", ["Ridge", "Lasso", "ElasticNet"], key="p_model", help="Ridge (L2), Lasso (L1), ElasticNet (Mixed).")
                 with c3:
                     p_alpha = st.number_input("Alpha (Reg)", 0.0, 100.0, step=0.1, key="p_alp", help="Regularization strength.")
                 
                 if p_model == "ElasticNet":
                     p_l1 = st.slider("L1 Ratio (ElasticNet Only)", 0.0, 1.0, key="p_l1", help="0=Ridge, 1=Lasso")
                 else:
                     p_l1 = 0.5
                 
                 c4, c5 = st.columns(2)
                 with c4:
                     p_iter = st.number_input("Max Iterations", 100, 100000, step=1000, key="p_iter")
                 with c5:
                     p_tol = st.number_input("Tolerance", 1e-5, 1e-1, step=1e-4, format="%.5f", key="p_tol")
                 
                 p_bias = st.toggle("Include Bias Term", key="p_bias", help="Include a bias column (all 1s).")
                 p_inter = st.toggle("Interaction Features Only", key="p_int", help="Only produce interaction features (e.g. A*B) without squared terms (A^2).")
                 
                 current_tuning['poly'] = {
                     'degree': p_degree, 'interaction_only': p_inter, 'include_bias': p_bias, 
                     'alpha': p_alpha, 'model_type': p_model, 'l1_ratio': p_l1,
                     'max_iter': p_iter, 'tol': p_tol
                 }
                 
        # === NEURAL NETWORK CONFIG ===
        if "Neural Network" in selected_models:
             with st.expander("🧠 Neural Config", expanded=True):
                 
                 # --- AI Preset Button ---
                 def apply_neural_preset():
                     # Architecture
                     st.session_state.n_layers = "128, 64, 32"
                     st.session_state.n_act = "relu"
                     st.session_state.n_init = "he_normal"
                     
                     # Training
                     st.session_state.n_opt = "Adam"
                     st.session_state.n_loss = "mae" # Robust to outliers
                     st.session_state.n_lr = 0.001
                     st.session_state.n_ep = 300
                     st.session_state.n_bs = 32
                     st.session_state.n_mom = 0.9 # Placeholder (only if SGD)
                     st.session_state.n_shuff = True
                     
                     # Regularization
                     st.session_state.n_dr = 0.2
                     st.session_state.n_bn = True
                     st.session_state.n_l2 = 0.0001
                     
                     # Callbacks
                     st.session_state.n_es = 30
                     st.session_state.n_red = 15
                     st.session_state.n_fac = 0.5
                     st.session_state.n_val = 0.2

                 if st.button("✨ Apply AI Recommendations", key="btn_apply_nn", use_container_width=True):
                     apply_neural_preset()
                     st.rerun()
                 # ------------------------

                 st.markdown("**Architecture Design**")
                 if 'n_layers' not in st.session_state: st.session_state.n_layers = "64, 32"
                 n_layers_str = st.text_input("Hidden Layers", key="n_layers", help="Comma-separated neuron counts for each layer.")
                 
                 c1, c2 = st.columns(2)
                 with c1:
                     n_act = st.selectbox("Activation", ["relu", "tanh", "sigmoid", "elu", "linear"], key="n_act", help="Activation function.")
                 with c2:
                     n_init = st.selectbox("Initializer", ["glorot_uniform", "he_normal", "lecun_normal", "random_normal"], key="n_init", help="Weight initialization strategy.")
                 
                 
                 # --- Initialize Default state ---
                 if 'n_bn' not in st.session_state: st.session_state.n_bn = True
                 if 'n_dr' not in st.session_state: st.session_state.n_dr = 0.2
                 if 'n_lr' not in st.session_state: st.session_state.n_lr = 0.001
                 if 'n_ep' not in st.session_state: st.session_state.n_ep = 100
                 if 'n_bs' not in st.session_state: st.session_state.n_bs = 32
                 if 'n_l2' not in st.session_state: st.session_state.n_l2 = 0.001
                 if 'n_mom' not in st.session_state: st.session_state.n_mom = 0.9
                 if 'n_shuff' not in st.session_state: st.session_state.n_shuff = True

                 c3, c4 = st.columns(2)
                 with c3:
                     n_bn = st.toggle("Batch Norm", key="n_bn", help="Normalize layer inputs.")
                     n_shuff = st.toggle("Shuffle Data", key="n_shuff", help="Shuffle training data at each epoch.")
                 with c4:
                     n_l2 = st.number_input("L2 Regularization", 0.0, 0.1, 0.001, format="%.4f", key="n_l2", help="Weight decay to prevent overfitting.")
                 
                 c_do, c_bs = st.columns(2)
                 with c_do:
                     n_drop = st.slider("Dropout Rate", 0.0, 0.5, key="n_dr", help="Fraction of neurons to drop.")
                 with c_bs:
                     n_bs = st.selectbox("Batch Size", [16, 32, 64, 128, 256], key="n_bs", help="Number of samples per gradient update.")
                 
                 st.markdown("---")
                 st.markdown("**Training Strategy**")
                 c5, c6 = st.columns(2)
                 with c5:
                     n_opt = st.selectbox("Optimizer", ["Adam", "SGD", "RMSprop"], key="n_opt")
                     if n_opt in ["SGD", "RMSprop"]:
                         n_mom = st.slider("Momentum", 0.0, 0.99, 0.9, key="n_mom", help="Accelerates gradient descent.")
                     else:
                         n_mom = 0.0
                 with c6:
                     n_loss = st.selectbox("Loss Func", ["mse", "mae", "huber"], index=2, key="n_loss")

                 c7, c8 = st.columns(2)
                 with c7:
                     n_lr = st.selectbox("Learning Rate", [0.0001, 0.001, 0.01, 0.1], key="n_lr")
                 with c8:
                     n_epochs = st.number_input("Epochs", 50, 1000, step=50, key="n_ep")
                 
                 st.markdown("**Callbacks & Validation**")
                 n_val = st.slider("Validation Split", 0.1, 0.4, 0.2, key="n_val", help="Data fraction for validation.")
                 
                 c9, c10 = st.columns(2)
                 with c9:
                     n_es = st.number_input("Early Stop (Patience)", 5, 50, 30, key="n_es", help="Stop if no improvement.")
                 with c10:
                     n_reduce = st.number_input("Reduce LR (Patience)", 2, 20, 15, key="n_red", help="Reduce LR if plateaued.")
                 
                 n_factor = st.slider("Reduce LR Factor", 0.1, 0.9, 0.5, key="n_fac", help="Multiplicative factor.")
                 
                 try:
                     n_layers = [int(x.strip()) for x in n_layers_str.split(",")]
                 except:
                     n_layers = [64, 32]
                 current_tuning['neural'] = {
                     'layers': n_layers, 'lr': n_lr, 'epochs': n_epochs,
                     'activation': n_act, 'optimizer': n_opt, 'loss': n_loss,
                     'dropout_rate': n_drop, 'batch_norm': n_bn, 'validation_split': n_val,
                     'kernel_initializer': n_init, 'early_stop_patience': n_es,
                     'reduce_lr_patience': n_reduce, 'reduce_lr_factor': n_factor,
                     'batch_size': n_bs, 'l2': n_l2, 'momentum': n_mom, 'shuffle': n_shuff
                 }

    # Real-time Training Logic
    st.markdown("---")
    if st.button("🚀  เทรนโมเดล", type="primary", use_container_width=True):
        st.session_state.training_requested = True
        st.session_state.tuning_params = current_tuning
        st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HEADER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.markdown("""
<div style="padding:16px 0 8px;">
    <h1 style="font-size:2.2rem !important; margin:0 !important;">
        ✦ AI Pipeline <span style="font-weight:400; color:#6366f1;">Dashboard</span>
    </h1>
    <p style="color:#475569; font-size:0.9rem; margin:4px 0 0;">
        Boston Housing Price Prediction — เปรียบเทียบ 3 โมเดล Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TABS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN LOGIC
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Check for training request
if st.session_state.get('training_requested', False):
    st.session_state.training_requested = False
    # Retrieve params
    t_params = st.session_state.get('tuning_params', None)
    run_training(selected_models, tuning_params=t_params)
    st.rerun()

tabs = st.tabs(["📊 Overview", "🔧 Data", "📈 Linear", "📉 Poly", "🧠 Neural", "🎯 Compare", "💻 Code"])

# ── TAB 1: Overview ──────────────────────
with tabs[0]:
    section("📊", "Overview", "ภาพรวมผลลัพธ์ทั้งหมด")
    st.markdown("")

    # Results Check
    if not st.session_state.results:
        st.info("👈 กดปุ่ม **เทรนโมเดล** ด้านซ้ายเพื่อเริ่มต้น")
    else:
        results = st.session_state.results
        # Find best model
        best_model_name = max(results, key=lambda k: results[k]['r2'])
        best_val = results[best_model_name]
        
        # ── KPI Row ──
        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi("🏆 Champion", best_model_name, f"R² {best_val['r2']:.4f}", "emerald")
        with c2: kpi("⚡ Speed", f"{best_val.get('execution_time', 0):.2f}s", "Execution Time", "indigo")
        with c3: kpi("📉 Error", f"{best_val['rmse']:.3f}", "Root Mean Sq Error", "rose")
        
        # Improvement
        if len(results) > 1:
            worst_r2 = min(v['r2'] for v in results.values())
            imp = (best_val['r2'] - worst_r2) * 100
            with c4: kpi("🚀 Gain", f"+{imp:.1f}%", "vs Lowest Model", "amber")
        else:
             with c4: kpi("⏳ Status", "Ready", "Waiting for comparison", "slate")

        st.markdown("")

        # ── Analysis & Charts ──
        c1, c2 = st.columns([1.5, 1])

        with c1:

            st.markdown("##### 🧠 AI Insight: Why is this best?")
            
            # Ranking Analysis
            ranking_text = analyze_rankings(results)
            for rt in ranking_text:
                st.markdown(f"- {rt}")
            
            with st.expander("📚 วิธีอ่านค่า (Metric Guide)"):
                st.markdown("""
                - **Accuracy (R²)**: ยิ่งสูงยิ่งดี (สูงสุด 100%) บอกความแม่นยำของโมเดล
                - **Error (RMSE/MAE)**: ยิ่งต่ำยิ่งดี บอกว่าทายราคาผิดพลาดเฉลี่ยเป็นเงินเท่าไหร่
                - **Execution Time**: เวลาที่ใช้เทรน ยิ่งเร็วยิ่งดี ถ้าข้อมูลเยอะอาจต้องแลกมาด้วยความแม่นยำที่ลดลงเล็กน้อย
                - **Model Complexity**: โมเดลที่ซับซ้อน (Poly, Neural) อาจแม่นยำกว่า แต่เสี่ยงต่อการจำข้อสอบ (Overfitting)
                """)
            
            st.markdown("---")
            
            # Combined Actual vs Predicted
            st.markdown("##### 🎯 Combined Actual vs Predicted")
            fig = go.Figure()
            colors = {"Linear Regression": "#6366f1", "Polynomial Regression": "#10b981", "Neural Network": "#ec4899"}
            
            # Ideal line
            # 4. Error Distribution (Histogram)
            st.markdown("##### 📉 Error Distribution (Bias Analysis)")
            error_data = []
            for name, res in results.items():
                if 'chart_data' in res:
                    cd = res['chart_data']
                    errors = [p - a for p, a in zip(cd['y_pred'], cd['y_actual'])]
                    error_data.extend([{'Model': name, 'Error': e} for e in errors])
            
            if error_data:
                df_err = pd.DataFrame(error_data)
                fig_hist = px.histogram(df_err, x="Error", color="Model", barmode="overlay", nbins=30, opacity=0.7)
                fig_hist.update_layout(**plotly_layout(title="", xaxis_title="Prediction Error ($)", yaxis_title="Count", height=350))
                st.plotly_chart(fig_hist, use_container_width=True)

            # 5. Prediction Scatter Plot (Interactive)
            st.markdown("##### 🎯 Prediction Accuracy (Actual vs Predicted)")
            fig_scat = go.Figure()
            # Add Ideal Line
            if results:
                first_key = list(results.keys())[0]
                if 'chart_data' in results[first_key]:
                    cd = results[first_key]['chart_data']
                    min_val = min(min(cd['y_actual']), min(cd['y_pred']))
                    max_val = max(max(cd['y_actual']), max(cd['y_pred']))
                    fig_scat.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], 
                                             mode='lines', name='Perfect Prediction', line=dict(color='#94a3b8', dash='dash')))

            for name, res in results.items():
                if 'chart_data' in res:
                    cd = res['chart_data']
                    fig_scat.add_trace(go.Scatter(x=cd['y_actual'], y=cd['y_pred'], mode='markers', name=name, 
                                             marker=dict(size=7, opacity=0.7),
                                             hovertemplate='<b>Actual</b>: %{x}<br><b>Predicted</b>: %{y}<extra></extra>'))
            
            fig_scat.update_layout(**plotly_layout(title="", xaxis_title="Actual Price", yaxis_title="Predicted Price", height=400))
            st.plotly_chart(fig_scat, use_container_width=True)

            # 6. Top Misses Table
            st.markdown("##### ⚠️ Top 5 Worst Predictions (Biggest Errors)")
            misses = []
            for name, res in results.items():
                if 'chart_data' in res:
                    cd = res['chart_data']
                    for a, p in zip(cd['y_actual'], cd['y_pred']):
                        err_abs = abs(a - p)
                        misses.append({'Model': name, 'Actual': a, 'Predicted': p, 'Error': err_abs, 'Error %': (err_abs/a)*100})
            
            if misses:
                df_miss = pd.DataFrame(misses).sort_values('Error', ascending=False).head(5)
                st.dataframe(df_miss.style.format({'Actual': '${:,.2f}', 'Predicted': '${:,.2f}', 'Error': '${:,.2f}', 'Error %': '{:.2f}%'}))


        with c2:

            st.markdown("##### 🕸️ Model Comparison Radar")
            
            # Radar Data Prep
            categories = ['Accuracy (R²)', 'Speed (1/Time)', 'Precision (1/RMSE)', 'Simplicity (Low Params)']
            fig = go.Figure()
            
            max_r2 = max(r['r2'] for r in results.values())
            max_time = max(r.get('execution_time', 1) for r in results.values())
            min_rmse = min(r['rmse'] for r in results.values())
            
            for name, res in results.items():
                r2_norm = res['r2'] / max_r2 if max_r2 > 0 else 0
                time_norm = 1 - (res.get('execution_time', 0) / max_time) if max_time > 0 else 0
                rmse_norm = min_rmse / res['rmse'] if res['rmse'] > 0 else 0
                
                # Simplicity proxy: Linear=1, Poly=0.7, NN=0.4
                if "Linear" in name: simple = 1.0
                elif "Polynomial" in name: simple = 0.7
                else: simple = 0.4
                
                fig.add_trace(go.Scatterpolar(
                    r=[r2_norm, time_norm, rmse_norm, simple],
                    theta=categories,
                    fill='toself',
                    name=name,
                    line_color=colors.get(name, "#cbd5e1")
                ))
                
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, linecolor='rgba(255,255,255,0.1)')),
                margin=dict(t=20, b=20, l=40, r=40),
                height=300,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94a3b8'),
                legend=dict(orientation="h", y=-0.1)
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Residual Box Plot
            st.markdown("##### 📉 Residual Distribution")
            fig = go.Figure()
            for name, res in results.items():
                if 'chart_data' in res:
                    cd = res['chart_data']
                    residuals = np.array(cd['y_actual']) - np.array(cd['y_pred'])
                    fig.add_trace(go.Box(y=residuals, name=name.split()[0], marker_color=colors.get(name, "#cbd5e1")))
            
            fig.update_layout(**plotly_layout(title="", yaxis_title="Error (Actual - Pred)", height=250, showlegend=False))
            st.plotly_chart(fig, use_container_width=True)


        # ── Training Log ──
        with st.expander("📝 System Execution Log (Training History)", expanded=False):
            all_logs = []
            for name, res in results.items():
                if 'training_log' in res:
                    for log in res['training_log']:
                        all_logs.append(f"**{name}**: {log}")
            
            # Sort by timestamp? Actually logs already have timestamp.
            # But they are separate lists. Merging them might be messy if timestamps are not perfectly aligned or if sequential.
            # Since training is sequential in app.py, simply extending is fine.
            
            log_text = ""
            for name, res in results.items():
                if 'training_log' in res:
                    log_text += f"\n### 🔹 {name}\n"
                    log_text += "\n".join([f"- {l}" for l in res['training_log']])
            
            st.markdown(log_text)


        # ── Detailed Table ──


        st.markdown("##### 📋 ตารางสรุปผลลัพธ์")
        
        df = pd.DataFrame({k: {"R²": v["r2"], "RMSE": v["rmse"], "MAE": v.get("mae", 0)} for k, v in results.items()}).T
        df["CV Score"] = [d.get("cv", "-") for d in results.values()]
        df["Status"] = df["R²"].apply(lambda x: f"{get_status_emoji(x)} {get_status_text(x)}")
        df = df.sort_values("R²", ascending=False)
        st.dataframe(
            df.style.format({"R²": "{:.4f}", "RMSE": "{:.3f}", "MAE": "{:.3f}"}),
            use_container_width=True,
        )



# ── TAB 2: Data ──────────────────────────
with tabs[1]:
    section("🔧", "Data Preparation", "เตรียมข้อมูลและสร้าง Features ใหม่")
    st.markdown("")

    # Check for both data files
    has_raw   = os.path.exists("boston.csv")
    has_clean = os.path.exists("boston_clean.csv")

    if has_raw or has_clean:
        # ─ Data source selector ─
        data_source = st.radio(
            "เลือกข้อมูลที่ต้องการดู",
            [s for s in ["📦 Raw Data (boston.csv)" if has_raw else None, "✨ Clean Data (boston_clean.csv)" if has_clean else None] if s],
            horizontal=True, label_visibility="collapsed",
        )

        is_raw = "Raw" in data_source
        df_view = pd.read_csv("boston.csv" if is_raw else "boston_clean.csv")

        # ─ KPI row ─
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi("📄 Rows", f"{len(df_view):,}", "", "indigo")
        with c2:
            kpi("📊 Columns", str(len(df_view.columns)), "", "emerald")
        with c3:
            missing = int(df_view.isnull().sum().sum())
            kpi("⚠️ Missing", str(missing), "ค่าว่าง" if missing > 0 else "ไม่มี ✓", "rose" if missing > 0 else "emerald")
        with c4:
            kpi("🎯 Target", "MEDV", "ราคาบ้าน ($1000s)", "amber")

        st.markdown("")

        # ─ Sub-tabs inside Data ─
        dt1, dt2, dt3, dt4 = st.tabs(["📋 ข้อมูล", "📈 สถิติ", "🔗 Correlation", "📊 Distribution"])

        with dt1:
            st.markdown("##### ข้อมูลทั้งหมด")
            st.dataframe(df_view, use_container_width=True, height=480)
            st.caption(f"แสดงข้อมูลทั้งหมด {len(df_view):,} แถว × {len(df_view.columns)} คอลัมน์")
        with dt2:
            st.markdown("##### Descriptive Statistics")
            st.dataframe(df_view.describe().T.style.format("{:.3f}"), use_container_width=True, height=480)
        with dt3:
            st.markdown("##### Correlation Heatmap")
            numeric_cols = df_view.select_dtypes(include=np.number).columns.tolist()
            corr = df_view[numeric_cols].corr()
            fig = go.Figure(data=go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.columns,
                colorscale=[[0,"#312e81"],[0.5,"#0f172a"],[1,"#10b981"]],
                zmin=-1, zmax=1,
                text=np.round(corr.values, 2), texttemplate="%{text}",
                textfont=dict(size=8, color="#94a3b8"),
            ))
            fig.update_layout(**plotly_layout(height=max(400, len(numeric_cols)*28)))
            st.plotly_chart(fig, use_container_width=True)
        with dt4:
            st.markdown("##### Feature Distribution")
            dist_col = st.selectbox("เลือก Feature", numeric_cols, label_visibility="collapsed")
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=df_view[dist_col], nbinsx=40,
                marker=dict(color="#6366f1", line=dict(color="#818cf8", width=0.5)),
            ))
            fig.update_layout(**plotly_layout(title=f"Distribution: {dist_col}", xaxis_title=dist_col, yaxis_title="Count", height=360))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ ไม่พบไฟล์ข้อมูล (boston.csv หรือ boston_clean.csv)")


# ── TAB 3: Linear ────────────────────────
with tabs[2]:
    section("📈", "Linear Regression", "โมเดลเชิงเส้น 4 แบบ — OLS · Ridge · Lasso · ElasticNet")
    st.markdown("")

    # Results
    if "Linear Regression" in st.session_state.results:
        res = st.session_state.results["Linear Regression"]
        
        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi("Best Model", res['best_model_name'], f"Alpha: {res['best_alpha']:.4f}" if res['best_alpha'] else "OLS", "indigo")
        with c2: kpi("R² Score", f"{res['r2']:.4f}", "Test Set", "emerald")
        with c3: kpi("RMSE", f"{res['rmse']:.3f}", "Root Mean Sq Error", "rose")
        with c4: kpi("CV Score", res['cv'], "Cross-Validation", "cyan")

        st.markdown("")

        c1, c2 = st.columns([2.5, 1])

        with c1:

            st.markdown(f"##### Feature Importance ({res['best_model_name']})")
            
            if res['feature_importance']:
                feats = res['feature_importance']
                fig = go.Figure(go.Bar(
                    x=list(feats.values()), y=list(feats.keys()), orientation="h",
                    marker=dict(color=list(feats.values()), colorscale=[[0,"#6366f1"],[0.5,"#8b5cf6"],[1,"#a78bfa"]], cornerradius=4),
                    text=[f"{v:.2f}" for v in feats.values()], textposition="outside",
                    textfont=dict(color="#94a3b8"),
                ))
                fig.update_layout(**plotly_layout(height=280, showlegend=False, title=""))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("ℹ️ โมเดลนี้ไม่มี Feature Importance (หรือค่าเป็น 0 ทั้งหมด)")


        with c2:

            st.markdown("##### 💡 โมเดลแต่ละแบบ")
            st.markdown("""
**ElasticNet** — ผสม L1 + L2
            """)

            with st.expander("⚙️ Configuration Used"):
                st.json(res.get('config', '{}'))


            
            if 'comparison_df' in res:
    
                st.markdown("##### 🏆 ตารางเปรียบเทียบ Auto-Tune")
                st.markdown("Model ที่มี **CV R² (Mean)** สูงสุดคือโมเดลที่เสถียรที่สุดสำหรับข้อมูลชุดนี้")
                
                # Format to show Alpha and CV
                disp_df = res['comparison_df'].copy()
                disp_df['Alpha'] = disp_df['Alpha'].apply(lambda x: f"{x:.4f}" if x > 0 else "-")
                
                st.dataframe(
                    disp_df[['Model', 'Alpha', 'CV R² (Mean)', 'R² Test', 'RMSE']].style.format({
                        "CV R² (Mean)": "{:.4f}", 
                        "R² Test": "{:.4f}", 
                        "RMSE": "{:.2f}"
                    }), 
                    use_container_width=True, 
                    hide_index=True
                )
                
                best_model_name = res['best_model_name']
                st.success(f"💡 **AI's Choice:** เลือก **{best_model_name}** เพราะทำคะแนน Cross-Validation ได้ดีที่สุด")
    

        if 'chart_data' in res:

            st.markdown("##### 🎯 Actual vs Predicted (Validation Set)")
            cd = res['chart_data']
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cd['y_actual'], y=cd['y_pred'], mode='markers', name='Prediction', marker=dict(color='#6366f1', size=8, opacity=0.7)))
            fig.add_trace(go.Scatter(x=[min(cd['y_actual']), max(cd['y_actual'])], y=[min(cd['y_actual']), max(cd['y_actual'])], mode='lines', name='Ideal', line=dict(color='#10b981', dash='dash')))
            fig.update_layout(**plotly_layout(title="", xaxis_title="Actual Price", yaxis_title="Predicted Price", height=300))
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("⚠️ ยังไม่ได้เทรน Linear Regression (กด **🚀 เทรนโมเดล** ด้านซ้าย)")


# ── TAB 4: Polynomial ────────────────────
with tabs[3]:
    section("📉", "Polynomial Regression", "จับ Non-linear patterns ด้วย Polynomial Features + Ridge")
    st.markdown("")

    if "Polynomial Regression" in st.session_state.results:
        res = st.session_state.results["Polynomial Regression"]
        
        st.markdown(f"""
        <div style="margin-bottom:16px;">
            <span class="badge badge-success">🏆 Best Degree: {res['best_degree']}</span>
            <span class="badge badge-info">{res['n_features']} Features</span>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi("Degree", str(res['best_degree']), f"Alpha {res['best_alpha']:.2f}", "emerald")
        with c2: kpi("R² Score", f"{res['r2']:.4f}", "Test Set", "indigo")
        with c3: kpi("RMSE", f"{res['rmse']:.3f}", "Root Mean Sq Error", "rose")
        with c4: kpi("CV Score", res['cv'], "Cross-Validation", "violet")

        st.markdown("")

        c1, c2 = st.columns([2.5, 1])

        with c1:

            st.markdown("##### เปรียบเทียบ Degree")
            
            if 'degree_comparison' in res:
                comp_df = res['degree_comparison']
                fig = go.Figure(go.Bar(
                    x=comp_df['degree'].astype(str), y=comp_df['r2'],
                    marker=dict(color=["#475569", "#10b981", "#f59e0b", "#6366f1"], cornerradius=6),
                    text=[f"{v:.4f}" for v in comp_df['r2']], textposition="outside",
                    hovertext=[f"Alpha: {a:.2f}<br>CV: {c:.4f}" for a, c in zip(comp_df['alpha'], comp_df['cv_score'])],
                    textfont=dict(color="#94a3b8", size=13),
                ))
                fig.update_layout(**plotly_layout(title="", yaxis_title="R²", height=320, showlegend=False))
                fig.update_yaxes(range=[0.5, 1.0])
                st.plotly_chart(fig, use_container_width=True)
                
                # Table for detail
                st.info(f"💡 **AI's Choice:** Degree **{res['best_degree']}** (Alpha={res['best_alpha']}) ให้ผลลัพธ์ที่สมดุลที่สุด")


        with c2:
            
            # Fix NameError: define poly_max_degree safely
            if 'degree_comparison' in res and not res['degree_comparison'].empty:
                # Handle 'Interaction' string using coerce
                poly_max_degree = pd.to_numeric(res['degree_comparison']['degree'], errors='coerce').max()
                if pd.isna(poly_max_degree):
                     poly_max_degree = 0 # Fallback
            else:
                poly_max_degree = res['best_degree']

            st.markdown(f"##### ทำไม Degree {res['best_degree']}?")
            
            with st.expander("⚙️ Configuration Used"):
                st.json(res.get('config', '{}'))

            st.markdown(f"""
✅ Complex enough to fit patterns  
✅ Generalized enough for test set  
✅ Selected by Cross-Validation

| Metric | Value |
|---|---|
| Max Degree | {poly_max_degree} |
| Best α | {res['best_alpha']:.2f} |
            """)


        if 'chart_data' in res:

            st.markdown("##### 🎯 Actual vs Predicted (Validation Set)")
            cd = res['chart_data']
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cd['y_actual'], y=cd['y_pred'], mode='markers', name='Prediction', marker=dict(color='#f59e0b', size=8, opacity=0.7)))
            fig.add_trace(go.Scatter(x=[min(cd['y_actual']), max(cd['y_actual'])], y=[min(cd['y_actual']), max(cd['y_actual'])], mode='lines', name='Ideal', line=dict(color='#10b981', dash='dash')))
            fig.update_layout(**plotly_layout(title="", xaxis_title="Actual Price", yaxis_title="Predicted Price", height=300))
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("⚠️ ยังไม่ได้เทรน Polynomial Regression (กด **🚀 เทรนโมเดล** ด้านซ้าย)")


# ── TAB 5: Neural Net ────────────────────
with tabs[4]:
    section("🧠", "Neural Network", "Deep Learning — ResNet-style Architecture")
    st.markdown("")

    if "Neural Network" in st.session_state.results:
        res = st.session_state.results["Neural Network"]
        c1, c2, c3, c4 = st.columns(4)
        with c1: kpi("R²", f"{res['r2']:.4f}", "Test Set", "violet")
        with c2: kpi("RMSE", f"{res['rmse']:.3f}", "Root Mean Sq Error", "rose")
        with c3: kpi("MAE", f"{res['mae']:.3f}", "Mean Abs Error", "cyan")
        with c4: kpi("CV Score", res['cv'], "Cross-Validation", "indigo")

        st.markdown("")

        c1, c2 = st.columns([2.2, 1])

        with c1:

            st.markdown("##### 🏗️ Architecture")
            st.markdown("""
    <div class="arch-flow">
        <div class="arch-node" style="background:#312e81; color:#a5b4fc;">Input (Scaled)</div>
        <div class="arch-arrow">→</div>
        <div class="arch-node" style="background:#1e3a5f; color:#7dd3fc;">Dense(256) + BN + Drop</div>
        <div class="arch-arrow">→</div>
        <div class="arch-node" style="background:#064e3b; color:#6ee7b7;">Dense(128) + BN + Res</div>
    </div>
    <div class="arch-flow">
        <div class="arch-arrow">→</div>
        <div class="arch-node" style="background:#3b1a45; color:#d8b4fe;">Dense(64) + BN + Drop</div>
        <div class="arch-arrow">→</div>
        <div class="arch-node" style="background:#451a03; color:#fcd34d;">Dense(32) + Drop</div>
        <div class="arch-arrow">→</div>
        <div class="arch-node" style="background:#064e3b; color:#6ee7b7;">Output (1)</div>
    </div>
            """, unsafe_allow_html=True)


        with c2:

            st.markdown("##### ⚙️ Info")
            st.markdown(f"""
| Metric | Value |
|---|---|
| Epochs | {res.get('config', {}).get('epochs', 'N/A')} |
| Batch | {res.get('config', {}).get('batch_size', 'N/A')} |
| LR | {res.get('config', {}).get('lr', 'N/A')} |
| **Params** | **{res.get('params', 0):,}** |
| **MAPE** | **{res.get('mape', 0):.2f}%** |
            """)
            
            with st.expander("⚙️ Configuration Used"):
                st.json(res.get('config', '{}'))



        if 'chart_data' in res:

            st.markdown("##### 🎯 Actual vs Predicted (Validation Set)")
            cd = res['chart_data']
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cd['y_actual'], y=cd['y_pred'], mode='markers', name='Prediction', marker=dict(color='#ec4899', size=8, opacity=0.7)))
            fig.add_trace(go.Scatter(x=[min(cd['y_actual']), max(cd['y_actual'])], y=[min(cd['y_actual']), max(cd['y_actual'])], mode='lines', name='Ideal', line=dict(color='#10b981', dash='dash')))
            fig.update_layout(**plotly_layout(title="", xaxis_title="Actual Price", yaxis_title="Predicted Price", height=300))
            st.plotly_chart(fig, use_container_width=True)

    
    elif not KERAS_AVAILABLE:
        st.error("❌ TensorFlow is not installed. Please install specific dependencies.")
    else:
        st.info("⚠️ ยังไม่ได้เทรน Neural Network (กด **🚀 เทรนโมเดล** ด้านซ้าย)")


# ── TAB 6: Compare ───────────────────────
with tabs[5]:
    section("🎯", "Model Comparison", "เปรียบเทียบทุกโมเดลอย่างละเอียด")
    st.markdown("")

    # Diagnostic plots
    c1, c2 = st.columns(2)
    with c1:

        if os.path.exists("model_evaluation_plots.png"):
            st.markdown("##### Diagnostic Plots")
            st.image(Image.open("model_evaluation_plots.png"))
        else:
            st.info("📊 กด **เทรนโมเดล** เพื่อสร้าง Diagnostic Plots")


    with c2:

        if os.path.exists("model_comparison_bars.png"):
            st.markdown("##### Comparison Chart")
            st.image(Image.open("model_comparison_bars.png"))
        else:
            st.info("📈 กด **เทรนโมเดล** เพื่อสร้าง Comparison Chart")


    # Radar

    st.markdown("##### 🕸️ Radar Comparison")
    cats = ["R²", "1/RMSE", "1/MAE", "Speed", "Simplicity"]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[0.81, 1/3.593, 1/2.647, 0.95, 0.95], theta=cats, fill="toself",
        name="Linear", line=dict(color="#6366f1", width=2),
        fillcolor="rgba(99,102,241,0.08)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=[0.91, 1/2.550, 1/1.965, 0.80, 0.70], theta=cats, fill="toself",
        name="Polynomial", line=dict(color="#10b981", width=2),
        fillcolor="rgba(16,185,129,0.08)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=[0.89, 1/2.754, 1/2.083, 0.50, 0.30], theta=cats, fill="toself",
        name="Neural Net", line=dict(color="#8b5cf6", width=2),
        fillcolor="rgba(139,92,246,0.08)",
    ))
    fig.update_layout(**plotly_layout(
        height=440,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, gridcolor="rgba(148,163,184,0.06)", color="#475569", showticklabels=False),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.06)", color="#94a3b8"),
        ),
    ))
    st.plotly_chart(fig, use_container_width=True)


    # Readiness

    st.markdown("##### ✅ Production Readiness")
    ready = {
        "Polynomial Regression": {"r2": 0.9051, "label": "Excellent · พร้อมใช้งาน", "badge": "badge-success"},
        "Neural Network":        {"r2": 0.8892, "label": "Very Good · แนะนำ",      "badge": "badge-warning"},
        "Linear Regression":     {"r2": 0.8116, "label": "Good · ใช้ได้ดี",          "badge": "badge-info"},
    }
    for name, info in ready.items():
        st.markdown(f"""
        <div style="display:flex; align-items:center; justify-content:space-between; padding:12px 0; border-bottom:1px solid rgba(148,163,184,0.06);">
            <div>
                <span style="font-weight:600; color:#e2e8f0;">{name}</span>
                <span style="margin-left:12px; color:#64748b; font-size:0.82rem;">{info['label']}</span>
            </div>
            <span class="badge {info['badge']}">R² {info['r2']:.4f}</span>
        </div>
        """, unsafe_allow_html=True)



# ── TAB 7: Code ──────────────────────────
with tabs[6]:
    section("💻", "Source Code", "ดูและแก้ไขโค้ดของแต่ละโมดูล")
    st.markdown("")

    code_map = {
        "📦  Data Preparation":      "data_preparation.py",
        "📈  Linear Regression":     "model_linear_regression.py",
        "📉  Polynomial Regression": "model_polynomial_regression.py",
        "🧠  Neural Network":        "model_neural_network.py",
        "🎯  Model Evaluation":      "model_evaluation.py",
        "🔄  Main Pipeline":         "main.py",
    }


    pick = st.selectbox("เลือกโมดูล", list(code_map.keys()), label_visibility="collapsed")
    if pick:
        fpath = code_map[pick]
        if os.path.exists(fpath):
            original_code = load_code(fpath)
            edited_code = st.text_area(
                "แก้ไขโค้ดด้านล่าง",
                value=original_code,
                height=500,
                key=f"code_editor_{fpath}",
                label_visibility="collapsed",
            )
            c1, c2 = st.columns([1, 4])
            with c1:
                if st.button("💾  บันทึก", key=f"save_{fpath}", type="primary", use_container_width=True):
                    try:
                        with open(fpath, "w", encoding="utf-8") as f:
                            f.write(edited_code)
                        st.success(f"✅ บันทึก {fpath} สำเร็จ!")
                    except Exception as e:
                        st.error(f"❌ บันทึกไม่ได้: {e}")
            with c2:
                if edited_code != original_code:
                    st.caption("⚠️ มีการแก้ไข — อย่าลืมกดบันทึก")
                else:
                    st.caption("ไม่มีการเปลี่ยนแปลง")
        else:
            st.error(f"❌ ไม่พบ: {fpath}")



# ━━━ Footer ━━━
st.markdown("---")
st.markdown("""
<div style="text-align:center; padding:16px 0 24px; color:#334155;">
    <p style="font-size:0.78rem; margin:0;">✦ AI Pipeline Dashboard · Built with Streamlit · Best R² 90.51%</p>
</div>
""", unsafe_allow_html=True)
