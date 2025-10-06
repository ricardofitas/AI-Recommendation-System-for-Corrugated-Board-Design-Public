# streamlit_app.py — ALL-IN-ONE (UI + selector engine + AI helpers)
import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import requests
from typing import Tuple, Dict, Any, List

# =============== Matplotlib: transparent figures for dark Streamlit themes ===============
plt.rcParams["figure.facecolor"]  = "none"
plt.rcParams["axes.facecolor"]    = "none"
plt.rcParams["savefig.facecolor"] = "none"

# =========================
# Optional dependency: Plotly (graceful fallback if missing)
# =========================
try:
    import plotly.express as px  # noqa: F401
    HAS_PLOTLY = True
except Exception:
    px = None
    HAS_PLOTLY = False

# =========================
# App config
# =========================
st.set_page_config(
    page_title="AI Recommendation System for Corrugated Board Design",
    layout="wide"
)

PARETO_PATH = "Pareto.xlsx"   # keep the file next to this script

# =========================
# OpenRouter helper
# =========================
def ask_openrouter_chat(prompt: str, api_key: str, model: str = "meta-llama/llama-3.3-70b-instruct") -> str:
    """Minimal wrapper with graceful error handling."""
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501/",
        "X-Title": "Corrugated Packaging Recommender"
    }
    sys = (
        "You are an expert assistant for a corrugated packaging decision tool using a fixed, pre-computed Pareto table. "
        "Outputs are the FIRST TWO columns (objectives) chosen by the dataset. Inputs (user preferences) are the LAST THREE columns. "
        "All other columns are design variables. The app min–max normalizes the two objective axes to [0,1], builds a preference "
        "direction from three sliders (low weight, high ECT, high OoP), and selects the Pareto row with minimum perpendicular distance, "
        "with a small forward bonus along the line. If the table lacks price/cost, provide only qualitative cost guidance. "
        "Do not claim ML predictions—reason only from the uploaded table and general engineering trade-offs."
    )
    data = {
        "model": model,
        "messages": [{"role":"system","content":sys},{"role":"user","content":prompt}],
        "temperature": 0.6
    }
    try:
        r = requests.post(url, headers=headers, json=data, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        return f":warning: Could not reach OpenRouter: {e}"
    except KeyError:
        return ":warning: Unexpected response format from OpenRouter."

# =========================
# Core selector engine (merged from recommender_model_training.py)
# =========================
@st.cache_data(show_spinner=False)
def load_pareto(path: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    if df.shape[1] < 5:
        raise ValueError("Pareto file must have at least 5 columns (2 outputs, ≥1 design, 3 inputs).")
    return df

def detect_role(name: str) -> str:
    n = str(name).lower().strip()
    if "weight/stress_ect" in n:            return "ratio_weight_ect"
    if "weight/stiffness_oop" in n:         return "ratio_weight_oop"
    if n.startswith("weight"):              return "weight"
    if "ect" in n:                          return "ect"
    if "oop" in n or "stiffness" in n or "fct" in n or "ezz" in n: return "oop"
    if "cost" in n or "price" in n:         return "cost"
    if any(k in n for k in ["liner","thickness_liner","flute","thickness_flute","wavelength","amplitude","höhe","height","typ","type"]):
        return "design"
    return "unknown"

def map_pref_scalar(obj_name: str, w_weight: float, w_ect: float, w_oop: float) -> float:
    role = detect_role(obj_name)
    if role == "ratio_weight_ect": return 0.5*(w_weight + w_ect)
    if role == "ratio_weight_oop": return 0.5*(w_weight + w_oop)
    if role == "weight":           return w_weight
    if role == "ect":              return w_ect
    if role == "oop":              return w_oop
    return 0.5  # neutral if unknown

def pick_nearest_indices(dfp: pd.DataFrame, obj_x: str, obj_y: str, prefs: Tuple[float,float,float]):
    """Returns (best_index, X_normalized, dist_array, unit_vector, t_projection)"""
    w_weight, w_ect, w_oop = prefs
    X = dfp[[obj_x, obj_y]].copy()
    Xn = (X - X.min()) / (X.max() - X.min() + 1e-12)

    w_x = map_pref_scalar(obj_x, w_weight, w_ect, w_oop)
    w_y = map_pref_scalar(obj_y, w_weight, w_ect, w_oop)
    v = np.array([w_x, w_y], dtype=float)
    if np.allclose(v, 0): v = np.array([1.0, 1.0])
    v = v / (np.linalg.norm(v) + 1e-12)

    P = Xn.values
    t = P @ v                  # projection length along v
    proj = np.outer(t, v)      # projected points on the line
    dist = np.linalg.norm(P - proj, axis=1)
    score = dist - 0.10 * t    # small forward bonus
    best_idx = int(np.argmin(score))
    return best_idx, Xn, dist, v, t

def board_mass_grams(tw_mm: float, L_mm: float, W_mm: float, density_g_cm3: float = 0.587) -> float:
    """Quick panel mass estimate in grams, given thickness tw and LxW in mm."""
    return tw_mm * L_mm * W_mm * density_g_cm3 / 1000.0

def build_param_descriptions(all_cols: List[str], obj_x: str, obj_y: str,
                             input_cols: List[str], design_cols: List[str]) -> Dict[str, str]:
    param_descriptions: Dict[str,str] = {}
    for col in all_cols:
        role = detect_role(col)
        if col in [obj_x, obj_y]:
            group = "Output (objective)"
        elif col in input_cols:
            group = "Input (preference slider)"
        elif col in design_cols:
            group = "Design variable"
        else:
            group = "Custom"

        if role in ["weight", "ratio_weight_ect", "ratio_weight_oop"]:
            desc = "Weight-related metric. Lower is better when weight is prioritized."
        elif role == "ect":
            desc = "Edge Crush Test strength (in-plane). Higher is better."
        elif role == "oop":
            desc = "Out-of-plane stiffness / flat-crush related. Higher is better."
        elif role == "cost":
            desc = "Price/Cost measure (lower is cheaper)."
        elif role == "design":
            desc = "Geometric/material design parameter."
        else:
            desc = "Dataset parameter."

        param_descriptions[col] = f"{group}: {desc}"
    return param_descriptions

# =========================
# Load data once
# =========================
try:
    dfp = load_pareto(PARETO_PATH)
except Exception as e:
    st.error(f"Failed to load '{PARETO_PATH}': {e}")
    st.stop()

all_cols   = list(dfp.columns)
obj_x, obj_y = all_cols[0], all_cols[1]     # outputs (objectives): FIRST TWO columns
input_cols = all_cols[-3:]                  # inputs (sliders): LAST THREE columns
design_cols = all_cols[2:-3]                # design variables: middle columns
has_cost = any(detect_role(c) == "cost" for c in all_cols)

# =========================
# UI — Title & Sidebar
# =========================
st.title("AI Recommendation System for Corrugated Board Design")

with st.sidebar:
    st.subheader("Dataset Overview")
    st.write(f"**Outputs (objectives):** {obj_x}, {obj_y}")
    st.write(f"**Inputs (sliders):** {', '.join(input_cols)}")
    if design_cols:
        st.write(f"**Design variables:** {', '.join(design_cols)}")
    st.caption("Both objective axes are min–max normalized to [0,1] for the plot & selection logic.")

    # Column descriptions (for the bot context)
    param_descriptions = build_param_descriptions(all_cols, obj_x, obj_y, input_cols, design_cols)

    st.subheader("💬 Packaging Knowledge Bot")
    api_key_sidebar = st.text_input("🔑 OpenRouter API Key (Sidebar Bot)", type="password", key="sidebar_bot_key")
    user_query = st.text_input("Ask about scaling, any column, or price impact:")
    if user_query and api_key_sidebar:
        price_note = "This table includes a price/cost column." if has_cost else \
                     "This table has NO price/cost column; provide only qualitative price guidance."
        param_context = "\n".join([f"- {k}: {v}" for k, v in param_descriptions.items()])
        sidebar_prompt = (
            f"Objectives (X,Y): '{obj_x}', '{obj_y}'.\n"
            f"Inputs (sliders): {', '.join(input_cols)}.\n"
            f"Design variables: {', '.join(design_cols) if design_cols else '(none)'}.\n"
            "Scaling: Both objective axes are min–max normalized to [0,1]. Selection picks the point nearest to the "
            "preference line from the origin (with a small bonus for being farther along the line).\n"
            f"{price_note}\n\n"
            f"Column descriptions:\n{param_context}\n\n"
            f"User question: {user_query}\n"
            "Answer succinctly and practically."
        )
        with st.spinner("Answering..."):
            st.markdown(ask_openrouter_chat(sidebar_prompt, api_key_sidebar))
    elif user_query and not api_key_sidebar:
        st.warning("Please enter your API key above to ask the bot.")

# =========================
# Preference sliders (mapped to the LAST THREE columns in your file)
# =========================
colP1, colP2, colP3 = st.columns(3)
with colP1: w_weight = st.slider(f"Importance: {input_cols[0]}", 0.0, 1.0, 0.33, 0.01)
with colP2: w_ect    = st.slider(f"Importance: {input_cols[1]}", 0.0, 1.0, 0.33, 0.01)
with colP3: w_oop    = st.slider(f"Importance: {input_cols[2]}", 0.0, 1.0, 0.34, 0.01)

# Scenario A (base)
idx_A, XnA, distA, vA, tA = pick_nearest_indices(dfp, obj_x, obj_y, (w_weight, w_ect, w_oop))

# Optional Scenario B for comparison
compare_mode = st.checkbox("Compare with Scenario B?", value=False)
idx_B = None; XnB=None; vB=None
if compare_mode:
    with st.expander("Scenario B settings"):
        colB1, colB2, colB3 = st.columns(3)
        with colB1: w_weight_B = st.slider(f"Importance: {input_cols[0]} (B)", 0.0, 1.0, w_weight, 0.01)
        with colB2: w_ect_B    = st.slider(f"Importance: {input_cols[1]} (B)", 0.0, 1.0, w_ect, 0.01)
        with colB3: w_oop_B    = st.slider(f"Importance: {input_cols[2]} (B)", 0.0, 1.0, w_oop, 0.01)
        idx_B, XnB, distB, vB, tB = pick_nearest_indices(dfp, obj_x, obj_y, (w_weight_B, w_ect_B, w_oop_B))

# =========================
# Themed Pareto plot (normalized, transparent, white legend text)
# =========================
def plot_pareto(XnA: pd.DataFrame, idx_A: int, vA: np.ndarray,
                XnB: pd.DataFrame = None, idx_B: int = None):
    text_color = "#FFFFFF"  # white for dark themes
    muted_line = "#888888"
    color_A    = "#FF4B4B"
    color_B    = "#3773FF"

    fig, ax = plt.subplots(figsize=(6.8, 5.2), facecolor="none")
    ax.set_facecolor("none")

    # Cloud of Pareto points
    ax.scatter(
        XnA[obj_x], XnA[obj_y],
        s=40, alpha=0.65, marker='o',
        edgecolors="black", linewidths=0.3,
        label="Pareto points"
    )

    # Scenario A
    xA, yA = float(XnA.iloc[idx_A][obj_x]), float(XnA.iloc[idx_A][obj_y])
    for s, a in [(140*2.6, 0.10), (140*1.9, 0.16), (140*1.4, 0.22)]:
        ax.scatter([xA], [yA], s=s, marker='o', color=color_A, alpha=a, edgecolors="none", zorder=2)
    ax.scatter(xA, yA, s=140, marker='o', color=color_A, edgecolors="black", linewidths=0.7, zorder=3, label="Scenario A")
    ax.annotate("A", (xA, yA), textcoords="offset points", xytext=(8, 6), ha="left",
                color=text_color, fontsize=10, weight="bold")

    # Scenario B (optional)
    if XnB is not None and idx_B is not None:
        xB, yB = float(XnB.iloc[idx_B][obj_x]), float(XnB.iloc[idx_B][obj_y])
        for s, a in [(140*2.6, 0.10), (140*1.9, 0.16), (140*1.4, 0.22)]:
            ax.scatter([xB], [yB], s=s, marker='o', color=color_B, alpha=a, edgecolors="none", zorder=2)
        ax.scatter(xB, yB, s=140, marker='^', color=color_B, edgecolors="black", linewidths=0.7, zorder=3, label="Scenario B")
        ax.annotate("B", (xB, yB), textcoords="offset points", xytext=(8, 6), ha="left",
                    color=text_color, fontsize=10, weight="bold")

    # Preference direction (short segment to unit vector tip)
    ax.plot([0, vA[0]], [0, vA[1]], linestyle="--", linewidth=2, color=muted_line, label="Preference direction")

    # Styling
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.35, color=text_color)
    ax.set_xlabel(f"{obj_x} (normalized)", color=text_color)
    ax.set_ylabel(f"{obj_y} (normalized)", color=text_color)
    ax.set_title("Pareto front — closest to preference line", color=text_color, pad=10)
    ax.tick_params(colors=text_color)
    for spine in ax.spines.values():
        spine.set_edgecolor(text_color)
        spine.set_alpha(0.4)

    leg = ax.legend(frameon=True)
    leg.get_frame().set_alpha(0.08)
    leg.get_frame().set_edgecolor(text_color)
    for txt in leg.get_texts():
        txt.set_color(text_color)

    fig.tight_layout()
    return fig

fig = plot_pareto(XnA, idx_A, vA, XnB if compare_mode and idx_B is not None else None, idx_B)

# === (5) Interactive hover plot toggle (Plotly) — safe even if Plotly isn't installed ===
use_plotly = st.checkbox(
    "Interactive hover plot (Plotly)",
    value=False,
    help="Show tooltips for each row",
    disabled=not HAS_PLOTLY
)
if use_plotly and HAS_PLOTLY:
    # Build a normalized view for plotting with hover tooltips from original df
    df_hover = dfp.copy()
    df_hover["_norm_x"] = XnA[obj_x].values
    df_hover["_norm_y"] = XnA[obj_y].values
    df_hover["_is_A"] = False
    df_hover.loc[idx_A, "_is_A"] = True
    if compare_mode and idx_B is not None and XnB is not None:
        df_hover["_is_B"] = False
        df_hover.loc[idx_B, "_is_B"] = True

    hover_cols = [obj_x, obj_y] + design_cols + input_cols

    fig_plotly = px.scatter(
        df_hover,
        x="_norm_x",
        y="_norm_y",
        hover_data=hover_cols,
        title="Pareto (normalized to [0,1])",
    )

    # Emphasize A
    fig_plotly.add_scatter(
        x=[XnA.iloc[idx_A][obj_x]],
        y=[XnA.iloc[idx_A][obj_y]],
        mode="markers+text",
        marker=dict(size=14, symbol="circle"),
        text=["A"],
        textposition="top center",
        name="Scenario A",
    )
    # Emphasize B if present
    if compare_mode and idx_B is not None and XnB is not None:
        fig_plotly.add_scatter(
            x=[XnB.iloc[idx_B][obj_x]],
            y=[XnB.iloc[idx_B][obj_y]],
            mode="markers+text",
            marker=dict(size=14, symbol="triangle-up"),
            text=["B"],
            textposition="top center",
            name="Scenario B",
        )

    fig_plotly.update_layout(
        xaxis_title=f"{obj_x} (normalized)",
        yaxis_title=f"{obj_y} (normalized)",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_plotly, use_container_width=True)
else:
    if not HAS_PLOTLY:
        st.info("Plotly is not installed. To enable interactive hover, run: pip install plotly")
    st.pyplot(fig, clear_figure=True)

# =========================
# Always-On AI Analysis
# =========================
st.subheader("📊 AI Analysis of Current Pareto Selection")
api_key_input_auto = st.text_input("🔑 OpenRouter API Key for auto-analysis", type="password", key="auto_ai_key")
if api_key_input_auto:
    rowA: Dict[str, Any] = dfp.iloc[idx_A].to_dict()
    rowB: Dict[str, Any] = dfp.iloc[idx_B].to_dict() if compare_mode and idx_B is not None else None
    price_cols = [c for c in all_cols if detect_role(c) == "cost"]

    header = (
        f"Objectives (X,Y): '{obj_x}', '{obj_y}' (min–max normalized to [0,1]).\n"
        f"Inputs (sliders): {', '.join(input_cols)}.\n"
        "Selection rule: nearest to the preference line from origin + small forward bonus.\n"
        + ("Price column(s): " + ", ".join(price_cols) + "\n" if price_cols else
           "No price/cost column → only qualitative cost guidance.\n")
    )

    if compare_mode and rowB:
        prompt = (
            header +
            f"Scenario A: {obj_x}={rowA.get(obj_x)}, {obj_y}={rowA.get(obj_y)}; "
            f"prefs A: {input_cols[0]}={w_weight:.2f}, {input_cols[1]}={w_ect:.2f}, {input_cols[2]}={w_oop:.2f}\n"
            f"Scenario B: {obj_x}={rowB.get(obj_x)}, {obj_y}={rowB.get(obj_y)}; "
            f"prefs B: {input_cols[0]}={w_weight_B:.2f}, {input_cols[1]}={w_ect_B:.2f}, {input_cols[2]}={w_oop_B:.2f}\n"
            f"Scenario A design info: {[(c, rowA.get(c)) for c in design_cols]}\n"
            f"Scenario B design info: {[(c, rowB.get(c)) for c in design_cols]}\n"
            "Compare which scenario better serves each goal (weight/ECT/OoP), explain trade-offs, and suggest design tweaks."
        )
    else:
        prompt = (
            header +
            f"Selected Pareto point: {obj_x}={rowA.get(obj_x)}, {obj_y}={rowA.get(obj_y)}; "
            f"prefs: {input_cols[0]}={w_weight:.2f}, {input_cols[1]}={w_ect:.2f}, {input_cols[2]}={w_oop:.2f}\n"
            f"Design info: {[(c, rowA.get(c)) for c in design_cols]}\n"
            "Explain what this point implies, trade-offs, and design suggestions."
        )
    with st.spinner("Generating AI analysis…"):
        st.markdown(ask_openrouter_chat(prompt, api_key_input_auto))
else:
    st.info("Enter your OpenRouter API key above to see AI-generated Pareto analysis.")

# =========================
# Details (JSON snapshot of the chosen rows)
# =========================
def show_row(label: str, idx: int):
    row = dfp.iloc[idx]
    st.subheader(f"{label}: Closest Pareto point")
    info = {obj_x: row[obj_x], obj_y: row[obj_y]}
    if design_cols:
        info.update({c: row[c] for c in design_cols})
    # Include raw input-column values for transparency
    info.update({c: row[c] for c in input_cols})
    # Convert to JSON-safe types
    out: Dict[str, Any] = {}
    for k, v in info.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            out[k] = float(v)
        else:
            out[k] = v
    st.json(out)

if compare_mode and idx_B is not None:
    c1, c2 = st.columns(2)
    with c1: show_row("Scenario A", idx_A)
    with c2: show_row("Scenario B", idx_B)
else:
    show_row("Scenario A", idx_A)

# === (7) Export current recommendation(s) — placed right after JSON snapshot ===
from io import StringIO

def _make_export_series(label: str, idx: int) -> pd.Series:
    """Create a tidy Series for export with objectives, design vars, and input columns."""
    row = dfp.iloc[idx]
    cols = [obj_x, obj_y] + (design_cols if design_cols else []) + input_cols
    s = row[cols]
    s.index = [f"{label} | {c}" for c in s.index]  # prefix for clarity if both A and B are exported
    return s

st.subheader("⬇️ Export recommendation")
if compare_mode and idx_B is not None:
    sA = _make_export_series("A", idx_A)
    sB = _make_export_series("B", idx_B)
    export_df = pd.concat([sA, sB]).to_frame(name="value")

    # CSV
    buf_csv = StringIO()
    export_df.to_csv(buf_csv)
    st.download_button(
        "Download A & B (CSV)",
        buf_csv.get_value(),
        file_name="recommendations_AB.csv",
        mime="text/csv"
    )

    # JSON (flat)
    json_payload = {
        "Scenario_A": dfp.iloc[idx_A][[obj_x, obj_y] + (design_cols if design_cols else []) + input_cols].to_dict(),
        "Scenario_B": dfp.iloc[idx_B][[obj_x, obj_y] + (design_cols if design_cols else []) + input_cols].to_dict(),
    }
    st.download_button(
        "Download A & B (JSON)",
        pd.Series(json_payload).to_json(),
        file_name="recommendations_AB.json",
        mime="application/json"
    )
else:
    sA = _make_export_series("A", idx_A)
    export_df = sA.to_frame(name="value")

    # CSV
    buf_csv = StringIO()
    export_df.to_csv(buf_csv)
    st.download_button(
        "Download Scenario A (CSV)",
        buf_csv.getvalue(),
        file_name="recommendation_A.csv",
        mime="text/csv"
    )

    # JSON
    json_payload = {
        "Scenario_A": dfp.iloc[idx_A][[obj_x, obj_y] + (design_cols if design_cols else []) + input_cols].to_dict()
    }
    st.download_button(
        "Download Scenario A (JSON)",
        pd.Series(json_payload).to_json(),
        file_name="recommendation_A.json",
        mime="application/json"
    )

# =========================
# Weight converter utility
# =========================
with st.expander("Convert tw (mm) to grams for a panel"):
    tw = st.number_input("tw (mm)", value=1.0101, step=0.01)
    L  = st.number_input("Length L (mm)", value=100.0, step=1.0)
    W  = st.number_input("Width W (mm)", value=25.0, step=1.0)
    grams = board_mass_grams(tw, L, W, 0.587)
    st.write(f"Estimated mass: **{grams:.3f} g**")

# =========================
# (Optional) Embedded console-style demo of the selector)
# =========================
with st.expander("🔧 Console demo (sanity check of selector)"):
    w_weight_demo, w_ect_demo, w_oop_demo = 0.33, 0.33, 0.34
    idx_demo, Xn_demo, _, _, _ = pick_nearest_indices(dfp, obj_x, obj_y, (w_weight_demo, w_ect_demo, w_oop_demo))
    st.code(
        f"== Pareto file loaded ==\n"
        f"Objective X: {obj_x}\n"
        f"Objective Y: {obj_y}\n"
        f"Inputs (sliders): {input_cols}\n"
        f"Design variables: {design_cols if design_cols else '(none detected)'}\n"
        f"Rows: {len(dfp)}\n\n"
        f"== Example selection with preferences ==\n"
        f"Importance → weight={w_weight_demo:.2f}, ECT={w_ect_demo:.2f}, OoP/FCT={w_oop_demo:.2f}\n"
        f"Closest Pareto row index: {idx_demo}\n"
        f"Objectives: {{{obj_x}: {dfp.iloc[idx_demo][obj_x]}, {obj_y}: {dfp.iloc[idx_demo][obj_y]}}}\n",
        language="text"
    )