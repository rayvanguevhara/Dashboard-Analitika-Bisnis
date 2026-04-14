"""
B2B Sales Pipeline Dashboard
Senior Data Scientist & Streamlit UI/UX Expert Edition
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="B2B Sales Pipeline Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# THEME & GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Base ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Background ── */
    .stApp { background: #0f1117; }
    section[data-testid="stSidebar"] { background: #161b27 !important; border-right: 1px solid #1e2d40; }

    /* ── KPI Cards ── */
    .kpi-grid { display: flex; gap: 16px; margin-bottom: 8px; }
    .kpi-card {
        flex: 1; padding: 20px 24px; border-radius: 12px;
        background: linear-gradient(135deg, #1a2236 0%, #1e2d40 100%);
        border: 1px solid #2a3f5f; position: relative; overflow: hidden;
    }
    .kpi-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0;
        height: 3px; border-radius: 12px 12px 0 0;
    }
    .kpi-card.green::before  { background: linear-gradient(90deg, #00c853, #69f0ae); }
    .kpi-card.blue::before   { background: linear-gradient(90deg, #2979ff, #82b1ff); }
    .kpi-card.purple::before { background: linear-gradient(90deg, #aa00ff, #ea80fc); }
    .kpi-card.orange::before { background: linear-gradient(90deg, #ff6d00, #ffd180); }
    .kpi-label { font-size: 11px; font-weight: 600; letter-spacing: 1.2px;
                 text-transform: uppercase; color: #6b7a99; margin-bottom: 6px; }
    .kpi-value { font-size: 28px; font-weight: 700; color: #e8eaf6; line-height: 1.1; }
    .kpi-delta { font-size: 12px; font-weight: 500; margin-top: 6px; }
    .kpi-delta.pos { color: #00c853; } .kpi-delta.neg { color: #ff5252; }

    /* ── Section headers ── */
    .section-header {
        font-size: 13px; font-weight: 600; letter-spacing: 1.5px;
        text-transform: uppercase; color: #4a6fa5;
        border-left: 3px solid #2979ff; padding-left: 10px; margin: 20px 0 12px;
    }

    /* ── Expander insight box ── */
    .insight-box {
        background: linear-gradient(135deg, #0d1f33 0%, #112240 100%);
        border: 1px solid #1e3a5f; border-left: 4px solid #2979ff;
        border-radius: 8px; padding: 16px 20px; font-size: 14px;
        color: #a8b2d8; line-height: 1.7;
    }
    .insight-box b { color: #ccd6f6; }
    .insight-box .highlight { color: #64ffda; font-weight: 600; }
    .insight-box .warn { color: #ffb74d; font-weight: 600; }

    /* ── Tab styling ── */
    button[data-baseweb="tab"] {
        font-size: 13px !important; font-weight: 600 !important;
        letter-spacing: 0.5px;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #4fc3f7 !important;
    }

    /* ── Plotly chart container ── */
    .js-plotly-plot { border-radius: 10px; }

    /* ── Divider ── */
    hr { border-color: #1e2d40 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
PLOTLY_TEMPLATE = "plotly_dark"
COLOR_WON       = "#00c853"
COLOR_LOST      = "#ff5252"
COLOR_ACCENT    = "#4fc3f7"
COLOR_SEQ       = px.colors.sequential.Viridis
COLOR_QUAL      = px.colors.qualitative.Bold

CHART_BG        = "rgba(15,17,23,0)"
PAPER_BG        = "rgba(15,17,23,0)"
GRID_COLOR      = "#1e2d40"

def fig_base(fig):
    """Apply consistent dark theme to any Plotly figure."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=CHART_BG,
        font=dict(family="Inter, sans-serif", color="#a8b2d8", size=12),
        margin=dict(l=16, r=16, t=48, b=16),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2d40", borderwidth=1),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, showgrid=True)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, showgrid=True)
    return fig

# ─────────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Loading pipeline data…")
def load_data(path: str = "Data_Gabungan.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["engage_date"] = pd.to_datetime(df["engage_date"], errors="coerce")
    df["close_date"]  = pd.to_datetime(df["close_date"],  errors="coerce")
    df["close_value"] = pd.to_numeric(df["close_value"], errors="coerce").fillna(0)
    df["sales_price"] = pd.to_numeric(df["sales_price"], errors="coerce").fillna(0)
    df["month_year"]  = df["close_date"].dt.to_period("M").astype(str)
    df["quarter"]     = df["close_date"].dt.to_period("Q").astype(str)
    df["is_won"]      = (df["deal_stage"] == "Won").astype(int)
    # Normalise typo in sector
    df["sector"] = df["sector"].str.strip().str.lower().replace({"technolgy": "technology"})
    return df

# ─────────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────────
def build_sidebar(df: pd.DataFrame):
    with st.sidebar:
        st.markdown("## 🔭 Filter Dashboard")
        st.markdown("---")

        st.markdown("#### 🌏 Regional Office")
        offices = sorted(df["regional_office"].dropna().unique())
        sel_offices = st.multiselect("", offices, default=offices, key="offices",
                                     placeholder="Select regions…")

        st.markdown("#### 👔 Manager")
        managers = sorted(df["manager"].dropna().unique())
        sel_managers = st.multiselect("", managers, default=managers, key="managers",
                                      placeholder="Select managers…")

        st.markdown("#### 🗓️ Date Range (Close Date)")
        min_d = df["close_date"].min().date()
        max_d = df["close_date"].max().date()
        date_range = st.date_input("", (min_d, max_d), min_value=min_d, max_value=max_d)

        st.markdown("#### 🎯 Deal Stage")
        stages = sorted(df["deal_stage"].dropna().unique())
        sel_stages = st.multiselect("", stages, default=stages, key="stages",
                                    placeholder="Select stages…")

        st.markdown("---")
        st.caption("📌 Data: B2B Sales Pipeline  \n🔄 Filters apply to all tabs")

    return sel_offices, sel_managers, date_range, sel_stages


def apply_filters(df, sel_offices, sel_managers, date_range, sel_stages):
    mask = (
        df["regional_office"].isin(sel_offices) &
        df["manager"].isin(sel_managers) &
        df["deal_stage"].isin(sel_stages)
    )
    if len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask &= df["close_date"].between(start, end)
    return df[mask].copy()

st.title("📈 B2B Sales Pipeline Dashboard")
st.markdown("Eksplorasi performa tim penjualan, tren pendapatan, dan keberhasilan produk secara interaktif.")

# ─────────────────────────────────────────────
# HELPER: EMPTY DATA GUARD
# ─────────────────────────────────────────────
def empty_state(msg="No data matches the selected filters."):
    st.info(f"🔍 {msg}", icon="ℹ️")

# ─────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────
def render_kpis(df: pd.DataFrame):
    won  = df[df["deal_stage"] == "Won"]
    lost = df[df["deal_stage"] == "Lost"]

    total_rev   = won["close_value"].sum()
    total_deals = len(won)
    total_all   = len(df)
    win_rate    = (total_deals / total_all * 100) if total_all else 0
    avg_deal    = won["close_value"].mean() if len(won) else 0
    avg_cycle   = (won["close_date"] - won["engage_date"]).dt.days.mean() if len(won) else 0

    def fmt_currency(v):
        if v >= 1_000_000: return f"${v/1_000_000:.2f}M"
        if v >= 1_000:     return f"${v/1_000:.1f}K"
        return f"${v:.0f}"

    cards = [
        ("green",  "💰 Total Revenue Won",    fmt_currency(total_rev),
         f"From {total_deals:,} won deals"),
        ("blue",   "🎯 Win Rate",             f"{win_rate:.1f}%",
         f"{total_deals} Won  ·  {len(lost)} Lost"),
        ("purple", "📦 Total Deals Tracked",  f"{total_all:,}",
         f"Active pipeline snapshot"),
        ("orange", "⚡ Avg. Deal Value",      fmt_currency(avg_deal),
         f"Avg. cycle: {avg_cycle:.0f} days"),
    ]

    html = '<div class="kpi-grid">'
    for color, label, value, sub in cards:
        html += f"""
        <div class="kpi-card {color}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta pos">{sub}</div>
        </div>"""
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TAB 1: TEAM & AGENT PERFORMANCE
# ─────────────────────────────────────────────
def tab_team_performance(df: pd.DataFrame):
    st.markdown('<div class="section-header">Q1 & Q2 · Team & Agent Performance</div>',
                unsafe_allow_html=True)

    if df.empty:
        empty_state(); return

    won = df[df["deal_stage"] == "Won"].copy()

    # ── Row 1: Manager Revenue + Regional Pie ──
    col1, col2 = st.columns([3, 2])

    with col1:
        mgr = (won.groupby("manager")
               .agg(total_revenue=("close_value","sum"),
                    deals_won=("close_value","count"))
               .reset_index()
               .sort_values("total_revenue", ascending=True))

        fig = px.bar(mgr, x="total_revenue", y="manager", orientation="h",
                     text="total_revenue", color="total_revenue",
                     color_continuous_scale="Blues",
                     title="💼 Total Revenue Won by Manager",
                     labels={"total_revenue":"Revenue ($)", "manager":"Manager"})
        fig.update_traces(texttemplate="$%{x:,.0f}", textposition="outside",
                          marker_line_width=0)
        fig.update_coloraxes(showscale=False)
        fig = fig_base(fig)
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        reg = (won.groupby("regional_office")["close_value"]
               .sum().reset_index())
        fig2 = px.pie(reg, values="close_value", names="regional_office",
                      title="🌏 Revenue Share by Region",
                      color_discrete_sequence=["#4fc3f7","#00c853","#aa00ff"],
                      hole=0.45)
        fig2.update_traces(textinfo="percent+label", pull=[0.05]*len(reg))
        fig2 = fig_base(fig2)
        fig2.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # ── Row 2: Agent Quadrant ──
    st.markdown('<div class="section-header">Agent Performance Quadrant (Win Count vs Revenue)</div>',
                unsafe_allow_html=True)

    agent_perf = (df.groupby("sales_agent").apply(
        lambda g: pd.Series({
            "deals_won"    : (g["deal_stage"] == "Won").sum(),
            "total_revenue": g.loc[g["deal_stage"]=="Won","close_value"].sum(),
            "win_rate"     : (g["deal_stage"]=="Won").mean()*100,
            "manager"      : g["manager"].mode()[0] if len(g) > 0 else "Unknown",
            "total_deals"  : len(g),
        })
    , include_groups=False).reset_index())

    avg_rev  = agent_perf["total_revenue"].mean()
    avg_wins = agent_perf["deals_won"].mean()

    fig3 = px.scatter(
        agent_perf, x="deals_won", y="total_revenue",
        size="win_rate", color="manager",
        hover_name="sales_agent",
        hover_data={"deals_won":True, "total_revenue":":.2f",
                    "win_rate":":.1f", "manager":True},
        title="🎯 Agent Performance Quadrant  ·  Size = Win Rate %",
        labels={"deals_won":"Deals Won", "total_revenue":"Total Revenue ($)",
                "manager":"Manager"},
        color_discrete_sequence=COLOR_QUAL,
        size_max=28,
    )

    # Add agent name labels
    for _, row in agent_perf.iterrows():
        fig3.add_annotation(
            x=row["deals_won"], y=row["total_revenue"],
            text=row["sales_agent"].split()[0],
            showarrow=False, font=dict(size=9, color="#ccd6f6"),
            xshift=0, yshift=14,
        )

    # Quadrant lines
    fig3.add_hline(y=avg_rev,  line_dash="dot", line_color="#ffb74d",
                   annotation_text=f"Avg Rev ${avg_rev:,.0f}",
                   annotation_font_color="#ffb74d")
    fig3.add_vline(x=avg_wins, line_dash="dot", line_color="#ef5350",
                   annotation_text=f"Avg Wins {avg_wins:.1f}",
                   annotation_font_color="#ef5350")

    # Quadrant shading
    fig3.add_shape(type="rect",
        x0=0, y0=0, x1=avg_wins, y1=avg_rev,
        fillcolor="rgba(255,82,82,0.04)", line_width=0)
    fig3.add_annotation(
        x=avg_wins*0.45, y=avg_rev*0.1,
        text="⚠️ Lagging Behind", showarrow=False,
        font=dict(size=11, color="#ef5350", family="Inter"))

    fig3 = fig_base(fig3)
    fig3.update_layout(height=500)
    st.plotly_chart(fig3, use_container_width=True)

    # ── Row 3: Agent Revenue Breakdown Heatmap ──
    st.markdown('<div class="section-header">Agent Revenue Heatmap by Manager</div>',
                unsafe_allow_html=True)
    heatmap_df = (won.groupby(["manager","sales_agent"])["close_value"]
                  .sum().reset_index())
    pivot = heatmap_df.pivot(index="manager", columns="sales_agent", values="close_value").fillna(0)

    fig4 = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="Viridis",
        hoverongaps=False,
        text=[[f"${v:,.0f}" for v in row] for row in pivot.values],
        texttemplate="%{text}",
        textfont={"size":10},
    ))
    fig4.update_layout(
        title="Revenue Heatmap: Manager × Agent",
        xaxis_title="Sales Agent", yaxis_title="Manager",
        paper_bgcolor=PAPER_BG, plot_bgcolor=CHART_BG,
        font=dict(family="Inter", color="#a8b2d8"),
        margin=dict(l=16, r=16, t=48, b=80), height=280,
    )
    st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────
# TAB 2: PRODUCT ANALYSIS
# ─────────────────────────────────────────────
def tab_product_analysis(df: pd.DataFrame):
    st.markdown('<div class="section-header">Q4 · Product Win Rate & Revenue Analysis</div>',
                unsafe_allow_html=True)

    if df.empty:
        empty_state(); return

    prod = df.groupby("product").apply(
        lambda g: pd.Series({
            "win_rate"     : (g["deal_stage"]=="Won").mean()*100,
            "total_revenue": g.loc[g["deal_stage"]=="Won","close_value"].sum(),
            "total_deals"  : len(g),
            "won_deals"    : (g["deal_stage"]=="Won").sum(),
            "avg_deal_val" : g.loc[g["deal_stage"]=="Won","close_value"].mean(),
            "series"       : g["series"].mode()[0] if len(g) > 0 else "Unknown",
        })
    , include_groups=False).reset_index().sort_values("win_rate", ascending=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        fig = px.bar(
            prod, x="win_rate", y="product", orientation="h",
            color="total_revenue", color_continuous_scale="Viridis",
            text="win_rate",
            title="🏅 Product Win Rate (%) — Colored by Total Revenue",
            labels={"win_rate":"Win Rate (%)", "product":"Product",
                    "total_revenue":"Total Revenue ($)"},
        )
        fig.update_traces(texttemplate="%{x:.1f}%", textposition="outside",
                          marker_line_width=0)
        fig.update_coloraxes(colorbar_title="Revenue ($)", colorbar_tickformat="$,.0f")
        fig = fig_base(fig)
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(
            prod.sort_values("total_revenue", ascending=True),
            x="total_revenue", y="product", orientation="h",
            color="won_deals", color_continuous_scale="Blues",
            text="total_revenue",
            title="💰 Total Revenue by Product",
            labels={"total_revenue":"Revenue ($)", "product":"Product",
                    "won_deals":"Won Deals"},
        )
        fig2.update_traces(texttemplate="$%{x:,.0f}", textposition="outside",
                           marker_line_width=0)
        fig2 = fig_base(fig2)
        fig2.update_layout(height=380)
        fig2.update_coloraxes(showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Scatter: Win Rate vs Avg Deal Value (bubble = total deals) ──
    st.markdown('<div class="section-header">Win Rate vs Avg Deal Value (Bubble = Total Deals)</div>',
                unsafe_allow_html=True)

    fig3 = px.scatter(
        prod, x="win_rate", y="avg_deal_val",
        size="total_deals", color="series",
        text="product",
        title="🔍 Win Rate vs. Average Deal Value per Product",
        labels={"win_rate":"Win Rate (%)", "avg_deal_val":"Avg Deal Value ($)",
                "series":"Series"},
        color_discrete_sequence=COLOR_QUAL,
        size_max=50,
    )
    fig3.update_traces(textposition="top center", textfont_size=11)
    fig3 = fig_base(fig3)
    fig3.update_layout(height=420)
    st.plotly_chart(fig3, use_container_width=True)

    # ── Win vs Lost Stacked Bar per product ──
    stage_prod = (df.groupby(["product","deal_stage"])
                  .size().reset_index(name="count"))
    fig4 = px.bar(
        stage_prod, x="product", y="count", color="deal_stage",
        barmode="stack",
        title="📊 Deal Outcome Distribution per Product",
        color_discrete_map={"Won": COLOR_WON, "Lost": COLOR_LOST},
        labels={"count":"# Deals","product":"Product","deal_stage":"Stage"},
    )
    fig4 = fig_base(fig4)
    fig4.update_layout(height=320)
    st.plotly_chart(fig4, use_container_width=True)

# ─────────────────────────────────────────────
# TAB 3: REVENUE TREND
# ─────────────────────────────────────────────
def tab_revenue_trend(df: pd.DataFrame):
    st.markdown('<div class="section-header">Q3 · Revenue Trends Over Time</div>',
                unsafe_allow_html=True)

    if df.empty:
        empty_state(); return

    won = df[df["deal_stage"] == "Won"].copy()
    if won.empty:
        empty_state("No Won deals in selected filters."); return

    granularity = st.radio(
        "Time Granularity", ["Monthly", "Quarterly"],
        horizontal=True, key="granularity"
    )
    grp_col = "month_year" if granularity == "Monthly" else "quarter"

    trend = (won.groupby(grp_col).agg(
        revenue=("close_value","sum"),
        deals=("close_value","count"),
        avg_deal=("close_value","mean"),
    ).reset_index().sort_values(grp_col))

    trend["revenue_cum"] = trend["revenue"].cumsum()

    # ── Main trend line ──
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Bar(
        x=trend[grp_col], y=trend["revenue"],
        name="Revenue", marker_color="#1565c0",
        opacity=0.6, showlegend=True,
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=trend[grp_col], y=trend["revenue"],
        mode="lines+markers",
        name="Revenue Trend",
        line=dict(color=COLOR_ACCENT, width=3),
        marker=dict(size=9, color=COLOR_ACCENT,
                    line=dict(color="#0d1f33", width=2)),
        showlegend=True,
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=trend[grp_col], y=trend["revenue_cum"],
        mode="lines+markers",
        name="Cumulative Revenue",
        line=dict(color=COLOR_WON, width=2, dash="dash"),
        marker=dict(size=7, color=COLOR_WON),
        showlegend=True,
    ), secondary_y=True)

    fig.update_layout(
        title=f"📈 {granularity} Revenue Trend & Cumulative Revenue",
        xaxis_title=granularity, height=430,
        paper_bgcolor=PAPER_BG, plot_bgcolor=CHART_BG,
        font=dict(family="Inter", color="#a8b2d8"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=16, r=16, t=48, b=16),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, title_text="Revenue ($)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Revenue ($)", secondary_y=True,
                     gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

    # ── Revenue by Product over time ──
    st.markdown('<div class="section-header">Revenue by Product Over Time</div>',
                unsafe_allow_html=True)

    trend_prod = (won.groupby([grp_col, "product"])["close_value"]
                  .sum().reset_index().sort_values(grp_col))

    fig2 = px.line(
        trend_prod, x=grp_col, y="close_value", color="product",
        markers=True,
        title=f"🧩 {granularity} Revenue Breakdown by Product",
        labels={"close_value":"Revenue ($)", grp_col: granularity},
        color_discrete_sequence=COLOR_QUAL,
    )
    fig2.update_traces(line_width=2.5, marker_size=8)
    fig2 = fig_base(fig2)
    fig2.update_layout(height=380)
    st.plotly_chart(fig2, use_container_width=True)

    # ── Revenue by Region over time ──
    col1, col2 = st.columns(2)
    with col1:
        trend_reg = (won.groupby([grp_col, "regional_office"])["close_value"]
                     .sum().reset_index().sort_values(grp_col))
        fig3 = px.area(
            trend_reg, x=grp_col, y="close_value",
            color="regional_office",
            title=f"🌏 Revenue by Region",
            color_discrete_sequence=["#4fc3f7","#00c853","#aa00ff"],
            labels={"close_value":"Revenue ($)", grp_col: granularity},
        )
        fig3 = fig_base(fig3)
        fig3.update_layout(height=320)
        st.plotly_chart(fig3, use_container_width=True)

    with col2:
        deals_trend = (df.groupby([grp_col, "deal_stage"])
                       .size().reset_index(name="count")
                       .sort_values(grp_col))
        fig4 = px.bar(
            deals_trend, x=grp_col, y="count", color="deal_stage",
            barmode="group",
            title=f"📊 Deal Outcomes Over Time",
            color_discrete_map={"Won":COLOR_WON, "Lost":COLOR_LOST},
            labels={"count":"# Deals", grp_col: granularity},
        )
        fig4 = fig_base(fig4)
        fig4.update_layout(height=320)
        st.plotly_chart(fig4, use_container_width=True)

  

# ─────────────────────────────────────────────
# TAB 4: ADVANCED EXPLORATION
# ─────────────────────────────────────────────
def tab_advanced(df: pd.DataFrame):
    st.markdown('<div class="section-header">Extra Insights · Client Intelligence & Pipeline Health</div>',
                unsafe_allow_html=True)

    if df.empty:
        empty_state(); return

    won = df[df["deal_stage"] == "Won"].copy()

    col1, col2 = st.columns(2)

    # ── Donut: Revenue by Sector ──
    with col1:
        sector_rev = (won.groupby("sector")["close_value"]
                      .sum().reset_index().sort_values("close_value", ascending=False))
        fig = px.pie(
            sector_rev, values="close_value", names="sector",
            title="🏭 Revenue Won by Client Sector",
            color_discrete_sequence=px.colors.qualitative.Vivid,
            hole=0.5,
        )
        fig.update_traces(textinfo="percent+label",
                          hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.0f}<br>Share: %{percent}")
        fig = fig_base(fig)
        fig.update_layout(height=380, showlegend=True,
                          legend=dict(orientation="v", x=1.01))
        st.plotly_chart(fig, use_container_width=True)

    # ── Win Rate by Sector (bar) ──
    with col2:
        sector_wr = df.groupby("sector").apply(
            lambda g: pd.Series({
                "win_rate": (g["deal_stage"]=="Won").mean()*100,
                "total_deals": len(g),
            })
        , include_groups=False).reset_index().sort_values("win_rate", ascending=True)

        fig2 = px.bar(
            sector_wr, x="win_rate", y="sector", orientation="h",
            color="win_rate", color_continuous_scale="Teal",
            text="win_rate",
            title="📊 Win Rate (%) by Sector",
            labels={"win_rate":"Win Rate (%)", "sector":"Sector"},
        )
        fig2.update_traces(texttemplate="%{x:.1f}%", textposition="outside")
        fig2.update_coloraxes(showscale=False)
        fig2 = fig_base(fig2)
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)


    # ── Funnel: Deal Stage Funnel ──
    col3, col4 = st.columns(2)

    with col3:
        stage_counts = df["deal_stage"].value_counts().reset_index()
        stage_counts.columns = ["stage","count"]
        stage_counts["revenue"] = stage_counts["stage"].map(
            df.groupby("deal_stage")["close_value"].sum())

        fig4 = go.Figure(go.Funnel(
            y=stage_counts["stage"].tolist(),
            x=stage_counts["count"].tolist(),
            textinfo="value+percent initial",
            marker=dict(color=["#00c853","#ff5252","#ffb74d","#42a5f5"]),
        ))
        fig4.update_layout(
            title="📐 Deal Stage Funnel (by Count)",
            paper_bgcolor=PAPER_BG, plot_bgcolor=CHART_BG,
            font=dict(family="Inter", color="#a8b2d8"),
            margin=dict(l=16, r=16, t=48, b=16), height=340,
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        # Days to close distribution (Won deals)
        won2 = won.copy()
        won2["days_to_close"] = (won2["close_date"] - won2["engage_date"]).dt.days
        won2 = won2[won2["days_to_close"] > 0]

        fig5 = px.histogram(
            won2, x="days_to_close", color="product",
            nbins=30, barmode="overlay", opacity=0.75,
            title="⏱️ Sales Cycle Length Distribution (Won Deals)",
            labels={"days_to_close":"Days to Close","product":"Product"},
            color_discrete_sequence=COLOR_QUAL,
        )
        fig5.add_vline(x=won2["days_to_close"].median(), line_dash="dot",
                       line_color="#ffb74d",
                       annotation_text=f"Median: {won2['days_to_close'].median():.0f}d",
                       annotation_font_color="#ffb74d")
        fig5 = fig_base(fig5)
        fig5.update_layout(height=340)
        st.plotly_chart(fig5, use_container_width=True)

    # ── Revenue Concentration (Top accounts) ──
    st.markdown('<div class="section-header">Revenue Concentration — Top Client Accounts</div>',
                unsafe_allow_html=True)

    top_accts = (won.groupby("account")
                 .agg(revenue=("close_value","sum"),
                      deals=("close_value","count"),
                      sector=("sector","first"))
                 .reset_index()
                 .sort_values("revenue", ascending=False)
                 .head(15))

    fig6 = px.bar(
        top_accts, x="revenue", y="account", orientation="h",
        color="sector", text="revenue",
        title="🏢 Top 15 Client Accounts by Revenue",
        labels={"revenue":"Revenue ($)", "account":"Account"},
        color_discrete_sequence=COLOR_QUAL,
    )
    fig6.update_traces(texttemplate="$%{x:,.0f}", textposition="outside")
    fig6 = fig_base(fig6)
    fig6.update_layout(height=450)
    st.plotly_chart(fig6, use_container_width=True)

  

# ─────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────
def main():
    # ── Load Data ──
    try:
        df_raw = load_data("Data_Gabungan.csv")
    except FileNotFoundError:
        st.error("❌ `Data_Gabungan.csv` not found. Place the file in the same directory as `app.py`.")
        st.stop()

    # ── Sidebar Filters ──
    sel_offices, sel_managers, date_range, sel_stages = build_sidebar(df_raw)

    # ── Apply Filters ──
    df = apply_filters(df_raw, sel_offices, sel_managers, date_range, sel_stages)

    # ── Header ──
    col_logo, col_title = st.columns([1, 11])
    with col_logo:
        st.markdown("## 📊")
    with col_title:
        st.markdown("## B2B Sales Pipeline Dashboard")
        st.caption(f"Showing **{len(df):,}** records · "
                   f"{len(df[df['deal_stage']=='Won']):,} Won · "
                   f"{len(df[df['deal_stage']=='Lost']):,} Lost")

    st.markdown("---")

    # ── KPI Section ──
    if df.empty:
        st.warning("⚠️ No data matches the current filters. Please adjust your selections.")
        st.stop()

    render_kpis(df)
    st.markdown("---")

    # ── Tabs ──
    t1, t2, t3, t4 = st.tabs([
        "🏆  Team & Agent Performance",
        "📦  Product Analysis",
        "📈  Revenue Trends",
        "🔍  Advanced Insights",
    ])

    with t1: tab_team_performance(df)
    with t2: tab_product_analysis(df)
    with t3: tab_revenue_trend(df)
    with t4: tab_advanced(df)

    # ── Footer ──
    st.markdown("---")
    st.caption("Built with Streamlit & Plotly  ·  B2B Sales Pipeline Analytics Dashboard  ·  Data: CRM Export")


if __name__ == "__main__":
    main()