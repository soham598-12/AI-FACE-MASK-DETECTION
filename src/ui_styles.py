"""Reusable CSS styling and HTML card helpers for the Streamlit dashboard."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    """Inject modern dark-slate dashboard typography, cards, and status badges."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }

        /* Sidebar polish */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #0B1120 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        .sidebar-brand {
            padding: 1rem 1rem 0.9rem 1rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.18), rgba(6, 182, 212, 0.12));
            border: 1px solid rgba(56, 189, 248, 0.28);
            margin-bottom: 1rem;
        }

        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #F8FAFC;
            letter-spacing: -0.01em;
            margin: 0;
        }

        .sidebar-brand-team {
            font-size: 0.78rem;
            font-weight: 600;
            color: #38BDF8;
            margin-top: 0.25rem;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Hero section */
        .hero-card {
            padding: 2rem 2.2rem;
            border-radius: 18px;
            background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.18), transparent 45%),
                        linear-gradient(135deg, #111827 0%, #0F172A 100%);
            border: 1px solid rgba(56, 189, 248, 0.24);
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
            margin-bottom: 1.4rem;
        }

        .hero-pill {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.30);
            margin-bottom: 0.75rem;
            font-family: 'JetBrains Mono', monospace;
        }

        .hero-title {
            font-size: 2.15rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
            margin: 0 0 0.6rem 0;
            letter-spacing: -0.025em;
        }

        .hero-subtitle {
            font-size: 1.02rem;
            color: #CBD5E1;
            line-height: 1.6;
            margin: 0;
            max-width: 820px;
        }

        /* Info / metric cards */
        .dash-card {
            padding: 1.25rem 1.35rem;
            border-radius: 14px;
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.16);
            box-shadow: 0 4px 16px rgba(2, 6, 23, 0.28);
            height: 100%;
        }

        .dash-card h4 {
            margin: 0 0 0.45rem 0;
            font-size: 1rem;
            font-weight: 700;
            color: #F1F5F9;
        }

        .dash-card p {
            margin: 0;
            font-size: 0.9rem;
            color: #94A3B8;
            line-height: 1.55;
        }

        .kpi-card {
            padding: 1.1rem 1.25rem;
            border-radius: 14px;
            background: linear-gradient(180deg, #111827 0%, #0F172A 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }

        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }

        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
        }

        .kpi-sub {
            font-size: 0.78rem;
            color: #38BDF8;
            margin-top: 0.28rem;
        }

        /* Status pills */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.68rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }

        .badge-green {
            color: #34D399;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
        }

        .badge-red {
            color: #F87171;
            background: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(239, 68, 68, 0.35);
        }

        .badge-amber {
            color: #FBBF24;
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.35);
        }

        .badge-blue {
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.35);
        }

        /* Pipeline steps */
        .step-box {
            padding: 1rem;
            border-radius: 12px;
            background: #0F172A;
            border: 1px solid rgba(56, 189, 248, 0.2);
            text-align: center;
        }

        .step-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            color: #38BDF8;
            margin-bottom: 0.3rem;
        }

        .step-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.25rem;
        }

        .step-desc {
            font-size: 0.78rem;
            color: #94A3B8;
            line-height: 1.4;
        }

        /* Team member cards */
        .member-card {
            padding: 1.35rem 1.15rem;
            border-radius: 16px;
            background: linear-gradient(180deg, #111827 0%, #0F172A 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            text-align: center;
        }

        .member-avatar {
            width: 54px;
            height: 54px;
            margin: 0 auto 0.75rem auto;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
            font-weight: 800;
            color: #0B1120;
            background: linear-gradient(135deg, #38BDF8 0%, #2563EB 100%);
        }

        .member-name {
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.2rem;
        }

        .member-role {
            font-size: 0.8rem;
            color: #38BDF8;
            font-weight: 500;
        }

        /* Section divider */
        .section-heading {
            font-size: 1.25rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 1.25rem 0 0.75rem 0;
            letter-spacing: -0.01em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a compact KPI metric card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(text: str, variant: str = "blue") -> str:
    """Return an HTML status pill span."""
    return f'<span class="status-badge badge-{variant}">{text}</span>'
