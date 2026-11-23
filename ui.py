"""
Twin Builder - Streamlit HTML components in the MH Emerald & Gold identity.

Every HTML snippet is built on ONE line before being handed to
``st.markdown``: Streamlit renders markdown first, and four-space indentation
inside an HTML string turns the block into a code block.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import streamlit as st

import theme

T = theme.tokens(dark=True)


def inject_css() -> None:
    """Global styles: fonts, surfaces, and the few widgets Streamlit exposes."""
    css = (
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&"
        "family=JetBrains+Mono:wght@400;600;700&display=swap');"
        f".stApp{{background:{T['ground']};}}"
        f"html,body,[class*='css']{{font-family:{theme.FONT_SANS};color:{T['ink']};}}"
        f"section[data-testid='stSidebar']{{background:{T['surface']};"
        f"border-right:1px solid {T['line']};}}"
        f"h1,h2,h3,h4{{font-family:{theme.FONT_SANS};color:{T['ink']};"
        "letter-spacing:-0.01em;}"
        "h1{font-weight:800;font-size:32px;}h2{font-weight:700;font-size:22px;}"
        f"code,pre{{font-family:{theme.FONT_MONO};}}"
        f"[data-testid='stMetricValue']{{font-family:{theme.FONT_MONO};"
        f"color:{T['ink']};}}"
        f"hr{{border-color:{T['line']};}}"
        f".stDataFrame{{border:1px solid {T['line']};border-radius:{theme.RADIUS['md']};}}"
        f"div.stButton>button{{background:{T['surface2']};color:{T['ink']};"
        f"border:1px solid {T['line']};border-radius:{theme.RADIUS['sm']};"
        "font-weight:600;}"
        f"div.stButton>button:hover{{border-color:{theme.EMERALD};"
        f"color:{theme.EMERALD};}}"
    )
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def masthead(title: str, subtitle: str) -> None:
    mark = (
        f"<div style=\"display:flex;align-items:center;gap:14px;\">"
        f"<div style=\"width:44px;height:44px;border-radius:{theme.RADIUS['md']};"
        f"background:{theme.EMERALD};display:flex;align-items:center;"
        f"justify-content:center;font-family:{theme.FONT_SANS};font-weight:800;"
        f"font-size:17px;color:{T['ground']};\">MH</div>"
        f"<div><div style=\"font-size:30px;font-weight:800;color:{T['ink']};"
        f"line-height:1.1;\">{title}</div>"
        f"<div style=\"height:3px;width:52px;background:{theme.GOLD};"
        "margin:7px 0 7px 0;border-radius:2px;\"></div>"
        f"<div style=\"font-size:14px;color:{T['ink_soft']};\">{subtitle}</div>"
        "</div></div>"
    )
    st.markdown(mark, unsafe_allow_html=True)


def simulated_badge(text: str = "All data on this page is simulated") -> None:
    html = (
        f"<span style=\"display:inline-block;padding:4px 11px;"
        f"border-radius:{theme.RADIUS['pill']};background:rgba(230,185,74,0.14);"
        f"border:1px solid {theme.GOLD};color:{theme.GOLD};"
        f"font-family:{theme.FONT_MONO};font-size:11px;font-weight:600;"
        f"letter-spacing:0.08em;text-transform:uppercase;\">{text}</span>"
    )
    st.markdown(html, unsafe_allow_html=True)


def kpi_row(items: Sequence[Dict[str, object]]) -> None:
    """Each item: {label, value, note (optional), tone: good|warning|neutral}."""
    cols = st.columns(len(items)) if items else []
    tones = {"good": theme.EMERALD, "warning": theme.GOLD,
             "critical": theme.CRITICAL, "neutral": T["ink"]}
    for col, item in zip(cols, items):
        colour = tones.get(str(item.get("tone", "neutral")), T["ink"])
        note = str(item.get("note", ""))
        html = (
            f"<div style=\"background:{T['surface']};border:1px solid {T['line']};"
            f"border-radius:{theme.RADIUS['md']};padding:15px 16px;height:100%;\">"
            f"<div style=\"font-family:{theme.FONT_MONO};font-size:11px;"
            f"font-weight:600;letter-spacing:0.14em;text-transform:uppercase;"
            f"color:{T['ink_muted']};\">{item.get('label','')}</div>"
            f"<div style=\"font-family:{theme.FONT_MONO};font-size:27px;"
            f"font-weight:700;color:{colour};margin-top:7px;line-height:1.1;\">"
            f"{item.get('value','')}</div>"
            + (f"<div style=\"font-size:12px;color:{T['ink_muted']};"
               f"margin-top:6px;\">{note}</div>" if note else "")
            + "</div>"
        )
        with col:
            st.markdown(html, unsafe_allow_html=True)


def card(title: str, body: str, tone: str = "neutral") -> None:
    edge = {"good": theme.EMERALD, "warning": theme.GOLD,
            "critical": theme.CRITICAL}.get(tone, T["line"])
    html = (
        f"<div style=\"background:{T['surface']};border:1px solid {T['line']};"
        f"border-left:3px solid {edge};border-radius:{theme.RADIUS['md']};"
        "padding:14px 16px;margin:8px 0;\">"
        f"<div style=\"font-weight:700;font-size:14px;color:{T['ink']};\">{title}</div>"
        f"<div style=\"font-size:13px;color:{T['ink_soft']};margin-top:6px;"
        f"line-height:1.55;\">{body}</div></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def insight(text: str, tone: str = "good") -> None:
    card("Reading", text, tone)


def section(title: str, note: str = "") -> None:
    html = (
        f"<div style=\"margin:26px 0 10px 0;\">"
        f"<div style=\"font-size:21px;font-weight:700;color:{T['ink']};\">{title}</div>"
        + (f"<div style=\"font-size:13px;color:{T['ink_muted']};margin-top:3px;\">"
           f"{note}</div>" if note else "")
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def finding_list(rows: Sequence[Dict[str, object]]) -> None:
    """Checker findings, coloured by severity, newest tier first."""
    if not rows:
        card("No findings", "Every check passed.", "good")
        return
    for r in rows:
        tone = "critical" if r.get("severity") == "error" else "warning"
        colour = theme.CRITICAL if tone == "critical" else theme.GOLD
        where = f" · {r['station']}" if r.get("station") else ""
        html = (
            f"<div style=\"background:{T['surface']};border:1px solid {T['line']};"
            f"border-left:3px solid {colour};border-radius:{theme.RADIUS['sm']};"
            "padding:10px 13px;margin:6px 0;\">"
            f"<span style=\"font-family:{theme.FONT_MONO};font-size:11px;"
            f"font-weight:700;color:{colour};\">TIER {r.get('tier','')} · "
            f"{str(r.get('code','')).upper()}{where}</span>"
            f"<div style=\"font-size:13px;color:{T['ink_soft']};margin-top:4px;\">"
            f"{r.get('message','')}</div></div>"
        )
        st.markdown(html, unsafe_allow_html=True)


def verdict(passed: bool, n_errors: int, n_warnings: int) -> None:
    colour = theme.EMERALD if passed else theme.CRITICAL
    label = "ACCEPTED" if passed else "REJECTED"
    detail = (f"{n_errors} error(s), {n_warnings} warning(s)")
    html = (
        f"<div style=\"background:{T['surface']};border:1px solid {colour};"
        f"border-radius:{theme.RADIUS['md']};padding:14px 18px;margin:10px 0;"
        "display:flex;align-items:center;gap:14px;\">"
        f"<span style=\"font-family:{theme.FONT_MONO};font-size:15px;"
        f"font-weight:700;color:{colour};letter-spacing:0.1em;\">{label}</span>"
        f"<span style=\"font-size:13px;color:{T['ink_soft']};\">{detail}</span>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def caption(text: str) -> None:
    st.markdown(
        f"<div style=\"font-size:12px;color:{T['ink_muted']};margin-top:-6px;"
        f"margin-bottom:14px;\">{text}</div>", unsafe_allow_html=True)
