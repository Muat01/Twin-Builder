"""
Twin Builder - MH Emerald & Gold design tokens.

One source of truth for colour, type and spacing, shared by the Streamlit app
(``ui.py``) and the figures (``charts.py``, ``make_docs.py``), so the app and the
README cannot drift apart.

The categorical series order is fixed and must not be cycled or re-ordered per
chart: a series keeps its colour wherever it appears.  The order below was
checked with the dataviz palette validator against the dark chart surface
(#171E1B): lightness band, chroma floor, adjacent-pair CVD separation (worst
pair deutan dE 9.6), normal-vision separation (16.9) and contrast vs surface all
pass.
"""
from __future__ import annotations

from typing import Any, Dict, List

# ─── surfaces and ink ──────────────────────────────────────────────────────
DARK: Dict[str, str] = {
    "ground": "#0E1311",
    "surface": "#171E1B",
    "surface2": "#1F2824",
    "line": "#2A3530",
    "grid": "#232D29",
    "ink": "#EEF2EF",
    "ink_soft": "#B7C2BC",
    "ink_muted": "#7E8C85",
}
LIGHT: Dict[str, str] = {
    "ground": "#F6F8F6",
    "surface": "#FFFFFF",
    "surface2": "#EFF3F0",
    "line": "#D7DEDA",
    "grid": "#E6EBE8",
    "ink": "#0E1311",
    "ink_soft": "#3C4944",
    "ink_muted": "#6B7872",
}

# ─── brand hues ────────────────────────────────────────────────────────────
EMERALD = "#22C98A"      # brand, "better", active
GOLD = "#E6B94A"         # value and cost, highlights, "simulated data" badge
STEEL = "#6FA8FF"        # support
CRITICAL = "#F0616D"     # reserved status; always shown with a label

EMERALD_PRINT = "#0C7F54"
GOLD_PRINT = "#8A6610"
STEEL_PRINT = "#2F65C2"

#: Fixed categorical order. Validated for dark (above) and light surfaces.
SERIES_DARK: List[str] = ["#16A673", "#4F86E0", "#B88A26", "#D05A74", "#9479E6"]
SERIES_LIGHT: List[str] = ["#0F8A5C", "#2F65C2", "#9A7212", "#B23E5A", "#6E54C9"]

#: Status palette. Kept out of the categorical order on purpose.
STATUS: Dict[str, str] = {"good": EMERALD, "warning": GOLD, "critical": CRITICAL}

# ─── type and shape ────────────────────────────────────────────────────────
FONT_SANS = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Mono', Consolas, monospace"
RADIUS = {"sm": "6px", "md": "10px", "lg": "16px", "pill": "999px"}
SPACE = [4, 8, 12, 16, 24, 32]


def tokens(dark: bool = True) -> Dict[str, str]:
    return dict(DARK if dark else LIGHT)


def series(dark: bool = True) -> List[str]:
    return list(SERIES_DARK if dark else SERIES_LIGHT)


def accent(name: str, dark: bool = True) -> str:
    """Brand accents, stepped for the light surface where contrast requires it."""
    if dark:
        return {"emerald": EMERALD, "gold": GOLD, "steel": STEEL,
                "critical": CRITICAL}[name]
    return {"emerald": EMERALD_PRINT, "gold": GOLD_PRINT, "steel": STEEL_PRINT,
            "critical": "#B3303C"}[name]


# ─── Plotly layout ─────────────────────────────────────────────────────────
def merge(*layouts: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge layout dicts.

    Plotly raises if the same keyword reaches ``update_layout`` twice, so every
    caller merges first and updates once.  This helper exists so that rule is
    impossible to forget.
    """
    out: Dict[str, Any] = {}
    for layout in layouts:
        for k, v in layout.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merge(out[k], v)
            else:
                out[k] = v
    return out


def plotly_layout(dark: bool = True, height: int = 420,
                  legend: bool = True, **extra: Any) -> Dict[str, Any]:
    """The house layout: recessive grid and axes, ink-coloured text, no chart
    frame, legend across the top."""
    t = tokens(dark)
    base: Dict[str, Any] = {
        "paper_bgcolor": t["surface"],
        "plot_bgcolor": t["surface"],
        "font": {"family": FONT_SANS, "size": 13, "color": t["ink_soft"]},
        "title": {"font": {"family": FONT_SANS, "size": 17,
                           "color": t["ink"]}, "x": 0.0, "xanchor": "left"},
        "height": height,
        "margin": {"l": 70, "r": 28, "t": 64, "b": 56},
        "xaxis": {"gridcolor": t["grid"], "zerolinecolor": t["line"],
                  "linecolor": t["line"], "tickfont": {"color": t["ink_muted"],
                                                       "family": FONT_MONO,
                                                       "size": 11},
                  "title": {"font": {"color": t["ink_muted"], "size": 12}}},
        "yaxis": {"gridcolor": t["grid"], "zerolinecolor": t["line"],
                  "linecolor": t["line"], "tickfont": {"color": t["ink_muted"],
                                                       "family": FONT_MONO,
                                                       "size": 11},
                  "title": {"font": {"color": t["ink_muted"], "size": 12}}},
        "showlegend": legend,
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02,
                   "xanchor": "left", "x": 0.0,
                   "font": {"color": t["ink_soft"], "size": 12},
                   "bgcolor": "rgba(0,0,0,0)"},
        "hoverlabel": {"bgcolor": t["surface2"], "bordercolor": t["line"],
                       "font": {"family": FONT_SANS, "size": 12,
                                "color": t["ink"]}},
        "colorway": series(dark),
    }
    return merge(base, extra)
