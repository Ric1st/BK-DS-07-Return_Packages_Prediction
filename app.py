import html
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PHI = 1.618

st.set_page_config(
    page_title="Delibix Return Intelligence · Prediksi Retur E-Commerce",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# KEY POINT: Palet biru-putih doff (matte #F3F6FA + steel blue #274C77) dengan Golden Ratio (1.618:1), kontainer transparan agar canvas Vanta.js menyatu rapi dan light-mode tetap terkunci.
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Dancing+Script:wght@600;700&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #142334;
        }}
        .stApp {{
            background: #F3F6FA !important;
            color: #142334 !important;
        }}
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > .main,
        [data-testid="stMain"],
        section.main {{
            background: transparent !important;
            position: relative;
            z-index: 1;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
            color: #142334 !important;
            height: 2.5rem !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: #53677C !important;
            fill: #53677C !important;
        }}
        div[data-testid="stDecoration"] {{
            display: none !important;
        }}
        iframe[title^="st."] ,
        div[data-testid="stCustomComponentV1"] iframe {{
            background: transparent !important;
            color-scheme: light !important;
            border: 0 !important;
        }}
        /* KEY POINT: Sembunyikan ruang kosong wrapper iframe Vanta (height=0) tanpa mematikan eksekusi script background. */
        div[data-testid="stElementContainer"]:has(iframe[height="0"]),
        div[data-testid="stCustomComponentV1"]:has(iframe[height="0"]) {{
            position: fixed !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            pointer-events: none !important;
        }}
        .block-container {{
            padding-top: 2.6rem !important;
            padding-bottom: {PHI * 1.8:.2f}rem;
            max-width: 1260px;
            position: relative;
            z-index: 2;
        }}
        .step-strip {{
            background: rgba(250, 252, 254, 0.94);
            border: 1px solid #D9E3EE;
            border-radius: 14px;
            padding: 0.72rem 1.15rem;
            margin: 0.85rem 0 1.3rem 0;
            box-shadow: 0 2px 10px -4px rgba(20, 35, 52, 0.06);
            font-size: 0.87rem;
            color: #364B61;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }}
        .step-chip {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 999px;
            background: #274C77;
            color: #F8FAFC;
            font-size: 0.74rem;
            font-weight: 700;
            margin-right: 0.25rem;
        }}
        div[data-testid="stMetric"] {{
            background: rgba(250, 252, 254, 0.95);
            border: 1px solid #D9E3EE;
            border-radius: 14px;
            padding: 0.88rem 1.05rem;
            box-shadow: 0 2px 12px -6px rgba(20, 35, 52, 0.07);
        }}
        div[data-testid="stMetric"] label {{
            color: #5C7085 !important;
            font-weight: 600 !important;
            font-size: 0.78rem !important;
            letter-spacing: 0.01em;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: #274C77 !important;
            font-weight: 800 !important;
            font-size: 1.48rem !important;
        }}
        div[data-testid="stForm"],
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: rgba(250, 252, 254, 0.95) !important;
            border: 1px solid #D9E3EE !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 18px -10px rgba(20, 35, 52, 0.08) !important;
        }}
        div[data-testid="stWidgetLabel"] label,
        div[data-testid="stWidgetLabel"] p,
        div[data-testid="stForm"] label,
        div[data-testid="stForm"] p,
        h1, h2, h3 {{
            color: #142334 !important;
        }}
        div[data-testid="stWidgetLabel"] label,
        div[data-testid="stWidgetLabel"] p,
        div[data-testid="stForm"] label,
        div[data-testid="stForm"] p {{
            font-weight: 600 !important;
        }}
        div[data-testid="stWidgetLabel"] svg {{
            color: #6B7F94 !important;
            fill: #6B7F94 !important;
        }}
        div[data-testid="stCaptionContainer"] p {{
            color: #6B7F94 !important;
        }}
        div[data-testid="stNumberInputContainer"],
        div[data-baseweb="input"],
        div[data-baseweb="select"] > div {{
            background: #F4F7FB !important;
            border-color: #CBD7E4 !important;
            color: #142334 !important;
            border-radius: 10px !important;
        }}
        div[data-testid="stNumberInputContainer"] input,
        div[data-baseweb="input"] input,
        div[data-baseweb="select"] span {{
            color: #142334 !important;
            -webkit-text-fill-color: #142334 !important;
        }}
        div[data-baseweb="popover"] ul,
        div[data-baseweb="popover"] li {{
            background: #FAFCFE !important;
            color: #142334 !important;
        }}
        div[data-baseweb="popover"] li:hover {{
            background: #E8F0F8 !important;
        }}
        div[data-testid="stNumberInputContainer"] button {{
            background: #ECF1F7 !important;
            color: #1E3A5A !important;
            border-color: #CBD7E4 !important;
        }}
        div[data-testid="stNumberInputContainer"] button:hover {{
            background: #DCE7F2 !important;
            color: #142334 !important;
        }}
        .stButton > button,
        .stDownloadButton > button {{
            border-radius: 10px !important;
            border: 1px solid #CDD9E6 !important;
            background: #F8FAFC !important;
            color: #214166 !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 4px rgba(20, 35, 52, 0.04) !important;
            transition: background 0.16s ease, border-color 0.16s ease;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            border-color: #5278A3 !important;
            background: #E9F0F7 !important;
            color: #16304E !important;
        }}
        /* KEY POINT: Override warna tombol prediksi ke biru cerah (#2563EB) + font signature Dancing Script + paksa teks putih agar tidak tertimpa rule stForm p. */
        .stButton > button[kind="primary"],
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button,
        div[data-testid="stFormSubmitButton"] > button {{
            background: #2563EB !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            border: 1px solid #1D4ED8 !important;
            border-radius: 10px !important;
            font-family: 'Dancing Script', 'Plus Jakarta Sans', cursive !important;
            font-size: 1.32rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.02em !important;
            padding: 0.58rem 1.25rem !important;
            min-height: 2.95rem !important;
            box-shadow: 0 4px 14px -3px rgba(37, 99, 235, 0.38) !important;
        }}
        .stButton > button[kind="primary"] *,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button *,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button p,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button span,
        div[data-testid="stFormSubmitButton"] > button p,
        div[data-testid="stFormSubmitButton"] > button span {{
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            font-family: 'Dancing Script', 'Plus Jakarta Sans', cursive !important;
            font-size: 1.32rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.02em !important;
            line-height: 1.25 !important;
        }}
        .stButton > button[kind="primary"]:hover,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {{
            background: #1D4ED8 !important;
            border-color: #1E40AF !important;
        }}
        .stButton > button[kind="primary"]:active,
        div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button:active,
        div[data-testid="stFormSubmitButton"] > button:active {{
            background: #1E40AF !important;
            border-color: #1E3A8A !important;
        }}
        .stProgress > div > div > div {{
            background: #E3ECF5 !important;
        }}
        .stProgress > div > div > div > div {{
            background: #36608F !important;
        }}
        .fi-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.85rem;
            color: #1F3247;
            margin: 0.5rem 0 0.18rem 0;
        }}
        .fi-val {{
            color: #274C77;
            font-weight: 700;
        }}
        .driver-pill {{
            display: inline-block;
            background: #EFF4F9;
            border: 1px solid #D5E0EC;
            border-radius: 8px;
            padding: 0.3rem 0.58rem;
            margin: 0.18rem 0.25rem 0.18rem 0;
            font-size: 0.8rem;
            color: #2C435C;
            font-weight: 500;
        }}
        .sec-tag {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #3F6691;
            margin-bottom: 0.25rem;
        }}
        .footer-note {{
            text-align: center;
            color: #6B7F94;
            font-size: 0.78rem;
            margin-top: 1.5rem;
            padding-top: 0.9rem;
            border-top: 1px solid #D9E3EE;
        }}
        /* KEY POINT: Reset border & outline bawaan <details>, <summary>, dan stExpanderDetails agar border hitam luar expander hilang dan seragam #D9E3EE. */
        div[data-testid="stExpander"] {{
            background: rgba(250, 252, 254, 0.96) !important;
            border: 1px solid #D9E3EE !important;
            border-radius: 14px !important;
            overflow: hidden !important;
            box-shadow: 0 2px 12px -6px rgba(20, 35, 52, 0.07) !important;
        }}
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] details[open],
        div[data-testid="stExpander"] details:hover,
        div[data-testid="stExpander"] details:focus,
        div[data-testid="stExpander"] details:focus-within,
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary:hover,
        div[data-testid="stExpander"] summary:focus,
        div[data-testid="stExpander"] summary:focus-visible {{
            border: 0 !important;
            border-color: transparent !important;
            outline: none !important;
            box-shadow: none !important;
            border-radius: 0 !important;
        }}
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary {{
            background: #FAFCFE !important;
            color: #142334 !important;
            font-weight: 700 !important;
        }}
        div[data-testid="stExpander"] summary:hover {{
            background: #EFF4F9 !important;
            color: #274C77 !important;
        }}
        div[data-testid="stExpander"] summary svg {{
            fill: #274C77 !important;
            color: #274C77 !important;
        }}
        div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {{
            background: #FAFCFE !important;
            color: #142334 !important;
            border: 0 !important;
            border-top: 1px solid #D9E3EE !important;
            outline: none !important;
            box-shadow: none !important;
        }}
        /* KEY POINT: Styling tabel HTML matte biru-putih sebagai pengganti canvas st.dataframe agar 100% kebal dark mode. */
        .tbl-wrap {{
            width: 100%;
            overflow-x: auto;
            border: 1px solid #D9E3EE;
            border-radius: 12px;
            background: #FAFCFE;
            box-shadow: 0 2px 10px -6px rgba(20, 35, 52, 0.06);
        }}
        /* KEY POINT: Reset total border & margin bawaan Streamlit di stMarkdownContainer agar garis hitam vertikal/header & celah bawah hilang. */
        div[data-testid="stMarkdownContainer"] .themed-tbl,
        div[data-testid="stMarkdownContainer"] .themed-tbl thead,
        div[data-testid="stMarkdownContainer"] .themed-tbl tbody,
        div[data-testid="stMarkdownContainer"] .themed-tbl tr,
        div[data-testid="stMarkdownContainer"] .themed-tbl th,
        div[data-testid="stMarkdownContainer"] .themed-tbl td {{
            border: 0 !important;
            border-top: 0 !important;
            border-right: 0 !important;
            border-bottom: 0 !important;
            border-left: 0 !important;
            outline: none !important;
            box-shadow: none !important;
        }}
        div[data-testid="stMarkdownContainer"] .themed-tbl {{
            width: 100%;
            margin: 0 !important;
            border-collapse: separate !important;
            border-spacing: 0 !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            font-size: 0.85rem;
            color: #142334;
            background: #FAFCFE;
        }}
        div[data-testid="stMarkdownContainer"] .themed-tbl thead th {{
            background: #EBF1F8;
            color: #274C77;
            font-weight: 700;
            font-size: 0.78rem;
            letter-spacing: 0.02em;
            text-align: left;
            padding: 0.7rem 0.9rem;
            border-bottom: 1px solid #CFDCE9 !important;
            white-space: nowrap;
        }}
        div[data-testid="stMarkdownContainer"] .themed-tbl tbody td {{
            padding: 0.65rem 0.9rem;
            border-bottom: 1px solid #E5ECF3 !important;
            color: #22364C;
            vertical-align: middle;
        }}
        div[data-testid="stMarkdownContainer"] .themed-tbl tbody tr:last-child td {{
            border-bottom: 0 !important;
        }}
        .themed-tbl tbody tr:hover td {{
            background: #F2F6FA;
        }}
        .themed-tbl th.num,
        .themed-tbl td.num {{
            text-align: right;
            font-variant-numeric: tabular-nums;
        }}
        .tbl-pill {{
            display: inline-block;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            white-space: nowrap;
        }}
        .pill-retur {{ background: #FAF1F1; border: 1px solid #E5C7C7; color: #7A2B2B; }}
        .pill-aman {{ background: #F1F6F3; border: 1px solid #C8DDD0; color: #214A34; }}
        .pill-utama {{ background: #E8F0F8; border: 1px solid #C8D7E7; color: #274C77; }}
        .pill-pendukung {{ background: #F2F6FA; border: 1px solid #D5E0EC; color: #53677C; }}
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
META_PATH = BASE_DIR / "model_metadata.json"

FEATURE_META = {
    "support_contact_count": ("Jumlah Kontak CS", "kali", "Berapa kali pelanggan menghubungi layanan dukungan."),
    "survey_satisfaction_score": ("Skor Survei Kepuasan", "skala 1–10", "Skor kepuasan pasca-pesanan dari survei pelanggan."),
    "order_amount_hike_pct": ("Kenaikan Nilai Pesanan (%)", "%", "Persentase kenaikan nilai pesanan dibanding rata-rata."),
    "customer_rating": ("Rating Pelanggan", "skala 1–5", "Penilaian bintang yang diberikan pelanggan."),
    "account_age_months": ("Usia Akun", "bulan", "Lama akun aktif (<1 bulan dicatat 0.5, >20 dicatat 21)."),
    "estimated_monthly_spend_usd": ("Estimasi Belanja Bulanan", "USD", "Perkiraan pengeluaran belanja pelanggan per bulan."),
    "promised_delivery_days": ("Estimasi Pengiriman", "hari", "Lama waktu pengiriman yang dijanjikan."),
    "shipping_method": ("Metode Pengiriman", "pilihan", "Jenis layanan pengiriman pesanan."),
}
PRIMARY_ORDER = [
    "support_contact_count",
    "survey_satisfaction_score",
    "order_amount_hike_pct",
    "customer_rating",
]
INT_COLS = {
    "support_contact_count",
    "survey_satisfaction_score",
    "customer_rating",
    "promised_delivery_days",
}
SCALE_BOUNDS = {
    "customer_rating": (1, 5),
    "survey_satisfaction_score": (1, 10),
}
FLOAT_FORMATS = {
    "order_amount_hike_pct": (0.5, "%.1f"),
    "account_age_months": (0.5, "%.1f"),
    "estimated_monthly_spend_usd": (10.0, "%.2f"),
}

# KEY POINT: Render DataFrame ke HTML responsif (aman XSS lewat html.escape) agar warna & tipografi menyatu penuh dengan tema biru-putih doff.
def render_themed_table(df: pd.DataFrame) -> None:
    pill_map = {
        "Retur (1)": "pill-retur",
        "Aman (0)": "pill-aman",
        "Utama": "pill-utama",
        "Pendukung": "pill-pendukung",
    }
    num_cols = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    headers = "".join(
        f'<th class="{"num" if c in num_cols else ""}">{html.escape(str(c))}</th>'
        for c in df.columns
    )
    rows_html = []
    for row in df.itertuples(index=False, name=None):
        cells = []
        for col, val in zip(df.columns, row):
            txt = html.escape(str(val))
            if txt in pill_map:
                cells.append(f'<td><span class="tbl-pill {pill_map[txt]}">{txt}</span></td>')
            elif col in num_cols:
                cells.append(f'<td class="num">{txt}</td>')
            else:
                cells.append(f"<td>{txt}</td>")
        rows_html.append(f'<tr>{"".join(cells)}</tr>')
    table_html = (
        f'<div class="tbl-wrap"><table class="themed-tbl">'
        f'<thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)

# KEY POINT: Helper builder JSON Lottie internal bebas URL eksternal agar animasi 100% stabil di Streamlit Cloud dan warnanya konsisten biru-putih doff.
def _hex_rgba(hex_color: str) -> list[float]:
    h = hex_color.lstrip("#")
    return [round(int(h[i : i + 2], 16) / 255.0, 4) for i in (0, 2, 4)] + [1]


def _prop_static(val):
    return {"a": 0, "k": val}


def _prop_anim(kfs: list[dict]):
    return {"a": 1, "k": kfs}


def _kf(t: int, val: list[float], hold: bool = False) -> dict:
    if hold:
        return {"t": t, "s": val, "h": 1}
    dim = len(val)
    return {
        "t": t,
        "s": val,
        "i": {"x": [0.42] * dim, "y": [1.0] * dim},
        "o": {"x": [0.58] * dim, "y": [0.0] * dim},
    }


def _group(items: list[dict], name: str = "G") -> dict:
    return {
        "ty": "gr",
        "nm": name,
        "it": items
        + [
            {
                "ty": "tr",
                "p": _prop_static([0, 0]),
                "a": _prop_static([0, 0]),
                "s": _prop_static([100, 100]),
                "r": _prop_static(0),
                "o": _prop_static(100),
            }
        ],
    }


def _ellipse(diameter: float, cx: float = 0, cy: float = 0) -> dict:
    return {"ty": "el", "d": 1, "s": _prop_static([diameter, diameter]), "p": _prop_static([cx, cy]), "nm": "E"}


def _path(vertices: list[list[float]], closed: bool = False) -> dict:
    zeros = [[0, 0]] * len(vertices)
    return {"ty": "sh", "ks": _prop_static({"i": zeros, "o": zeros, "v": vertices, "c": closed}), "nm": "P"}


def _fill(hex_color: str, opacity: float = 100) -> dict:
    return {"ty": "fl", "c": _prop_static(_hex_rgba(hex_color)), "o": _prop_static(opacity), "r": 1, "nm": "F"}


def _stroke(hex_color: str, width: float, opacity: float = 100) -> dict:
    return {
        "ty": "st",
        "c": _prop_static(_hex_rgba(hex_color)),
        "o": _prop_static(opacity),
        "w": _prop_static(width),
        "lc": 2,
        "lj": 2,
        "nm": "S",
    }


def _trim(end_prop: dict, start: float = 0, offset: float = 0) -> dict:
    return {"ty": "tm", "s": _prop_static(start), "e": end_prop, "o": _prop_static(offset), "m": 1, "nm": "T"}


def _layer(
    ind: int,
    shapes: list[dict],
    pos: list[float],
    op: int = 180,
    scale: dict | None = None,
    rot: dict | None = None,
    opacity: dict | None = None,
    name: str = "L",
) -> dict:
    return {
        "ddd": 0,
        "ind": ind,
        "ty": 4,
        "nm": name,
        "sr": 1,
        "ks": {
            "o": opacity or _prop_static(100),
            "r": rot or _prop_static(0),
            "p": pos if isinstance(pos, dict) else _prop_static(pos),
            "a": _prop_static([0, 0, 0]),
            "s": scale or _prop_static([100, 100, 100]),
        },
        "ao": 0,
        "shapes": shapes,
        "ip": 0,
        "op": op,
        "st": 0,
        "bm": 0,
    }


@st.cache_data
def build_hero_lottie_json() -> str:
    op = 180
    scan_layer = _layer(
        1,
        [_group([_path([[-28, 0], [28, 0]]), _stroke("#274C77", 2.2)], "Scan")],
        _prop_anim([_kf(0, [60, 42, 0]), _kf(90, [60, 78, 0]), {"t": 180, "s": [60, 42, 0]}]),
        op=op,
        opacity=_prop_anim([_kf(0, [0]), _kf(20, [75]), _kf(70, [75]), _kf(90, [0]), _kf(110, [75]), _kf(160, [75]), {"t": 180, "s": [0]}]),
        name="Scan",
    )
    cube_layer = _layer(
        2,
        [
            _group([_path([[-11, -18], [11, -6]]), _stroke("#FAFCFE", 2.6)], "Tape"),
            _group([_path([[0, -24], [22, -12], [0, 0], [-22, -12]], True), _fill("#DCE7F3")], "Top"),
            _group([_path([[0, 0], [22, -12], [22, 13], [0, 25]], True), _fill("#274C77")], "Right"),
            _group([_path([[-22, -12], [0, 0], [0, 25], [-22, 13]], True), _fill("#4A75A3")], "Left"),
        ],
        _prop_anim([_kf(0, [60, 57, 0]), _kf(90, [60, 62, 0]), {"t": 180, "s": [60, 57, 0]}]),
        op=op,
        name="Cube",
    )
    inner_arc = _layer(
        3,
        [_group([_ellipse(82), _trim(_prop_static(26)), _stroke("#9DB7D3", 1.8)], "InnerArc")],
        [60, 60, 0],
        op=op,
        rot=_prop_anim([{"t": 0, "s": [360], "i": {"x": [1], "y": [1]}, "o": {"x": [0], "y": [0]}}, {"t": 180, "s": [0]}]),
        name="InnerArc",
    )
    outer_arc = _layer(
        4,
        [_group([_ellipse(98), _trim(_prop_static(64)), _stroke("#5278A3", 2.2)], "OuterArc")],
        [60, 60, 0],
        op=op,
        rot=_prop_anim([{"t": 0, "s": [0], "i": {"x": [1], "y": [1]}, "o": {"x": [0], "y": [0]}}, {"t": 180, "s": [360]}]),
        name="OuterArc",
    )
    bg_circle = _layer(
        5,
        [_group([_ellipse(88), _fill("#E7EFF7")], "Bg")],
        [60, 60, 0],
        op=op,
        scale=_prop_anim([_kf(0, [95, 95, 100]), _kf(90, [104, 104, 100]), {"t": 180, "s": [95, 95, 100]}]),
        name="Bg",
    )
    spec = {
        "v": "5.7.4",
        "fr": 60,
        "ip": 0,
        "op": op,
        "w": 120,
        "h": 120,
        "nm": "HeroPackageAI",
        "ddd": 0,
        "assets": [],
        "layers": [scan_layer, cube_layer, inner_arc, outer_arc, bg_circle],
    }
    return json.dumps(spec, separators=(",", ":"))


@st.cache_data
def build_status_lottie_json(level: str) -> str:
    op = 120
    if level == "low":
        layers = [
            _layer(
                1,
                [_group([_path([[-13, 1], [-4, 10], [14, -9]]), _trim(_prop_anim([_kf(0, [0], True), _kf(22, [0]), _kf(56, [100]), {"t": op, "s": [100]}])), _stroke("#244F38", 4.4)], "Check")],
                [48, 48, 0],
                op=op,
            ),
            _layer(
                2,
                [_group([_ellipse(62), _trim(_prop_anim([_kf(0, [0]), _kf(40, [100]), {"t": op, "s": [100]}])), _stroke("#3A7556", 3.2)], "Ring")],
                [48, 48, 0],
                op=op,
            ),
            _layer(
                3,
                [_group([_ellipse(78), _fill("#DFECE4")], "Bg")],
                [48, 48, 0],
                op=op,
                scale=_prop_anim([_kf(0, [94, 94, 100]), _kf(60, [103, 103, 100]), {"t": op, "s": [94, 94, 100]}]),
            ),
        ]
    elif level == "mid":
        layers = [
            _layer(
                1,
                [
                    _group([_ellipse(5.2, 0, 12.5), _fill("#6E4E1B")], "Dot"),
                    _group([_path([[0, -14], [0, 3.5]]), _stroke("#6E4E1B", 4.4)], "Bar"),
                ],
                [48, 48, 0],
                op=op,
                scale=_prop_anim([_kf(0, [96, 96, 100]), _kf(60, [105, 105, 100]), {"t": op, "s": [96, 96, 100]}]),
            ),
            _layer(
                2,
                [_group([_ellipse(62), _trim(_prop_anim([_kf(0, [0]), _kf(42, [100]), {"t": op, "s": [100]}])), _stroke("#9A722C", 3.2)], "Ring")],
                [48, 48, 0],
                op=op,
            ),
            _layer(
                3,
                [_group([_ellipse(78), _fill("#F2E8D5")], "Bg")],
                [48, 48, 0],
                op=op,
                scale=_prop_anim([_kf(0, [94, 94, 100]), _kf(60, [104, 104, 100]), {"t": op, "s": [94, 94, 100]}]),
            ),
        ]
    elif level == "high":
        layers = [
            _layer(
                1,
                [
                    _group([_ellipse(4.8, 0, 12), _fill("#732A2A")], "Dot"),
                    _group([_path([[0, -8], [0, 4.5]]), _stroke("#732A2A", 4.0)], "Bar"),
                ],
                [48, 50, 0],
                op=op,
                scale=_prop_anim([_kf(0, [96, 96, 100]), _kf(30, [106, 106, 100]), _kf(60, [96, 96, 100]), _kf(90, [106, 106, 100]), {"t": op, "s": [96, 96, 100]}]),
            ),
            _layer(
                2,
                [_group([_path([[0, -23], [24, 19], [-24, 19]], True), _stroke("#9E4444", 3.4)], "Tri")],
                [48, 50, 0],
                op=op,
            ),
            _layer(
                3,
                [_group([_ellipse(64), _stroke("#C47A7A", 2.2)], "Wave")],
                [48, 48, 0],
                op=op,
                scale=_prop_anim([_kf(0, [84, 84, 100]), {"t": op, "s": [132, 132, 100]}]),
                opacity=_prop_anim([_kf(0, [75]), {"t": op, "s": [0]}]),
            ),
            _layer(
                4,
                [_group([_ellipse(74), _fill("#EEDBDB")], "Bg")],
                [48, 48, 0],
                op=op,
            ),
        ]
    else:
        layers = [
            _layer(
                1,
                [_group([_path([[0, -11], [11, 0], [0, 11], [-11, 0]], True), _fill("#274C77")], "Core")],
                [48, 48, 0],
                op=op,
                opacity=_prop_anim([_kf(0, [65]), _kf(60, [100]), {"t": op, "s": [65]}]),
            ),
            _layer(
                2,
                [_group([_ellipse(58), _trim(_prop_static(62)), _stroke("#4A75A3", 2.6)], "Arc")],
                [48, 48, 0],
                op=op,
                rot=_prop_anim([{"t": 0, "s": [0], "i": {"x": [1], "y": [1]}, "o": {"x": [0], "y": [0]}}, {"t": op, "s": [360]}]),
            ),
            _layer(
                3,
                [_group([_ellipse(72), _fill("#E5EEF6")], "Bg")],
                [48, 48, 0],
                op=op,
            ),
        ]
    spec = {
        "v": "5.7.4",
        "fr": 60,
        "ip": 0,
        "op": op,
        "w": 96,
        "h": 96,
        "nm": f"Status_{level}",
        "ddd": 0,
        "assets": [],
        "layers": layers,
    }
    return json.dumps(spec, separators=(",", ":"))


# KEY POINT: Vanta.js NET di-mount sekali pada parent window (idempotent antar rerun) memakai Three.js r134 warna steel-blue doff dan pointer-events:none agar interaksi form tidak terhalang.
def render_vanta_background():
    vanta_html = """
    <!DOCTYPE html>
    <html>
    <head><meta charset="utf-8"></head>
    <body>
    <script>
    (function () {
        try {
            const pWin = window.parent;
            const pDoc = pWin.document;
            const BG_ID = "delibix-vanta-bg";

            function mountVanta() {
                if (!pWin.VANTA || !pWin.VANTA.NET || !pWin.THREE) return;
                let el = pDoc.getElementById(BG_ID);
                if (el && pWin.__delibixVanta) {
                    if (typeof pWin.__delibixVanta.resize === "function") {
                        pWin.__delibixVanta.resize();
                    }
                    return;
                }
                if (!el) {
                    el = pDoc.createElement("div");
                    el.id = BG_ID;
                    el.style.cssText = [
                        "position:fixed",
                        "top:0",
                        "left:0",
                        "width:100vw",
                        "height:100vh",
                        "z-index:0",
                        "pointer-events:none",
                        "opacity:0.46"
                    ].join(";");
                    const host = pDoc.querySelector(".stApp") || pDoc.body;
                    host.insertBefore(el, host.firstChild);
                }
                pWin.__delibixVanta = pWin.VANTA.NET({
                    el: el,
                    THREE: pWin.THREE,
                    mouseControls: true,
                    touchControls: false,
                    gyroControls: false,
                    minHeight: 200.0,
                    minWidth: 200.0,
                    scale: 1.0,
                    scaleMobile: 1.0,
                    color: 0x5c84b2,
                    backgroundColor: 0xf3f6fa,
                    points: 9.0,
                    maxDistance: 21.0,
                    spacing: 20.0,
                    showDots: true
                });
            }

            function loadOnce(id, src, next) {
                const existing = pDoc.getElementById(id);
                if (existing) {
                    if (existing.dataset.loaded === "1") next();
                    else existing.addEventListener("load", next, { once: true });
                    return;
                }
                const s = pDoc.createElement("script");
                s.id = id;
                s.src = src;
                s.async = true;
                s.addEventListener("load", () => {
                    s.dataset.loaded = "1";
                    next();
                }, { once: true });
                pDoc.head.appendChild(s);
            }

            if (pWin.VANTA && pWin.VANTA.NET && pWin.THREE) {
                mountVanta();
            } else {
                loadOnce(
                    "delibix-three-r134",
                    "https://cdnjs.cloudflare.com/ajax/libs/three.js/r134/three.min.js",
                    () => loadOnce(
                        "delibix-vanta-net",
                        "https://cdn.jsdelivr.net/npm/vanta@0.5.24/dist/vanta.net.min.js",
                        mountVanta
                    )
                );
            }
        } catch (err) {
            console.warn("Vanta fallback:", err);
        }
    })();
    </script>
    </body>
    </html>
    """
    components.html(vanta_html, height=0, scrolling=False)


# KEY POINT: Hero section menggabungkan animasi Lottie paket AI dan sorotan Rough Notation (highlight + underline) pada iframe transparan agar bebas glitch font/positioning.
def render_hero_section(model_name: str, scenario: str, n_features: int):
    hero_tpl = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
        <script src="https://cdnjs.cloudflare.com/ajax/libs/lottie-web/5.12.2/lottie.min.js"></script>
        <script src="https://unpkg.com/rough-notation@0.5.1/lib/rough-notation.iife.js"></script>
        <style>
            html, body {
                margin: 0;
                padding: 0;
                background: transparent !important;
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
                color: #142334;
                overflow: hidden;
            }
            .wrap {
                text-align: center;
                padding: 6px 12px 10px 12px;
            }
            .pill {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                background: rgba(250, 252, 254, 0.92);
                border: 1px solid #CFDCE9;
                border-radius: 999px;
                padding: 6px 16px;
                font-size: 12.5px;
                font-weight: 600;
                color: #214166;
                box-shadow: 0 2px 10px -4px rgba(20, 35, 52, 0.08);
            }
            .dot {
                width: 7px;
                height: 7px;
                border-radius: 999px;
                background: #274C77;
            }
            .sep { color: #94A6B8; }
            .pill-sub { color: #53677C; font-weight: 500; }
            .lottie-box {
                width: 82px;
                height: 82px;
                margin: 10px auto 4px auto;
            }
            .badge {
                display: inline-block;
                background: #E8F0F8;
                border: 1px solid #C8D7E7;
                color: #274C77;
                font-size: 11.5px;
                font-weight: 700;
                letter-spacing: 0.02em;
                padding: 4px 13px;
                border-radius: 999px;
                margin-bottom: 10px;
            }
            h1 {
                font-size: 38px;
                font-weight: 800;
                letter-spacing: -0.03em;
                line-height: 1.18;
                color: #142334;
                margin: 0 auto 10px auto;
                max-width: 840px;
            }
            .hl-target {
                display: inline-block;
                padding: 0 3px;
                color: #1B3B60;
            }
            .sub {
                font-size: 14.8px;
                color: #4D6277;
                max-width: 650px;
                margin: 0 auto;
                line-height: 1.6;
            }
            .ul-target {
                color: #274C77;
                font-weight: 600;
            }
            @media (max-width: 720px) {
                h1 { font-size: 27px; }
                .sub { font-size: 13.2px; }
                .lottie-box { width: 68px; height: 68px; }
            }
        </style>
    </head>
    <body>
        <div class="wrap">
            <div class="pill">
                <span class="dot"></span>
                <span>Return Intelligence</span>
                <span class="sep">·</span>
                <span class="pill-sub">__MODEL_NAME__</span>
            </div>
            <div id="lottie-hero" class="lottie-box"></div>
            <div class="badge">Pipeline Anti-Leakage · __N_FEAT__ Fitur Terpilih</div>
            <h1>Prediksi <span id="rn-title" class="hl-target">Retur Pesanan</span> E-Commerce</h1>
            <p class="sub">
                Estimasi probabilitas pengajuan retur secara <span id="rn-sub" class="ul-target">real-time</span>
                dengan model <b>__SCENARIO__</b> untuk membantu prioritas QC, SLA kurir, dan penanganan CS.
            </p>
        </div>
        <script>
            const heroData = __HERO_LOTTIE__;
            const lottieEl = document.getElementById("lottie-hero");
            if (window.lottie) {
                window.lottie.loadAnimation({
                    container: lottieEl,
                    renderer: "svg",
                    loop: true,
                    autoplay: true,
                    animationData: heroData
                });
            } else {
                lottieEl.innerHTML = '<svg viewBox="0 0 80 80" width="76" height="76"><circle cx="40" cy="40" r="34" fill="#E7EFF7" stroke="#5278A3" stroke-width="2"/><polygon points="40,18 58,28 40,38 22,28" fill="#DCE7F3"/><polygon points="22,28 40,38 40,60 22,50" fill="#4A75A3"/><polygon points="40,38 58,28 58,50 40,60" fill="#274C77"/></svg>';
            }

            let rnGroup = null;
            function drawAnnotations() {
                if (!window.RoughNotation) return;
                const a1 = window.RoughNotation.annotate(document.getElementById("rn-title"), {
                    type: "highlight",
                    color: "#D6E4F2",
                    animationDuration: 1050,
                    multiline: true,
                    padding: [2, 8],
                    iterations: 2
                });
                const a2 = window.RoughNotation.annotate(document.getElementById("rn-sub"), {
                    type: "underline",
                    color: "#4A75A3",
                    strokeWidth: 1.8,
                    animationDuration: 700,
                    padding: 1
                });
                rnGroup = window.RoughNotation.annotationGroup([a1, a2]);
                rnGroup.show();
            }

            const readyFonts = document.fonts ? document.fonts.ready : Promise.resolve();
            readyFonts.then(() => setTimeout(drawAnnotations, 120));
            let resizeTimer;
            window.addEventListener("resize", () => {
                clearTimeout(resizeTimer);
                resizeTimer = setTimeout(() => {
                    if (rnGroup && typeof rnGroup.hide === "function") {
                        rnGroup.hide();
                        rnGroup.show();
                    }
                }, 180);
            });
        </script>
    </body>
    </html>
    """
    hero_html = (
        hero_tpl.replace("__MODEL_NAME__", html.escape(model_name))
        .replace("__SCENARIO__", html.escape(scenario))
        .replace("__N_FEAT__", str(n_features))
        .replace("__HERO_LOTTIE__", build_hero_lottie_json())
    )
    components.html(hero_html, height=282, scrolling=False)


# KEY POINT: Kartu status prediksi responsif (auto-resize height iframe via ResizeObserver & redraw Rough Notation) agar kotak hijau/kuning/merah tidak pernah terpotong di berbagai ukuran layar.
def render_risk_card(level: str, title: str, keyword: str, desc: str, pct_label: str = ""):
    palettes = {
        "idle": ("#F2F6FA", "#D3DFE9", "#1E3A5A", "#4F657A", "#416B99", "underline"),
        "low": ("#F1F6F3", "#C8DDD0", "#214A34", "#3B5F4C", "#3A7556", "underline"),
        "mid": ("#FAF6EE", "#E6D6B8", "#6B4B19", "#7C6033", "#9A722C", "underline"),
        "high": ("#FAF1F1", "#E5C7C7", "#6E2727", "#7D4141", "#F2D5D5", "highlight"),
    }
    bg, border, fg, sub_fg, rn_color, rn_type = palettes[level]
    safe_title = html.escape(title)
    safe_kw = html.escape(keyword)
    if safe_kw in safe_title:
        title_html = safe_title.replace(safe_kw, f'<span id="rn-kw">{safe_kw}</span>', 1)
    else:
        title_html = f'<span id="rn-kw">{safe_title}</span>'
    badge_html = f'<span class="pct-pill">{html.escape(pct_label)}</span>' if pct_label else ""

    tpl = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
        <script src="https://cdnjs.cloudflare.com/ajax/libs/lottie-web/5.12.2/lottie.min.js"></script>
        <script src="https://unpkg.com/rough-notation@0.5.1/lib/rough-notation.iife.js"></script>
        <style>
            html, body {
                margin: 0;
                padding: 2px;
                background: transparent !important;
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
                box-sizing: border-box;
                overflow: hidden;
            }
            .card {
                display: flex;
                align-items: center;
                gap: 14px;
                width: 100%;
                height: auto;
                min-height: 98px;
                background: __BG__;
                border: 1px solid __BORDER__;
                border-radius: 13px;
                padding: 13px 15px;
                box-sizing: border-box;
            }
            .anim {
                width: 62px;
                height: 62px;
                flex: 0 0 62px;
            }
            .body {
                flex: 1;
                min-width: 0;
                overflow-wrap: break-word;
            }
            .top-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 6px;
                margin-bottom: 5px;
            }
            .title {
                font-size: 15px;
                font-weight: 800;
                color: __FG__;
                line-height: 1.32;
                overflow-wrap: break-word;
            }
            .pct-pill {
                background: #FAFCFE;
                border: 1px solid __BORDER__;
                color: __FG__;
                font-size: 11.5px;
                font-weight: 700;
                padding: 2px 9px;
                border-radius: 999px;
                white-space: nowrap;
            }
            .desc {
                margin: 0;
                font-size: 12.8px;
                color: __SUB_FG__;
                line-height: 1.5;
                overflow-wrap: break-word;
            }
            @media (max-width: 360px) {
                .card {
                    flex-direction: column;
                    text-align: center;
                    gap: 10px;
                    padding: 12px 13px;
                }
                .anim {
                    width: 52px;
                    height: 52px;
                    flex: 0 0 52px;
                }
                .top-row {
                    justify-content: center;
                }
            }
        </style>
    </head>
    <body>
        <div class="card">
            <div id="lottie-status" class="anim"></div>
            <div class="body">
                <div class="top-row">
                    <div class="title">__TITLE_HTML__</div>
                    __BADGE_HTML__
                </div>
                <p class="desc">__DESC__</p>
            </div>
        </div>
        <script>
            const data = __STATUS_LOTTIE__;
            const el = document.getElementById("lottie-status");
            if (window.lottie) {
                window.lottie.loadAnimation({
                    container: el,
                    renderer: "svg",
                    loop: true,
                    autoplay: true,
                    animationData: data
                });
            }

            let lastH = 0;
            function syncHeight() {
                try {
                    const card = document.querySelector(".card");
                    if (!card || !window.frameElement) return;
                    const h = Math.ceil(card.getBoundingClientRect().height) + 10;
                    if (h > 20 && Math.abs(h - lastH) >= 2) {
                        lastH = h;
                        window.frameElement.style.height = h + "px";
                        window.frameElement.style.minHeight = h + "px";
                        window.frameElement.setAttribute("height", String(h));
                    }
                } catch (e) {}
            }

            let rnInst = null;
            function drawAnnotation() {
                if (!window.RoughNotation) return;
                const kw = document.getElementById("rn-kw");
                if (!kw) return;
                if (rnInst && typeof rnInst.remove === "function") {
                    rnInst.remove();
                }
                rnInst = window.RoughNotation.annotate(kw, {
                    type: "__RN_TYPE__",
                    color: "__RN_COLOR__",
                    strokeWidth: 2.0,
                    animationDuration: 800,
                    multiline: true,
                    padding: __RN_PAD__
                });
                rnInst.show();
            }

            syncHeight();
            requestAnimationFrame(syncHeight);

            const cardEl = document.querySelector(".card");
            if (window.ResizeObserver && cardEl) {
                new ResizeObserver(() => syncHeight()).observe(cardEl);
            }

            const ready = document.fonts ? document.fonts.ready : Promise.resolve();
            ready.then(() => setTimeout(() => {
                syncHeight();
                drawAnnotation();
            }, 90));

            let resizeTimer;
            window.addEventListener("resize", () => {
                clearTimeout(resizeTimer);
                resizeTimer = setTimeout(() => {
                    syncHeight();
                    if (rnInst && typeof rnInst.hide === "function") {
                        rnInst.hide();
                        rnInst.show();
                    }
                }, 150);
            });
        </script>
    </body>
    </html>
    """
    card_html = (
        tpl.replace("__BG__", bg)
        .replace("__BORDER__", border)
        .replace("__FG__", fg)
        .replace("__SUB_FG__", sub_fg)
        .replace("__TITLE_HTML__", title_html)
        .replace("__BADGE_HTML__", badge_html)
        .replace("__DESC__", html.escape(desc))
        .replace("__STATUS_LOTTIE__", build_status_lottie_json(level))
        .replace("__RN_TYPE__", rn_type)
        .replace("__RN_COLOR__", rn_color)
        .replace("__RN_PAD__", "[1, 5]" if rn_type == "highlight" else "1")
    )
    components.html(card_html, height=185, scrolling=False)


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def load_metadata(meta_path: str):
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def aggregate_feature_importance(_pipe, raw_features: tuple[str, ...]) -> pd.DataFrame:
    prep = _pipe.named_steps.get("prep")
    est = _pipe.named_steps.get("model")
    if prep is None or not hasattr(est, "feature_importances_"):
        return pd.DataFrame()
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    imps = np.asarray(est.feature_importances_, dtype=float)
    totals = {col: 0.0 for col in raw_features}
    ordered_feats = sorted(raw_features, key=len, reverse=True)
    for n, val in zip(names, imps):
        for col in ordered_feats:
            if n == col or n.startswith(f"{col}_"):
                totals[col] += val
                break
    return (
        pd.DataFrame(
            [{"Kolom": k, "Fitur": FEATURE_META.get(k, (k, "", ""))[0], "Importance": v} for k, v in totals.items()]
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def get_default_value(col: str, cfg: dict):
    if cfg["type"] != "numeric":
        opts = cfg["options"]
        default = cfg.get("default", opts[0])
        return default if default in opts else opts[0]
    med = float(cfg["median"])
    if col in INT_COLS:
        val = max(0, int(round(med)))
        if col in SCALE_BOUNDS:
            lo, hi = SCALE_BOUNDS[col]
            val = min(max(val, lo), hi)
        return val
    return max(0.0, round(med, 2))


def build_preset(mode: str, features: list[str], schema: dict) -> dict:
    vals = {col: get_default_value(col, schema[col]) for col in features}
    overrides = {
        "satisfied": {"support_contact_count": 0, "survey_satisfaction_score": 9, "customer_rating": 5},
        "complaints": {"support_contact_count": 7, "survey_satisfaction_score": 2, "customer_rating": 1},
    }.get(mode, {})
    for col, raw_v in overrides.items():
        if col not in vals:
            continue
        if col in INT_COLS:
            v = int(raw_v)
            if col in SCALE_BOUNDS:
                lo, hi = SCALE_BOUNDS[col]
                v = min(max(v, lo), hi)
            vals[col] = v
        else:
            vals[col] = float(raw_v)
    return vals


def init_state(features: list[str], schema: dict):
    for col in features:
        key = f"inp_{col}"
        if key not in st.session_state:
            st.session_state[key] = get_default_value(col, schema[col])
    st.session_state.setdefault("pred_inputs", None)
    st.session_state.setdefault("history", [])


def run_prediction(values: dict, source_label: str, model, features: list[str]):
    input_df = pd.DataFrame([values], columns=features)
    classes = list(model.named_steps["model"].classes_)
    proba = model.predict_proba(input_df)[0]
    p_retur = float(proba[classes.index(1)])
    p_tidak = float(proba[classes.index(0)])
    pred = int(classes[int(np.argmax(proba))])
    st.session_state["pred_inputs"] = dict(values)
    st.session_state["last_result"] = {
        "pred": pred,
        "p_retur": p_retur,
        "p_tidak": p_tidak,
        "source": source_label,
    }
    row = {
        "Waktu": datetime.now().strftime("%H:%M:%S"),
        "Sumber": source_label,
        "Prediksi": "Retur (1)" if pred == 1 else "Aman (0)",
        "Risiko Retur (%)": round(p_retur * 100, 1),
    }
    for c in PRIMARY_ORDER:
        if c in values:
            row[FEATURE_META[c][0]] = values[c]
    st.session_state["history"] = [row] + st.session_state["history"][:9]


def apply_preset(values: dict, label: str, model, features: list[str]):
    for col, val in values.items():
        st.session_state[f"inp_{col}"] = val
    run_prediction(values, label, model, features)


def get_risk_profile(p_retur: float) -> tuple[str, str, str, str]:
    if p_retur >= 0.65:
        return (
            "high",
            "Risiko Tinggi — Prioritas Intervensi",
            "Risiko Tinggi",
            "Lakukan inspeksi QC sebelum kirim, konfirmasi alamat/kurir, dan siapkan kontak CS proaktif.",
        )
    if p_retur >= 0.40:
        return (
            "mid",
            "Risiko Menengah — Perlu Pemantauan",
            "Risiko Menengah",
            "Pantau tiket CS dan status pengiriman. Pastikan SLA kurir terpenuhi untuk mencegah retur.",
        )
    return (
        "low",
        "Risiko Rendah — Cenderung Aman",
        "Risiko Rendah",
        "Lanjutkan pemenuhan pesanan normal dan pertahankan standar kualitas layanan.",
    )


def get_local_signals(values: dict, schema: dict) -> list[str]:
    signals = []
    if values.get("support_contact_count", 0) >= 4:
        signals.append(f"Kontak CS tinggi ({values['support_contact_count']}×)")
    elif values.get("support_contact_count", 0) == 0:
        signals.append("Tanpa keluhan CS (0×)")
    if "survey_satisfaction_score" in values:
        sc = values["survey_satisfaction_score"]
        if sc <= 4:
            signals.append(f"Survei rendah ({sc}/10)")
        elif sc >= 8:
            signals.append(f"Survei tinggi ({sc}/10)")
    if "customer_rating" in values:
        rt = values["customer_rating"]
        if rt <= 2:
            signals.append(f"Rating rendah ({rt}/5)")
        elif rt >= 4:
            signals.append(f"Rating baik ({rt}/5)")
    if "order_amount_hike_pct" in values and "order_amount_hike_pct" in schema:
        med_hike = float(schema["order_amount_hike_pct"]["median"])
        if values["order_amount_hike_pct"] > med_hike + 5:
            signals.append(f"Kenaikan nilai di atas median ({values['order_amount_hike_pct']:g}%)")
    return signals


def render_input_widget(col: str, cfg: dict):
    label, unit, desc = FEATURE_META.get(col, (col, "", ""))
    key = f"inp_{col}"
    if cfg["type"] == "numeric":
        tr_lo, tr_hi = float(cfg["min"]), float(cfg["max"])
        unit_txt = unit if unit == "%" else (f" {unit}" if unit else "")
        if col in INT_COLS:
            lo_i = SCALE_BOUNDS[col][0] if col in SCALE_BOUNDS else 0
            hi_i = SCALE_BOUNDS[col][1] if col in SCALE_BOUNDS else None
            caption = f"Skala tetap {lo_i}–{hi_i}" if hi_i is not None else f"Rentang data {int(tr_lo)}–{int(tr_hi)}{unit_txt}"
            val = st.number_input(label, min_value=lo_i, max_value=hi_i, step=1, format="%d", key=key, help=desc)
        else:
            step_f, fmt_f = FLOAT_FORMATS.get(col, (0.5, "%.2f"))
            val = st.number_input(label, min_value=0.0, max_value=None, step=step_f, format=fmt_f, key=key, help=desc)
            caption = f"Rentang data {tr_lo:g}–{tr_hi:g}{unit_txt}"
        st.caption(caption)
        return val
    opts = cfg["options"]
    val = st.selectbox(label, options=opts, format_func=lambda x: str(x).replace("_", " ").title(), key=key, help=desc)
    st.caption("Pilih sesuai data transaksi")
    return val


if not META_PATH.exists():
    st.error(f"File metadata tidak ditemukan: `{META_PATH.name}`.")
    st.stop()

meta = load_metadata(str(META_PATH))
model_path = BASE_DIR / meta.get("model_file", "best_return_model.joblib")
if not model_path.exists():
    st.error(f"File model tidak ditemukan: `{model_path.name}`.")
    st.stop()

model = load_model(str(model_path))
features = meta["features"]
schema = meta["schema"]
metrics = meta["metrics_test"]
init_state(features, schema)

render_vanta_background()
render_hero_section(meta["model_name"], meta["scenario"], len(features))

# KPI Cards
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("Accuracy (Test)", f"{metrics['accuracy']:.4f}")
m2.metric("Precision (Test)", f"{metrics['precision']:.4f}")
m3.metric("Recall (Test)", f"{metrics['recall']:.4f}")
m4.metric("F1-Score (Test)", f"{metrics['f1_score']:.4f}")

# Step Strip
st.markdown(
    """
    <div class="step-strip">
        <span style="font-weight:700;color:#142334;margin-right:0.35rem;">Alur cepat:</span>
        <span><span class="step-chip">1</span> Pilih preset atau isi data</span>
        <span style="color:#94A6B8;">→</span>
        <span><span class="step-chip">2</span> Klik Prediksi Risiko Retur</span>
        <span style="color:#94A6B8;">→</span>
        <span><span class="step-chip">3</span> Tinjau level risiko &amp; riwayat</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Golden Ratio Layout (1.618 : 1)
left, right = st.columns([PHI, 1.0], gap="large")

with left:
    st.markdown('<div class="sec-tag">Input Transaksi</div>', unsafe_allow_html=True)
    st.subheader("1. Data Pesanan")
    p1, p2, p3 = st.columns(3, gap="small")
    p1.button(
        "Pelanggan Puas",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("satisfied", features, schema), "Preset Puas", model, features),
    )
    p2.button(
        "Banyak Keluhan",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("complaints", features, schema), "Preset Keluhan", model, features),
    )
    p3.button(
        "Reset Median",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("median", features, schema), "Reset Median", model, features),
    )

    primary_feats = [c for c in PRIMARY_ORDER if c in features]
    support_feats = [c for c in features if c not in PRIMARY_ORDER]

    with st.form("return_form", border=True):
        inputs = {}
        st.markdown("**Faktor Utama** *(paling memengaruhi prediksi)*")
        prim_cols = st.columns(2, gap="medium")
        for i, col in enumerate(primary_feats):
            with prim_cols[i % 2]:
                inputs[col] = render_input_widget(col, schema[col])

        if support_feats:
            st.divider()
            st.markdown("**Faktor Pendukung** *(konteks pelanggan & pengiriman)*")
            sup_cols = st.columns(2, gap="medium")
            for i, col in enumerate(support_feats):
                with sup_cols[i % 2]:
                    inputs[col] = render_input_widget(col, schema[col])

        if st.form_submit_button("Prediksi Risiko Retur →", type="primary", use_container_width=True):
            run_prediction(inputs, "Input Manual", model, features)

with right:
    st.markdown('<div class="sec-tag">Keputusan Model</div>', unsafe_allow_html=True)
    st.subheader("2. Hasil Prediksi")
    pred_inputs = st.session_state.get("pred_inputs")
    last_res = st.session_state.get("last_result")

    with st.container(border=True):
        if pred_inputs is not None and last_res is not None:
            p_retur = last_res["p_retur"]
            p_tidak = last_res["p_tidak"]
            risk_level, risk_title, risk_kw, risk_desc = get_risk_profile(p_retur)

            render_risk_card(risk_level, risk_title, risk_kw, risk_desc, f"{p_retur * 100:.1f}%")
            st.progress(min(max(p_retur, 0.0), 1.0), text=f"Skor Risiko Retur: {p_retur * 100:.1f}%")
            r1, r2 = st.columns(2)
            r1.metric("Tidak Retur (0)", f"{p_tidak * 100:.1f}%")
            r2.metric("Retur (1)", f"{p_retur * 100:.1f}%")

            signals = get_local_signals(pred_inputs, schema)
            if signals:
                st.caption("**Indikator utama input ini:**")
                pills = "".join(f'<span class="driver-pill">{s}</span>' for s in signals)
                st.markdown(pills, unsafe_allow_html=True)
        else:
            render_risk_card(
                "idle",
                "Siap Menganalisis Pesanan",
                "Siap Menganalisis",
                "Pilih preset Pelanggan Puas, Banyak Keluhan, atau tekan Prediksi Risiko Retur untuk menghitung skor.",
            )

    fi_df = aggregate_feature_importance(model, tuple(features))
    if not fi_df.empty:
        with st.container(border=True):
            st.markdown("**Kontribusi Fitur (MDI)**")
            st.caption("Bobot pengaruh fitur pada pohon keputusan (total = 100%).")
            for _, row in fi_df.iterrows():
                pct = float(row["Importance"])
                st.markdown(
                    f'<div class="fi-row"><span>{row["Fitur"]}</span><span class="fi-val">{pct * 100:.1f}%</span></div>',
                    unsafe_allow_html=True,
                )
                st.progress(min(max(pct, 0.0), 1.0))

# Riwayat Simulasi & Ekspor CSV
if st.session_state["history"]:
    st.markdown("<br>", unsafe_allow_html=True)
    h_left, h_right = st.columns([PHI, 1.0])
    with h_left:
        st.markdown('<div class="sec-tag">Audit Simulasi</div>', unsafe_allow_html=True)
        st.subheader("3. Riwayat Prediksi Sesi Ini")
    hist_df = pd.DataFrame(st.session_state["history"])
    with h_right:
        b1, b2 = st.columns(2)
        b1.download_button(
            "Unduh CSV",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_prediksi_retur.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if b2.button("Hapus Riwayat", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()
    render_themed_table(hist_df)

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("Ringkasan 8 Fitur & Metodologi Model"):
    desc_df = pd.DataFrame(
        [
            {
                "Fitur": FEATURE_META.get(c, (c, "", ""))[0],
                "Kelompok": "Utama" if c in PRIMARY_ORDER else "Pendukung",
                "Kolom": c,
                "Rentang / Pilihan": (
                    f"{float(schema[c]['min']):g}–{float(schema[c]['max']):g}"
                    if schema[c]["type"] == "numeric"
                    else ", ".join(schema[c]["options"])
                ),
                "Keterangan": FEATURE_META.get(c, (c, "", ""))[2],
            }
            for c in features
        ]
    )
    render_themed_table(desc_df)
    st.caption(
        "Dilatih pada data bersih bebas duplikat & leakage (return_reason dan order_id dihapus) "
        "dengan imputasi, scaling, OneHotEncoder, dan SMOTE hanya di data latih."
    )

st.markdown(
    '<div class="footer-note">Delibix Return Intelligence · Pipeline Scikit-Learn &amp; Imbalanced-Learn · Siap Deployment Streamlit Cloud</div>',
    unsafe_allow_html=True,
)