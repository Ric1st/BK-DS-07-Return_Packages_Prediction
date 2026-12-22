import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PHI = 1.618

st.set_page_config(
    page_title="Delibix Return Intelligence · Prediksi Retur E-Commerce",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# KEY POINT: Palet biru bersih + Golden Ratio (1.618:1), dilengkapi level risiko bertingkat, faktor pendorong lokal, riwayat simulasi, dan ekspor CSV agar siap demo produksi.
# KEY POINT: Membuat header bawaan Streamlit transparan/menyatu dengan background putih-biru dan menambah padding-top agar elemen paling atas tidak terpotong.
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .stApp {{
            background: radial-gradient(circle at 50% -10%, #EEF4FF 0%, #F8FAFC 46%, #FFFFFF 100%);
            color: #0F172A;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
            color: #0F172A !important;
            height: 2.6rem !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: #475569 !important;
            fill: #475569 !important;
        }}
        div[data-testid="stDecoration"] {{
            display: none !important;
        }}
        .block-container {{
            padding-top: 3.8rem !important;
            padding-bottom: {PHI * 1.8:.2f}rem;
            max-width: 1280px;
        }}
        .nav-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.6rem;
            background: rgba(255, 255, 255, 0.94);
            border: 1px solid #DBEAFE;
            border-radius: 999px;
            padding: 0.42rem 1.1rem;
            box-shadow: 0 8px 24px -8px rgba(37, 99, 235, 0.14);
            font-size: 0.84rem;
            font-weight: 600;
            color: #1E3A8A;
            margin-bottom: 1.05rem;
        }}
        .nav-dot {{
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: #2563EB;
        }}
        .hero-wrap {{
            text-align: center;
            padding: 0.25rem 0 1.15rem 0;
        }}
        .hero-badge {{
            display: inline-block;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            color: #1D4ED8;
            font-size: 0.77rem;
            font-weight: 600;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
        }}
        .hero-title {{
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1.12;
            color: #0B132B;
            margin: 0 auto 0.5rem auto;
            max-width: 820px;
        }}
        .hero-sub {{
            font-size: 0.96rem;
            color: #475569;
            max-width: 660px;
            margin: 0 auto;
            line-height: 1.55;
        }}
        .step-strip {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 0.72rem 1.15rem;
            margin: 0.9rem 0 1.3rem 0;
            box-shadow: 0 4px 16px -6px rgba(15, 23, 42, 0.06);
            font-size: 0.87rem;
            color: #334155;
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
            background: linear-gradient(135deg, #2563EB, #3B82F6);
            color: #FFFFFF;
            font-size: 0.75rem;
            font-weight: 700;
            margin-right: 0.25rem;
        }}
        .risk-card {{
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.85rem;
            border: 1px solid;
        }}
        .risk-low {{
            background: #F0FDF4;
            border-color: #BBF7D0;
            color: #166534;
        }}
        .risk-mid {{
            background: #FFFBEB;
            border-color: #FDE68A;
            color: #92400E;
        }}
        .risk-high {{
            background: #FEF2F2;
            border-color: #FECACA;
            color: #991B1B;
        }}
        .risk-title {{
            font-size: 1.05rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }}
        .risk-desc {{
            font-size: 0.86rem;
            line-height: 1.45;
            margin: 0;
        }}
        div[data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 0.85rem 1rem;
            box-shadow: 0 8px 24px -10px rgba(37, 99, 235, 0.10);
        }}
        div[data-testid="stMetric"] label {{
            color: #64748B !important;
            font-weight: 600 !important;
            font-size: 0.78rem !important;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: #2563EB !important;
            font-weight: 800 !important;
            font-size: 1.5rem !important;
        }}
        div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 18px !important;
            box-shadow: 0 10px 28px -12px rgba(15, 23, 42, 0.07) !important;
        }}
        div[data-testid="stWidgetLabel"] label,
        div[data-testid="stWidgetLabel"] p,
        div[data-testid="stForm"] label,
        div[data-testid="stForm"] p {{
            color: #0F172A !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stWidgetLabel"] svg {{
            color: #64748B !important;
            fill: #64748B !important;
        }}
        div[data-testid="stNumberInputContainer"],
        div[data-baseweb="input"],
        div[data-baseweb="select"] > div {{
            background: #F8FAFC !important;
            border-color: #CBD5E1 !important;
            color: #0F172A !important;
        }}
        div[data-testid="stNumberInputContainer"] input,
        div[data-baseweb="input"] input,
        div[data-baseweb="select"] span {{
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
        }}
        div[data-testid="stNumberInputContainer"] button {{
            background: #F1F5F9 !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }}
        div[data-testid="stNumberInputContainer"] button:hover {{
            background: #EFF6FF !important;
            color: #2563EB !important;
        }}
        .stButton > button,
        .stDownloadButton > button {{
            border-radius: 12px !important;
            border: 1px solid #DBEAFE !important;
            background: #FFFFFF !important;
            color: #1E3A8A !important;
            font-weight: 600 !important;
            box-shadow: 0 4px 12px -6px rgba(37, 99, 235, 0.16) !important;
            transition: all 0.18s ease;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            border-color: #3B82F6 !important;
            background: #EFF6FF !important;
            color: #1D4ED8 !important;
        }}
        .stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button {{
            background: linear-gradient(135deg, #2563EB 0%, #3B82F6 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            padding: 0.62rem 1.2rem !important;
            box-shadow: 0 10px 22px -6px rgba(37, 99, 235, 0.42) !important;
        }}
        div[data-testid="stFormSubmitButton"] > button:hover {{
            filter: brightness(1.05);
        }}
        .stProgress > div > div > div > div {{
            background: linear-gradient(90deg, #2563EB 0%, #60A5FA 100%) !important;
        }}
        .fi-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.85rem;
            color: #1E293B;
            margin: 0.5rem 0 0.18rem 0;
        }}
        .fi-val {{
            color: #2563EB;
            font-weight: 700;
        }}
        .driver-pill {{
            display: inline-block;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.32rem 0.6rem;
            margin: 0.18rem 0.25rem 0.18rem 0;
            font-size: 0.8rem;
            color: #334155;
        }}
        .sec-tag {{
            font-size: 0.77rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #2563EB;
            margin-bottom: 0.3rem;
        }}
        .footer-note {{
            text-align: center;
            color: #94A3B8;
            font-size: 0.78rem;
            margin-top: 1.5rem;
            padding-top: 0.9rem;
            border-top: 1px solid #E2E8F0;
        }}
        div[data-testid="stExpander"] {{
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 16px !important;
            overflow: hidden !important;
            box-shadow: 0 8px 24px -12px rgba(15, 23, 42, 0.08) !important;
        }}
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary {{
            background: #FFFFFF !important;
            color: #0F172A !important;
            font-weight: 700 !important;
        }}
        div[data-testid="stExpander"] summary:hover {{
            background: #F8FAFC !important;
            color: #1D4ED8 !important;
        }}
        div[data-testid="stExpander"] summary svg {{
            fill: #2563EB !important;
            color: #2563EB !important;
        }}
        div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {{
            background: #FFFFFF !important;
            color: #0F172A !important;
            border-top: 1px solid #E2E8F0 !important;
        }}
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


def get_risk_profile(p_retur: float) -> tuple[str, str, str]:
    if p_retur >= 0.65:
        return (
            "risk-high",
            "Risiko Tinggi — Prioritas Intervensi",
            "Lakukan inspeksi QC sebelum kirim, konfirmasi alamat/kurir, dan siapkan kontak CS proaktif.",
        )
    if p_retur >= 0.40:
        return (
            "risk-mid",
            "Risiko Menengah — Perlu Pemantauan",
            "Pantau tiket CS dan status pengiriman. Pastikan SLA kurir terpenuhi untuk mencegah retur.",
        )
    return (
        "risk-low",
        "Risiko Rendah — Cenderung Aman",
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

# Top Pill & Hero
st.markdown(
    f"""
    <div style="text-align:center;">
        <div class="nav-pill">
            <span class="nav-dot"></span>
            <span>Return Prediction</span>
            <span style="color:#94A3B8;">·</span>
            <span style="color:#475569;font-weight:500;">{meta['model_name']}</span>
        </div>
    </div>
    <div class="hero-wrap">
        <div class="hero-badge">Pipeline · {len(features)} Fitur Terpilih</div>
        <div class="hero-title">Prediksi Retur Pesanan E-Commerce</div>
        <div class="hero-sub">
            Estimasi probabilitas pengajuan retur secara real-time dengan model <b>{meta['scenario']}</b>
            untuk membantu prioritas QC, SLA kurir, dan penanganan CS.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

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
        <span style="font-weight:700;color:#0F172A;margin-right:0.35rem;">Alur cepat:</span>
        <span><span class="step-chip">1</span> Pilih preset atau isi data</span>
        <span style="color:#94A3B8;">→</span>
        <span><span class="step-chip">2</span> Klik Prediksi Risiko Retur</span>
        <span style="color:#94A3B8;">→</span>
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
        "🟢 Pelanggan Puas",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("satisfied", features, schema), "Preset Puas", model, features),
    )
    p2.button(
        "🔴 Banyak Keluhan",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("complaints", features, schema), "Preset Keluhan", model, features),
    )
    p3.button(
        "↺ Reset Median",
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
            risk_cls, risk_title, risk_desc = get_risk_profile(p_retur)

            st.markdown(
                f'<div class="risk-card {risk_cls}">'
                f'<div class="risk-title">{risk_title}</div>'
                f'<p class="risk-desc">{risk_desc}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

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
            st.info("Klik **Pelanggan Puas**, **Banyak Keluhan**, atau tekan **Prediksi Risiko Retur →** untuk melihat skor risiko.")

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
    st.dataframe(hist_df, hide_index=True, use_container_width=True)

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
    st.dataframe(desc_df, hide_index=True, use_container_width=True)
    st.caption(
        "Dilatih pada data bersih bebas duplikat & leakage (return_reason dan order_id dihapus) "
        "dengan imputasi, scaling, OneHotEncoder, dan SMOTE hanya di data latih."
    )

st.markdown(
    '<div class="footer-note">Delibix Return Intelligence · Pipeline Scikit-Learn &amp; Imbalanced-Learn · Siap Deployment Streamlit Cloud</div>',
    unsafe_allow_html=True,
)