# KEY POINT: Layout Golden Ratio (1.618:1) dengan label rentang bersih ala sistem produksi, tanpa peringatan OOD/training di panel hasil, serta input numerik terbuka dan preset skenario cepat.
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PHI = 1.618

st.set_page_config(
    page_title="Prediksi Retur Pesanan E-Commerce",
    page_icon="📦",
    layout="wide",
)

st.markdown(
    f"""
    <style>
        .block-container {{
            padding-top: {PHI:.3f}rem;
            padding-bottom: {PHI * 1.5:.3f}rem;
            max-width: 1320px;
        }}
        h1 {{ font-size: 2.05rem !important; margin-bottom: 0.25rem !important; }}
        h2, h3 {{ font-size: 1.27rem !important; }}
        .step-box {{
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            padding: 0.72rem 1rem;
            margin: 0.62rem 0 1rem 0;
            font-size: 0.9rem;
            line-height: 1.5;
        }}
        .step-num {{
            display: inline-block;
            font-weight: 700;
            margin-right: 0.35rem;
            color: #e07a5f;
        }}
        .fi-row {{
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            margin: 0.45rem 0 0.15rem 0;
        }}
        div[data-testid="stMetric"] {{
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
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
    overrides = {}
    if mode == "satisfied":
        overrides = {
            "support_contact_count": 0,
            "survey_satisfaction_score": 9,
            "customer_rating": 5,
        }
    elif mode == "complaints":
        overrides = {
            "support_contact_count": 7,
            "survey_satisfaction_score": 2,
            "customer_rating": 1,
        }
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
    if "pred_inputs" not in st.session_state:
        st.session_state["pred_inputs"] = None


def apply_preset(values: dict):
    for col, val in values.items():
        st.session_state[f"inp_{col}"] = val
    st.session_state["pred_inputs"] = dict(values)


def render_input_widget(col: str, cfg: dict):
    label, unit, desc = FEATURE_META.get(col, (col, "", ""))
    key = f"inp_{col}"
    if cfg["type"] == "numeric":
        tr_lo, tr_hi = float(cfg["min"]), float(cfg["max"])
        unit_txt = unit if unit == "%" else (f" {unit}" if unit else "")
        if col in INT_COLS:
            lo_i = SCALE_BOUNDS[col][0] if col in SCALE_BOUNDS else 0
            hi_i = SCALE_BOUNDS[col][1] if col in SCALE_BOUNDS else None
            caption = (
                f"Skala tetap {lo_i}–{hi_i}"
                if hi_i is not None
                else f"Rentang {int(tr_lo)}–{int(tr_hi)}{unit_txt}"
            )
            val = st.number_input(
                label,
                min_value=lo_i,
                max_value=hi_i,
                step=1,
                format="%d",
                key=key,
                help=desc,
            )
        else:
            step_f, fmt_f = FLOAT_FORMATS.get(col, (0.5, "%.2f"))
            caption = f"Rentang {tr_lo:g}–{tr_hi:g}{unit_txt}"
            val = st.number_input(
                label,
                min_value=0.0,
                max_value=None,
                step=step_f,
                format=fmt_f,
                key=key,
                help=desc,
            )
        st.caption(caption)
        return val
    opts = cfg["options"]
    val = st.selectbox(
        label,
        options=opts,
        format_func=lambda x: str(x).replace("_", " ").title(),
        key=key,
        help=desc,
    )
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

# Header & KPI
st.title("📦 Prediksi Pengajuan Retur Pesanan E-Commerce")
st.caption(
    f"Model aktif: **{meta['scenario']} — {meta['model_name']}** · "
    f"{len(features)} fitur terpilih (Pipeline anti-data leakage)"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy (Test)", f"{metrics['accuracy']:.4f}", help="Proporsi seluruh prediksi yang benar.")
m2.metric("Precision (Test)", f"{metrics['precision']:.4f}", help="Dari yang diprediksi retur, berapa persen yang benar-benar retur.")
m3.metric("Recall (Test)", f"{metrics['recall']:.4f}", help="Dari seluruh retur nyata, berapa persen yang berhasil tertangkap.")
m4.metric("F1-Score (Test)", f"{metrics['f1_score']:.4f}", help="Keseimbangan Precision & Recall (metrik utama data imbalanced).")

# Panduan penggunaan cepat 3 langkah
st.markdown(
    """
    <div class="step-box">
        <b>Cara pakai cepat:</b>&nbsp;&nbsp;
        <span class="step-num">1</span> Klik salah satu <b>contoh cepat</b> atau isi data pesanan di kiri &nbsp;→&nbsp;
        <span class="step-num">2</span> Tekan <b>Prediksi Risiko Retur</b> &nbsp;→&nbsp;
        <span class="step-num">3</span> Baca peluang retur &amp; rekomendasi tindakan di kanan.
    </div>
    """,
    unsafe_allow_html=True,
)

# Proporsi Golden Ratio: 61.8% Form Input | 38.2% Panel Hasil
left, right = st.columns([PHI, 1.0], gap="large")

with left:
    st.subheader("1. Data Pesanan")
    p1, p2, p3 = st.columns(3)
    p1.button(
        "🟢 Contoh Pelanggan Puas",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("satisfied", features, schema),),
    )
    p2.button(
        "🔴 Contoh Banyak Keluhan",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("complaints", features, schema),),
    )
    p3.button(
        "↺ Reset ke Median",
        use_container_width=True,
        on_click=apply_preset,
        args=(build_preset("median", features, schema),),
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

        submitted = st.form_submit_button(
            "Prediksi Risiko Retur",
            type="primary",
            use_container_width=True,
        )
        if submitted:
            st.session_state["pred_inputs"] = dict(inputs)

with right:
    st.subheader("2. Hasil Prediksi")
    pred_inputs = st.session_state.get("pred_inputs")

    with st.container(border=True):
        if pred_inputs is not None:
            input_df = pd.DataFrame([pred_inputs], columns=features)
            classes = list(model.named_steps["model"].classes_)
            proba = model.predict_proba(input_df)[0]
            p_retur = float(proba[classes.index(1)])
            p_tidak = float(proba[classes.index(0)])
            pred = int(classes[int(np.argmax(proba))])

            if pred == 1:
                st.error(f"**Berpotensi Diretur (Kelas 1)**\n\nPeluang Retur: **{p_retur * 100:.1f}%**")
                st.info("**Tindakan disarankan:** Prioritaskan cek kualitas barang, konfirmasi kurir/alamat, dan tangani tiket CS secara proaktif.")
            else:
                st.success(f"**Cenderung Aman / Tidak Diretur (Kelas 0)**\n\nPeluang Aman: **{p_tidak * 100:.1f}%**")
                st.info("**Tindakan disarankan:** Lanjutkan proses pengiriman normal dan jaga ketepatan SLA.")

            st.progress(min(max(p_retur, 0.0), 1.0), text=f"Skor Risiko Retur: {p_retur * 100:.1f}%")
            r1, r2 = st.columns(2)
            r1.metric("Tidak Retur (0)", f"{p_tidak * 100:.1f}%")
            r2.metric("Retur (1)", f"{p_retur * 100:.1f}%")
        else:
            st.info(
                "Belum ada prediksi yang ditampilkan.\n\n"
                "Klik **Contoh Pelanggan Puas** / **Contoh Banyak Keluhan**, "
                "atau ubah nilai di kiri lalu tekan **Prediksi Risiko Retur**."
            )

    fi_df = aggregate_feature_importance(model, tuple(features))
    if not fi_df.empty:
        with st.container(border=True):
            st.markdown("**Kontribusi Fitur pada Model (MDI)**")
            st.caption("Persentase pengaruh tiap fitur di pohon keputusan (total = 100%).")
            for _, row in fi_df.iterrows():
                pct = float(row["Importance"])
                st.markdown(
                    f'<div class="fi-row"><span>{row["Fitur"]}</span><b>{pct * 100:.1f}%</b></div>',
                    unsafe_allow_html=True,
                )
                st.progress(min(max(pct, 0.0), 1.0))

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
        "Model dilatih pada data bersih bebas duplikat & data leakage (return_reason dan order_id dihapus) "
        "dengan imputasi, scaling, OneHotEncoder, dan SMOTE hanya di data latih."
    )