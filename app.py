"""
Sistem Deteksi Kondisi Pompa Air - Fuzzy Logic (Mamdani & Sugeno)
Dibuat dari scratch tanpa library fuzzy pihak ketiga
Dataset: Data_Pompa_Air_8_Sensor.xlsx
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import math

# ─────────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Sistem Fuzzy Pompa Air",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Kustom
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }
    .stMetric { background: #0f172a; border-radius: 8px; padding: 12px; border-left: 3px solid #38bdf8; }
    .status-normal { background: #052e16; border: 1px solid #16a34a; border-radius: 6px; padding: 10px 16px; color: #4ade80; font-weight: 600; }
    .status-warning { background: #431407; border: 1px solid #c2410c; border-radius: 6px; padding: 10px 16px; color: #fb923c; font-weight: 600; }
    .status-broken { background: #450a0a; border: 1px solid #dc2626; border-radius: 6px; padding: 10px 16px; color: #f87171; font-weight: 600; }
    .rule-card { background: #1e293b; border-radius: 6px; padding: 8px 12px; margin: 3px 0; font-family: 'IBM Plex Mono', monospace; font-size: 12px; }
    h1 { color: #38bdf8 !important; }
    .stSidebar { background: #0f172a; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
# BATAS SENSOR BERDASARKAN DATA NYATA
# ─────────────────────────────────────────────────
SENSOR_META = {
    "sensor_04": {"label": "Sensor 04 (Tekanan)",     "unit": "bar",  "min": 0.0,   "max": 670.0,  "mean": 384.0},
    "sensor_06": {"label": "Sensor 06 (Aliran)",      "unit": "L/s",  "min": 0.0,   "max": 16.0,   "mean": 10.0},
    "sensor_10": {"label": "Sensor 10 (Temp Core)",   "unit": "°C",   "min": 0.0,   "max": 61.0,   "mean": 24.6},
    "sensor_11": {"label": "Sensor 11 (Vibrasi)",     "unit": "mm/s", "min": 0.0,   "max": 61.0,   "mean": 31.0},
    "sensor_12": {"label": "Sensor 12 (Arus Motor)",  "unit": "A",    "min": 0.0,   "max": 43.0,   "mean": 19.6},
    "sensor_27": {"label": "Sensor 27 (Daya)",        "unit": "W",    "min": 21.0,  "max": 990.0,  "mean": 496.0},
    "sensor_35": {"label": "Sensor 35 (Tekanan Out)", "unit": "bar",  "min": 233.0, "max": 695.0,  "mean": 366.0},
    "sensor_44": {"label": "Sensor 44 (Suhu Casing)", "unit": "°C",   "min": 28.0,  "max": 221.0,  "mean": 45.0},
}

# ─────────────────────────────────────────────────
# FUNGSI KEANGGOTAAN (MEMBERSHIP FUNCTIONS)
# ─────────────────────────────────────────────────
def mf_trapezoid(x, a, b, c, d):
    """Trapesium: naik dari a ke b, datar dari b ke c, turun dari c ke d"""
    if x <= a or x >= d: return 0.0
    if b <= x <= c:       return 1.0
    if a < x < b:         return (x - a) / (b - a)
    if c < x < d:         return (d - x) / (d - c)
    return 0.0

def mf_triangle(x, a, b, c):
    """Segitiga: naik dari a ke b, turun dari b ke c"""
    if x <= a or x >= c: return 0.0
    if x <= b:            return (x - a) / (b - a) if b != a else 1.0
    return (c - x) / (c - b) if c != b else 1.0

def normalize(value, vmin, vmax):
    """Normalisasi nilai ke rentang 0–100"""
    return max(0.0, min(100.0, (value - vmin) / (vmax - vmin) * 100))

# ─────────────────────────────────────────────────
# FUZZIFIKASI (8 SENSOR)
# ─────────────────────────────────────────────────
def fuzzifikasi(vals: dict) -> dict:
    """
    Mengubah nilai crisp sensor menjadi derajat keanggotaan fuzzy.
    Menggunakan trapesium untuk batas bawah/atas dan segitiga untuk tengah.
    Rentang dinormalisasi ke [0,100] berdasarkan data nyata.
    """
    hasil = {}
    for key, v in vals.items():
        n = normalize(v, SENSOR_META[key]["min"], SENSOR_META[key]["max"])
        hasil[key] = {
            "Rendah":  mf_trapezoid(n,  0,  0, 25, 45),
            "Normal":  mf_triangle(n,  30, 50, 70),
            "Tinggi":  mf_trapezoid(n, 55, 75, 100, 100),
        }
    return hasil

# ─────────────────────────────────────────────────
# BASIS ATURAN (20 ATURAN)
# ─────────────────────────────────────────────────
def evaluasi_aturan(f: dict) -> list:
    """
    Evaluasi 20 aturan fuzzy berbasis domain pompa air.
    Menggunakan operator MIN untuk konjungsi AND.
    Returns: list of (label_output, derajat_aktivasi)
    """
    rules = []

    # ── Kondisi Normal ────────────────────────────
    r = min(f["sensor_04"]["Normal"], f["sensor_06"]["Normal"])
    rules.append(("Normal", r, "S04=Normal ∧ S06=Normal → Normal"))

    r = min(f["sensor_10"]["Rendah"], f["sensor_11"]["Rendah"], f["sensor_12"]["Rendah"])
    rules.append(("Normal", r, "S10=Rendah ∧ S11=Rendah ∧ S12=Rendah → Normal"))

    r = min(f["sensor_27"]["Normal"], f["sensor_35"]["Normal"])
    rules.append(("Normal", r, "S27=Normal ∧ S35=Normal → Normal"))

    r = min(f["sensor_44"]["Rendah"], f["sensor_04"]["Normal"])
    rules.append(("Normal", r, "S44=Rendah ∧ S04=Normal → Normal"))

    r = min(f["sensor_06"]["Normal"], f["sensor_10"]["Rendah"], f["sensor_27"]["Normal"])
    rules.append(("Normal", r, "S06=Normal ∧ S10=Rendah ∧ S27=Normal → Normal"))

    r = min(f["sensor_35"]["Normal"], f["sensor_44"]["Rendah"])
    rules.append(("Normal", r, "S35=Normal ∧ S44=Rendah → Normal"))

    r = min(f["sensor_11"]["Rendah"], f["sensor_12"]["Rendah"])
    rules.append(("Normal", r, "S11=Rendah ∧ S12=Rendah → Normal"))

    # ── Kondisi Recovering/Warning ────────────────
    r = min(f["sensor_10"]["Normal"], f["sensor_11"]["Normal"])
    rules.append(("Recovering", r, "S10=Normal ∧ S11=Normal → Recovering"))

    r = min(f["sensor_04"]["Tinggi"], f["sensor_06"]["Rendah"])
    rules.append(("Recovering", r, "S04=Tinggi ∧ S06=Rendah → Recovering"))

    r = min(f["sensor_12"]["Tinggi"], f["sensor_27"]["Normal"])
    rules.append(("Recovering", r, "S12=Tinggi ∧ S27=Normal → Recovering"))

    r = min(f["sensor_44"]["Normal"], f["sensor_10"]["Normal"])
    rules.append(("Recovering", r, "S44=Normal ∧ S10=Normal → Recovering"))

    r = min(f["sensor_35"]["Tinggi"], f["sensor_04"]["Normal"])
    rules.append(("Recovering", r, "S35=Tinggi ∧ S04=Normal → Recovering"))

    r = min(f["sensor_06"]["Rendah"], f["sensor_27"]["Rendah"])
    rules.append(("Recovering", r, "S06=Rendah ∧ S27=Rendah → Recovering"))

    # ── Kondisi Broken/Rusak ──────────────────────
    r = min(f["sensor_04"]["Tinggi"], f["sensor_06"]["Tinggi"])
    rules.append(("Broken", r, "S04=Tinggi ∧ S06=Tinggi → Broken"))

    r = min(f["sensor_10"]["Tinggi"], f["sensor_44"]["Tinggi"])
    rules.append(("Broken", r, "S10=Tinggi ∧ S44=Tinggi → Broken"))

    r = min(f["sensor_11"]["Tinggi"], f["sensor_12"]["Tinggi"])
    rules.append(("Broken", r, "S11=Tinggi ∧ S12=Tinggi → Broken"))

    r = min(f["sensor_27"]["Tinggi"], f["sensor_35"]["Tinggi"])
    rules.append(("Broken", r, "S27=Tinggi ∧ S35=Tinggi → Broken"))

    r = min(f["sensor_04"]["Rendah"], f["sensor_06"]["Rendah"], f["sensor_27"]["Rendah"])
    rules.append(("Broken", r, "S04=Rendah ∧ S06=Rendah ∧ S27=Rendah → Broken"))

    r = min(f["sensor_44"]["Tinggi"], f["sensor_12"]["Tinggi"])
    rules.append(("Broken", r, "S44=Tinggi ∧ S12=Tinggi → Broken"))

    r = min(f["sensor_10"]["Tinggi"], f["sensor_11"]["Tinggi"], f["sensor_12"]["Tinggi"])
    rules.append(("Broken", r, "S10=Tinggi ∧ S11=Tinggi ∧ S12=Tinggi → Broken"))

    return rules

# ─────────────────────────────────────────────────
# DEFUZZIFIKASI MAMDANI (CENTROID)
# ─────────────────────────────────────────────────
def defuzz_mamdani(rules: list) -> float:
    """
    Centroid of Area menggunakan sampling diskrit.
    Output domain [0,100]: Normal=0–35, Recovering=35–70, Broken=70–100
    """
    mu_normal     = max((w for lbl, w, _ in rules if lbl == "Normal"),     default=0.0)
    mu_recovering = max((w for lbl, w, _ in rules if lbl == "Recovering"), default=0.0)
    mu_broken     = max((w for lbl, w, _ in rules if lbl == "Broken"),     default=0.0)

    n_samples = 200
    pembilang = penyebut = 0.0
    for i in range(n_samples + 1):
        z = i / n_samples * 100
        area = max(
            min(mu_normal,     mf_trapezoid(z,  0,  0, 25, 45)),
            min(mu_recovering, mf_triangle(z,  30, 52, 75)),
            min(mu_broken,     mf_trapezoid(z, 60, 80, 100, 100))
        )
        pembilang += z * area
        penyebut  += area

    return pembilang / penyebut if penyebut > 1e-9 else 50.0

# ─────────────────────────────────────────────────
# DEFUZZIFIKASI SUGENO (WEIGHTED AVERAGE)
# ─────────────────────────────────────────────────
def defuzz_sugeno(rules: list) -> float:
    """
    Weighted average dengan singleton output:
    Normal=15, Recovering=50, Broken=85
    """
    singleton = {"Normal": 15.0, "Recovering": 50.0, "Broken": 85.0}
    pembilang = penyebut = 0.0
    for lbl, w, _ in rules:
        pembilang += w * singleton[lbl]
        penyebut  += w
    return pembilang / penyebut if penyebut > 1e-9 else 50.0

# ─────────────────────────────────────────────────
# LABEL STATUS DARI NILAI OUTPUT
# ─────────────────────────────────────────────────
def get_status(val):
    if val <= 35:   return "NORMAL",     "status-normal",  "✅"
    if val <= 70:   return "RECOVERING", "status-warning", "⚠️"
    return "BROKEN", "status-broken", "🔴"

# ─────────────────────────────────────────────────
# LOAD DATA EXCEL
# ─────────────────────────────────────────────────
@st.cache_data
def load_data(path="Data_Pompa_Air_8_Sensor.xlsx"):
    df = pd.read_excel(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

# ─────────────────────────────────────────────────
# EVALUASI BATCH DATASET
# ─────────────────────────────────────────────────
@st.cache_data
def hitung_batch(df_raw, method="mamdani"):
    """Menjalankan fuzzy inference pada seluruh dataset (sampling tiap 10 baris)."""
    results = []
    df_sample = df_raw.dropna().iloc[::10].reset_index(drop=True)
    sensors = list(SENSOR_META.keys())
    for _, row in df_sample.iterrows():
        vals = {s: row[s] for s in sensors}
        fuzz = fuzzifikasi(vals)
        rules = evaluasi_aturan(fuzz)
        val = defuzz_mamdani(rules) if method == "mamdani" else defuzz_sugeno(rules)
        status, _, _ = get_status(val)
        results.append({
            "timestamp": row["timestamp"],
            "actual": row["machine_status"],
            "predicted": status,
            "score": val,
        })
    return pd.DataFrame(results)

def hitung_akurasi(df_eval):
    """Hitung akurasi, MAE, MSE sederhana."""
    label_map = {"NORMAL": 15.0, "RECOVERING": 50.0, "BROKEN": 85.0}
    actual_scores = df_eval["actual"].map(label_map).fillna(50.0)
    mae = (df_eval["score"] - actual_scores).abs().mean()
    mse = ((df_eval["score"] - actual_scores) ** 2).mean()
    rmse = math.sqrt(mse)
    correct = (df_eval["predicted"] == df_eval["actual"]).sum()
    acc = correct / len(df_eval) * 100
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "Akurasi": acc}

# ─────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────
try:
    df = load_data("Data_Pompa_Air_8_Sensor.xlsx")
    data_loaded = True
except Exception as e:
    st.error(f"Gagal membaca file Excel: {e}")
    st.info("Pastikan file `Data_Pompa_Air_8_Sensor.xlsx` ada di folder yang sama.")
    data_loaded = False
    df = pd.DataFrame()

# ─────────────────────────────────────────────────
# SIDEBAR – INPUT SENSOR
# ─────────────────────────────────────────────────
st.sidebar.title("⚙️ Panel Kontrol Sensor")
st.sidebar.markdown("---")

mode = st.sidebar.radio("Mode Input", ["Manual", "Dari Dataset"], index=0)

if mode == "Dari Dataset" and data_loaded:
    row_idx = st.sidebar.slider("Pilih baris data", 0, len(df)-1, 0)
    row_data = df.iloc[row_idx]
    sensor_vals = {k: float(row_data[k]) for k in SENSOR_META if not pd.isna(row_data[k])}
    for k in SENSOR_META:
        if k not in sensor_vals:
            sensor_vals[k] = SENSOR_META[k]["mean"]
    st.sidebar.markdown(f"**Status aktual:** `{row_data['machine_status']}`")
    st.sidebar.markdown(f"**Waktu:** `{str(row_data['timestamp'])[:16]}`")
else:
    sensor_vals = {}
    for key, meta in SENSOR_META.items():
        default = meta["mean"]
        v = st.sidebar.slider(
            f"{meta['label']} ({meta['unit']})",
            float(meta["min"]), float(meta["max"]), float(default),
            key=key
        )
        sensor_vals[key] = v

st.sidebar.markdown("---")
st.sidebar.markdown("**📖 Keterangan Singkat**")
st.sidebar.caption("""
- **Rendah** → derajat keanggotaan bawah  
- **Normal** → kondisi operasional ideal  
- **Tinggi** → nilai melebihi batas normal  
- Aturan MIN dipakai untuk operator AND  
- Centroid untuk Mamdani, Singleton untuk Sugeno  
""")

# ─────────────────────────────────────────────────
# PROSES FUZZY
# ─────────────────────────────────────────────────
fuzz_out   = fuzzifikasi(sensor_vals)
rules_out  = evaluasi_aturan(fuzz_out)
val_mam    = defuzz_mamdani(rules_out)
val_sug    = defuzz_sugeno(rules_out)
st_mam, cls_mam, ico_mam = get_status(val_mam)
st_sug, cls_sug, ico_sug = get_status(val_sug)

# ─────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────
st.title("🚰 Sistem Deteksi Kondisi Pompa Air")
st.markdown("**Implementasi Fuzzy Logic Mamdani & Sugeno** — *From Scratch* (tanpa library fuzzy pihak ketiga)")
st.markdown("---")

# ─────────────────────────────────────────────────
# TAB NAVIGASI
# ─────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Hasil Inferensi", "📊 Analisis Dataset", "🔎 Basis Aturan", "📐 Fungsi Keanggotaan"])

# ══════════════════════════════════════════════════
# TAB 1: HASIL INFERENSI
# ══════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🤖 Mamdani (Centroid Area)")
        st.metric("Indeks Degradasi", f"{val_mam:.2f} / 100")
        st.markdown(f'<div class="{cls_mam}">{ico_mam} STATUS: {st_mam}</div>', unsafe_allow_html=True)
        st.caption("Defuzzifikasi dengan metode pusat massa (centroid) area fuzzy")

        # Gauge Mamdani
        fig_g1 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=val_mam,
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#38bdf8"},
                "steps": [
                    {"range": [0, 35],   "color": "#052e16"},
                    {"range": [35, 70],  "color": "#431407"},
                    {"range": [70, 100], "color": "#450a0a"},
                ],
                "threshold": {"line": {"color": "white", "width": 3}, "value": val_mam}
            },
            title={"text": "Mamdani Score", "font": {"color": "#94a3b8"}},
            number={"font": {"color": "#38bdf8"}}
        ))
        fig_g1.update_layout(paper_bgcolor="#0f172a", height=250, margin=dict(t=40,b=0,l=20,r=20))
        st.plotly_chart(fig_g1, use_container_width=True)

    with col2:
        st.subheader("⚡ Sugeno (Weighted Average)")
        st.metric("Indeks Degradasi", f"{val_sug:.2f} / 100")
        st.markdown(f'<div class="{cls_sug}">{ico_sug} STATUS: {st_sug}</div>', unsafe_allow_html=True)
        st.caption("Defuzzifikasi dengan rata-rata terbobot singleton crisp")

        # Gauge Sugeno
        fig_g2 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=val_sug,
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#818cf8"},
                "steps": [
                    {"range": [0, 35],   "color": "#052e16"},
                    {"range": [35, 70],  "color": "#431407"},
                    {"range": [70, 100], "color": "#450a0a"},
                ],
            },
            title={"text": "Sugeno Score", "font": {"color": "#94a3b8"}},
            number={"font": {"color": "#818cf8"}}
        ))
        fig_g2.update_layout(paper_bgcolor="#0f172a", height=250, margin=dict(t=40,b=0,l=20,r=20))
        st.plotly_chart(fig_g2, use_container_width=True)

    st.markdown("---")

    # Derajat keanggotaan per sensor
    st.subheader("📡 Derajat Keanggotaan Sensor (Fuzzifikasi)")
    sensor_labels = [SENSOR_META[k]["label"].split("(")[1].rstrip(")") for k in SENSOR_META]
    rendah_vals = [fuzz_out[k]["Rendah"] for k in SENSOR_META]
    normal_vals = [fuzz_out[k]["Normal"] for k in SENSOR_META]
    tinggi_vals = [fuzz_out[k]["Tinggi"] for k in SENSOR_META]

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(name="Rendah", x=sensor_labels, y=rendah_vals, marker_color="#3b82f6"))
    fig_bar.add_trace(go.Bar(name="Normal", x=sensor_labels, y=normal_vals, marker_color="#22c55e"))
    fig_bar.add_trace(go.Bar(name="Tinggi", x=sensor_labels, y=tinggi_vals, marker_color="#ef4444"))
    fig_bar.update_layout(
        barmode="group", paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font_color="#94a3b8", legend=dict(bgcolor="#1e293b"),
        margin=dict(t=10, b=20), height=320,
        yaxis=dict(range=[0, 1], gridcolor="#1e293b"),
        xaxis=dict(gridcolor="#1e293b")
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Radar chart keanggotaan
    st.subheader("🕸️ Radar Keanggotaan Tinggi (Indikator Risiko)")
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=tinggi_vals + [tinggi_vals[0]],
        theta=sensor_labels + [sensor_labels[0]],
        fill="toself", name="µ Tinggi",
        line_color="#ef4444", fillcolor="rgba(239,68,68,0.2)"
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=normal_vals + [normal_vals[0]],
        theta=sensor_labels + [sensor_labels[0]],
        fill="toself", name="µ Normal",
        line_color="#22c55e", fillcolor="rgba(34,197,94,0.15)"
    ))
    fig_radar.update_layout(
        polar=dict(bgcolor="#1e293b", radialaxis=dict(range=[0,1], gridcolor="#334155"),
                   angularaxis=dict(gridcolor="#334155")),
        paper_bgcolor="#0f172a", font_color="#94a3b8",
        legend=dict(bgcolor="#1e293b"), height=380, margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 2: ANALISIS DATASET
# ══════════════════════════════════════════════════
with tab2:
    if not data_loaded:
        st.warning("File Excel tidak tersedia.")
    else:
        st.subheader("📈 Tren Sensor dari Dataset")

        sensor_pilih = st.selectbox("Pilih sensor untuk ditampilkan",
                                    list(SENSOR_META.keys()),
                                    format_func=lambda k: SENSOR_META[k]["label"])

        df_plot = df.tail(500).reset_index(drop=True)
        color_map = {"NORMAL": "#22c55e", "RECOVERING": "#f97316", "BROKEN": "#ef4444"}
        fig_ts = px.scatter(df_plot, x="timestamp", y=sensor_pilih,
                            color="machine_status", color_discrete_map=color_map,
                            title=f"Tren {SENSOR_META[sensor_pilih]['label']} (500 data terakhir)",
                            labels={"machine_status": "Status"})
        fig_ts.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
                             font_color="#94a3b8", height=350,
                             xaxis=dict(gridcolor="#1e293b"),
                             yaxis=dict(gridcolor="#1e293b"))
        st.plotly_chart(fig_ts, use_container_width=True)

        # Distribusi status
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("📊 Distribusi Status Mesin")
            status_count = df["machine_status"].value_counts().reset_index()
            status_count.columns = ["Status", "Jumlah"]
            fig_pie = px.pie(status_count, names="Status", values="Jumlah",
                             color="Status", color_discrete_map=color_map,
                             hole=0.4)
            fig_pie.update_layout(paper_bgcolor="#0f172a", font_color="#94a3b8", height=300)
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_b:
            st.subheader("📐 Statistik Deskriptif")
            sensors_cols = list(SENSOR_META.keys())
            stats = df[sensors_cols].describe().loc[["mean","std","min","max"]]
            stats.columns = [SENSOR_META[c]["label"].split("(")[0].strip() for c in sensors_cols]
            st.dataframe(stats.T.style.format("{:.2f}"), use_container_width=True)

        # Evaluasi batch
        st.markdown("---")
        st.subheader("⚖️ Evaluasi Performa Sistem pada Dataset")
        st.caption("Evaluasi dilakukan pada 10% sampel data (sampling setiap 10 baris) untuk efisiensi.")

        if st.button("🚀 Jalankan Evaluasi Batch"):
            with st.spinner("Menghitung inferensi untuk seluruh sampel dataset..."):
                df_mam = hitung_batch(df, "mamdani")
                df_sug = hitung_batch(df, "sugeno")
                m_mam = hitung_akurasi(df_mam)
                m_sug = hitung_akurasi(df_sug)

            col_m, col_s = st.columns(2)
            with col_m:
                st.markdown("**Mamdani**")
                st.metric("Akurasi Klasifikasi", f"{m_mam['Akurasi']:.1f}%")
                st.metric("MAE", f"{m_mam['MAE']:.2f}")
                st.metric("RMSE", f"{m_mam['RMSE']:.2f}")
            with col_s:
                st.markdown("**Sugeno**")
                st.metric("Akurasi Klasifikasi", f"{m_sug['Akurasi']:.1f}%")
                st.metric("MAE", f"{m_sug['MAE']:.2f}")
                st.metric("RMSE", f"{m_sug['RMSE']:.2f}")

            st.markdown("**Tren Prediksi vs Aktual (Mamdani)**")
            fig_eval = go.Figure()
            fig_eval.add_trace(go.Scatter(x=df_mam["timestamp"], y=df_mam["score"],
                                          mode="lines", name="Skor Mamdani", line_color="#38bdf8"))
            # Garis referensi
            fig_eval.add_hline(y=35,  line_dash="dot", line_color="#22c55e",  annotation_text="Normal/Recovering")
            fig_eval.add_hline(y=70,  line_dash="dot", line_color="#ef4444",  annotation_text="Recovering/Broken")
            fig_eval.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
                                   font_color="#94a3b8", height=320,
                                   xaxis=dict(gridcolor="#1e293b"),
                                   yaxis=dict(gridcolor="#1e293b", range=[0,100]))
            st.plotly_chart(fig_eval, use_container_width=True)

        # Korelasi antar sensor
        st.subheader("🔗 Matriks Korelasi Sensor")
        corr = df[list(SENSOR_META.keys())].corr()
        corr.columns = [SENSOR_META[c]["label"].split("(")[0].strip() for c in corr.columns]
        corr.index   = corr.columns
        fig_corr = px.imshow(corr, color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, text_auto=".2f",
                             aspect="auto")
        fig_corr.update_layout(paper_bgcolor="#0f172a", font_color="#94a3b8", height=400)
        st.plotly_chart(fig_corr, use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 3: BASIS ATURAN
# ══════════════════════════════════════════════════
with tab3:
    st.subheader("📋 Aktivasi 20 Aturan Fuzzy")
    st.caption("Warna baris menunjukkan tingkat aktivasi: hijau = aktif kuat, abu = tidak aktif")

    cols_rule = st.columns([3, 1, 1])
    cols_rule[0].markdown("**Aturan**")
    cols_rule[1].markdown("**Output**")
    cols_rule[2].markdown("**Aktivasi (µ)**")

    label_colors = {"Normal": "#22c55e", "Recovering": "#f97316", "Broken": "#ef4444"}
    for lbl, w, desc in rules_out:
        bg = f"rgba({','.join(str(int(c,16)) for c in [label_colors[lbl][1:3], label_colors[lbl][3:5], label_colors[lbl][5:7]])},{min(w*0.5,0.25):.2f})"
        c1, c2, c3 = st.columns([3, 1, 1])
        c1.markdown(f'<div class="rule-card" style="background:{bg}">{desc}</div>', unsafe_allow_html=True)
        c2.markdown(f"<span style='color:{label_colors[lbl]};font-weight:600'>{lbl}</span>", unsafe_allow_html=True)
        c3.markdown(f"`{w:.4f}`")

    st.markdown("---")
    st.subheader("🔷 Agregasi Output")
    mu_n = max((w for lbl, w, _ in rules_out if lbl == "Normal"),     default=0.0)
    mu_r = max((w for lbl, w, _ in rules_out if lbl == "Recovering"), default=0.0)
    mu_b = max((w for lbl, w, _ in rules_out if lbl == "Broken"),     default=0.0)

    fig_agg = go.Figure()
    cats = ["Normal", "Recovering", "Broken"]
    vals_agg = [mu_n, mu_r, mu_b]
    clrs_agg = ["#22c55e", "#f97316", "#ef4444"]
    fig_agg.add_trace(go.Bar(x=cats, y=vals_agg, marker_color=clrs_agg,
                              text=[f"{v:.4f}" for v in vals_agg], textposition="outside"))
    fig_agg.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
                          font_color="#94a3b8", height=280,
                          yaxis=dict(range=[0, 1.1], gridcolor="#1e293b"),
                          xaxis=dict(gridcolor="#1e293b"), showlegend=False)
    st.plotly_chart(fig_agg, use_container_width=True)

    st.markdown("---")
    # Perbandingan metode
    st.subheader("⚖️ Perbandingan Mamdani vs Sugeno")
    compare_data = {
        "Aspek": ["Pendekatan Defuzzifikasi", "Bentuk Konsekuen", "Kompleksitas Komputasi",
                  "Akurasi Transisi Halus", "Cocok Untuk", "Output"],
        "Mamdani": ["Centroid (Pusat Massa)", "Himpunan fuzzy (kurva)",
                    "Lebih tinggi (integrasi)", "Sangat baik",
                    "Sistem kontrol linguistik", f"{val_mam:.2f}"],
        "Sugeno":  ["Weighted Average (Rata-rata Terbobot)", "Singleton crisp (konstanta)",
                    "Rendah (cocok real-time)", "Baik untuk sistem linear",
                    "Embedded & real-time system", f"{val_sug:.2f}"],
    }
    st.dataframe(pd.DataFrame(compare_data).set_index("Aspek"), use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 4: FUNGSI KEANGGOTAAN
# ══════════════════════════════════════════════════
with tab4:
    st.subheader("📐 Visualisasi Fungsi Keanggotaan per Sensor")
    sensor_mf = st.selectbox("Pilih sensor", list(SENSOR_META.keys()),
                              format_func=lambda k: SENSOR_META[k]["label"], key="mf_sel")

    meta = SENSOR_META[sensor_mf]
    xs_raw = np.linspace(meta["min"], meta["max"], 300)
    xs_norm = [(v - meta["min"]) / (meta["max"] - meta["min"]) * 100 for v in xs_raw]

    mu_rend = [mf_trapezoid(n,  0,  0, 25, 45) for n in xs_norm]
    mu_norm = [mf_triangle(n, 30, 50, 70)       for n in xs_norm]
    mu_ting = [mf_trapezoid(n, 55, 75, 100, 100) for n in xs_norm]

    fig_mf = go.Figure()
    fig_mf.add_trace(go.Scatter(x=xs_raw, y=mu_rend, mode="lines", name="Rendah",
                                 line=dict(color="#3b82f6", width=2.5)))
    fig_mf.add_trace(go.Scatter(x=xs_raw, y=mu_norm, mode="lines", name="Normal",
                                 line=dict(color="#22c55e", width=2.5)))
    fig_mf.add_trace(go.Scatter(x=xs_raw, y=mu_ting, mode="lines", name="Tinggi",
                                 line=dict(color="#ef4444", width=2.5)))

    # Garis nilai saat ini
    current_val = sensor_vals[sensor_mf]
    fig_mf.add_vline(x=current_val, line_dash="dash", line_color="white",
                      annotation_text=f"Input = {current_val:.1f} {meta['unit']}")

    fig_mf.update_layout(
        title=f"MF – {meta['label']}",
        xaxis_title=f"Nilai ({meta['unit']})",
        yaxis_title="Derajat Keanggotaan µ(x)",
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font_color="#94a3b8", height=380,
        legend=dict(bgcolor="#1e293b"),
        yaxis=dict(range=[0, 1.05], gridcolor="#1e293b"),
        xaxis=dict(gridcolor="#1e293b")
    )
    st.plotly_chart(fig_mf, use_container_width=True)

    # Nilai keanggotaan saat ini
    st.subheader(f"Derajat Keanggotaan Saat Ini – {meta['label']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("µ Rendah", f"{fuzz_out[sensor_mf]['Rendah']:.4f}", delta=None)
    c2.metric("µ Normal", f"{fuzz_out[sensor_mf]['Normal']:.4f}", delta=None)
    c3.metric("µ Tinggi", f"{fuzz_out[sensor_mf]['Tinggi']:.4f}", delta=None)

    st.markdown("---")
    st.subheader("📊 Semua Fungsi Keanggotaan Output (Mamdani)")
    z_range = np.linspace(0, 100, 300)
    fig_out = go.Figure()
    fig_out.add_trace(go.Scatter(x=z_range,
                                  y=[mf_trapezoid(z, 0, 0, 25, 45) for z in z_range],
                                  mode="lines", name="Normal (output)",
                                  fill="tozeroy", line_color="#22c55e",
                                  fillcolor="rgba(34,197,94,0.1)"))
    fig_out.add_trace(go.Scatter(x=z_range,
                                  y=[mf_triangle(z, 30, 52, 75) for z in z_range],
                                  mode="lines", name="Recovering (output)",
                                  fill="tozeroy", line_color="#f97316",
                                  fillcolor="rgba(249,115,22,0.1)"))
    fig_out.add_trace(go.Scatter(x=z_range,
                                  y=[mf_trapezoid(z, 60, 80, 100, 100) for z in z_range],
                                  mode="lines", name="Broken (output)",
                                  fill="tozeroy", line_color="#ef4444",
                                  fillcolor="rgba(239,68,68,0.1)"))
    fig_out.add_vline(x=val_mam, line_dash="dash", line_color="#38bdf8",
                       annotation_text=f"Mamdani={val_mam:.1f}")
    fig_out.add_vline(x=val_sug, line_dash="dash", line_color="#818cf8",
                       annotation_text=f"Sugeno={val_sug:.1f}")
    fig_out.update_layout(
        title="Domain Output Fuzzy [0–100]",
        xaxis_title="Indeks Degradasi",
        yaxis_title="µ(z)",
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font_color="#94a3b8", height=350,
        legend=dict(bgcolor="#1e293b"),
        yaxis=dict(range=[0, 1.1], gridcolor="#1e293b"),
        xaxis=dict(gridcolor="#1e293b")
    )
    st.plotly_chart(fig_out, use_container_width=True)

# ─────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────
st.markdown("---")
st.caption("🔬 Implementasi Fuzzy Logic Mamdani & Sugeno From Scratch · Dataset: Data_Pompa_Air_8_Sensor.xlsx · 5000 records · 8 sensors")