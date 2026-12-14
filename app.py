# -*- coding: utf-8 -*-
"""
==============================================================================
 FatigueSense — Aplikasi Web (Streamlit)
==============================================================================
Antarmuka untuk pipeline di fatiguesense.py. Navigasi di sidebar kiri; setiap bagian
digambar sendiri supaya muat satu layar (detail dibuka lewat popover / dialog):
  Persiapan : Data, Pemetaan kolom, Pengaturan model, Training
  Hasil     : Stamina board, Lapangan, Analisis sesi, Pertandingan berikutnya
  Lainnya   : Model tersimpan, Panduan

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py

Catatan: semua logika ML ada di fatiguesense.py. File ini hanya UI.
Konfigurasi (bobot label, pemetaan kolom, dst.) diteruskan ke modul tersebut
lewat apply_config(). Cocok untuk prototipe 1 pengguna; untuk banyak pengguna
sekaligus, ubah fatiguesense.py agar konfigurasi dikirim sebagai parameter.
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import inspect
import io
import json
import math
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import fatiguesense as fs
import formations as FM

st.set_page_config(page_title="FatigueSense", page_icon=":material/monitor_heart:", layout="wide")

# =============================================================================
# Pengaturan yang bertahan antar-bagian
# =============================================================================
# Streamlit menghapus nilai widget yang tidak digambar pada satu run. Karena setiap
# bagian (Data, Pemetaan kolom, Pengaturan, …) hanya digambar saat dibuka, nilai
# widget-nya disimpan ulang di awal setiap run supaya tidak hilang saat pindah bagian.
_PERSIST: set = st.session_state.setdefault("_persist_keys", set())
for _key in list(_PERSIST):
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]


def keep(key: str, default):
    """Daftarkan key widget agar nilainya bertahan; isi nilai awal jika belum ada.
    Widget yang memakai key ini TIDAK boleh diberi value/index sendiri."""
    _PERSIST.add(key)
    if key not in st.session_state:
        st.session_state[key] = default
    return key


def setting(key: str, default):
    """Nilai pengaturan saat ini (dipakai walaupun widget-nya tidak sedang digambar)."""
    return st.session_state[keep(key, default)]

# =============================================================================
# Tema tampilan (gelap / terang)
# =============================================================================
# Palet netral ala dashboard wallet: grafit + satu aksen periwinkle.
# Hijau/kuning/merah HANYA dipakai untuk status, supaya warna selalu berarti sesuatu.
PALETTES = {
    "light": {
        "bg": "#EEF0F3", "surface": "#FFFFFF", "raised": "#F3F4F6",
        "line": "#DDE0E6", "ink": "#16191F", "ink2": "#3A404A",
        "muted": "#6A717D", "primary": "#4B5BD1", "secondary": "#16191F", "accent": "#4B5BD1",
        "accent_soft": "#E4E7FA", "pill_mix": "78%",
        "grass1": "#3E8A55", "grass2": "#39804F", "grass_out": "#336F46",
        "gline": "rgba(255,255,255,0.9)",
        "status": {"SIAP": "#14A366", "PANTAU": "#D98A0B", "EVALUASI": "#D93A40"},
    },
    "dark": {
        "bg": "#16181D", "surface": "#1E2128", "raised": "#272B33",
        "line": "#2F343D", "ink": "#ECEEF2", "ink2": "#B9BEC8",
        "muted": "#8A909C", "primary": "#8EA2FF", "secondary": "#ECEEF2", "accent": "#8EA2FF",
        "accent_soft": "#262C45", "pill_mix": "100%",
        "grass1": "#2F6A46", "grass2": "#2B623F", "grass_out": "#25553A",
        "gline": "rgba(255,255,255,0.82)",
        "status": {"SIAP": "#3DD68C", "PANTAU": "#F2B33D", "EVALUASI": "#F2555A"},
    },
}

try:  # modul konfigurasi internal Streamlit, dipakai untuk ganti tema saat aplikasi berjalan
    from streamlit import config as _st_config
except Exception:  # noqa: BLE001
    _st_config = None


def _streamlit_theme(mode: str) -> dict:
    p = PALETTES[mode]
    return {"base": mode, "primaryColor": p["primary"], "backgroundColor": p["bg"],
            "secondaryBackgroundColor": p["raised"], "textColor": p["ink"],
            "borderColor": p["line"]}


def _active_base() -> str:
    try:
        return _st_config.get_option("theme.base") or "dark"
    except Exception:  # noqa: BLE001
        return "dark"


def _sync_streamlit_theme(mode: str) -> bool:
    """Samakan tema bawaan Streamlit (widget, tabel, grafik) dengan mode pilihan.
    Mengembalikan True jika tema baru saja diganti (perlu rerun sekali)."""
    if _st_config is None:
        return False
    changed = False
    for k, v in _streamlit_theme(mode).items():
        try:   # opsi yang tidak dikenal versi Streamlit lama dilewati saja
            if _st_config.get_option(f"theme.{k}") != v:
                _st_config.set_option(f"theme.{k}", v)
                changed = True
        except Exception:  # noqa: BLE001
            continue
    return changed


if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True   # default gelap, seperti referensi dashboard
MODE = "dark" if st.session_state["dark_mode"] else "light"
PAL = PALETTES[MODE]
if _sync_streamlit_theme(MODE) and not st.session_state.get("_theme_rerun"):
    st.session_state["_theme_rerun"] = True
    st.rerun()  # tema baru dikirim ke browser di awal run berikutnya
st.session_state["_theme_rerun"] = False

STATUS_COLOR = PAL["status"]
STATUS_ORDER = ["EVALUASI", "PANTAU", "SIAP"]
NONE_OPT = "— tidak ada —"

# =============================================================================
# Konstanta tampilan
# =============================================================================
FEATURE_GROUPS = {
    "1 · Beban Volume": ["total_distance", "total_duration", "player_load"],
    "2 · Kecepatan Tinggi & Sprint": ["hir_distance", "sprint_distance", "total_18_plus",
                                      "max_velocity", "highest_all_session"],
    "3 · Stres Mekanis": ["accels", "decels"],
    "4 · Beban Kardiovaskular": ["hr4_distance", "hr4_duration", "hr5_distance", "hr5_duration"],
    "5 · Kepadatan & Rasio": ["dist_per_min", "dist_per_min_of_md", "pct_distance_of_md",
                              "pct_load_of_md"],
}
ID_LABELS = {"player": "ID / nama pemain", "date": "Tanggal sesi",
             "session_type": "Jenis sesi (MD, MD-1, …)", "age": "Usia (opsional)",
             "position": "Posisi (opsional)"}

# Nama ramah untuk ditampilkan (fitur turunan dijelaskan singkat)
FEATURE_LABELS = {**fs._DEFAULT_COLUMN_MAP, **{
    "load_per_min": "Player Load / menit",
    "hsr_per_min": "Jarak >18 km/j / menit",
    "sprint_per_min": "Jarak sprint / menit",
    "hsr_ratio": "Rasio jarak >18 km/j",
    "pct_max_velocity": "% kecepatan maks pribadi",
    "acc_dec_total": "Total accel + decel",
    "acc_dec_per_min": "Accel + decel / menit",
    "hr_high_duration": "Menit di HR band 4+5",
    "hr_high_pct": "% waktu di HR band 4+5",
    "hr5_share": "Porsi HR band 5",
    "acute_load_7d": "Beban akut 7 hari",
    "chronic_load_28d": "Beban kronis 28 hari",
    "acwr": "ACWR (akut : kronis)",
    # fitur mode pertandingan berikutnya
    "baseline": "Rata-rata pribadi (pertandingan lalu)",
    "prev_target_pct": "Performa relatif pertandingan lalu",
    "rest_days": "Jeda hari sejak pertandingan lalu",
    "matches_7d": "Jumlah pertandingan 7 hari terakhir",
    "matches_14d": "Jumlah pertandingan 14 hari terakhir",
    "matches_28d": "Jumlah pertandingan 28 hari terakhir",
    "minutes_14d": "Menit main 14 hari terakhir",
    "minutes_28d": "Menit main 28 hari terakhir",
    "load_14d": "Player Load 14 hari terakhir",
    "age": "Usia",
}}
for _c in fs._PREV_FEATS:
    FEATURE_LABELS[f"prev_{_c}"] = f"Pertandingan lalu: {FEATURE_LABELS.get(_c, _c)}"
FEATURE_LABELS["prev_total_duration"] = "Pertandingan lalu: menit main"
FEATURE_LABELS["prev_dist_per_min"] = "Pertandingan lalu: jarak / menit"

STATUS_TEXT = {"SIAP": "Siap", "PANTAU": "Pantau", "EVALUASI": "Evaluasi"}
# Simbol status (bukan emoji) supaya status tidak hanya dibaca dari warna
STATUS_ICON = {"SIAP": "✓", "PANTAU": "!", "EVALUASI": "▼"}

# Metrik beban sesi yang ditampilkan di detail pemain & grafik (jika kolomnya ada)
LOAD_LABELS = {
    "total_duration": "Durasi (menit)",
    "total_distance": "Jarak total (m)",
    "player_load": "Player Load",
    "total_18_plus": "Jarak kecepatan tinggi (m)",
    "hir_distance": "Jarak HIR (m)",
    "sprint_distance": "Jarak sprint (m)",
    "accels": "Akselerasi",
    "decels": "Deselerasi",
    "acc_dec_total": "Total accel + decel",
    "max_velocity": "Kecepatan maks (km/j)",
    "dist_per_min": "Jarak per menit (m)",
    "hr_high_duration": "Menit di HR band 4+5",
}
LOAD_HELP = {
    "player_load": "Akumulasi beban mekanis dari akselerometer (satuan Catapult).",
    "total_18_plus": "Jarak yang ditempuh di atas ambang kecepatan tinggi preset "
                     "(Catapult: >18 km/j; UNIFESP: >20 km/j).",
    "hir_distance": "High-intensity running: jarak di zona kecepatan tinggi sebelum sprint.",
    "sprint_distance": "Jarak di zona sprint (Catapult: >24,5 km/j; UNIFESP: >25 km/j).",
    "acc_dec_total": "Jumlah akselerasi + deselerasi tajam, penanda beban mekanis.",
    "dist_per_min": "Jarak total dibagi durasi: ukuran intensitas sesi.",
    "hr_high_duration": "Menit di zona detak jantung 4 dan 5 (intensitas kardiovaskular tinggi).",
}
CHART_LOAD_METRICS = ["player_load", "total_distance", "total_18_plus", "sprint_distance",
                      "acc_dec_total", "hr_high_duration", "total_duration"]


_BULAN_VL = "['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des']"


# =============================================================================
# CSS
# =============================================================================
def build_css(p: dict) -> str:
    s = p["status"]
    return f"""<style>
@font-face{{font-family:'Onest';font-style:normal;font-weight:100 900;font-display:swap;
src:url('app/static/fonts/onest-latin-wght-normal.woff2') format('woff2');
unicode-range:U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD}}
@font-face{{font-family:'Onest';font-style:normal;font-weight:100 900;font-display:swap;
src:url('app/static/fonts/onest-latin-ext-wght-normal.woff2') format('woff2');
unicode-range:U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF}}
:root{{--fs-bg:{p['bg']};--fs-surface:{p['surface']};--fs-raised:{p['raised']};--fs-line:{p['line']};
--fs-ink:{p['ink']};--fs-ink2:{p['ink2']};--fs-muted:{p['muted']};--fs-primary:{p['primary']};
--fs-accent:{p['accent']};--fs-accent-soft:{p['accent_soft']};--fs-pill-mix:{p['pill_mix']};
--fs-siap:{s['SIAP']};--fs-pantau:{s['PANTAU']};--fs-eval:{s['EVALUASI']};
--fs-font:'Onest',system-ui,-apple-system,'Segoe UI',sans-serif;--fs-r:16px;--fs-r-sm:10px}}

/* ---------- kerangka ---------- */
.stApp,.stApp button,.stApp input,.stApp textarea,.stApp [data-baseweb]{{font-family:var(--fs-font)}}
.stApp{{background:var(--fs-bg);color:var(--fs-ink)}}
[data-testid="stHeader"]{{background:transparent;height:2.2rem}}
[data-testid="stAppDeployButton"]{{display:none}}
[data-testid="stSidebar"]{{background:var(--fs-surface);border-right:1px solid var(--fs-line)}}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{{padding-top:.4rem}}
[data-testid="stSidebarHeader"]{{height:2.4rem;padding-top:.6rem}}
.block-container{{padding-top:1.4rem;padding-bottom:2rem;max-width:1360px}}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5{{font-family:var(--fs-font)!important;color:var(--fs-ink);letter-spacing:-.012em}}
.stApp h3{{font-weight:650!important;font-size:1.25rem!important}}
.stApp h4{{font-weight:600!important;font-size:1.05rem!important}}
.stApp h5{{font-weight:600!important;font-size:.95rem!important}}
.stApp [data-testid="stCaptionContainer"]{{color:var(--fs-muted)}}
.stApp hr{{border-color:var(--fs-line)}}
[data-testid="stMain"] [data-testid="stVerticalBlock"]{{gap:.85rem}}

/* ---------- kepala halaman ---------- */
.fs-head{{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;padding:2px 0 4px}}
.fs-head .fs-title{{margin:0;padding:0;font-size:1.7rem;font-weight:650;line-height:1.15;letter-spacing:-.02em;color:var(--fs-ink)}}
.fs-head p{{margin:4px 0 0;color:var(--fs-muted);font-size:14px;max-width:72ch}}
.fs-chip{{display:inline-flex;align-items:center;gap:7px;white-space:nowrap;padding:6px 12px;border-radius:999px;
background:var(--fs-surface);border:1px solid var(--fs-line);color:var(--fs-ink2);font-size:13px;font-weight:500}}
.fs-chip i{{width:7px;height:7px;border-radius:50%;background:var(--fs-primary);display:inline-block}}
.fs-chip.is-off i{{background:var(--fs-muted)}}

/* ---------- sidebar: merek + navigasi ---------- */
.fs-brand{{display:flex;align-items:center;gap:10px;margin:0 0 14px 4px}}
.fs-brand-mark{{width:30px;height:30px;border-radius:9px;display:grid;place-items:center;
background:var(--fs-primary);color:var(--fs-bg)}}
.fs-brand span{{font-weight:700;font-size:1.15rem;letter-spacing:-.02em;color:var(--fs-ink)}}
.fs-navgroup{{color:var(--fs-muted);font-size:12px;font-weight:500;padding:14px 0 18px 10px;margin:0}}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.fs-navgroup){{margin-bottom:-6px}}
[class*="st-key-nav_"]{{margin:0}}
[class*="st-key-nav_"] button{{width:100%;justify-content:flex-start;padding:7px 10px;min-height:36px;border-radius:var(--fs-r-sm);
border:0;font-weight:500;color:var(--fs-ink2);background:transparent}}
[class*="st-key-nav_"] button > div{{justify-content:flex-start;gap:10px}}
[class*="st-key-nav_"] button p{{font-size:14px}}
[class*="st-key-nav_"] button:hover{{background:var(--fs-raised);color:var(--fs-ink)}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"]{{background:var(--fs-accent-soft);color:var(--fs-ink);font-weight:600}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] p{{color:var(--fs-ink);font-weight:600}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="tertiary"] p{{color:var(--fs-ink2)}}
[class*="st-key-nav_"] button[kind="primary"] [data-testid="stIconMaterial"]{{color:var(--fs-primary)}}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{{gap:2px}}
.fs-side-foot{{color:var(--fs-muted);font-size:12px;line-height:1.45;margin-top:10px}}

/* ---------- panel, metrik, tombol, input ---------- */
[data-testid="stMetric"]{{background:var(--fs-surface);border-radius:var(--fs-r);border-color:var(--fs-line)!important;padding:12px 16px}}
[data-testid="stMetricValue"]{{font-weight:650;color:var(--fs-ink);font-size:1.75rem;letter-spacing:-.02em}}
[data-testid="stMetricLabel"]{{color:var(--fs-muted)}}
[data-testid="stExpander"] details{{border-radius:var(--fs-r-sm);border-color:var(--fs-line);background:var(--fs-surface)}}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][class*="border"]{{border-radius:var(--fs-r);border-color:var(--fs-line)!important;background:var(--fs-surface)}}
.stButton button,.stDownloadButton button,[data-testid="stPopover"] button{{border-radius:var(--fs-r-sm);font-weight:600;border-color:var(--fs-line)}}
.stButton button:hover,.stDownloadButton button:hover,[data-testid="stPopover"] button:hover{{border-color:var(--fs-primary);color:var(--fs-ink)}}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"]{{color:var(--fs-bg);border-color:var(--fs-primary)}}
.stButton button[kind="primary"]:hover{{color:var(--fs-bg);filter:brightness(1.07)}}
[data-baseweb="select"] > div,[data-baseweb="input"] > div{{border-radius:var(--fs-r-sm)!important}}
[data-baseweb="select"] > div:hover,[data-baseweb="input"] > div:hover{{border-color:var(--fs-primary)!important}}
[data-testid="stToast"]{{border-left:3px solid var(--fs-primary)}}
[data-testid="stAlert"]{{border-radius:var(--fs-r-sm)}}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p{{font-size:14px}}
[data-testid="stWidgetLabel"] p{{color:var(--fs-ink2)}}
/* sub-navigasi (segmented control) dibuat seperti tab ramping */
[class*="st-key-sub_"] [data-testid="stButtonGroup"]{{background:var(--fs-surface);border:1px solid var(--fs-line);
border-radius:12px;padding:3px;display:inline-flex;width:auto}}
[class*="st-key-sub_"] [data-testid="stButtonGroup"] button{{border:0!important;border-radius:9px!important;
font-weight:500;padding:4px 14px;min-height:32px;background:transparent}}
[class*="st-key-sub_"] [data-testid="stButtonGroup"] button[kind*="Active"]{{background:var(--fs-raised);color:var(--fs-ink);font-weight:600}}

/* ---------- elemen yang bisa diklik (kartu + tombol transparan di atasnya) ---------- */
[class*="st-key-fsclick_"]{{position:relative;gap:0}}
[class*="st-key-fsgrid_"]{{gap:12px!important}}
/* Streamlit memberi margin-bawah negatif pada markdown; blok HTML kustom tidak butuh itu */
[data-testid="stMarkdownContainer"]:has(> .fs-card,> .fs-stat,> .fs-fcard,> .fs-panel,> .fs-kv,> .fs-empty,> .fs-head){{margin-bottom:0}}
[class*="st-key-fsclick_"] [data-testid="stElementContainer"]:has([data-testid="stButton"]){{position:absolute;inset:0;z-index:4;margin:0}}
[class*="st-key-fsclick_"] [data-testid="stButton"],[class*="st-key-fsclick_"] [data-testid="stButton"] > div,
[class*="st-key-fsclick_"] [data-testid="stButton"] button{{width:100%;height:100%}}
[class*="st-key-fsclick_"] [data-testid="stButton"] button{{opacity:0;cursor:pointer;min-height:0;padding:0;border:0}}
[class*="st-key-fsclick_"]:hover .fs-card,[class*="st-key-fsclick_"]:hover .fs-fcard{{border-color:var(--fs-ink2)}}
[class*="st-key-fsclick_"]:hover .fs-stat{{background:var(--fs-raised)}}
[class*="st-key-fsclick_"]:has(button:focus-visible) .fs-card,
[class*="st-key-fsclick_"]:has(button:focus-visible) .fs-stat,
[class*="st-key-fsclick_"]:has(button:focus-visible) .fs-fcard{{outline:2px solid var(--fs-primary);outline-offset:2px}}

/* ---------- strip statistik: satu panel, empat sel ---------- */
[class*="st-key-fsstrip_"]{{background:var(--fs-surface);border:1px solid var(--fs-line);border-radius:var(--fs-r);overflow:hidden}}
[class*="st-key-fsstrip_"] [data-testid="stHorizontalBlock"]{{gap:0}}
[class*="st-key-fsstrip_"] [data-testid="stColumn"] + [data-testid="stColumn"] .fs-stat{{border-left:1px solid var(--fs-line)}}
.fs-stat{{padding:14px 18px 14px;height:100%;transition:background-color .15s ease}}
.fs-stat.is-active{{background:var(--fs-raised)}}
.fs-stat-top{{display:flex;align-items:center;gap:8px;color:var(--fs-ink2);font-size:13.5px;font-weight:500}}
.fs-dot{{width:8px;height:8px;border-radius:50%;background:var(--c);flex:none}}
.fs-stat-go{{margin-left:auto;color:var(--fs-muted);display:flex;font-size:12px;gap:2px;align-items:center}}
.fs-stat-num{{font-weight:650;font-size:38px;line-height:1;margin:10px 0 10px;letter-spacing:-.03em;
color:var(--fs-ink)}}
.fs-stat-num small{{font-size:.45em;font-weight:500;color:var(--fs-muted);margin-left:3px;letter-spacing:0}}
.fs-stat-share{{height:4px;border-radius:2px;background:var(--fs-raised);overflow:hidden}}
.fs-stat-share span{{display:block;height:100%;background:var(--c);border-radius:2px}}
.fs-stat-sub{{color:var(--fs-muted);font-size:12.5px;margin-top:8px}}

/* ---------- kartu pemain (bar baterai) ---------- */
.fs-card{{position:relative;background:var(--fs-surface);border:1px solid var(--fs-line);
border-radius:14px;padding:11px 13px 12px;transition:border-color .15s ease}}
.fs-top{{display:flex;justify-content:space-between;align-items:center;gap:8px}}
.fs-name{{color:var(--fs-ink);font-weight:600;font-size:14px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.fs-min{{color:var(--fs-muted);font-size:12px;white-space:nowrap;font-variant-numeric:tabular-nums}}
.fs-row{{display:flex;justify-content:space-between;align-items:flex-end;margin:5px 0 9px}}
.fs-pct{{color:var(--fs-ink);font-size:28px;font-weight:650;line-height:1;letter-spacing:-.03em}}
.fs-pct small{{font-size:.5em;font-weight:500;color:var(--fs-muted);margin-left:2px;letter-spacing:0}}
.fs-pill{{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:600;white-space:nowrap;
color:color-mix(in srgb,var(--c) var(--fs-pill-mix),var(--fs-ink))}}
.fs-pill::before{{content:"";width:7px;height:7px;border-radius:50%;background:var(--c)}}
.fs-pill b{{display:none}}
.fs-bar{{position:relative;height:6px;background:var(--fs-raised);border-radius:3px}}
.fs-fill{{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:var(--c);transform-origin:left center;
animation:fs-grow .6s cubic-bezier(.2,.8,.2,1) both;animation-delay:calc(var(--i,0) * 18ms)}}
.fs-notch{{position:absolute;top:-3px;bottom:-3px;width:2px;border-radius:1px;background:var(--fs-surface);z-index:2}}
.fs-sub{{color:var(--fs-muted);font-size:12px;margin-top:8px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
@keyframes fs-grow{{from{{transform:scaleX(0)}}}}

/* ---------- detail pemain (dialog) ---------- */
.fs-detail{{display:flex;align-items:center;gap:18px;padding:2px 0 8px}}
.fs-detail .fs-pct{{font-size:52px;color:var(--fs-ink)}}
.fs-detail-body{{flex:1;min-width:0}}
.fs-detail-name{{font-weight:650;font-size:24px;line-height:1.1;color:var(--fs-ink);letter-spacing:-.02em}}
.fs-detail-meta{{color:var(--fs-muted);font-size:13px;margin:5px 0 10px}}

.fs-kv{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--fs-line);
border-radius:var(--fs-r);overflow:hidden;background:var(--fs-surface)}}
.fs-kv > div{{padding:11px 14px;border-right:1px solid var(--fs-line);border-bottom:1px solid var(--fs-line);margin:0 -1px -1px 0}}
.fs-kv span{{display:block;color:var(--fs-muted);font-size:12.5px;margin-bottom:4px}}
.fs-kv b{{display:block;color:var(--fs-ink);font-size:18px;font-weight:650;letter-spacing:-.01em}}
.fs-kv em{{display:block;font-style:normal;font-size:12px;margin-top:2px;color:var(--fs-muted)}}
@media (max-width:700px){{.fs-kv{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}

/* ---------- lapangan stamina ---------- */
.fs-legend{{display:flex;flex-wrap:wrap;gap:4px 16px;color:var(--fs-ink2);font-size:12.5px;font-weight:500;margin:0}}
.fs-legend span{{display:inline-flex;align-items:center}}
.fs-legend i{{display:inline-grid;place-items:center;width:16px;height:16px;border-radius:50%;margin-right:6px;
background:var(--c);color:#FFFFFF;font-style:normal;font-size:9px;font-weight:800}}
.fs-legend i.o{{background:transparent;border:1.5px dashed var(--fs-muted)}}
.fs-legend i.g{{background:var(--fs-raised);color:var(--fs-ink2);font-size:7px}}
[class*="st-key-fspitch_"]{{align-items:center}}
@media (max-width:1100px){{[class*="st-key-fspitch_"] canvas,[class*="st-key-fspitch_"] svg{{max-width:100%!important;height:auto!important}}}}
.fs-phead{{font-weight:600;color:var(--fs-ink);font-size:15px;line-height:1.3;margin:2px 0 2px}}
.fs-psub{{color:var(--fs-muted);font-size:12.5px;margin-bottom:8px}}
.fs-panel{{background:var(--fs-surface);border:1px solid var(--fs-line);border-radius:var(--fs-r);padding:12px 14px 6px}}
.fs-pstatus{{display:inline-flex;align-items:center;gap:7px;margin:0 0 6px;font-size:13px;font-weight:600;color:var(--fs-ink)}}
.fs-pstatus::before{{content:"";width:8px;height:8px;border-radius:50%;background:var(--c)}}
.fs-pstatus.is-ok{{--c:var(--fs-siap)}}.fs-pstatus.is-short{{--c:var(--fs-eval)}}.fs-pstatus.is-over{{--c:var(--fs-pantau)}}
.fs-prow{{display:flex;justify-content:space-between;gap:10px;padding:7px 0;border-top:1px solid var(--fs-line);font-size:13px}}
.fs-prow span{{color:var(--fs-muted)}}.fs-prow b{{color:var(--fs-ink);text-align:right;font-weight:600}}
.fs-badge{{display:inline-block;padding:1px 8px;border-radius:6px;font-size:12px;font-weight:600}}
.fs-badge.is-ds{{background:var(--fs-accent-soft);color:var(--fs-ink)}}
.fs-badge.is-man{{background:var(--fs-raised);color:var(--fs-ink2)}}
.fs-comp-title{{font-size:12.5px;font-weight:500;color:var(--fs-muted);margin:10px 0 4px}}
.fs-comp{{display:flex;justify-content:space-between;font-size:13px;padding:3px 0;color:var(--fs-ink2)}}
.fs-comp b{{font-variant-numeric:tabular-nums;font-weight:600}}
.fs-comp.ok b{{color:var(--fs-siap)}}.fs-comp.short b{{color:var(--fs-eval)}}.fs-comp.over b{{color:var(--fs-pantau)}}
.fs-fcard{{background:var(--fs-surface);border:1px solid var(--fs-line);border-radius:12px;padding:6px 6px 8px;text-align:center;
transition:border-color .15s ease}}
.fs-fcard svg{{display:block;width:100%;height:auto;border-radius:6px}}
.fs-fcard b{{display:block;font-size:12px;margin-top:5px;color:var(--fs-ink);line-height:1.2;font-weight:600}}
.fs-fcard.is-active{{border:2px solid var(--fs-primary)}}

/* ---------- empty state ---------- */
.fs-empty{{text-align:left;padding:28px 28px 24px;border:1px dashed var(--fs-line);border-radius:var(--fs-r);
background:var(--fs-surface);margin:4px 0 8px;display:flex;gap:28px;align-items:center}}
.fs-empty svg{{width:180px;flex:none;height:auto;color:var(--fs-muted);opacity:.6}}
.fs-empty-t{{font-weight:650;font-size:1.1rem;color:var(--fs-ink);margin:0 0 6px;letter-spacing:-.01em}}
.fs-empty p{{color:var(--fs-ink2);max-width:60ch;margin:0;line-height:1.55;font-size:14px}}
.fs-empty.is-small{{padding:18px 20px}}
.fs-empty.is-small svg{{display:none}}
@media (max-width:700px){{.fs-empty{{flex-direction:column;align-items:flex-start}}.fs-head{{flex-direction:column;align-items:flex-start}}}}

/* ---------- aksesibilitas & layar kecil ---------- */
.stApp :focus-visible{{outline:2px solid var(--fs-primary);outline-offset:2px}}
@media (max-width:640px){{.fs-stat-num{{font-size:30px}}.fs-detail .fs-pct{{font-size:40px}}
/* HP: panel status & kartu pemain 2 per baris (bukan 1 kolom memanjang) */
[class*="st-key-fsstrip_"] [data-testid="stHorizontalBlock"],
[class*="st-key-fsgrid_"] [data-testid="stHorizontalBlock"]{{flex-wrap:wrap!important;flex-direction:row!important}}
[class*="st-key-fsstrip_"] [data-testid="stColumn"]{{flex:1 1 50%!important;min-width:50%!important;max-width:50%!important}}
[class*="st-key-fsgrid_"] [data-testid="stHorizontalBlock"]{{gap:10px!important}}
[class*="st-key-fsgrid_"] [data-testid="stColumn"]{{flex:1 1 calc(50% - 5px)!important;min-width:calc(50% - 5px)!important;max-width:calc(50% - 5px)!important}}
[class*="st-key-fsgrid_"] [data-testid="stColumn"]:empty{{display:none}}
[class*="st-key-fsstrip_"] [data-testid="stColumn"] .fs-stat{{border-left:0!important;border-top:1px solid var(--fs-line)}}
.fs-stat{{padding:12px 14px}}.fs-stat-sub{{font-size:11.5px}}
.fs-head p{{font-size:13px}}}}
@media (prefers-reduced-motion:reduce){{.fs-fill{{animation:none}}.fs-card,.fs-fcard,.fs-stat{{transition:none}}}}
</style>"""


st.markdown(build_css(PAL), unsafe_allow_html=True)

BRAND_SVG = ('<span class="fs-brand-mark"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
             'stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" '
             'aria-hidden="true"><polyline points="3 12 7 12 9.5 7 13.5 17 16 12 21 12"/></svg></span>')


def pitch_svg() -> str:
    """Lapangan tampak atas (proporsi 105 × 68 m) untuk empty state."""
    return ('<svg viewBox="-2 -2 109 72" fill="none" stroke="currentColor" stroke-width=".5" '
            'aria-hidden="true"><rect x="0" y="0" width="105" height="68" rx=".6"/>'
            '<line x1="52.5" y1="0" x2="52.5" y2="68"/><circle cx="52.5" cy="34" r="9.15"/>'
            '<circle cx="52.5" cy="34" r=".5" fill="currentColor"/>'
            '<rect x="0" y="13.84" width="16.5" height="40.32"/><rect x="0" y="24.84" width="5.5" height="18.32"/>'
            '<rect x="88.5" y="13.84" width="16.5" height="40.32"/><rect x="99.5" y="24.84" width="5.5" height="18.32"/>'
            '<path d="M16.5 26.69 A9.15 9.15 0 0 1 16.5 41.31"/><path d="M88.5 26.69 A9.15 9.15 0 0 0 88.5 41.31"/>'
            '</svg>')


def empty_state(title: str, text: str, small: bool = False) -> None:
    st.markdown(f'<div class="fs-empty{" is-small" if small else ""}">{pitch_svg()}'
                f'<div><div class="fs-empty-t">{html.escape(title)}</div><p>{text}</p></div></div>', unsafe_allow_html=True)


# =============================================================================
# Utilitas
# =============================================================================
@contextlib.contextmanager
def capture_output():
    """Tangkap print() dari fatiguesense.py agar bisa ditampilkan sebagai log."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield buf


@st.cache_data(show_spinner=False)
def load_demo() -> pd.DataFrame:
    return fs.make_demo_dataset()


@st.cache_data(show_spinner=False)
def load_uploaded(name: str, data: bytes) -> pd.DataFrame:
    buf = io.BytesIO(data)
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buf, sheet_name=0)
    return pd.read_csv(buf, sep=None, engine="python", encoding="utf-8-sig")


def auto_match(columns, header: str | None) -> str | None:
    """Cari kolom di file yang cocok dengan nama header default (longgar)."""
    if not header:
        return None
    lookup = {fs._norm_name(c): c for c in columns}
    return lookup.get(fs._norm_name(header))


def apply_config(cfg: dict) -> None:
    """Teruskan pengaturan dari UI ke modul fatiguesense."""
    fs.COLUMN_MAP = dict(cfg["column_map"])
    fs.ID_COLUMNS = dict(cfg["id_columns"])
    fs.REAL_LABEL_COLUMN = cfg["real_label_column"]
    fs.REAL_LABEL_TYPE = cfg["real_label_type"]
    fs.LABEL_WEIGHTS = dict(cfg["label_weights"])
    fs.INDIVIDUAL_WEIGHT = cfg["individual_weight"]
    fs.ACWR_PENALTY = cfg["acwr_penalty"]
    fs.DATE_DAYFIRST = cfg["dayfirst"]
    fs.DECIMAL_COMMA = cfg["decimal_comma"]
    fs.NUMERIC_DURATION_UNIT = cfg["duration_unit"]
    fs.STATUS_THRESHOLDS = dict(cfg["thresholds"])
    fs.USE_ACWR = cfg["use_acwr"]
    fs.REAL_LABEL_HIGHER_IS_BETTER = cfg["label_higher_better"]
    fast = cfg["speed"] == "cepat"
    fs.RF_N_ESTIMATORS = 150 if fast else 400
    fs.CV_FOLDS = 3 if fast else 5
    fs.PERM_REPEATS = 3 if fast else 5


def cfg_key(cfg: dict, exclude=("thresholds",)) -> str:
    """Sidik jari pengaturan (ambang status tidak perlu training ulang)."""
    return json.dumps({k: v for k, v in cfg.items() if k not in exclude}, sort_keys=True, default=str)


@st.cache_data(show_spinner=False)
def prepare(_raw: pd.DataFrame, data_id: str, key: str, cfg: dict):
    """Bersihkan data, buat fitur & label. Di-cache per (data, pengaturan)."""
    apply_config(cfg)
    with capture_output() as log:
        df = fs.engineer_features(fs.clean_data(_raw))
        feature_cols = fs.get_feature_columns(df)
        if not feature_cols:
            return df, [], None, log.getvalue()
        df["stamina_target"], label_src = fs.build_target(df)
    return df, feature_cols, label_src, log.getvalue()


def with_status(df: pd.DataFrame) -> pd.DataFrame:
    """Hitung ulang status dengan ambang terbaru (tanpa training ulang)."""
    out = df.copy()
    out["status"] = out["stamina_pred"].map(fs.stamina_status)
    return out


@st.cache_data(show_spinner=False)
def board_png(board: pd.DataFrame, note: str, th_key: str) -> bytes:
    png = io.BytesIO()
    fs.plot_stamina_board(board, png, "FatigueSense — Estimasi Stamina (berbasis beban sesi)", note)
    return png.getvalue()


@st.cache_data(show_spinner=False)
def anonymize(_raw: pd.DataFrame, data_id: str, player_col: str) -> pd.DataFrame:
    """Ganti ID/nama pemain dengan kode P001, P002, … (urutan tetap)."""
    out = _raw.copy()
    ids = sorted(out[player_col].dropna().astype(str).unique())
    code = {v: f"P{i + 1:03d}" for i, v in enumerate(ids)}
    out[player_col] = out[player_col].astype(str).map(code)
    return out


def date_options(dates) -> list[str]:
    """Tanggal unik (terbaru dulu) sebagai string 'YYYY-MM-DD' agar aman untuk widget."""
    return sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates if pd.notna(d)}, reverse=True)


def _k(s) -> str:
    """Teks → potongan key widget yang aman."""
    return re.sub(r"[^A-Za-z0-9_]", "_", str(s))


def fmt_num(v) -> str:
    """Angka gaya Indonesia: 1.234 atau 12,5."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)) or pd.isna(v):
        return "–"
    v = float(v)
    if abs(v) >= 100:
        return f"{v:,.0f}".replace(",", ".")
    return f"{v:.1f}".replace(".", ",")


def _set_state(key: str, value) -> None:
    st.session_state[key] = value


# ---- grafik interaktif (Vega-Lite, bawaan Streamlit) -------------------------------
def _size_kwargs(stretch: bool) -> dict:
    """Atur lebar grafik; kompatibel dengan versi Streamlit lama & baru."""
    try:
        params = inspect.signature(st.vega_lite_chart).parameters
    except (TypeError, ValueError):
        return {}
    if "width" in params:
        return {"width": "stretch" if stretch else "content"}
    if "use_container_width" in params:
        return {"use_container_width": stretch}
    return {}


_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog")


def show_chart(chart, *, stretch: bool = True, key: str | None = None, select: bool = False):
    """Tampilkan grafik Vega-Lite. Arahkan kursor untuk detail; pada grafik yang
    bisa di-zoom: scroll/seret untuk zoom & geser, klik dua kali untuk reset.
    select=True → klik titik/batang mengembalikan pilihan (untuk membuka detail)."""
    data, spec = chart
    base = {"config": {"view": {"stroke": None}, "font": "Onest",
                       "axis": {"labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": "normal",
                                "labelColor": PAL["muted"], "titleColor": PAL["muted"],
                                "gridColor": PAL["line"], "domainColor": PAL["line"],
                                "tickColor": PAL["line"]},
                       "legend": {"labelColor": PAL["ink2"], "labelFontSize": 11}}}
    if stretch:
        base.update({"width": "container", "autosize": {"type": "fit-x", "contains": "padding"}})
    spec = {**base, **spec}
    kw = _size_kwargs(stretch)
    if select:
        try:
            # Hanya parameter klik ("pick") yang memicu rerun. Tanpa ini, efek hover
            # ("hov") ikut memicu rerun setiap kursor bergerak, sehingga popup detail
            # pemain langsung tertutup lagi.
            return st.vega_lite_chart(data, spec, on_select="rerun", selection_mode="pick",
                                      key=key, **kw)
        except Exception:  # noqa: BLE001  (versi lama tanpa dukungan klik)
            pass
    st.vega_lite_chart(data, spec, **kw)
    return None


def show_fig(chart) -> None:
    show_chart(chart)


def picked_value(event, param: str = "pick", field: str = "Pemain"):
    """Ambil nilai yang diklik dari hasil on_select Vega-Lite (format bisa berbeda per versi)."""
    if event is None:
        return None
    try:
        sel = event["selection"]
    except Exception:  # noqa: BLE001
        sel = getattr(event, "selection", None)
    if sel is None:
        return None
    try:
        sel = sel[param]
    except Exception:  # noqa: BLE001
        sel = getattr(sel, param, None)
    items = sel if isinstance(sel, list) else [sel]
    for item in items:
        if isinstance(item, dict) and field in item:
            v = item[field]
            return v[0] if isinstance(v, list) and v else v
    return None


def new_pick(event, state_key: str):
    """Kembalikan pemain yang baru diklik (None jika pilihan tidak berubah sejak run lalu)."""
    val = picked_value(event)
    last = st.session_state.get(state_key)
    st.session_state[state_key] = val
    return val if val is not None and val != last else None


def _status_scale() -> dict:
    return {"domain": [STATUS_TEXT[k] for k in STATUS_ORDER],
            "range": [STATUS_COLOR[k] for k in STATUS_ORDER]}


def _hover(name: str = "hov") -> dict:
    return {"name": name, "select": {"type": "point", "on": "mouseover", "clear": "mouseout"}}


def _date_axis() -> dict:
    return {"grid": False,
            "labelExpr": f"date(datum.value) + ' ' + {_BULAN_VL}[month(datum.value)]"}


# =============================================================================
# Komponen tampilan
# =============================================================================
def card_html(r: pd.Series, thresholds: dict, i: int = 0) -> str:
    """Satu kartu pemain: ID, durasi, angka stamina, status (ikon + teks), bar, tanggal."""
    color = STATUS_COLOR[r["status"]]
    pct = float(r["stamina_pred"])
    name = html.escape(str(r.get("player", "-")))
    mins = f"{r['total_duration']:.0f} mnt" if pd.notna(r.get("total_duration")) else ""
    sub = []   # tanggal & jenis sesi sudah ada di kepala halaman; di kartu cukup posisi
    if isinstance(r.get("pos_cat"), str):
        sub.append(FM.CATEGORIES.get(r["pos_cat"], ""))
    elif pd.notna(r.get("position")) and str(r.get("position")) not in ("", "nan"):
        sub.append(html.escape(str(r["position"])))
    notches = "".join(f'<div class="fs-notch" style="left:calc({v}% - 1px)"></div>'
                      for v in thresholds.values())
    return (f'<div class="fs-card is-{r["status"]}" style="--c:{color};--i:{min(i, 30)}">'
            f'<div class="fs-top"><span class="fs-name">{name}</span>'
            f'<span class="fs-min">{mins}</span></div>'
            f'<div class="fs-row"><span class="fs-pct">{pct:.0f}<small>%</small></span>'
            f'<span class="fs-pill"><b>{STATUS_ICON[r["status"]]}</b>'
            f'{STATUS_TEXT[r["status"]]}</span></div>'
            f'<div class="fs-bar" role="meter" aria-valuemin="0" aria-valuemax="100" '
            f'aria-valuenow="{pct:.0f}" aria-label="Estimasi stamina {name}">'
            f'<div class="fs-fill" style="width:{pct:.1f}%"></div>{notches}</div>'
            + (f'<div class="fs-sub">{" · ".join(sub)}</div>' if sub else "") + '</div>')


_CHEVRON = ('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<polyline points="9 18 15 12 9 6"/></svg>')


def stat_html(kind: str, board: pd.DataFrame, active: bool) -> str:
    th = fs.STATUS_THRESHOLDS
    n = len(board)
    if kind == "AVG":
        avg = board["stamina_pred"].mean() if n else float("nan")
        num = f"{avg:.0f}<small>%</small>" if n else "–"
        color, icon, label = PAL["primary"], "", "Rata-rata estimasi"
        share = avg if n else 0
        sub = f"dari {n} pemain di sesi ini"
    else:
        cnt = int((board["status"] == kind).sum())
        num = str(cnt)
        color, icon, label = STATUS_COLOR[kind], STATUS_ICON[kind], STATUS_TEXT[kind]
        share = 100 * cnt / n if n else 0
        rng = {"EVALUASI": f"stamina &lt; {th['PANTAU']}%",
               "PANTAU": f"stamina {th['PANTAU']}–{th['SIAP'] - 1}%",
               "SIAP": f"stamina ≥ {th['SIAP']}%"}[kind]
        sub = f"{share:.0f}% skuad, {rng}"
    return (f'<div class="fs-stat{" is-active" if active else ""}" style="--c:{color}">'
            f'<div class="fs-stat-top"><span class="fs-dot"></span>{label}'
            f'<span class="fs-stat-go">daftar{_CHEVRON}</span></div>'
            f'<div class="fs-stat-num">{num}</div>'
            f'<div class="fs-stat-share"><span style="width:{share:.1f}%"></span></div>'
            f'<div class="fs-stat-sub">{sub}</div></div>')


def player_table(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    keep = [c for c in ("player", "date", "session_type", "total_duration",
                        "stamina_pred", "status") if c in rows.columns]
    table = rows[keep].rename(columns={"player": "Pemain", "date": "Tanggal",
                                       "session_type": "Sesi", "total_duration": "Menit",
                                       "stamina_pred": "Estimasi stamina (%)", "status": "Status"})
    cfgs = {}
    with contextlib.suppress(Exception):
        cfgs["Estimasi stamina (%)"] = st.column_config.ProgressColumn(
            "Estimasi stamina (%)", min_value=0, max_value=100, format="%.0f%%")
        cfgs["Menit"] = st.column_config.NumberColumn("Menit", format="%.0f")
        cfgs["Tanggal"] = st.column_config.DateColumn("Tanggal", format="DD-MM-YYYY")
    return table, cfgs


# ---- grafik: lapangan stamina ---------------------------------------------------------
# Kategori posisi & formasi ada di formations.py (lapisan UI, bukan ML).
_AXIS_LANE_Y = {"CB": 10.0, "FB": 26.0, "MF": 42.0, "FW": 58.0}
PITCH_W = 660                  # lebar grafik lapangan (px), muat di samping panel info
_PX_PER_M = PITCH_W / 111      # rentang x -3 … 108 m


def _circle(cx, cy, r, a0=0.0, a1=360.0, n=60):
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


def _pitch_lines() -> list[dict]:
    """Garis lapangan standar 105 × 68 m sebagai polyline (x, y dalam meter)."""
    shapes = {
        "luar": [(0, 0), (105, 0), (105, 68), (0, 68), (0, 0)],
        "tengah": [(52.5, 0), (52.5, 68)],
        "lingkaran": _circle(52.5, 34, 9.15),
        "titik_tengah": _circle(52.5, 34, 0.35, n=12),
        "kotak_k": [(0, 13.84), (16.5, 13.84), (16.5, 54.16), (0, 54.16)],
        "kotak_kk": [(0, 24.84), (5.5, 24.84), (5.5, 43.16), (0, 43.16)],
        "kotak_n": [(105, 13.84), (88.5, 13.84), (88.5, 54.16), (105, 54.16)],
        "kotak_nk": [(105, 24.84), (99.5, 24.84), (99.5, 43.16), (105, 43.16)],
        "busur_k": _circle(11, 34, 9.15, -53.1, 53.1, 24),
        "busur_n": _circle(94, 34, 9.15, 126.9, 233.1, 24),
        "gawang_k": [(0, 30.34), (-1.6, 30.34), (-1.6, 37.66), (0, 37.66)],
        "gawang_n": [(105, 30.34), (106.6, 30.34), (106.6, 37.66), (105, 37.66)],
    }
    rows = []
    for g, pts in shapes.items():
        rows += [{"g": g, "o": i, "x": float(x), "y": float(y)} for i, (x, y) in enumerate(pts)]
    return rows


def _axes(ymin: float):
    X = {"field": "x", "type": "quantitative", "axis": None,
         "scale": {"domain": [-3, 108], "nice": False, "zero": False}}
    Y = {"field": "y", "type": "quantitative", "axis": None,
         "scale": {"domain": [ymin, 71], "nice": False, "zero": False}}
    return X, Y


def _f(enc: dict, field: str) -> dict:
    return {**enc, "field": field}


def _pitch_base(X, Y) -> list[dict]:
    """Rumput hijau cerah bergaris (10 pita) + garis putih."""
    stripes = [{"x0": i * 10.5, "x1": (i + 1) * 10.5, "y0": 0, "y1": 68, "s": "a" if i % 2 else "b"}
               for i in range(10)]
    return [
        {"data": {"values": [{"x0": -2.6, "x1": 107.6, "y0": -2.6, "y1": 70.6}]},
         "mark": {"type": "rect", "color": PAL["grass_out"], "cornerRadius": 6},
         "encoding": {"x": _f(X, "x0"), "x2": {"field": "x1"}, "y": _f(Y, "y0"), "y2": {"field": "y1"}}},
        {"data": {"values": stripes},
         "mark": {"type": "rect"},
         "encoding": {"x": _f(X, "x0"), "x2": {"field": "x1"}, "y": _f(Y, "y0"), "y2": {"field": "y1"},
                      "color": {"field": "s", "type": "nominal", "legend": None,
                                "scale": {"domain": ["a", "b"],
                                          "range": [PAL["grass1"], PAL["grass2"]]}}}},
        {"data": {"values": _pitch_lines()},
         "mark": {"type": "line", "color": PAL["gline"], "strokeWidth": 1.6,
                  "strokeCap": "round", "strokeJoin": "round"},
         "encoding": {"x": X, "y": Y, "detail": {"field": "g"},
                      "order": {"field": "o", "type": "quantitative"}}},
    ]


def _player_tooltip(show_name: bool, extra: list[dict] | None = None) -> list[dict]:
    tt = [{"field": "Pemain", "title": "Player ID"}]
    if show_name:
        tt.append({"field": "Nama", "title": "Nama"})
    tt += [{"field": "Stamina", "title": "Estimasi stamina (%)", "format": ".0f"},
           {"field": "Status", "title": "Status"},
           {"field": "Posisi", "title": "Posisi asli"},
           {"field": "Kategori", "title": "Kategori posisi"}]
    tt += extra or []
    tt += [{"field": "Menit", "title": "Durasi sesi (menit)", "format": ".0f"},
           {"field": "Jarak", "title": "Jarak total (m)", "format": ",.0f"},
           {"field": "Load", "title": "Player Load", "format": ",.1f"}]
    return tt


def _player_records(df: pd.DataFrame, show_name: bool) -> pd.DataFrame:
    """Kolom yang dipakai penanda & tooltip (nilai asli dari data, tanpa tambahan)."""
    out = pd.DataFrame({
        "Pemain": df["player"].astype(str).to_numpy(),
        "Stamina": df["stamina_pred"].astype(float).to_numpy(),
        "Status": [STATUS_TEXT[s] for s in df["status"]],
        "Ikon": [STATUS_ICON[s] for s in df["status"]],
        "Posisi": (df["position"].astype(str).replace({"nan": "–", "None": "–"}).to_numpy()
                   if "position" in df.columns else "–"),
        "Kategori": [FM.CATEGORIES.get(c, "Tidak dikenali") if isinstance(c, str) else "Tidak dikenali"
                     for c in (df["pos_cat"] if "pos_cat" in df.columns else [None] * len(df))],
        "Menit": df["total_duration"].astype(float).to_numpy() if "total_duration" in df.columns else np.nan,
        "Jarak": df["total_distance"].astype(float).to_numpy() if "total_distance" in df.columns else np.nan,
        "Load": df["player_load"].astype(float).to_numpy() if "player_load" in df.columns else np.nan,
    })
    if show_name and "player_name" in df.columns:
        out["Nama"] = df["player_name"].astype(str).replace({"nan": "–", "None": "–"}).to_numpy()
    else:
        out["Nama"] = "–"
    return out


def _marker_layers(recs: list[dict], X, Y, tooltip: list[dict]) -> list[dict]:
    """Penanda pemain: lingkaran warna status + cincin putih + ikon status + Player ID."""
    dim = {"condition": {"test": "datum.Aktif", "value": 1}, "value": 0.22}
    return [
        {"data": {"values": recs},
         "mark": {"type": "circle", "color": "#000000", "opacity": 0.28, "size": 700},
         "encoding": {"x": X, "y": {**Y, "field": "y_shadow"}, "opacity": {
             "condition": {"test": "datum.Aktif", "value": 0.28}, "value": 0.06}}},
        {"params": [{"name": "pick", "select": {"type": "point", "fields": ["Pemain"], "on": "click"}},
                    {"name": "hov", "select": {"type": "point", "fields": ["Pemain"],
                                               "on": "mouseover", "clear": "mouseout"}}],
         "data": {"values": recs},
         "mark": {"type": "circle", "stroke": "#FFFFFF", "strokeWidth": 2.6, "cursor": "pointer"},
         "encoding": {"x": X, "y": Y,
                      "color": {"field": "Status", "type": "nominal", "scale": _status_scale(),
                                "legend": None},
                      "size": {"condition": {"param": "hov", "empty": False, "value": 820},
                               "value": 560},
                      "opacity": {**dim, "condition": {**dim["condition"]}}, "tooltip": tooltip}},
        {"data": {"values": recs},
         "mark": {"type": "text", "fontSize": 12, "fontWeight": 800, "color": "#FFFFFF",
                  "baseline": "middle", "dy": 1},
         "encoding": {"x": X, "y": Y, "text": {"field": "Ikon"}, "opacity": dim, "tooltip": tooltip}},
        {"data": {"values": recs},
         "mark": {"type": "text", "fontSize": 11, "fontWeight": 700, "dy": 22,
                  "stroke": "rgba(0,0,0,0.55)", "strokeWidth": 3.2, "strokeJoin": "round",
                  "color": "rgba(0,0,0,0.55)"},
         "encoding": {"x": X, "y": Y, "text": {"field": "Pemain"}, "opacity": dim}},
        {"data": {"values": recs},
         "mark": {"type": "text", "fontSize": 11, "fontWeight": 700, "dy": 22, "color": "#FFFFFF"},
         "encoding": {"x": X, "y": Y, "text": {"field": "Pemain"}, "opacity": dim}},
    ]


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))   # NaN → null, tipe numpy → JSON biasa


def _spec(layers: list[dict], ymin: float) -> dict:
    h = int(round((71 - ymin) * _PX_PER_M))
    # Skala warna rumput & warna status harus terpisah; jika digabung, penanda pemain
    # ikut berwarna hijau rumput (bug versi sebelumnya).
    return {"width": PITCH_W, "height": h, "padding": {"top": 4, "bottom": 4, "left": 4, "right": 4},
            "resolve": {"scale": {"color": "independent"}}, "layer": layers}


def stamina_axis_chart(board: pd.DataFrame, active_ids: set, show_name: bool):
    """Tampilan 'Sumbu stamina': posisi sepanjang lapangan = estimasi stamina (0% → 100%).
    Lajur = kategori posisi jika tersedia; jika tidak, pemain disebar agar tidak bertumpuk."""
    th = fs.STATUS_THRESHOLDS
    b = board.sort_values("stamina_pred").reset_index(drop=True)
    cats = b["pos_cat"] if "pos_cat" in b.columns else pd.Series([None] * len(b))
    use_pos = bool(len(b)) and cats.notna().mean() >= 0.6
    ys = []
    if use_pos:
        counter: dict = {}
        offsets = [0, 5, -5, 2.5, -2.5, 7, -7]
        for c in cats:
            c = c if isinstance(c, str) else "MF"
            j = counter.get(c, 0)
            counter[c] = j + 1
            ys.append(_AXIS_LANE_Y[c] + offsets[j % len(offsets)])
    else:
        lanes = [34, 20, 48, 10, 58, 27, 41, 15, 53]
        ys = [lanes[j % len(lanes)] for j in range(len(b))]
    pts = _player_records(b, show_name)
    pts["x"] = b["stamina_pred"].clip(0, 100).astype(float).to_numpy() * 1.05
    pts["y"] = ys
    pts["y_shadow"] = pts["y"] - 0.5
    pts["Aktif"] = pts["Pemain"].isin(active_ids)
    ymin = -8.0
    X, Y = _axes(ymin)
    ticks = [{"x": 0.0, "t": "0%"}, {"x": th["PANTAU"] * 1.05, "t": f"{th['PANTAU']}%"},
             {"x": th["SIAP"] * 1.05, "t": f"{th['SIAP']}%"}, {"x": 105.0, "t": "100%"}]
    layers = _pitch_base(X, Y) + [
        {"data": {"values": ticks[1:3]},
         "mark": {"type": "rule", "strokeDash": [6, 4], "color": "#FFFFFF", "strokeWidth": 2,
                  "opacity": 0.9},
         "encoding": {"x": X, "y": {"datum": 0, **{k: v for k, v in Y.items() if k != "field"}},
                      "y2": {"datum": 68}}},
        {"data": {"values": ticks},
         "mark": {"type": "text", "baseline": "top", "dy": 6, "fontSize": 12, "fontWeight": 700,
                  "color": PAL["ink"]},
         "encoding": {"x": X, "y": {"datum": -2.6, **{k: v for k, v in Y.items() if k != "field"}},
                      "text": {"field": "t"}}},
    ]
    if use_pos:
        lane_lbl = [{"x": 0.8, "y": _AXIS_LANE_Y[c], "t": FM.CATEGORIES[c]} for c in FM.CATEGORY_ORDER]
        layers.append({"data": {"values": lane_lbl},
                       "mark": {"type": "text", "align": "left", "baseline": "middle", "fontSize": 10.5,
                                "fontWeight": 700, "color": "#FFFFFF", "opacity": 0.85},
                       "encoding": {"x": X, "y": Y, "text": {"field": "t"}}})
    layers += _marker_layers(_records(pts), X, Y, _player_tooltip(show_name))
    return None, _spec(layers, ymin), use_pos


def formation_chart(placed: pd.DataFrame, bench: pd.DataFrame, empty: list[dict],
                    active_ids: set, show_name: bool):
    """Papan taktik: pemain di slot formasi + slot kosong + kiper (visual) + area di luar susunan."""
    per_row = 11
    n_rows = math.ceil(len(bench) / per_row) if len(bench) else 0
    ymin = -6.0 - 9.0 * n_rows if n_rows else -4.0
    X, Y = _axes(ymin)
    layers = _pitch_base(X, Y)

    # kiper: elemen visual statis (dataset tidak punya kategori kiper)
    gk = [{"x": FM.GK_SLOT[0], "y": FM.GK_SLOT[1], "t": "GK",
           "info": "Penjaga gawang: elemen visual statis, tidak ada di dataset"}]
    layers += [
        {"data": {"values": gk},
         "mark": {"type": "circle", "size": 430, "color": "#FFFFFF", "opacity": 0.22,
                  "stroke": "#FFFFFF", "strokeWidth": 1.6, "strokeDash": [3, 3]},
         "encoding": {"x": X, "y": Y, "tooltip": [{"field": "info", "title": "Kiper"}]}},
        {"data": {"values": gk},
         "mark": {"type": "text", "fontSize": 10, "fontWeight": 700, "color": "#FFFFFF",
                  "baseline": "middle", "opacity": 0.9},
         "encoding": {"x": X, "y": Y, "text": {"field": "t"}}},
    ]
    # slot kosong (formasi belum lengkap)
    if empty:
        emp = [{**e, "info": f"Slot kosong: {e['role_label']} (butuh {e['cat_label']})"} for e in empty]
        layers += [
            {"data": {"values": emp},
             "mark": {"type": "circle", "size": 520, "filled": False, "stroke": "#FFFFFF",
                      "strokeWidth": 2, "strokeDash": [4, 3], "opacity": 0.95},
             "encoding": {"x": X, "y": Y, "tooltip": [{"field": "info", "title": "Slot"}]}},
            {"data": {"values": emp},
             "mark": {"type": "text", "fontSize": 9.5, "fontWeight": 700, "color": "#FFFFFF",
                      "baseline": "middle"},
             "encoding": {"x": X, "y": Y, "text": {"field": "role"}}},
        ]
    # area di luar susunan (pemain tetap ditampilkan, tidak dibuang)
    frames = []
    if len(placed):
        pr = _player_records(placed, show_name)
        pr["x"], pr["y"] = placed["x"].to_numpy(), placed["y"].to_numpy()
        pr["Peran"] = [f"{lbl}{' *' if vis else ''}" for lbl, vis
                       in zip(placed["role_label"], placed["role_visual"])]
        frames.append(pr)
    if len(bench):
        layers.append({"data": {"values": [{"x0": -2.6, "x1": 107.6, "y0": ymin + 0.6, "y1": -3.6}]},
                       "mark": {"type": "rect", "color": PAL["raised"], "cornerRadius": 6,
                                "stroke": PAL["line"]},
                       "encoding": {"x": _f(X, "x0"), "x2": {"field": "x1"},
                                    "y": _f(Y, "y0"), "y2": {"field": "y1"}}})
        layers.append({"data": {"values": [{"x": -1.6, "y": -4.8,
                                            "t": f"Di luar susunan ({len(bench)} pemain): kelebihan "
                                                 "kategori posisi atau posisi tidak dikenali"}]},
                       "mark": {"type": "text", "align": "left", "baseline": "top", "fontSize": 11,
                                "fontWeight": 600, "color": PAL["ink2"]},
                       "encoding": {"x": X, "y": Y, "text": {"field": "t"}}})
        br = _player_records(bench, show_name)
        idx = np.arange(len(bench))
        br["x"] = 5.0 + (idx % per_row) * 9.5
        br["y"] = -11.5 - (idx // per_row) * 9.0
        br["Peran"] = "Di luar susunan"
        frames.append(br)
    if frames:
        pts = pd.concat(frames, ignore_index=True)
        pts["y_shadow"] = pts["y"] - 0.5
        pts["Aktif"] = pts["Pemain"].isin(active_ids)
        tooltip = _player_tooltip(show_name, [{"field": "Peran", "title": "Slot (visual)"}])
        layers += _marker_layers(_records(pts), X, Y, tooltip)
    return None, _spec(layers, ymin)


def formation_thumb(key: str) -> str:
    """Ilustrasi mini formasi (SVG) untuk galeri."""
    dots = "".join(f'<circle cx="{x:.1f}" cy="{68 - y:.1f}" r="3.1"/>' for _, x, y in FM.FORMATIONS[key]["slots"])
    gx, gy = FM.GK_SLOT
    return ('<svg viewBox="-2 -2 109 72" aria-hidden="true">'
            f'<rect x="-2" y="-2" width="109" height="72" rx="4" fill="{PAL["grass1"]}"/>'
            f'<g fill="none" stroke="{PAL["gline"]}" stroke-width=".9">'
            '<rect x="0" y="0" width="105" height="68"/><line x1="52.5" y1="0" x2="52.5" y2="68"/>'
            '<circle cx="52.5" cy="34" r="9.15"/><rect x="0" y="13.84" width="16.5" height="40.32"/>'
            '<rect x="88.5" y="13.84" width="16.5" height="40.32"/></g>'
            f'<circle cx="{gx}" cy="{68 - gy}" r="3.1" fill="#FFFFFF" opacity=".45"/>'
            f'<g fill="#FFFFFF" stroke="{PAL["grass_out"]}" stroke-width="1">{dots}</g></svg>')


def build_meta(raw: pd.DataFrame, player_col: str | None, date_col: str | None,
               extra: dict, dayfirst: bool, show_names: bool) -> pd.DataFrame | None:
    """Kolom tambahan (formasi, match/session ID, nama) dibaca langsung dari file mentah,
    lalu dicocokkan ke hasil prediksi lewat pemain + tanggal. Tidak mengubah data ML."""
    if not player_col or player_col not in raw.columns or not date_col or date_col not in raw.columns:
        return None
    cols = {k: v for k, v in extra.items() if v and v in raw.columns}
    if not show_names:
        cols.pop("name", None)
    if not cols:
        return None
    m = pd.DataFrame({"player": raw[player_col].astype(str).str.strip(),
                      "date": pd.to_datetime(raw[date_col], dayfirst=dayfirst, errors="coerce")
                      .dt.normalize()})
    def _clean(series: pd.Series) -> list:
        """Sel kosong/NaN → None (bukan teks 'nan'); angka bulat seperti 12.0 → '12'."""
        out = []
        for v in series.tolist():
            if v is None or (isinstance(v, float) and not math.isfinite(v)) or pd.isna(v):
                out.append(None)
                continue
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            t = str(v).strip()
            out.append(t if t and t.lower() not in ("nan", "none", "-") else None)
        return out

    if "formation" in cols:
        m["formation_raw"] = _clean(raw[cols["formation"]])
        m["formation_key"] = [FM.parse_formation(v) for v in m["formation_raw"]]
    if "match" in cols:
        m["match_id"] = _clean(raw[cols["match"]])
    if "name" in cols:
        m["player_name"] = raw[cols["name"]].astype(str).str.strip()
    m = m.dropna(subset=["date"]).drop_duplicates(["player", "date"])
    m["date"] = m["date"].astype("datetime64[ns]")
    return m


def attach_meta(df: pd.DataFrame, meta: pd.DataFrame | None) -> pd.DataFrame:
    """Gabungkan kolom tambahan + kategori posisi ke hasil prediksi (tanpa mengubah angka)."""
    out = df.copy()
    if meta is not None and {"player", "date"} <= set(out.columns):
        out["date"] = out["date"].astype("datetime64[ns]")
        drop = [c for c in meta.columns if c not in ("player", "date") and c in out.columns]
        out = out.drop(columns=drop).merge(meta, on=["player", "date"], how="left")
    out["pos_cat"] = out["position"].map(FM.position_category) if "position" in out.columns else None
    return out


def render_pitch(board: pd.DataFrame, active_ids: set, prefix: str, tag: str,
                 show_name: bool, has_formation_col: bool):
    """Lapangan Stamina dalam satu layar: baris kontrol, papan taktik + panel ringkas.
    Catatan & galeri formasi dibuka lewat popover/dialog supaya tidak perlu scroll.
    Mengembalikan Player ID yang baru diklik (atau None)."""
    has_pos = "pos_cat" in board.columns and board["pos_cat"].notna().any()
    vkey = keep(f"{prefix}_pitchview", "formasi" if has_pos else "sumbu")
    if st.session_state.get(vkey) not in ("formasi", "sumbu"):
        st.session_state[vkey] = "formasi" if has_pos else "sumbu"
    legend = "".join(f'<span style="--c:{STATUS_COLOR[k]}"><i>{STATUS_ICON[k]}</i>{STATUS_TEXT[k]}</span>'
                     for k in STATUS_ORDER)
    ctl = st.columns([1.9, 1.6, 2.0, 0.95, 1.25], vertical_alignment="bottom")
    with ctl[0].container(key=f"sub_{prefix}_pview"):
        view = st.segmented_control(
            "Tampilan", ["formasi", "sumbu"], key=vkey, label_visibility="collapsed",
            format_func={"formasi": "Formasi", "sumbu": "Sumbu stamina"}.get,
            help="Formasi: pemain ditempatkan di slot formasi menurut kategori posisinya. "
                 "Sumbu stamina: posisi sepanjang lapangan = estimasi stamina (0% kiri → 100% kanan).") \
            or "formasi"
    notes: list[tuple[str, str]] = []   # (jenis, teks) → ditampilkan di popover "Catatan"

    def _notes_popover(col):
        label = f"Catatan ({len(notes)})" if notes else "Catatan"
        with col.popover(label, icon=":material/sticky_note_2:", width="stretch"):
            for kind, text in notes:
                (st.warning if kind == "warn" else st.info)(text, icon=":material/warning:" if kind == "warn"
                                                            else ":material/info:")
            if not notes:
                st.caption("Tidak ada catatan untuk susunan ini.")

    if view == "sumbu":
        left, right = st.columns([5, 2])
        with left:
            with st.container(key=f"fspitch_{prefix}_axis"):
                _, spec, use_pos = stamina_axis_chart(board, active_ids, show_name)
                ev = show_chart((None, spec), stretch=False, key=f"{prefix}_axis_{tag}", select=True)
        with right:
            st.markdown('<div class="fs-phead">Sumbu stamina</div>'
                        '<div class="fs-psub">Makin ke kanan, makin tinggi estimasi stamina.</div>'
                        f'<div class="fs-legend" style="margin-bottom:10px">{legend}</div>',
                        unsafe_allow_html=True)
            st.caption(("Lajur atas–bawah = kategori posisi. " if use_pos else "")
                       + "Garis putus-putus = batas status. Klik penanda untuk detail; pemain di luar "
                         "filter ditampilkan samar.")
        notes.append(("info", "Tampilan ini tidak memakai formasi. Pilih **Formasi** untuk papan taktik."))
        _notes_popover(ctl[4])
        return new_pick(ev, f"_pick_{prefix}_axis")

    # ---------- sumber formasi ----------
    ds_opts = []   # formasi tercatat di dataset untuk sesi ini
    if has_formation_col and "formation_raw" in board.columns:
        sub = board[board["formation_raw"].notna()]
        group_cols = ["formation_raw"] + (["match_id"] if "match_id" in sub.columns else [])
        for keys, g in sub.groupby(group_cols, dropna=False, sort=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            raw_f = keys[0]
            match = keys[1] if len(keys) > 1 and keys[1] is not None and str(keys[1]) != "nan" else None
            ds_opts.append({"raw": raw_f, "key": FM.parse_formation(raw_f), "match": match,
                            "players": set(g["player"].astype(str))})
    src_key, man_key, ds_key = (keep(f"{prefix}_fsrc", "manual"), keep(f"{prefix}_fman", "4-3-3"),
                                keep(f"{prefix}_fds", 0))
    src_options = (["dataset", "manual"] if ds_opts else ["manual"])
    # Sesi berganti → utamakan formasi yang tercatat di dataset (jika ada)
    if st.session_state.get(f"{prefix}_fsrc_tag") != tag:
        st.session_state[f"{prefix}_fsrc_tag"] = tag
        st.session_state[src_key] = src_options[0]
        st.session_state[ds_key] = 0
    if st.session_state.get(src_key) not in src_options:
        st.session_state[src_key] = src_options[0]
    if st.session_state.get(man_key) not in FM.FORMATIONS:
        st.session_state[man_key] = "4-3-3"

    with ctl[1].container(key=f"sub_{prefix}_fsrc"):
        source = st.segmented_control(
            "Sumber formasi", src_options, key=src_key, label_visibility="collapsed",
            format_func={"dataset": "Dataset", "manual": "Pilihan manual"}.get,
            help="Dataset: formasi yang tercatat di kolom formasi file. Manual: simulasi taktik "
                 "untuk visualisasi, bukan formasi pertandingan.") or src_options[0]
    chosen_ds = None
    if source == "dataset":
        labels = [f"{o['raw']}" + (f" (pertandingan {o['match']})" if o["match"] else "") for o in ds_opts]
        if st.session_state.get(ds_key) not in range(len(ds_opts)):
            st.session_state[ds_key] = 0
        i = ctl[2].selectbox("Formasi tercatat di sesi ini", list(range(len(ds_opts))), key=ds_key,
                             label_visibility="collapsed",
                             format_func=lambda j: labels[j],
                             help="Semua formasi unik yang tercatat di dataset untuk sesi yang dipilih.")
        chosen_ds = ds_opts[i]
        fkey = chosen_ds["key"]
    else:
        fkey = ctl[2].selectbox(
            "Formasi (ketik untuk mencari)", FM.FORMATION_ORDER, key=man_key,
            label_visibility="collapsed",
            format_func=lambda k: f"{FM.FORMATIONS[k]['name']} · {FM.GROUP_LABEL[FM.FORMATIONS[k]['group']]}",
            help="23 formasi, dikelompokkan menurut jumlah bek. Buka Galeri untuk melihat bentuknya.")
    if ctl[3].button("Galeri", icon=":material/grid_view:", key=f"{prefix}_galbtn", width="stretch",
                     help="Lihat ke-23 formasi dan pilih salah satu sebagai pilihan manual."):
        formation_gallery_dialog(prefix)

    if not has_formation_col:
        notes.append(("info", "Dataset tidak memuat informasi formasi pertandingan, jadi formasi "
                              "dipilih manual sebagai simulasi taktik."))
    elif not ds_opts:
        notes.append(("info", "Kolom formasi ada, tetapi sesi ini tidak memuat nilai formasi. "
                              "Formasi dipilih manual."))

    # ---------- pemain yang dipakai ----------
    players = board
    if chosen_ds is not None and chosen_ds["match"] is not None:
        players = board[board["player"].astype(str).isin(chosen_ds["players"])]
    n_avail = len(players)

    if fkey is None:   # formasi tercatat tapi tidak ada di katalog → tidak dikarang
        _notes_popover(ctl[4])
        st.warning(f"Formasi '{chosen_ds['raw']}' tercatat di dataset, tetapi tidak cocok dengan "
                   "23 formasi di katalog sehingga susunannya tidak bisa digambar. Pilih "
                   "**Pilihan manual** untuk visualisasi.", icon=":material/warning:")
        return None

    if not has_pos:
        notes.append(("warn", "Kolom posisi belum dipetakan atau tidak dikenali, sehingga pemain "
                              "tidak dapat ditempatkan sesuai formasi. Semua pemain ditampilkan di "
                              "area luar susunan. Petakan kolom **Posisi** di bagian Pemetaan kolom."))
    pl = players.copy()
    if "pos_cat" not in pl.columns:
        pl["pos_cat"] = None
    placed, bench, empty = FM.assign_players(pl, fkey)
    req = FM.requirement(fkey)
    have = {c: int((pl["pos_cat"] == c).sum()) for c in FM.CATEGORY_ORDER}
    shortfall = {c: req[c] - have[c] for c in FM.CATEGORY_ORDER if have[c] < req[c]}
    n_unknown = int(pl["pos_cat"].isna().sum())
    f = FM.FORMATIONS[fkey]
    if shortfall:
        need = ", ".join(f"{v} {FM.CATEGORIES[c]}" for c, v in shortfall.items())
        notes.append(("warn", f"Susunan belum lengkap: {len(placed)} dari 10 slot terisi. "
                              f"Kekurangan: {need}. Slot kosong ditandai lingkaran putus-putus; "
                              "tidak ada pemain yang ditambahkan."))
    if len(bench):
        extra = f", termasuk {n_unknown} dengan posisi tidak dikenali" if n_unknown else ""
        notes.append(("info", f"{len(bench)} pemain di luar susunan{extra} tetap ditampilkan di "
                              "area bawah lapangan."))
    notes.append(("info", f"**{f['name']}**: {f['desc']} Komposisi: {FM.composition_text(fkey)}. "
                          "Slot diisi menurut kategori posisi asli, pemain dengan menit main "
                          "terbanyak lebih dulu. Peran bertanda * dan sisi kiri/kanan hanya "
                          "representasi visual; dataset tidak memuat informasi peran tersebut."))
    _notes_popover(ctl[4])

    if not has_pos:   # pesan penting: tampilkan langsung, jangan hanya di popover Catatan
        st.warning("**Slot kosong karena data tidak punya informasi posisi pemain.** Semua pemain "
                   "ditaruh di area *di luar susunan*. Petakan kolom **Posisi** di bagian Pemetaan "
                   "kolom (tab Identitas), atau pakai tampilan **Sumbu stamina**.",
                   icon=":material/info:")
    # ---------- papan + panel ----------
    left, right = st.columns([5.2, 2])
    with left:
        with st.container(key=f"fspitch_{prefix}"):
            _, spec = formation_chart(placed, bench, empty, active_ids, show_name)
            ev = show_chart((None, spec), stretch=False, select=True,
                            key=f"{prefix}_form_{tag}_{_k(fkey)}_{source}")
    with right:
        if source == "dataset":
            origin = (f"Pertandingan {html.escape(str(chosen_ds['match']))}" if chosen_ds["match"]
                      else "Tercatat di dataset")
            src_badge = '<span class="fs-badge is-ds">Dataset</span>'
        else:
            origin = "Simulasi taktik"
            src_badge = '<span class="fs-badge is-man">Pilihan manual</span>'
        comp = "".join(
            f'<div class="fs-comp {"ok" if have[c] == req[c] else ("short" if have[c] < req[c] else "over")}">'
            f'<span>{FM.CATEGORIES[c]}</span><b>{have[c]}/{req[c]}</b></div>'
            for c in FM.CATEGORY_ORDER if req[c] or have[c])
        if shortfall:
            stc, stt = "is-short", "Formasi belum lengkap"
        elif len(bench):
            stc, stt = "is-over", "Lengkap, ada pemain di luar susunan"
        else:
            stc, stt = "is-ok", "Formasi lengkap"
        rows = [("Sumber", src_badge), ("Asal", origin),
                ("Pemain tersedia", f"{n_avail}"),
                ("Sesuai filter",
                 f"{int(players['player'].astype(str).isin(active_ids).sum())} dari {n_avail}"),
                ("Di slot / di luar", f"{len(placed)} / {len(bench)}")]
        items = "".join(f'<div class="fs-prow"><span>{html.escape(k)}</span><b>{v}</b></div>' for k, v in rows)
        st.markdown(f'<div class="fs-panel"><div class="fs-phead">{html.escape(f["name"])}</div>'
                    f'<div class="fs-pstatus {stc}">{stt}</div>{items}'
                    f'<div class="fs-comp-title">Komposisi posisi (ada / butuh)</div>{comp}'
                    f'<div class="fs-legend" style="margin:12px 0 6px">{legend}'
                    '<span><i class="o"></i>Slot kosong</span><span><i class="g">GK</i>Kiper (visual)</span>'
                    '</div></div>', unsafe_allow_html=True)
    return new_pick(ev, f"_pick_{prefix}_form")


@_dialog("Galeri formasi", width="large")
def formation_gallery_dialog(prefix: str) -> None:
    """23 formasi dengan ilustrasi mini, dipisah per jumlah bek; klik untuk memilih."""
    src_key, man_key = f"{prefix}_fsrc", f"{prefix}_fman"
    current = st.session_state.get(man_key) if st.session_state.get(src_key) == "manual" else None
    st.caption("Klik salah satu untuk memakainya sebagai formasi pilihan manual.")
    tabs = st.tabs([f"{FM.GROUP_LABEL[g]}" for g in FM.GROUP_ORDER])
    chosen = None
    for tab, g in zip(tabs, FM.GROUP_ORDER):
        keys = [k for k in FM.FORMATION_ORDER if FM.FORMATIONS[k]["group"] == g]
        with tab:
            per_row = 5
            for start in range(0, len(keys), per_row):
                cols = st.columns(per_row)
                for col, k in zip(cols, keys[start:start + per_row]):
                    with col:
                        with st.container(key=f"fsclick_{prefix}_fg_{_k(k)}"):
                            st.markdown(
                                f'<div class="fs-fcard{" is-active" if k == current else ""}">'
                                f'{formation_thumb(k)}<b>{html.escape(FM.FORMATIONS[k]["name"])}</b></div>',
                                unsafe_allow_html=True)
                            if st.button(f"Pilih {k}", key=f"fsbtn_{prefix}_fg_{_k(k)}"):
                                chosen = k
    if chosen:
        st.session_state[src_key] = "manual"
        st.session_state[man_key] = chosen
        st.rerun()


# ---- grafik analisis sesi ---------------------------------------------------------
def distribution_chart(board: pd.DataFrame):
    """Distribusi estimasi stamina (rentang 10%), ditumpuk per status."""
    bins = np.clip((board["stamina_pred"] // 10).astype(int), 0, 9)
    labels = [f"{lo * 10}–{lo * 10 + 10}" for lo in range(10)]
    rows = []
    for (b, s), g in board.assign(_b=bins).groupby(["_b", "status"]):
        names = ", ".join(g["player"].astype(str)) if "player" in g else ""
        rows.append({"Rentang": labels[int(b)], "Status": STATUS_TEXT[s], "Jumlah": len(g),
                     "Pemain": names if len(names) <= 90 else names[:87] + "…"})
    d = pd.DataFrame(rows, columns=["Rentang", "Status", "Jumlah", "Pemain"])
    spec = {"height": 230,
            "params": [_hover()],
            "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3,
                     "cursor": "pointer"},
            "encoding": {
                "x": {"field": "Rentang", "type": "ordinal", "sort": labels,
                      "scale": {"domain": labels}, "title": "Estimasi stamina (%)",
                      "axis": {"labelAngle": 0}},
                "y": {"field": "Jumlah", "type": "quantitative", "title": "Jumlah pemain",
                      "axis": {"tickMinStep": 1, "gridDash": [2, 3]}},
                "color": {"field": "Status", "type": "nominal", "scale": _status_scale(),
                          "legend": {"orient": "top", "title": None}},
                "order": {"field": "Status"},
                "opacity": {"condition": {"param": "hov", "empty": True, "value": 1}, "value": 0.45},
                "tooltip": [{"field": "Rentang", "title": "Rentang (%)"},
                            {"field": "Status", "title": "Status"},
                            {"field": "Jumlah", "title": "Jumlah pemain"},
                            {"field": "Pemain", "title": "Pemain"}]}}
    return d, spec


def load_bar_chart(view: pd.DataFrame, metric: str):
    d = pd.DataFrame({"Pemain": view["player"].astype(str),
                      "Nilai": view[metric].astype(float),
                      "Status": [STATUS_TEXT[s] for s in view["status"]],
                      "Stamina": view["stamina_pred"].astype(float)}).dropna(subset=["Nilai"])
    d = d.sort_values("Nilai", ascending=False)
    label = LOAD_LABELS.get(metric, metric)
    spec = {"height": 260,
            "params": [{"name": "pick", "select": {"type": "point", "fields": ["Pemain"], "on": "click"}},
                       _hover()],
            "mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3,
                     "cursor": "pointer"},
            "encoding": {
                "x": {"field": "Pemain", "type": "nominal", "sort": list(d["Pemain"]), "title": None,
                      "axis": {"labelAngle": -45, "labelLimit": 80}},
                "y": {"field": "Nilai", "type": "quantitative", "title": label,
                      "axis": {"gridDash": [2, 3]}},
                "color": {"field": "Status", "type": "nominal", "scale": _status_scale(),
                          "legend": None},
                "opacity": {"condition": {"param": "hov", "empty": True, "value": 1}, "value": 0.45},
                "tooltip": [{"field": "Pemain", "title": "Pemain"},
                            {"field": "Nilai", "title": label, "format": ",.1f"},
                            {"field": "Stamina", "title": "Estimasi stamina (%)", "format": ".0f"},
                            {"field": "Status", "title": "Status"}]}}
    return d, spec


def volume_intensity_chart(view: pd.DataFrame):
    dpm = (view["dist_per_min"] if "dist_per_min" in view.columns
           else view["total_distance"] / view["total_duration"])
    d = pd.DataFrame({"Pemain": view["player"].astype(str),
                      "Volume": view["total_distance"].astype(float),
                      "Intensitas": dpm.astype(float).replace([np.inf, -np.inf], np.nan),
                      "Menit": view["total_duration"].astype(float) if "total_duration" in view else np.nan,
                      "Stamina": view["stamina_pred"].astype(float),
                      "Status": [STATUS_TEXT[s] for s in view["status"]]}).dropna(subset=["Volume", "Intensitas"])
    spec = {"height": 260,
            "params": [{"name": "zoomvi", "select": "interval", "bind": "scales"},
                       {"name": "hov", "select": {"type": "point", "on": "mouseover", "nearest": True,
                                                  "clear": "mouseout"}}],
            "mark": {"type": "circle", "stroke": PAL["surface"], "strokeWidth": 1.2, "cursor": "pointer"},
            "encoding": {
                "x": {"field": "Volume", "type": "quantitative", "title": "Volume: jarak total (m)",
                      "scale": {"zero": False}, "axis": {"gridDash": [2, 3]}},
                "y": {"field": "Intensitas", "type": "quantitative",
                      "title": "Intensitas: jarak per menit (m)", "scale": {"zero": False},
                      "axis": {"gridDash": [2, 3]}},
                "color": {"field": "Status", "type": "nominal", "scale": _status_scale(),
                          "legend": None},
                "size": {"condition": {"param": "hov", "empty": False, "value": 260}, "value": 110},
                "opacity": {"value": 0.9},
                "tooltip": [{"field": "Pemain", "title": "Pemain"},
                            {"field": "Volume", "title": "Jarak total (m)", "format": ",.0f"},
                            {"field": "Intensitas", "title": "Jarak per menit (m)", "format": ".1f"},
                            {"field": "Menit", "title": "Durasi (menit)", "format": ".0f"},
                            {"field": "Stamina", "title": "Estimasi stamina (%)", "format": ".0f"}]}}
    return d, spec


def trend_chart(full: pd.DataFrame, cutoff, selected=None):
    """Rata-rata estimasi stamina tim per tanggal sesi (pita = rentang min–maks)."""
    g = full.dropna(subset=["date"]).groupby("date")["stamina_pred"]
    d = pd.DataFrame({"Rata": g.mean(), "Min": g.min(), "Maks": g.max(), "N": g.size()}).reset_index()
    if "session_type" in full.columns:
        st_mode = full.groupby("date")["session_type"].agg(
            lambda s: s.mode().iat[0] if s.notna().any() else "")
        d["Sesi"] = d["date"].map(st_mode).fillna("").astype(str)
    else:
        d["Sesi"] = ""
    d["Tgl"] = [fs.format_tanggal(t) for t in d["date"]]
    d = d.rename(columns={"date": "Tanggal"})
    x = {"field": "Tanggal", "type": "temporal", "title": None, "axis": _date_axis()}
    y = {"field": "Rata", "type": "quantitative", "title": "Estimasi stamina (%)",
         "scale": {"domain": [0, 100]}, "axis": {"gridDash": [2, 3]}}
    layers = [
        {"mark": {"type": "area", "color": PAL["primary"], "opacity": 0.14, "interpolate": "monotone"},
         "encoding": {"x": x, "y": {**y, "field": "Min"}, "y2": {"field": "Maks"}}},
        {"mark": {"type": "line", "color": PAL["primary"], "strokeWidth": 2.2, "interpolate": "monotone"},
         "encoding": {"x": x, "y": y}},
    ]
    marks = []
    if cutoff is not None:
        marks.append({"c": pd.Timestamp(cutoff).strftime("%Y-%m-%d"), "t": "← data latih  ",
                      "dash": 0})
    if selected is not None:
        marks.append({"c": pd.Timestamp(selected).strftime("%Y-%m-%d"), "t": "", "dash": 1})
    if marks:
        layers.append({"data": {"values": marks},
                       "mark": {"type": "rule", "color": PAL["muted"]},
                       "encoding": {"x": {"field": "c", "type": "temporal"},
                                    "strokeDash": {"field": "dash", "type": "nominal",
                                                   "scale": {"domain": [0, 1],
                                                             "range": [[1, 0], [4, 3]]},
                                                   "legend": None}}})
        layers.append({"data": {"values": marks},
                       "mark": {"type": "text", "align": "right", "baseline": "top", "y": 2,
                                "fontSize": 10.5, "color": PAL["muted"]},
                       "encoding": {"x": {"field": "c", "type": "temporal"}, "text": {"field": "t"}}})
    layers.append(
        {"params": [{"name": "zoomtr", "select": {"type": "interval", "encodings": ["x"]},
                     "bind": "scales"},
                    {"name": "hov", "select": {"type": "point", "on": "mouseover", "nearest": True,
                                               "clear": "mouseout"}}],
         "mark": {"type": "point", "filled": True, "color": PAL["primary"], "cursor": "pointer"},
         "encoding": {"x": x, "y": y,
                      "size": {"condition": {"param": "hov", "empty": False, "value": 140}, "value": 34},
                      "tooltip": [{"field": "Tgl", "title": "Tanggal"},
                                  {"field": "Sesi", "title": "Sesi"},
                                  {"field": "Rata", "title": "Rata-rata (%)", "format": ".1f"},
                                  {"field": "Min", "title": "Terendah (%)", "format": ".1f"},
                                  {"field": "Maks", "title": "Tertinggi (%)", "format": ".1f"},
                                  {"field": "N", "title": "Jumlah pemain"}]}})
    return d, {"height": 260, "layer": layers}


def load_vs_team_chart(r: pd.Series, session: pd.DataFrame, metrics: list[str]):
    rows = []
    for m in metrics:
        team = session[m].astype(float).mean()
        if pd.notna(r.get(m)) and pd.notna(team) and team > 0:
            rows.append({"Metrik": LOAD_LABELS.get(m, m), "Persen": 100 * float(r[m]) / team,
                         "Pemain": float(r[m]), "Tim": float(team)})
    d = pd.DataFrame(rows)
    if d.empty:
        return None
    d["Label"] = [f"{v:.0f}%" for v in d["Persen"]]
    xmax = max(200.0, float(d["Persen"].max()) * 1.15)
    y = {"field": "Metrik", "type": "nominal", "sort": list(d["Metrik"]), "title": None,
         "scale": {"paddingInner": 0.35}, "axis": {"labelLimit": 220, "ticks": False, "domain": False}}
    x = {"field": "Persen", "type": "quantitative", "scale": {"domain": [0, xmax]},
         "title": "% dari rata-rata tim pada sesi ini (100 = rata-rata)", "axis": {"gridDash": [2, 3]}}
    spec = {"height": 30 * len(d) + 30, "layer": [
        {"params": [_hover()],
         "mark": {"type": "bar", "cornerRadiusEnd": 4, "color": PAL["primary"], "cursor": "pointer"},
         "encoding": {"y": y, "x": x,
                      "opacity": {"condition": {"param": "hov", "empty": True, "value": 1}, "value": 0.45},
                      "tooltip": [{"field": "Metrik", "title": "Metrik"},
                                  {"field": "Pemain", "title": "Pemain", "format": ",.1f"},
                                  {"field": "Tim", "title": "Rata-rata tim", "format": ",.1f"},
                                  {"field": "Label", "title": "% dari rata-rata tim"}]}},
        {"mark": {"type": "text", "align": "left", "dx": 5, "fontSize": 11, "color": PAL["ink2"]},
         "encoding": {"y": y, "x": x, "text": {"field": "Label"}}},
        {"data": {"values": [{"v": 100}]},
         "mark": {"type": "rule", "strokeDash": [4, 3], "color": PAL["muted"]},
         "encoding": {"x": {"field": "v", "type": "quantitative"}}},
    ]}
    return d, spec


# =============================================================================
# Dialog (modal)
# =============================================================================
@_dialog("Detail pemain", width="large")
def player_dialog(player: str, date_s: str | None, full: pd.DataFrame, cutoff) -> None:
    th = fs.STATUS_THRESHOLDS
    has_date = "date" in full.columns and full["date"].notna().any()
    rows = full[full["player"].astype(str) == str(player)]
    if rows.empty:
        st.info("Data pemain ini tidak ditemukan pada data yang sedang dipilih.",
                icon=":material/info:")
        return
    if has_date:
        rows = rows.sort_values("date")
        same = rows[rows["date"] == pd.Timestamp(date_s)] if date_s else rows.iloc[0:0]
        r = (same if len(same) else rows).iloc[-1]
        session = full[full["date"] == r["date"]]
    else:
        r, session = rows.iloc[-1], full
    color = STATUS_COLOR[r["status"]]
    pct = float(r["stamina_pred"])
    meta = []
    if pd.notna(r.get("date")):
        meta.append(fs.format_tanggal(r["date"]))
    if pd.notna(r.get("session_type")) and str(r.get("session_type")) not in ("", "nan"):
        meta.append(f"Sesi {html.escape(str(r['session_type']))}")
    if "position" in r.index and pd.notna(r.get("position")):
        cat = FM.CATEGORIES.get(r.get("pos_cat"), "kategori tidak dikenali") \
            if isinstance(r.get("pos_cat"), str) else "kategori tidak dikenali"
        meta.append(f"Posisi {html.escape(str(r['position']))} ({cat})")
    if isinstance(r.get("player_name"), str) and r.get("player_name") not in ("", "nan"):
        meta.insert(0, html.escape(r["player_name"]))
    if isinstance(r.get("match_id"), str) and r.get("match_id"):
        meta.append(f"Pertandingan {html.escape(r['match_id'])}")
    if isinstance(r.get("formation_raw"), str) and r.get("formation_raw"):
        meta.append(f"Formasi tercatat {html.escape(r['formation_raw'])}")
    notches = "".join(f'<div class="fs-notch" style="left:calc({v}% - 1px)"></div>' for v in th.values())
    st.markdown(
        f'<div class="fs-detail" style="--c:{color}">'
        f'<span class="fs-pct">{pct:.0f}<small>%</small></span>'
        f'<div class="fs-detail-body"><div class="fs-detail-name">{html.escape(str(player))}</div>'
        f'<div class="fs-detail-meta">{" · ".join(meta)}</div>'
        f'<div class="fs-bar"><div class="fs-fill" style="width:{pct:.1f}%"></div>{notches}</div></div>'
        f'<span class="fs-pill"><b>{STATUS_ICON[r["status"]]}</b>{STATUS_TEXT[r["status"]]}</span></div>',
        unsafe_allow_html=True)

    rank = int((session["stamina_pred"] < pct).sum()) + 1
    dur = f"{r['total_duration']:.0f} menit" if pd.notna(r.get("total_duration")) else "–"
    facts = [("Durasi sesi", dur), ("Status", STATUS_TEXT[r["status"]]),
             ("Urutan di sesi", f"{rank} dari {len(session)}"),
             ("Batas status", f"Siap ≥ {th['SIAP']}%, Evaluasi < {th['PANTAU']}%")]
    st.markdown('<div class="fs-kv is-4">' + "".join(
        f'<div><span>{k}</span><b>{v}</b></div>' for k, v in facts) + "</div>",
        unsafe_allow_html=True)

    loads = [c for c in LOAD_LABELS if c != "total_duration" and c in full.columns
             and pd.notna(r.get(c))]
    tabs = []
    if loads:
        tabs += ["Beban sesi", "Dibanding tim"]
    if has_date and rows["date"].nunique() > 1:
        tabs.append("Tren estimasi")
    if not tabs:
        return
    panes = dict(zip(tabs, st.tabs(tabs)))
    if loads:
        with panes["Beban sesi"]:
            cells = []
            for c in loads:
                team = session[c].astype(float).mean()
                if pd.notna(team) and team > 0:
                    d = 100 * (float(r[c]) - team) / team
                    delta = f'<em class="{"up" if d >= 0 else "down"}">{d:+.0f}% vs tim</em>'
                else:
                    delta = ""
                tip = html.escape(LOAD_HELP.get(c, ""), quote=True)
                cells.append(f'<div title="{tip}"><span>{LOAD_LABELS[c]}</span>'
                             f'<b>{fmt_num(r[c])}</b>{delta}</div>')
            st.markdown(f'<div class="fs-kv is-4">{"".join(cells)}</div>', unsafe_allow_html=True)
            st.caption("Persentase = selisih terhadap rata-rata tim pada tanggal yang sama. "
                       "Arahkan kursor ke metrik untuk penjelasannya.")
        with panes["Dibanding tim"]:
            chart = load_vs_team_chart(r, session, loads)
            if chart is not None:
                show_fig(chart)
    if "Tren estimasi" in panes:
        with panes["Tren estimasi"]:
            show_fig(history_chart(rows, cutoff, highlight=r["date"]))


@_dialog("Daftar pemain", width="large")
def status_dialog(kind: str, board: pd.DataFrame, filter_key: str) -> None:
    th = fs.STATUS_THRESHOLDS
    if kind == "AVG":
        st.markdown(f"### Rata-rata estimasi {board['stamina_pred'].mean():.0f}%")
        st.caption(f"{len(board)} pemain pada sesi yang dipilih, diurutkan dari estimasi terendah.")
        show_fig(distribution_chart(board))
        rows = board
    else:
        rows = board[board["status"] == kind]
        st.markdown(f"### {STATUS_TEXT[kind]}: {len(rows)} pemain")
        st.caption({"EVALUASI": f"Estimasi stamina < {th['PANTAU']}%: beban tinggi, "
                                "perlu dicek pelatih/tim medis",
                    "PANTAU": f"Stamina {th['PANTAU']}–{th['SIAP'] - 1}%",
                    "SIAP": f"Stamina ≥ {th['SIAP']}%"}[kind])
    if rows.empty:
        empty_state("Tidak ada pemain di kategori ini",
                    "Pada sesi yang dipilih tidak ada pemain dengan status ini. "
                    "Coba pilih tanggal sesi lain.", small=True)
        return
    table, cfgs = player_table(rows.sort_values("stamina_pred"))
    st.dataframe(table, hide_index=True, width="stretch", column_config=cfgs)
    if kind != "AVG":
        if st.button(f"Tampilkan hanya status {STATUS_TEXT[kind]}", type="primary",
                     icon=":material/filter_list:", on_click=_set_state, args=(filter_key, kind)):
            st.rerun()


# =============================================================================
# Stamina Board
# =============================================================================
STATUS_FILTERS = ["Semua", "EVALUASI", "PANTAU", "SIAP"]


def board_context(board: pd.DataFrame, key_prefix: str, title_note: str = "", *,
                  full: pd.DataFrame | None = None, cutoff=None, prefix: str = "b",
                  selected_date=None, meta: pd.DataFrame | None = None,
                  has_formation_col: bool = False, show_name: bool = False) -> dict:
    """Siapkan data satu sesi + status filter (filter dibaca dari session_state, jadi
    berlaku sama di Stamina Board, Lapangan, dan Analisis)."""
    board = attach_meta(with_status(board), meta).sort_values("stamina_pred")
    full = attach_meta(with_status(full), meta) if full is not None else board
    fkey, qkey, pkey = (keep(f"{prefix}_status", "Semua"), keep(f"{prefix}_q", ""),
                        keep(f"{prefix}_pos", []))
    if st.session_state.get(fkey) not in STATUS_FILTERS:
        st.session_state[fkey] = "Semua"
    cats_here = [c for c in FM.CATEGORY_ORDER if (board["pos_cat"] == c).any()]
    if not isinstance(st.session_state.get(pkey), list) or \
            any(c not in cats_here for c in st.session_state[pkey]):
        st.session_state[pkey] = []
    ctx = {"board": board, "full": full, "key_prefix": key_prefix, "tag": _k(key_prefix),
           "note": title_note, "cutoff": cutoff, "prefix": prefix, "selected_date": selected_date,
           "has_formation_col": has_formation_col, "show_name": show_name,
           "fkey": fkey, "qkey": qkey, "pkey": pkey, "cats": cats_here, "pending": None}
    _apply_filters(ctx)
    return ctx


def _apply_filters(ctx: dict) -> pd.DataFrame:
    board = ctx["board"]
    view = board
    q = st.session_state.get(ctx["qkey"]) or ""
    status_f = st.session_state.get(ctx["fkey"]) or "Semua"
    pos_f = st.session_state.get(ctx["pkey"]) or []
    if q and "player" in view.columns:
        view = view[view["player"].astype(str).str.contains(q.strip(), case=False, regex=False)]
    if status_f != "Semua":
        view = view[view["status"] == status_f]
    if pos_f:
        view = view[view["pos_cat"].isin(pos_f)]
    ctx["view"] = view
    ctx["active_ids"] = set(view["player"].astype(str)) if "player" in view.columns else set()
    return view


def filter_popover(ctx: dict, col) -> None:
    """Pencarian + filter status + filter posisi dalam satu popover (hemat tempat)."""
    n_on = sum([bool(st.session_state.get(ctx["qkey"])),
                (st.session_state.get(ctx["fkey"]) or "Semua") != "Semua",
                bool(st.session_state.get(ctx["pkey"]))])
    with col.popover(f"Filter ({n_on})" if n_on else "Filter", icon=":material/filter_list:",
                     width="stretch"):
        st.text_input("Cari pemain", key=ctx["qkey"], placeholder="Ketik ID pemain, mis. P003",
                      help="Mencari berdasarkan Player ID. Tekan Enter untuk menerapkan.")
        st.segmented_control(
            "Status", STATUS_FILTERS, key=ctx["fkey"],
            format_func=lambda k: k if k == "Semua" else STATUS_TEXT[k])
        if ctx["cats"]:
            st.pills("Posisi", ctx["cats"], selection_mode="multi", key=ctx["pkey"],
                     format_func=FM.CATEGORIES.get,
                     help="Kategori posisi asli dataset. Kosongkan untuk menampilkan semua.")
        st.button("Hapus semua filter", icon=":material/filter_alt_off:", key=f"{ctx['prefix']}_clear",
                  width="stretch", disabled=not n_on,
                  on_click=lambda: (_set_state(ctx["fkey"], "Semua"), _set_state(ctx["qkey"], ""),
                                    _set_state(ctx["pkey"], [])))
    _apply_filters(ctx)


def export_popover(ctx: dict, col) -> None:
    board, th = ctx["board"], fs.STATUS_THRESHOLDS
    table, cfgs = player_table(board)
    with col.popover("Ekspor", icon=":material/download:", width="stretch"):
        if st.button("Lihat sebagai tabel", icon=":material/table_rows:", key=f"{ctx['prefix']}_tblbtn",
                     width="stretch"):
            ctx["pending"] = ("table", None)
        st.download_button("Unduh CSV", table.to_csv(index=False).encode("utf-8"),
                           file_name=f"prediksi_stamina_{ctx['key_prefix']}.csv", mime="text/csv",
                           key=f"csv_{ctx['key_prefix']}", width="stretch", icon=":material/description:")
        st.download_button("Unduh gambar PNG",
                           board_png(board, ctx["note"] or "", json.dumps(th, sort_keys=True)),
                           file_name=f"stamina_board_{ctx['key_prefix']}.png", mime="image/png",
                           key=f"png_{ctx['key_prefix']}", width="stretch", icon=":material/image:")


def stat_strip(ctx: dict) -> None:
    """Empat sel statistik dalam satu panel; klik sel → popup daftar pemain."""
    board, prefix = ctx["board"], ctx["prefix"]
    status_f = st.session_state.get(ctx["fkey"]) or "Semua"
    with st.container(key=f"fsstrip_{prefix}"):
        cols = st.columns(4, gap=None)
        for col, kind in zip(cols, ["EVALUASI", "PANTAU", "SIAP", "AVG"]):
            with col:
                with st.container(key=f"fsclick_{prefix}_stat_{kind}"):
                    st.markdown(stat_html(kind, board, active=status_f == kind), unsafe_allow_html=True)
                    label = "rata-rata estimasi" if kind == "AVG" else STATUS_TEXT[kind]
                    if st.button(f"Lihat daftar {label}", key=f"fsbtn_{prefix}_stat_{kind}"):
                        ctx["pending"] = ("status", kind)
    # Disclaimer lengkap selalu terlihat di kaki sidebar; di sini cukup ringkas + tooltip.
    st.caption((f"{ctx['note']}. " if ctx["note"] else "") + "Estimasi berbasis beban sesi, bukan "
               "alat diagnosis medis.", help=fs.DISCLAIMER)


def view_cards(ctx: dict) -> None:
    th, view, board, prefix, tag = (fs.STATUS_THRESHOLDS, ctx["view"], ctx["board"],
                                     ctx["prefix"], ctx["tag"])
    if view.empty:
        empty_state("Tidak ada pemain yang cocok",
                    "Filter atau kata kunci pencarian tidak cocok dengan pemain mana pun di sesi "
                    "ini. Buka <b>Filter</b> lalu pilih <b>Hapus semua filter</b>.", small=True)
        return
    rows = list(view.iterrows())
    per_row = 6
    with st.container(key=f"fsgrid_{prefix}"):
        for start in range(0, len(rows), per_row):
            cols = st.columns(per_row, gap="small")
            for j, (_, r) in enumerate(rows[start:start + per_row]):
                i = start + j
                with cols[j]:
                    with st.container(key=f"fsclick_{prefix}_card_{tag}_{i}"):
                        st.markdown(card_html(r, th, i), unsafe_allow_html=True)
                        if st.button(f"Detail {r.get('player', i)}",
                                     key=f"fsbtn_{prefix}_card_{tag}_{i}"):
                            ctx["pending"] = ("player", str(r.get("player", "")))
    st.caption(f"{len(view)} dari {len(board)} pemain, urut dari estimasi terendah. "
               "Klik kartu untuk detail pemain.")


def view_pitch(ctx: dict) -> None:
    board = ctx["board"]
    if "player" not in board.columns or not len(board):
        empty_state("Lapangan belum bisa digambar", "Butuh kolom pemain pada sesi ini.", small=True)
        return
    pick = render_pitch(board, ctx["active_ids"], ctx["prefix"], ctx["tag"], ctx["show_name"],
                        ctx["has_formation_col"])
    if pick:
        ctx["pending"] = ("player", pick)


def view_analysis(ctx: dict) -> None:
    board, view, full, prefix, tag = ctx["board"], ctx["view"], ctx["full"], ctx["prefix"], ctx["tag"]
    part = sub_nav(f"{prefix}_anaview", {"sesi": "Sebaran sesi", "beban": "Beban per pemain",
                                         "tren": "Tren & riwayat"})
    if part == "sesi":
        a1, a2 = st.columns(2)
        with a1.container(border=True):
            st.markdown("**Distribusi estimasi stamina**",
                        help="Jumlah pemain per rentang 10% pada sesi ini, diwarnai menurut status.")
            show_fig(distribution_chart(board))
        with a2.container(border=True):
            st.markdown("**Volume vs intensitas**",
                        help="Volume = jarak total; intensitas = jarak per menit. Pemain di kanan atas "
                             "menjalani sesi yang panjang sekaligus intens. Scroll untuk zoom.")
            if {"total_distance", "total_duration"} <= set(view.columns) and view["total_distance"].notna().any():
                show_fig(volume_intensity_chart(view))
            else:
                empty_state("Data belum cukup", "Butuh kolom jarak total dan durasi yang terpetakan, "
                            "serta minimal satu pemain pada filter saat ini.", small=True)
        return
    if part == "beban":
        with st.container(border=True):
            avail = [m for m in CHART_LOAD_METRICS if m in view.columns and view[m].notna().any()]
            h1, h2 = st.columns([3, 1], vertical_alignment="center")
            h1.markdown("**Perbandingan beban antar pemain**",
                        help="Klik batang untuk membuka detail pemain.")
            if avail and "player" in view.columns:
                mkey = keep(f"{prefix}_loadmetric", avail[0])
                if st.session_state.get(mkey) not in avail:
                    st.session_state[mkey] = avail[0]
                metric = h2.selectbox("Metrik beban", avail, format_func=lambda m: LOAD_LABELS.get(m, m),
                                      key=mkey, label_visibility="collapsed")
                ev2 = show_chart(load_bar_chart(view, metric), key=f"{prefix}_load_{tag}_{metric}",
                                 select=True)
                pick2 = new_pick(ev2, f"_pick_{prefix}_load")
                if pick2:
                    ctx["pending"] = ("player", pick2)
            else:
                empty_state("Data belum cukup", "Tidak ada metrik beban yang terisi untuk pemain "
                            "pada filter saat ini.", small=True)
        return
    t1, t2 = st.columns(2)
    with t1.container(border=True):
        st.markdown("**Tren estimasi stamina tim**",
                    help="Garis = rata-rata tim per tanggal; pita = rentang terendah–tertinggi. "
                         "Garis putus-putus = sesi yang sedang dipilih. Scroll untuk zoom.")
        if "date" in full.columns and full["date"].nunique() > 1:
            show_fig(trend_chart(full, ctx["cutoff"], ctx["selected_date"]))
        else:
            empty_state("Belum ada tren", "Butuh data dari lebih dari satu tanggal sesi.", small=True)
    with t2.container(border=True):
        if "player" in full.columns and "date" in full.columns and full["date"].nunique() > 1:
            players = sorted(full["player"].dropna().astype(str).unique())
            lowest = str(board["player"].iat[0]) if len(board) else players[0]
            hkey = keep(f"{prefix}_hist_player", lowest)
            if st.session_state.get(hkey) not in players:
                st.session_state[hkey] = lowest
            h1, h2 = st.columns([3, 2], vertical_alignment="center")
            h1.markdown("**Riwayat stamina pemain**",
                        help="Titik = 1 sesi, warna = status. Sesi sebelum garis vertikal dipakai "
                             "untuk melatih model.")
            p = h2.selectbox("Pemain", players, key=hkey, label_visibility="collapsed")
            hist = full[full["player"].astype(str) == p].sort_values("date")
            show_fig(history_chart(hist, ctx["cutoff"], highlight=ctx["selected_date"]))
        else:
            empty_state("Belum ada riwayat", "Butuh kolom pemain dan lebih dari satu tanggal sesi.",
                        small=True)


@_dialog("Tabel estimasi stamina", width="large")
def table_dialog(board: pd.DataFrame) -> None:
    table, cfgs = player_table(board)
    st.dataframe(table, hide_index=True, width="stretch", column_config=cfgs, height=420)


def open_pending(ctx: dict) -> None:
    """Satu dialog per run (Streamlit hanya mengizinkan satu modal terbuka)."""
    if ctx["pending"] is None:
        return
    kind, val = ctx["pending"]
    if kind == "status":
        status_dialog(val, ctx["board"], ctx["fkey"])
    elif kind == "table":
        table_dialog(ctx["board"])
    else:
        sel = ctx["selected_date"]
        sel_s = pd.Timestamp(sel).strftime("%Y-%m-%d") if sel is not None else None
        player_dialog(val, sel_s, ctx["full"], ctx["cutoff"])


# ---- grafik lain (Training & Pertandingan Berikutnya) ---------------------------------
def importance_chart(importance: pd.Series, top: int = 12):
    imp = importance.head(top)
    d = pd.DataFrame({"Fitur": [FEATURE_LABELS.get(f, f) for f in imp.index],
                      "Nilai": imp.clip(lower=0).to_numpy(dtype=float),
                      "Label": [f"{v:.2f}" for v in imp]})
    xmax = max(float(d["Nilai"].max()), 1e-9) * 1.15
    y = {"field": "Fitur", "type": "nominal", "sort": list(d["Fitur"]), "title": None,
         "scale": {"paddingInner": 0.35},
         "axis": {"labelLimit": 260, "ticks": False, "domain": False}}
    x = {"field": "Nilai", "type": "quantitative", "axis": None, "scale": {"domain": [0, xmax]}}
    spec = {"height": 26 * len(d) + 10, "layer": [
        {"params": [_hover()],
         "mark": {"type": "bar", "cornerRadiusEnd": 4, "cursor": "pointer"},
         "encoding": {"y": y, "x": x, "color": {"value": PAL["primary"]},
                      "opacity": {"condition": {"param": "hov", "empty": True, "value": 1},
                                  "value": 0.4},
                      "tooltip": [{"field": "Fitur", "title": "Fitur"},
                                  {"field": "Label", "title": "Kenaikan MAE (poin%)"}]}},
        {"mark": {"type": "text", "align": "left", "dx": 5, "fontSize": 11, "color": PAL["ink2"]},
         "encoding": {"y": y, "x": x, "text": {"field": "Label"}}},
    ]}
    return d, spec


def history_chart(hist: pd.DataFrame, cutoff, highlight=None):
    th = fs.STATUS_THRESHOLDS
    d = pd.DataFrame({"Tanggal": pd.to_datetime(hist["date"]).to_numpy(),
                      "Stamina": hist["stamina_pred"].astype(float).to_numpy(),
                      "Status": [STATUS_TEXT[s] for s in hist["status"]],
                      "Tgl": [fs.format_tanggal(t) for t in hist["date"]]})
    x = {"field": "Tanggal", "type": "temporal", "title": None, "axis": _date_axis()}
    y = {"field": "Stamina", "type": "quantitative", "title": None,
         "scale": {"domain": [0, 108], "nice": False},
         "axis": {"values": [0, 25, 50, 75, 100], "gridDash": [2, 3]}}
    lines = [{"v": th["SIAP"], "t": f" Siap ≥{th['SIAP']}"},
             {"v": th["PANTAU"], "t": f" Evaluasi <{th['PANTAU']}"}]
    layers = [
        {"data": {"values": lines}, "mark": {"type": "rule", "strokeDash": [3, 3],
                                              "color": PAL["muted"], "opacity": 0.7},
         "encoding": {"y": {"field": "v", "type": "quantitative"}}},
        {"data": {"values": lines}, "mark": {"type": "text", "align": "left", "baseline": "bottom",
                                              "x": 2, "dy": -3, "fontSize": 10.5,
                                              "color": PAL["muted"]},
         "encoding": {"y": {"field": "v", "type": "quantitative"}, "text": {"field": "t"}}},
    ]
    if cutoff is not None:
        cut = [{"c": pd.Timestamp(cutoff).strftime("%Y-%m-%d"), "t": "← data latih  "}]
        layers += [
            {"data": {"values": cut}, "mark": {"type": "rule", "color": PAL["muted"]},
             "encoding": {"x": {"field": "c", "type": "temporal"}}},
            {"data": {"values": cut}, "mark": {"type": "text", "align": "right", "baseline": "top",
                                                "y": 2, "fontSize": 10.5, "color": PAL["muted"]},
             "encoding": {"x": {"field": "c", "type": "temporal"}, "text": {"field": "t"}}},
        ]
    if highlight is not None:
        layers.append({"data": {"values": [{"c": pd.Timestamp(highlight).strftime("%Y-%m-%d")}]},
                       "mark": {"type": "rule", "strokeDash": [4, 3], "color": PAL["primary"]},
                       "encoding": {"x": {"field": "c", "type": "temporal"}}})
    layers += [
        {"mark": {"type": "line", "color": PAL["primary"], "strokeWidth": 2.2,
                  "interpolate": "monotone"},
         "encoding": {"x": x, "y": y}},
        {"params": [{"name": "zoom", "select": {"type": "interval", "encodings": ["x"]},
                     "bind": "scales"},
                    {"name": "hov", "select": {"type": "point", "on": "mouseover",
                                               "nearest": True, "clear": "mouseout"}}],
         "mark": {"type": "point", "filled": True, "opacity": 1, "stroke": PAL["surface"],
                  "strokeWidth": 1.5, "cursor": "pointer"},
         "encoding": {"x": x, "y": y,
                      "color": {"field": "Status", "type": "nominal", "scale": _status_scale(),
                                "legend": None},
                      "size": {"condition": {"param": "hov", "empty": False, "value": 170},
                               "value": 60},
                      "tooltip": [{"field": "Tgl", "title": "Tanggal"},
                                  {"field": "Stamina", "title": "Estimasi stamina (%)",
                                   "format": ".1f"},
                                  {"field": "Status", "title": "Status"}]}},
    ]
    return d, {"height": 300, "layer": layers}


def ablation_chart(ab: pd.DataFrame):
    labels = ["Semua fitur", "Tanpa sumber langsung", "Tanpa sumber + proksi"][:len(ab)]
    vals = ab["R²"].fillna(0).clip(lower=0).to_numpy(dtype=float)
    d = pd.DataFrame({"Skenario": labels, "R2": vals, "Label": [f"{v:.2f}" for v in vals]})
    y = {"field": "Skenario", "type": "nominal", "sort": labels, "title": None,
         "scale": {"paddingInner": 0.35}, "axis": {"labelLimit": 200, "ticks": False, "domain": False}}
    x = {"field": "R2", "type": "quantitative", "axis": None, "scale": {"domain": [0, 1.15]}}
    spec = {"height": 34 * len(d) + 10,
            "title": {"text": "R² data uji", "anchor": "start", "fontSize": 11,
                      "fontWeight": "normal", "color": PAL["muted"]},
            "layer": [
                {"params": [_hover()],
                 "mark": {"type": "bar", "cornerRadiusEnd": 4, "cursor": "pointer"},
                 "encoding": {"y": y, "x": x, "color": {"value": PAL["primary"]},
                              "opacity": {"condition": {"param": "hov", "empty": True, "value": 1},
                                          "value": 0.4},
                              "tooltip": [{"field": "Skenario", "title": "Skenario"},
                                          {"field": "Label", "title": "R²"}]}},
                {"mark": {"type": "text", "align": "left", "dx": 5, "fontSize": 11,
                          "color": PAL["ink2"]},
                 "encoding": {"y": y, "x": x, "text": {"field": "Label"}}},
            ]}
    return d, spec


def next_scatter(test: pd.DataFrame):
    lim = float(np.nanpercentile(np.abs(np.r_[test["target_pct"], test["pred_pct"]]), 99)) * 1.1
    lim = lim if np.isfinite(lim) and lim > 0 else 1.0
    d = pd.DataFrame({"Prediksi": test["pred_pct"].astype(float).to_numpy(),
                      "Aktual": test["target_pct"].astype(float).to_numpy(),
                      "Pemain": test["player"].astype(str).to_numpy(),
                      "Tgl": [fs.format_tanggal(t) for t in test["date"]]})
    x = {"field": "Prediksi", "type": "quantitative", "scale": {"domain": [-lim, lim]},
         "title": "Prediksi (% vs rata-rata pribadi)", "axis": {"gridDash": [2, 3]}}
    y = {"field": "Aktual", "type": "quantitative", "scale": {"domain": [-lim, lim]},
         "title": "Aktual (% vs rata-rata pribadi)", "axis": {"gridDash": [2, 3]}}
    zero = [{"z": 0}]
    layers = [
        {"data": {"values": zero}, "mark": {"type": "rule", "color": PAL["muted"], "opacity": 0.5},
         "encoding": {"x": {"field": "z", "type": "quantitative"}}},
        {"data": {"values": zero}, "mark": {"type": "rule", "color": PAL["muted"], "opacity": 0.5},
         "encoding": {"y": {"field": "z", "type": "quantitative"}}},
        {"data": {"values": [{"Prediksi": -lim, "Aktual": -lim}, {"Prediksi": lim, "Aktual": lim}]},
         "mark": {"type": "line", "strokeDash": [4, 4], "color": PAL["muted"]},
         "encoding": {"x": x, "y": y}},
        {"data": {"values": [{"Prediksi": lim * 0.95, "Aktual": -lim * 0.92,
                              "t": "garis putus-putus = prediksi sempurna"}]},
         "mark": {"type": "text", "align": "right", "baseline": "bottom", "fontSize": 10,
                  "color": PAL["muted"]},
         "encoding": {"x": x, "y": y, "text": {"field": "t"}}},
        {"params": [{"name": "zoom", "select": "interval", "bind": "scales"},
                    {"name": "hov", "select": {"type": "point", "on": "mouseover",
                                               "nearest": True, "clear": "mouseout"}}],
         "mark": {"type": "circle", "color": PAL["primary"], "cursor": "pointer"},
         "encoding": {"x": x, "y": y,
                      "size": {"condition": {"param": "hov", "empty": False, "value": 120},
                               "value": 22},
                      "opacity": {"condition": {"param": "hov", "empty": False, "value": 1},
                                  "value": 0.5},
                      "tooltip": [{"field": "Pemain", "title": "Pemain"},
                                  {"field": "Tgl", "title": "Tanggal"},
                                  {"field": "Prediksi", "title": "Prediksi (%)", "format": ".1f"},
                                  {"field": "Aktual", "title": "Aktual (%)", "format": ".1f"}]}},
    ]
    return d, {"height": 340, "layer": layers}


# =============================================================================
# NAVIGASI
# =============================================================================
# (id, label, ikon Material, grup). Setiap bagian digambar sendiri supaya muat satu layar.
NAV = [
    ("data", "Data", "database", "Persiapan"),
    ("kolom", "Pemetaan kolom", "view_column", "Persiapan"),
    ("setelan", "Pengaturan model", "tune", "Persiapan"),
    ("training", "Training", "model_training", "Persiapan"),
    ("board", "Stamina board", "battery_horiz_075", "Hasil"),
    ("lapangan", "Lapangan", "sports_soccer", "Hasil"),
    ("analisis", "Analisis sesi", "bar_chart", "Hasil"),
    ("next", "Pertandingan berikutnya", "event_upcoming", "Hasil"),
    ("saved", "Model tersimpan", "inventory_2", "Lainnya"),
    ("help", "Panduan", "menu_book", "Lainnya"),
]
NAV_IDS = [n[0] for n in NAV]
if setting("nav", "data") not in NAV_IDS:
    st.session_state["nav"] = "data"
NAV_NOW = st.session_state["nav"]


def go(section: str) -> None:
    st.session_state["nav"] = section
    st.session_state["_nav_clicked"] = st.session_state.get("_nav_clicked", 0) + 1


def close_sidebar_on_mobile() -> None:
    """Di HP, sidebar menutupi seluruh layar. Setelah memilih menu, tutup otomatis
    (seperti navigasi bawaan Streamlit). Di laptop tidak ada efeknya."""
    n = st.session_state.get("_nav_clicked", 0)
    if not n or st.session_state.get("_nav_closed") == n:
        return
    st.session_state["_nav_closed"] = n
    js = ("<script>(function(){var w=window.parent&&window.parent.document?window.parent:window;"
          "if(w.innerWidth>=768)return;var d=w.document;"
          "var b=d.querySelector('[data-testid=stSidebarCollapseButton] button');"
          f"if(b)b.click();}})();/*{n}*/</script>")
    try:
        st.html(js, unsafe_allow_javascript=True)
    except TypeError:   # Streamlit lama tanpa opsi ini
        import streamlit.components.v1 as components
        components.html(js, height=0)


def page_header(title: str, desc: str, right: list[float] | None = None) -> list:
    """Judul bagian + deskripsi singkat; kolom di kanan untuk kontrol (tanggal, filter, …)."""
    cols = st.columns([4.2] + right, vertical_alignment="bottom") if right else [st.container()]
    cols[0].markdown(f'<div class="fs-head"><div><div class="fs-title">{html.escape(title)}</div>'
                     f'<p>{desc}</p></div></div>', unsafe_allow_html=True)
    return cols[1:]


def sub_nav(key: str, options: dict, default: str | None = None) -> str:
    """Sub-bagian di dalam satu halaman (pengganti scroll panjang)."""
    k = keep(key, default or next(iter(options)))
    if st.session_state.get(k) not in options:
        st.session_state[k] = default or next(iter(options))
    with st.container(key=f"sub_{key}"):
        val = st.segmented_control(key, list(options), key=k, format_func=options.get,
                                   label_visibility="collapsed")
    return val or default or next(iter(options))


# =============================================================================
# SUMBER DATA (disimpan di session_state supaya file tidak hilang saat pindah bagian)
# =============================================================================
def _on_upload() -> None:
    f = st.session_state.get("up_file")
    if f is not None:
        st.session_state["_upload"] = (f.name, f.getvalue())
        st.session_state["_upload_toast"] = True


if setting("source", "Data demo") not in ("Data demo", "Upload file"):
    st.session_state["source"] = "Data demo"
source = st.session_state["source"]
raw, data_id, data_name, upload_error = None, None, None, None
if source == "Upload file":
    up = st.session_state.get("_upload")
    if up is not None:
        try:
            raw = load_uploaded(up[0], up[1])
            data_id, data_name = hashlib.md5(up[1]).hexdigest()[:10], up[0]
            if st.session_state.pop("_upload_toast", False):
                st.toast(f"File berhasil diunggah: {up[0]} ({len(raw):,} baris)".replace(",", "."),
                         icon=":material/check_circle:")
        except Exception as e:  # noqa: BLE001
            upload_error = str(e)
else:
    raw, data_id, data_name = load_demo(), "demo", "Data demo (22 pemain, 10 minggu)"

# =============================================================================
# SIDEBAR — hanya merek, navigasi, dan tema
# =============================================================================
with st.sidebar:
    st.markdown(f'<div class="fs-brand">{BRAND_SVG}<span>FatigueSense</span></div>',
                unsafe_allow_html=True)
    last_group = None
    for sid, label, icon, group in NAV:
        if group != last_group:
            st.markdown(f'<div class="fs-navgroup">{group}</div>', unsafe_allow_html=True)
            last_group = group
        st.button(label, icon=f":material/{icon}:", key=f"nav_{sid}", width="stretch",
                  type="primary" if sid == NAV_NOW else "tertiary", on_click=go, args=(sid,))
    st.divider()
    chip = (f'<span class="fs-chip"><i></i>{html.escape(data_name)}</span>' if raw is not None
            else '<span class="fs-chip is-off"><i></i>Belum ada data</span>')
    st.markdown(chip, unsafe_allow_html=True)
    st.toggle("Mode gelap", key="dark_mode", help="Berlaku untuk seluruh aplikasi.")
    st.markdown(f'<div class="fs-side-foot">{fs.DISCLAIMER}</div>', unsafe_allow_html=True)
    close_sidebar_on_mobile()


def need_data() -> bool:
    """Tampilkan ajakan memilih data jika belum ada. True = halaman boleh lanjut."""
    if raw is not None:
        return True
    empty_state("Belum ada data",
                "Pilih <b>Data demo</b> atau upload file export tracker di bagian <b>Data</b>: "
                "1 baris = 1 pemain × 1 sesi.")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("Pakai data demo", type="primary", icon=":material/play_arrow:", width="stretch",
              on_click=_set_state, args=("source", "Data demo"))
    c2.button("Buka bagian Data", icon=":material/database:", width="stretch", on_click=go,
              args=("data",))
    return False


# =============================================================================
# PENGATURAN (dibaca setiap run, digambar hanya di bagian Pengaturan model)
# =============================================================================
model_choice = setting("set_model", "auto")
scaler = setting("set_scaler", "standard")
speed = setting("set_speed", "cepat")
w_load = setting("set_w_load", 0.30)
w_hr = setting("set_w_hr", 0.30)
w_dist = setting("set_w_dist", 0.25)
w_mech = setting("set_w_mech", 0.15)
indiv = setting("set_indiv", 0.5)
acwr_pen = setting("set_acwr_pen", 0.15)
pantau, siap = setting("set_thr", (40, 70))
dayfirst = setting("set_dayfirst", True)
decimal_comma = setting("set_decimal_comma", False)
duration_unit = setting("set_duration_unit", "minutes")
anon = setting("set_anon", True)


def collect_mapping(raw: pd.DataFrame, data_id: str) -> dict:
    """Baca pemetaan kolom dari session_state (nilai awal = cocok otomatis dari preset)."""
    preset_keys = list(fs.PRESETS)
    pkey = keep(f"preset_{data_id}", fs.detect_preset(raw.columns))
    if st.session_state[pkey] not in preset_keys:
        st.session_state[pkey] = preset_keys[0]
    preset = st.session_state[pkey]
    pr = fs.PRESETS[preset]
    options = [NONE_OPT] + [str(c) for c in raw.columns]

    def _val(internal: str, header: str | None) -> str | None:
        match = auto_match(raw.columns, header)
        k = keep(f"map_{internal}_{data_id}_{preset}", str(match) if match is not None else NONE_OPT)
        if st.session_state[k] not in options:
            st.session_state[k] = NONE_OPT
        v = st.session_state[k]
        return None if v == NONE_OPT else v

    id_cols = {i: _val(i, pr["id_columns"].get(i)) for i in ID_LABELS}
    column_map = {i: _val(i, pr["column_map"].get(i)) for feats in FEATURE_GROUPS.values() for i in feats}
    use_acwr = setting(f"acwr_{data_id}_{preset}", pr["use_acwr"])
    used = [v for v in list(id_cols.values()) + list(column_map.values()) if v]

    label_opts = [NONE_OPT] + [o for o in options[1:] if o not in used]
    lk = keep(f"label_{data_id}", NONE_OPT)
    if st.session_state[lk] not in label_opts:
        st.session_state[lk] = NONE_OPT
    label_col = st.session_state[lk]
    ltk = keep(f"labeltype_{data_id}", next(iter(fs.LABEL_TYPES)))
    if st.session_state[ltk] not in fs.LABEL_TYPES:
        st.session_state[ltk] = next(iter(fs.LABEL_TYPES))
    label_type = st.session_state[ltk]
    label_higher_better = (setting(f"labeldir_{data_id}", True)
                           if label_type.startswith("scale") else True)

    taken = used + ([label_col] if label_col != NONE_OPT else [])
    detected = FM.detect_columns(raw.columns, exclude=taken)
    extra_opts = [NONE_OPT] + [o for o in options[1:] if o not in taken]
    extra_cols = {}
    for kind in ("formation", "match", "name"):
        d = detected.get(kind)
        ek = keep(f"extra_{kind}_{data_id}", d if d in extra_opts else NONE_OPT)
        if st.session_state[ek] not in extra_opts:
            st.session_state[ek] = NONE_OPT
        extra_cols[kind] = None if st.session_state[ek] == NONE_OPT else st.session_state[ek]
    return {"preset": preset, "pkey": pkey, "pr": pr, "options": options, "id_cols": id_cols,
            "column_map": column_map, "use_acwr": use_acwr, "used": used, "label_opts": label_opts,
            "label_col": label_col, "label_type": label_type,
            "label_higher_better": label_higher_better, "extra_cols": extra_cols,
            "extra_opts": extra_opts}


# =============================================================================
# PROSES DATA (setiap run; di-cache)
# =============================================================================
df, feature_cols, label_src, prep_log, prep_error, mp = None, [], None, "", None, None
meta, has_formation_col, show_names, cfg, key_now = None, False, False, None, None
raw_original = raw
if raw is not None:
    mp = collect_mapping(raw, data_id)
    cfg = {
        "column_map": mp["column_map"],
        "id_columns": mp["id_cols"],
        "real_label_column": None if mp["label_col"] == NONE_OPT else mp["label_col"],
        "real_label_type": mp["label_type"],
        "label_weights": {"player_load": w_load, "heart_rate": w_hr,
                          "distance": w_dist, "mechanical": w_mech},
        "individual_weight": indiv,
        "acwr_penalty": acwr_pen,
        "dayfirst": dayfirst,
        "decimal_comma": decimal_comma,
        "duration_unit": duration_unit,
        "thresholds": {"SIAP": siap, "PANTAU": pantau},
        "model": model_choice,
        "scaler": scaler,
        "speed": speed,
        "use_acwr": mp["use_acwr"],
        "label_higher_better": mp["label_higher_better"],
        "anonymize": anon,
    }
    apply_config(cfg)
    key_now = cfg_key(cfg)
    id_cols, extra_cols = mp["id_cols"], mp["extra_cols"]
    # Anonimkan ID pemain (berlaku ke semua proses, tampilan, dan unduhan)
    if anon and id_cols.get("player") and id_cols["player"] in raw.columns:
        raw = anonymize(raw, data_id, id_cols["player"])
    has_formation_col = bool(extra_cols.get("formation"))
    show_names = (not anon) and bool(extra_cols.get("name"))
    meta = build_meta(raw, id_cols.get("player"), id_cols.get("date"), extra_cols, dayfirst,
                      show_names=not anon)
    try:
        with st.spinner("Memproses data…"):
            df, feature_cols, label_src, prep_log = prepare(raw, data_id, key_now, cfg)
    except Exception as e:  # noqa: BLE001
        df, feature_cols, label_src, prep_log, prep_error = None, [], None, "", str(e)

has_date = df is not None and "date" in df.columns and df["date"].notna().any()


@_dialog("Pratinjau data mentah", width="large")
def raw_preview_dialog() -> None:
    st.caption("100 baris pertama, sebelum dibersihkan.")
    st.dataframe(raw_original.head(100), width="stretch", height=440)


@_dialog("Log pembersihan & label", width="large")
def log_dialog(text: str) -> None:
    st.code(text.strip() or "(tidak ada pesan)", language=None, height=440)


# =============================================================================
# BAGIAN: DATA
# =============================================================================
def section_data() -> None:
    page_header("Data", "Pilih sumber data, lalu cek apakah file terbaca dengan benar.")
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    with c1.container(key="sub_source"):
        keep("source", "Data demo")
        st.segmented_control("Sumber data", ["Data demo", "Upload file"], key="source",
                             label_visibility="collapsed")
    if (st.session_state.get("source") or "Data demo") == "Upload file":
        c2.file_uploader("File export tracker (CSV / Excel)", type=["csv", "xlsx", "xls"],
                         key="up_file", on_change=_on_upload,
                         help="1 baris = 1 pemain × 1 sesi (baris total sesi, bukan per drill).")
        up = st.session_state.get("_upload")
        if upload_error:
            st.error(f"Gagal membaca file: {upload_error}. Pastikan formatnya CSV atau Excel.",
                     icon=":material/error:")
        elif up is not None:
            st.caption(f":material/check_circle: File aktif: {up[0]}. Upload file lain untuk "
                       "menggantinya.")
    if raw is None:
        empty_state("Belum ada file",
                    "Upload file export tracker (CSV atau Excel): 1 baris = 1 pemain × 1 sesi. "
                    "Atau pilih <b>Data demo</b> untuk mencoba dengan 22 pemain selama 10 minggu.")
        return

    n_found = sum(1 for v in mp["column_map"].values() if v)
    m = st.columns(4)
    m[0].metric("Baris", f"{len(raw_original):,}".replace(",", "."), border=True)
    m[1].metric("Kolom", raw_original.shape[1], border=True)
    m[2].metric("Fitur tracker terpetakan", f"{n_found}/{len(mp['column_map'])}", border=True,
                help="Diatur di bagian Pemetaan kolom.")
    m[3].metric("Fitur dipakai model", len(feature_cols) if feature_cols else "–", border=True,
                help="Fitur asli + fitur turunan (per menit, rasio, ACWR).")

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.markdown("**Hasil pembersihan**")
        if prep_error:
            st.error(f"Data belum bisa diproses: {prep_error}", icon=":material/error:")
        elif not feature_cols:
            st.error("Tidak ada fitur yang terbaca. Periksa pemetaan kolom.", icon=":material/error:")
        else:
            rows = [("Baris bersih", f"{len(df):,}".replace(",", ".")),
                    ("Pemain", f"{df['player'].nunique()}" if "player" in df else "–")]
            if has_date:
                rows += [("Rentang tanggal", f"{fs.format_tanggal(df['date'].min())} – "
                                             f"{fs.format_tanggal(df['date'].max())}"),
                         ("Hari sesi", f"{df['date'].nunique()}")]
            rows.append(("Label", html.escape(str(label_src))))
            st.markdown("".join(f'<div class="fs-prow"><span>{k}</span><b>{v}</b></div>'
                                for k, v in rows), unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("Pratinjau data mentah", icon=":material/visibility:", width="stretch"):
            raw_preview_dialog()
        if b2.button("Log pembersihan", icon=":material/receipt_long:", width="stretch"):
            log_dialog(prep_log)
    with right.container(border=True):
        st.markdown("**Langkah berikutnya**")
        st.caption(f"Preset terdeteksi: {fs.PRESETS[mp['preset']]['label']}. Cek pemetaan kolom "
                   "jika ada fitur yang belum terbaca, lalu latih model.")
        st.button("Periksa pemetaan kolom", icon=":material/view_column:", width="stretch",
                  on_click=go, args=("kolom",))
        st.button("Lanjut ke Training", icon=":material/model_training:", width="stretch",
                  type="primary", on_click=go, args=("training",),
                  disabled=bool(prep_error or not feature_cols))


# =============================================================================
# BAGIAN: PEMETAAN KOLOM
# =============================================================================
def section_kolom() -> None:
    right = page_header("Pemetaan kolom",
                        "Kolom file dicocokkan otomatis dari preset. Ubah hanya yang keliru; fitur yang "
                        "tidak ada boleh dibiarkan '— tidak ada —'.", [2.2])
    if raw is None:
        need_data()
        return
    right[0].selectbox("Preset format data", list(fs.PRESETS), key=mp["pkey"],
                       format_func=lambda k: fs.PRESETS[k]["label"],
                       help="Dipilih otomatis dari nama kolom file.")
    pr, preset, options = mp["pr"], mp["preset"], mp["options"]

    def pick(label: str, internal: str, col) -> None:
        col.selectbox(label, options, key=f"map_{internal}_{data_id}_{preset}")

    n_found = sum(1 for v in mp["column_map"].values() if v)
    dupes = sorted({v for v in mp["used"] if mp["used"].count(v) > 1})
    s1, s2 = st.columns([4.4, 1.4], vertical_alignment="center")
    with s1:
        part = sub_nav("kolom_part", {"id": "Identitas", "vol": "Volume & kecepatan",
                                      "mek": "Mekanis & jantung", "rasio": "Kepadatan & ACWR",
                                      "label": "Label", "extra": "Kolom lapangan"})
    s2.markdown(f'<div style="text-align:right"><span class="fs-chip"><i></i>{n_found}/'
                f'{len(mp["column_map"])} fitur terpetakan</span></div>', unsafe_allow_html=True)
    if pr["note"]:
        st.caption(f":material/info: {pr['note']}")
    if dupes:
        st.warning(f"Kolom dipakai lebih dari sekali: {dupes}. Periksa pemetaan.",
                   icon=":material/warning:")

    def group_grid(groups: list[str]) -> None:
        for g in groups:
            with st.container(border=True):
                st.markdown(f"**{g.split('· ', 1)[-1]}**")
                feats = FEATURE_GROUPS[g]
                for start in range(0, len(feats), 3):
                    cols = st.columns(3)
                    for internal, col in zip(feats[start:start + 3], cols):
                        pick(fs._DEFAULT_COLUMN_MAP[internal], internal, col)

    gnames = list(FEATURE_GROUPS)
    if part == "id":
        with st.container(border=True):
            st.markdown("**Identitas sesi**")
            items = list(ID_LABELS.items())
            for start in range(0, len(items), 3):
                cols = st.columns(3)
                for (internal, label), col in zip(items[start:start + 3], cols):
                    pick(label, internal, col)
            st.caption("Posisi dipakai untuk menempatkan pemain di formasi pada bagian Lapangan.")
    elif part == "vol":
        group_grid(gnames[0:2])
    elif part == "mek":
        group_grid(gnames[2:4])
    elif part == "rasio":
        group_grid(gnames[4:5])
        with st.container(border=True):
            st.toggle("Hitung ACWR (beban akut : kronis)", key=f"acwr_{data_id}_{preset}",
                      help="Hanya bermakna jika file berisi SEMUA sesi (latihan + pertandingan). Untuk "
                           "data pertandingan saja, hari tanpa data dianggap beban 0 sehingga ACWR "
                           "menyesatkan.")
    elif part == "label":
        with st.container(border=True):
            st.markdown("**Label (target)**")
            lc1, lc2 = st.columns(2)
            lc1.selectbox("Kolom label asli (opsional)", mp["label_opts"], key=f"label_{data_id}",
                          help="Mis. RPE (Borg CR-10) yang diisi pemain ±30 menit setelah sesi. "
                               "Kosongkan untuk memakai label sintetis.")
            no_label = mp["label_col"] == NONE_OPT
            lc2.selectbox("Tipe label", list(fs.LABEL_TYPES), format_func=fs.LABEL_TYPES.get,
                          disabled=no_label, key=f"labeltype_{data_id}")
            if mp["label_type"].startswith("scale"):
                lc2.radio("Arah skala", [True, False], horizontal=True, key=f"labeldir_{data_id}",
                          format_func={True: "Nilai tinggi = lebih segar",
                                       False: "Nilai tinggi = lebih lelah"}.get,
                          disabled=no_label,
                          help="Cek kuesionernya. Arah yang terbalik akan membalik seluruh hasil.")
            st.caption(f"Label saat ini: {label_src or '–'}")
    else:
        extra_cols = mp["extra_cols"]
        with st.container(border=True):
            st.markdown("**Kolom tambahan untuk Lapangan**",
                        help="Dideteksi otomatis dari nama kolom file. Hanya dipakai untuk tampilan "
                             "lapangan dan detail pemain; tidak ikut ke model.")
            ec = st.columns(3)
            for col, (kind, lbl, hlp) in zip(ec, [
                    ("formation", "Kolom formasi (opsional)", "Mis. 'Formation' berisi 4-3-3, 4-4-2, …"),
                    ("match", "Match / Session ID (opsional)",
                     "Untuk memisahkan pertandingan di tanggal yang sama."),
                    ("name", "Nama pemain (opsional)",
                     "Ditampilkan hanya jika opsi Anonimkan ID pemain mati.")]):
                col.selectbox(lbl, mp["extra_opts"], key=f"extra_{kind}_{data_id}", help=hlp)
            if anon and extra_cols["name"]:
                st.caption(":material/visibility_off: Nama pemain disembunyikan karena opsi "
                           "*Anonimkan ID pemain* menyala (Pengaturan model → Format data).")
        b1, b2 = st.columns(2)
        with b1.container(border=True):
            st.markdown("**Formasi di dataset**")
            if extra_cols["formation"]:
                vals = raw_original[extra_cols["formation"]].dropna().astype(str).str.strip()
                vals = vals[vals.ne("")]
                if vals.empty:
                    st.caption("Kolom formasi terpilih tidak berisi nilai.")
                else:
                    summ = vals.value_counts().rename_axis("Formasi").reset_index(name="Baris")
                    summ["Dikenali sebagai"] = [
                        FM.FORMATIONS[k]["name"] if (k := FM.parse_formation(v)) else "Tidak dikenali"
                        for v in summ["Formasi"]]
                    st.dataframe(summ, hide_index=True, width="stretch", height=180)
            else:
                st.caption("Dataset tidak memuat informasi formasi pertandingan. Formasi tetap bisa "
                           "dipilih manual di bagian Lapangan untuk simulasi taktik.")
        with b2.container(border=True):
            st.markdown("**Normalisasi kategori posisi**")
            pos_col = mp["id_cols"].get("position")
            pos_vals = (raw_original[pos_col].dropna().astype(str).str.strip()
                        if pos_col else pd.Series(dtype=str))
            if pos_vals.empty:
                st.caption("Kolom posisi belum dipetakan (tab Identitas).")
            else:
                pv = pos_vals.value_counts().rename_axis("Posisi asli").reset_index(name="Baris")
                pv["Kategori"] = [FM.CATEGORIES.get(FM.position_category(v), "Tidak dikenali")
                                  for v in pv["Posisi asli"]]
                st.dataframe(pv, hide_index=True, width="stretch", height=180)


# =============================================================================
# BAGIAN: PENGATURAN MODEL (dulu di sidebar)
# =============================================================================
def section_setelan() -> None:
    page_header("Pengaturan model",
                "Algoritma, bobot label sintetis, ambang status, dan format data. Perubahan di "
                "sini perlu training ulang, kecuali ambang status.")
    part = sub_nav("setelan_part", {"model": "Model", "bobot": "Bobot label sintetis",
                                    "ambang": "Ambang status", "format": "Format data"})
    if part == "model":
        with st.container(border=True):
            c1, c2 = st.columns(2)
            c1.selectbox(
                "Algoritma", ["auto", "rf", "xgb"], key="set_model",
                format_func={"auto": "Otomatis (bandingkan RF & XGBoost)", "rf": "Random Forest",
                             "xgb": "XGBoost"}.get,
                help="Random Forest: stabil dan minim tuning. XGBoost: boosting, biasanya sedikit lebih "
                     "akurat tapi lebih sensitif ke pengaturan. Otomatis memilih yang MAE-nya terkecil.")
            c2.selectbox(
                "Normalisasi fitur", ["standard", "minmax", "none"], key="set_scaler",
                format_func={"standard": "StandardScaler (z-score)", "minmax": "MinMaxScaler (0–1)",
                             "none": "Tanpa normalisasi"}.get,
                help="Menyamakan skala fitur sebelum masuk model.")
            st.radio("Mode training", ["cepat", "akurat"], horizontal=True, key="set_speed",
                     format_func={"cepat": "Cepat: 150 pohon, 3-fold CV",
                                  "akurat": "Akurat: 400 pohon, 5-fold CV"}.get)
    elif part == "bobot":
        with st.container(border=True):
            st.caption("Dipakai hanya jika belum ada kolom label asli.")
            c1, c2 = st.columns(2)
            c1.slider("Player Load", 0.0, 1.0, step=0.05, key="set_w_load")
            c1.slider("Heart Rate (band 4 & 5)", 0.0, 1.0, step=0.05, key="set_w_hr")
            c1.slider("Distance (total + >18 km/j)", 0.0, 1.0, step=0.05, key="set_w_dist")
            c2.slider("Accel / Decel", 0.0, 1.0, step=0.05, key="set_w_mech")
            c2.slider("Bandingkan ke riwayat pemain sendiri", 0.0, 1.0, step=0.1, key="set_indiv",
                      help="0 = beban dibandingkan ke seluruh tim; 1 = ke kebiasaan pemain itu.")
            c2.slider("Penalti lonjakan beban (ACWR)", 0.0, 0.5, step=0.05, key="set_acwr_pen",
                      help="ACWR = rasio beban akut (7 hari) : kronis (28 hari).")
    elif part == "ambang":
        with st.container(border=True):
            st.slider("Batas Evaluasi | Siap (%)", 5, 95, step=5, key="set_thr",
                      help="Di bawah batas kiri = Evaluasi; di atas batas kanan = Siap.")
            th = fs.STATUS_THRESHOLDS
            st.markdown(
                "".join(f'<div class="fs-prow"><span><span class="fs-pill" style="--c:{STATUS_COLOR[k]}">'
                        f'{STATUS_TEXT[k]}</span></span><b>{r}</b></div>' for k, r in [
                            ("SIAP", f"≥ {th['SIAP']}%"),
                            ("PANTAU", f"{th['PANTAU']}–{th['SIAP'] - 1}%"),
                            ("EVALUASI", f"< {th['PANTAU']}%")]), unsafe_allow_html=True)
            st.caption("Ambang ini sebaiknya ditentukan bersama tim medis. Mengubahnya tidak "
                       "memerlukan training ulang.")
    else:
        with st.container(border=True):
            c1, c2 = st.columns(2)
            c1.toggle("Tanggal hari-dulu (25/10/2026)", key="set_dayfirst")
            c1.toggle("Koma sebagai desimal (1.234,5)", key="set_decimal_comma")
            c1.toggle("Anonimkan ID pemain (P001, P002, …)", key="set_anon",
                      help="Nama/ID asli diganti kode di semua tampilan & unduhan.")
            c2.selectbox(
                "Satuan durasi jika berupa angka", ["minutes", "seconds", "excel_days"],
                key="set_duration_unit",
                format_func={"minutes": "Menit", "seconds": "Detik",
                             "excel_days": "Pecahan hari (Excel)"}.get,
                help="Durasi format teks 'hh:mm:ss' selalu terbaca otomatis.")


# =============================================================================
# BAGIAN: TRAINING
# =============================================================================
def section_training() -> None:
    right = page_header("Training",
                        "Latih model dengan sesi sebelum tanggal yang dipilih, lalu prediksi sesi "
                        "itu sebagai data baru.", [2.0, 1.2])
    if raw is None:
        need_data()
        return
    if prep_error or not feature_cols:
        empty_state("Pemetaan kolom belum selesai",
                    "Selesaikan pemetaan kolom dulu. Model baru bisa dilatih setelah fitur tracker "
                    "terbaca.", small=True)
        st.button("Buka Pemetaan kolom", icon=":material/view_column:", on_click=go, args=("kolom",))
        return
    cutoff = None
    if has_date:
        dates = date_options(df["date"])
        default = dates[0]
        if data_id == "demo" and "session_type" in df.columns:  # demo: match terakhir
            last_md = df.loc[df["session_type"] == "MD", "date"].max().strftime("%Y-%m-%d")
            default = last_md if last_md in dates else dates[0]
        ck = keep(f"cutoff_{data_id}", default)
        if st.session_state[ck] not in dates:
            st.session_state[ck] = default
        cutoff = pd.Timestamp(right[0].selectbox(
            "Sesi yang ingin diprediksi", dates, format_func=fs.format_tanggal, key=ck,
            help="Model dilatih HANYA dengan sesi sebelum tanggal ini, sehingga prediksi "
                 "untuk tanggal ini benar-benar 'data baru' (seperti pemakaian nyata)."))
        train_df = df[(df["date"] < cutoff) & df["stamina_target"].notna()]
        split_note = f"{len(train_df)} baris data latih sebelum {fs.format_tanggal(cutoff)}"
    else:
        train_df = df[df["stamina_target"].notna()]
        split_note = "tidak ada kolom tanggal, model dilatih dengan split acak"
    enough = len(train_df) >= 40 and (not has_date or train_df["date"].nunique() >= 4)
    run = right[1].button("Latih model", type="primary", disabled=not enough,
                          icon=":material/play_arrow:", width="stretch")
    st.caption(f"Label: {label_src}. Data: {split_note}. Model: "
               f"{ {'auto': 'otomatis (RF vs XGBoost)', 'rf': 'Random Forest', 'xgb': 'XGBoost'}[model_choice] }, "
               f"mode {speed}.")
    if not enough:
        st.error("Data latih terlalu sedikit (minimal ±40 baris dari ≥4 hari sesi). "
                 "Pilih tanggal prediksi yang lebih akhir atau tambah data.", icon=":material/error:")

    if run:
        apply_config(cfg)
        with st.status("Melatih model…", expanded=True) as status:
            try:
                st.write(f"Data latih: {len(train_df)} baris · {len(feature_cols)} fitur")
                st.write("Cross-validation & evaluasi di data uji…")
                with capture_output() as log:
                    pipe, report = fs.train_and_evaluate(train_df, feature_cols, model_choice, scaler)
                ablation = None
                if label_src.startswith("SINTETIS"):
                    st.write("Uji ablation: latih ulang tanpa fitur pembentuk label…")
                    with capture_output():
                        ablation = fs.ablation_experiment(train_df, feature_cols, verbose=False)
                st.write("Memprediksi stamina semua sesi…")
                bundle = {"pipeline": pipe, "feature_cols": feature_cols,
                          "model_name": report["model"], "label_source": label_src,
                          "column_map": dict(fs.COLUMN_MAP), "id_columns": dict(fs.ID_COLUMNS),
                          "status_thresholds": dict(fs.STATUS_THRESHOLDS),
                          "use_acwr": fs.USE_ACWR}
                with capture_output():
                    pred_all = fs.predict_stamina(bundle, raw)
                model_buf = io.BytesIO()
                joblib.dump(bundle, model_buf, compress=3)
                st.session_state["result"] = {
                    "bundle": bundle, "model_bytes": model_buf.getvalue(), "report": report,
                    "pred_all": pred_all, "cutoff": cutoff, "label_src": label_src,
                    "log": log.getvalue(), "key": key_now, "data_id": data_id,
                    "synthetic": label_src.startswith("SINTETIS"), "ablation": ablation,
                }
                st.session_state["board_date"] = cutoff.strftime("%Y-%m-%d") if cutoff is not None else None
                status.update(label=f"Selesai: model terpilih {report['model']}",
                              state="complete", expanded=False)
                st.toast(f"Training selesai: {report['model']}.", icon=":material/check_circle:")
            except Exception as e:  # noqa: BLE001
                status.update(label="Training gagal", state="error", expanded=True)
                st.error(f"Training gagal: {e}", icon=":material/error:")

    res = st.session_state.get("result")
    if not res or res["data_id"] != data_id:
        empty_state("Belum ada model",
                    "Pilih sesi yang ingin diprediksi di kanan atas, lalu klik <b>Latih model</b>. "
                    "Hasil evaluasi, fitur terpenting, dan uji ablation muncul di sini.")
        return
    if res["key"] != key_now:
        st.info("Pengaturan berubah sejak training terakhir. Klik **Latih model** lagi untuk "
                "memperbarui hasil.", icon=":material/sync_problem:")
    rep, t = res["report"], res["report"]["test"]
    parts = {"ringkas": "Ringkasan", "fitur": "Fitur berpengaruh"}
    if res.get("ablation") is not None:
        parts["ablation"] = "Uji ablation"
    parts["log"] = "Log"
    h1, h2 = st.columns([3, 1], vertical_alignment="center")
    with h1:
        part = sub_nav("train_part", parts)
    h2.button("Buka Stamina board", icon=":material/battery_horiz_075:", width="stretch",
              on_click=go, args=("board",))
    if part == "ringkas":
        title = f"Cek pipeline: {rep['model']}" if res["synthetic"] else f"Hasil: {rep['model']}"
        st.markdown(f"#### {title}")
        if res["synthetic"]:
            st.warning(
                "**Ini bukan hasil utama.** Label masih sintetis dan dihitung dari fitur yang sama "
                "dengan input model, jadi skor di bawah hanya membuktikan pipeline berjalan, bukan "
                "bahwa model membaca kelelahan. Lihat **Uji ablation** dan bagian **Pertandingan "
                "berikutnya** untuk hasil yang tidak berasal dari rumus.", icon=":material/warning:")
        k = st.columns(4)
        k[0].metric("MAE data uji", f"{t['MAE']:.1f} poin%", border=True,
                    help="Rata-rata selisih prediksi vs label (poin persen). Makin kecil makin baik.")
        k[1].metric("R²", f"{t['R2']:.3f}", border=True,
                    help="Porsi variasi label yang dijelaskan model (1 = sempurna).")
        k[2].metric("MAE tebakan naif", f"{t['MAE_baseline']:.1f} poin%", border=True,
                    help="Jika selalu menebak rata-rata data latih. Model harus jauh di bawah ini.")
        k[3].metric("Status cocok", f"{t['status_agreement']:.0%}", border=True,
                    help="Seberapa sering kategori Siap/Pantau/Evaluasi prediksi = label.")
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        with c1:
            st.markdown("**Perbandingan model (cross-validation)**",
                        help="Data latih dibagi beberapa lipatan, model diuji bergantian di tiap lipatan.")
            st.dataframe(rep["cv"].drop(columns="key").round(3), hide_index=True, width="stretch")
        c2.download_button("Unduh model (.joblib)", res["model_bytes"],
                           file_name="fatiguesense_model.joblib", mime="application/octet-stream",
                           width="stretch", icon=":material/download:",
                           help="Bisa dimuat lagi di bagian Model tersimpan.")
        st.caption(f"Split evaluasi: {rep['split']}")
    elif part == "fitur":
        with st.container(border=True):
            st.markdown("**Fitur paling berpengaruh**",
                        help="Permutation importance: kenaikan error jika nilai satu fitur diacak.")
            st.caption("Kenaikan MAE (poin%) jika nilai fitur diacak; makin besar makin penting.")
            show_fig(importance_chart(rep["importance"]))
    elif part == "ablation":
        ab = res["ablation"]
        st.markdown("#### Apakah model hanya meniru rumus label?",
                    help="Ablation = melatih ulang model sambil membuang sebagian fitur.")
        a1, a2 = st.columns([3, 2])
        with a1:
            st.dataframe(ab.round(3), hide_index=True, width="stretch")
        with a2.container(border=True):
            show_fig(ablation_chart(ab))
        full_r2, mid_r2, last_r2 = ab["R²"].iloc[0], ab["R²"].iloc[1], ab["R²"].iloc[-1]
        st.markdown(
            f"**Cara membaca:** R² {full_r2:.2f} dengan semua fitur, {mid_r2:.2f} tanpa sumber label "
            f"langsung, {last_r2:.2f} tanpa sumber label beserta turunan/proksinya. Jika R² masih "
            "tinggi setelah sumber langsung dibuang, informasinya **bocor** lewat fitur turunan "
            "(mis. jarak/menit × durasi = jarak total). Sisa R² biasanya datang dari **durasi**: "
            "label sintetis pada dasarnya mengukur volume beban.")
    else:
        st.code(res["log"].strip(), language=None, height=420)


# =============================================================================
# BAGIAN: STAMINA BOARD / LAPANGAN / ANALISIS (berbagi tanggal & filter)
# =============================================================================
RESULT_PAGES = {
    "board": ("Stamina board", "Estimasi stamina tiap pemain pada satu sesi. Klik angka di panel "
                               "atas untuk daftar per status, klik kartu untuk detail."),
    "lapangan": ("Lapangan", "Posisi pemain di formasi, diwarnai menurut status estimasi stamina. "
                             "Klik penanda untuk detail pemain."),
    "analisis": ("Analisis sesi", "Grafik interaktif untuk sesi yang dipilih dan tren antar sesi."),
}


def section_results(which: str) -> None:
    title, desc = RESULT_PAGES[which]
    right = page_header(title, desc, [1.6, 1.2, 1.05] if which == "board" else [1.6, 1.2])
    if raw is None:
        need_data()
        return
    res = st.session_state.get("result")
    if not res or res["data_id"] != data_id:
        empty_state("Belum ada estimasi",
                    "Latih model dulu di bagian <b>Training</b>. Setelah itu kartu pemain, lapangan, "
                    "dan grafik analisis muncul di sini.")
        st.button("Buka Training", type="primary", icon=":material/model_training:",
                  on_click=go, args=("training",))
        return
    pred = with_status(res["pred_all"])
    cutoff = res["cutoff"]
    sel = None
    if "date" in pred.columns and pred["date"].notna().any():
        dates = date_options(pred["date"])
        cut_s = cutoff.strftime("%Y-%m-%d") if cutoff is not None else dates[0]
        dk = keep("board_date", cut_s if cut_s in dates else dates[0])
        if st.session_state[dk] not in dates:
            st.session_state[dk] = cut_s if cut_s in dates else dates[0]
        sel = pd.Timestamp(right[0].selectbox("Tanggal sesi", dates, format_func=fs.format_tanggal,
                                              key=dk))
        board = pred[pred["date"] == sel]
        stype = ""
        if "session_type" in board.columns and board["session_type"].notna().any():
            stype = f" ({board['session_type'].mode().iat[0]})"
        in_sample = cutoff is not None and sel < cutoff
        note = (f"Sesi {fs.format_tanggal(sel)}{stype}, "
                + ("termasuk data latih (prediksi in-sample)" if in_sample
                   else "prediksi data baru (out-of-sample)"))
        tag = f"{sel:%Y-%m-%d}"
    else:
        right[0].caption("Data tanpa tanggal")
        board, note, tag = pred.tail(30), "30 baris terakhir (data tanpa tanggal)", "terbaru"
    ctx = board_context(board, tag, note, full=pred, cutoff=cutoff, prefix="b", selected_date=sel,
                        meta=meta, has_formation_col=has_formation_col, show_name=show_names)
    filter_popover(ctx, right[1])
    if which == "board":
        export_popover(ctx, right[2])
        stat_strip(ctx)
        view_cards(ctx)
    elif which == "lapangan":
        view_pitch(ctx)
    else:
        view_analysis(ctx)
    open_pending(ctx)


# =============================================================================
# BAGIAN: PERTANDINGAN BERIKUTNYA
# =============================================================================
def section_next() -> None:
    page_header("Pertandingan berikutnya",
                "Bisakah beban pertandingan sebelumnya memprediksi penurunan performa di "
                "pertandingan berikutnya? Target diukur langsung dari GPS, bukan dari rumus.")
    if raw is None:
        need_data()
        return
    need = {"player", "date", "total_duration"}
    if prep_error or df is None or not need <= set(df.columns):
        empty_state("Kolom belum lengkap",
                    "Butuh kolom <b>pemain</b>, <b>tanggal</b>, dan <b>durasi</b> yang terpetakan "
                    "di bagian Pemetaan kolom.", small=True)
        return
    avail = {k: v for k, v in fs.NEXT_TARGETS.items()
             if k in df.columns or (k == "dist_per_min" and "total_distance" in df.columns)}
    tk = keep("nm_target", next(iter(avail)))
    if st.session_state[tk] not in avail:
        st.session_state[tk] = next(iter(avail))
    keep("nm_min", 60)
    keep("nm_hist", 3)
    keep("nm_incl", False)
    with st.container(border=True):
        n1, n2, n3, n4 = st.columns([2, 1.6, 1.6, 1.1], vertical_alignment="bottom")
        target = n1.selectbox("Metrik target", list(avail), format_func=avail.get, key=tk)
        min_minutes = n2.slider("Menit main minimal", 30, 90, step=5, key="nm_min",
                                help="Hanya pertandingan dengan menit main ≥ nilai ini yang "
                                     "dibandingkan, supaya pemain cadangan tidak mengacaukan "
                                     "rata-rata per menit.")
        min_hist = n3.slider("Riwayat minimal (pertandingan)", 2, 10, step=1, key="nm_hist")
        run = n4.button("Jalankan", type="primary", key="nm_run", icon=":material/play_arrow:",
                        width="stretch")
        incl_hist = st.toggle(
            "Sertakan performa masa lalu sebagai fitur (rata-rata pribadi & pertandingan lalu)",
            key="nm_incl",
            help="Mati (disarankan): hanya fitur BEBAN & JADWAL. Jika dinyalakan, R² bisa naik "
                 "karena efek statistik 'regression to the mean', bukan karena membaca kelelahan.")
    nm_key = json.dumps([data_id, key_now, target, min_minutes, min_hist, incl_hist])
    if run:
        apply_config(cfg)
        with st.spinner("Menyusun data pertandingan & melatih model…"):
            try:
                dn = fs.build_next_match_dataset(df, target, min_minutes, min_hist)
                nm = fs.train_next_match(dn, include_history=incl_hist, verbose=False)
                st.session_state["next"] = {"key": nm_key, "rep": nm, "target": avail[target]}
                st.toast("Analisis pertandingan berikutnya selesai.", icon=":material/check_circle:")
            except ValueError as e:
                st.session_state.pop("next", None)
                st.error(f"Analisis tidak bisa dijalankan: {e}", icon=":material/error:")
    nx = st.session_state.get("next")
    if not nx or json.loads(nx["key"])[0] != data_id:
        empty_state("Belum ada hasil analisis",
                    "Atur metrik target dan syarat pertandingan di atas, lalu klik <b>Jalankan</b>.",
                    small=True)
        return
    if nx["key"] != nm_key:
        st.info("Pengaturan berubah. Klik **Jalankan** lagi untuk memperbarui.",
                icon=":material/sync_problem:")
    nm = nx["rep"]
    tbl = nm["table"]
    naive = tbl.iloc[0]
    best = tbl[tbl["Model"] == nm["best"]].iloc[0]
    part = sub_nav("next_part", {"ringkas": "Ringkasan", "grafik": "Fitur & sebaran",
                                 "tabel": "Tabel model"})
    if part == "ringkas":
        n_rows = f"{nm['n_rows']:,}".replace(",", ".")
        st.caption(f"{n_rows} pertandingan dari {nm['n_players']} pemain. Target: "
                   f"{nx['target']}. Split: {nm['split']}.")
        q = st.columns(4)
        q[0].metric(f"MAE {nm['best']}", f"{best['MAE (poin %)']:.2f} poin%", border=True,
                    help="Rata-rata selisih prediksi vs aktual (poin persen).")
        q[1].metric("MAE tebakan naif", f"{naive['MAE (poin %)']:.2f} poin%", border=True,
                    help="Selalu menebak 'sama dengan rata-rata pribadi' (selisih 0%).")
        q[2].metric("R²", f"{best['R²']:.3f}", border=True,
                    help="Porsi variasi target yang dijelaskan model (1 = sempurna, 0 = tidak "
                         "lebih baik dari rata-rata).")
        q[3].metric("Korelasi Spearman", f"{best['Korelasi Spearman']:.2f}", border=True,
                    help="Seberapa searah urutan prediksi dengan urutan aktual (0 = tidak ada).")
        gain = 100 * (naive["MAE (poin %)"] - best["MAE (poin %)"]) / naive["MAE (poin %)"]
        if nm["n_rows"] < 200:
            st.warning(f"Sampel kecil ({nm['n_rows']} pertandingan): hasil sangat tidak stabil dan "
                       "belum bisa disimpulkan.", icon=":material/warning:")
        if best["R²"] < 0.1:
            st.info(f"**Hasil: sinyal sangat lemah.** Model hanya {gain:.0f}% lebih baik dari "
                    "tebakan naif dan R²-nya mendekati nol. Artinya beban & jadwal pertandingan "
                    "dari data GPS saja **hampir tidak bisa** memprediksi penurunan performa di "
                    "pertandingan berikutnya. Ini temuan yang sah dan sejalan dengan literatur: "
                    "kelelahan butuh ukuran lain (RPE, wellness, HRV, CMJ).",
                    icon=":material/push_pin:")
        else:
            st.info(f"**Hasil: ada sinyal sedang.** Model {gain:.0f}% lebih baik dari tebakan "
                    "naif. Periksa fitur terpenting: jika didominasi performa masa lalu, "
                    "sinyalnya kemungkinan efek statistik, bukan kelelahan.",
                    icon=":material/push_pin:")
    elif part == "grafik":
        r1, r2 = st.columns([3, 2])
        with r1.container(border=True):
            st.markdown("**Fitur paling berpengaruh**")
            show_fig(importance_chart(nm["importance"], top=10))
        with r2.container(border=True):
            st.markdown("**Prediksi vs aktual (data uji)**")
            show_fig(next_scatter(nm["test"]))
    else:
        st.dataframe(tbl.round(3), hide_index=True, width="stretch")


# =============================================================================
# BAGIAN: MODEL TERSIMPAN
# =============================================================================
def _keep_file(widget_key: str, store_key: str):
    def _cb():
        f = st.session_state.get(widget_key)
        if f is not None:
            st.session_state[store_key] = (f.name, f.getvalue())
    return _cb


def section_saved() -> None:
    page_header("Model tersimpan",
                "Pakai model .joblib hasil unduhan untuk data sesi baru, tanpa training ulang. "
                "Sertakan riwayat ±4 minggu agar fitur ACWR bisa dihitung.")
    mf, nf = st.session_state.get("_saved_model"), st.session_state.get("_saved_data")

    def _uploaders(where) -> None:
        s1, s2 = where.columns(2)
        s1.file_uploader("File model (.joblib)", type=["joblib"], key="saved_model",
                         on_change=_keep_file("saved_model", "_saved_model"),
                         help="File .joblib bisa menjalankan kode saat dimuat. Hanya muat model "
                              "buatanmu sendiri.")
        s2.file_uploader("Data sesi baru (CSV / Excel)", type=["csv", "xlsx", "xls"], key="saved_data",
                         on_change=_keep_file("saved_data", "_saved_data"))

    if not (mf and nf):
        _uploaders(st)
        empty_state("Unggah model dan data sesi",
                    "Pilih file model <b>.joblib</b> (unduh dari bagian Training) dan file data sesi "
                    "baru. Stamina board untuk data itu akan muncul di sini.", small=True)
        return
    try:
        saved = joblib.load(io.BytesIO(mf[1]))
        new_raw = load_uploaded(nf[0], nf[1])
        # gunakan pemetaan kolom yang tersimpan bersama model
        fs.COLUMN_MAP = dict(saved["column_map"])
        fs.ID_COLUMNS = {**{k: None for k in fs._DEFAULT_ID_COLUMNS}, **saved["id_columns"]}
        fs.USE_ACWR = saved.get("use_acwr", True)
        if anon and fs.ID_COLUMNS.get("player") in new_raw.columns:
            new_raw = anonymize(new_raw, "saved_" + nf[0], fs.ID_COLUMNS["player"])
        with capture_output():
            new_pred = fs.predict_stamina(saved, new_raw)
        saved_ids = dict(fs.ID_COLUMNS)
        if cfg:
            apply_config(cfg)  # kembalikan pengaturan aplikasi
        extra2 = FM.detect_columns(new_raw.columns, exclude=[v for v in saved_ids.values() if v])
        meta2 = build_meta(new_raw, saved_ids.get("player"), saved_ids.get("date"), extra2,
                           dayfirst, show_names=not anon)
    except Exception as e:  # noqa: BLE001
        if cfg:
            apply_config(cfg)
        st.error(f"Gagal memprediksi: {e}", icon=":material/error:")
        return
    top = st.columns([1.6, 2.6, 1.0, 1.0, 1.1], vertical_alignment="bottom")
    with top[4].popover("Ganti file", icon=":material/upload_file:", width="stretch"):
        st.caption(f"Model: {mf[0]}. Data: {nf[0]}.")
        _uploaders(st)
    sel2 = None
    if "date" in new_pred.columns and new_pred["date"].notna().any():
        nd = date_options(new_pred["date"])
        dk = keep("saved_date", nd[0])
        if st.session_state[dk] not in nd:
            st.session_state[dk] = nd[0]
        sel2 = pd.Timestamp(top[0].selectbox("Tanggal sesi", nd, format_func=fs.format_tanggal, key=dk))
        board2, kp, note2 = (new_pred[new_pred["date"] == sel2], f"model_{sel2:%Y-%m-%d}",
                             f"Sesi {fs.format_tanggal(sel2)}")
    else:
        board2, kp, note2 = new_pred.tail(30), "model_terbaru", "30 baris terakhir"
    ctx = board_context(board2, kp, note2, full=new_pred, prefix="m", selected_date=sel2, meta=meta2,
                        has_formation_col=bool(extra2.get("formation")),
                        show_name=(not anon) and bool(extra2.get("name")))
    with top[1]:
        part = sub_nav("saved_part", {"kartu": "Kartu pemain", "lapangan": "Lapangan",
                                      "analisis": "Analisis"})
    filter_popover(ctx, top[2])
    export_popover(ctx, top[3])
    if part == "kartu":
        stat_strip(ctx)
        view_cards(ctx)
    elif part == "lapangan":
        view_pitch(ctx)
    else:
        view_analysis(ctx)
    open_pending(ctx)


# =============================================================================
# BAGIAN: PANDUAN
# =============================================================================
def section_help() -> None:
    page_header("Panduan", "Cara memakai aplikasi, arti status, dan batasan estimasi.")
    th = fs.STATUS_THRESHOLDS
    part = sub_nav("help_part", {"pakai": "Cara pakai", "lapangan": "Lapangan & formasi",
                                 "format": "Format data & status", "label": "Label & batasan"})
    with st.container(border=True):
        if part == "pakai":
            st.markdown("""
1. **Data.** Pilih *Data demo* atau upload export tracker (CSV/Excel).
2. **Pemetaan kolom.** Pastikan tiap fitur terpetakan ke kolom yang benar. Kolom yang tidak
   dimiliki boleh dibiarkan kosong.
3. **Pengaturan model.** Opsional: algoritma, bobot label sintetis, ambang status, format data.
4. **Training.** Pilih sesi yang ingin diprediksi, lalu klik *Latih model*.
5. **Stamina board.** Estimasi stamina tiap pemain. Klik angka di panel atas untuk daftar
   pemain per status, klik kartu untuk detail, pakai **Filter** untuk mempersempit tampilan,
   dan **Ekspor** untuk tabel, CSV, atau PNG.
6. **Lapangan** dan **Analisis sesi** memakai tanggal dan filter yang sama dengan Stamina board.
7. **Pertandingan berikutnya.** Uji apakah beban memprediksi performa pertandingan berikutnya
   (target dari GPS, bukan rumus).
""")
        elif part == "lapangan":
            st.markdown("""
- **Formasi**: pemain ditempatkan di slot formasi menurut kategori posisi asli
  (Centre-back = ZAGUEIRO, Full-back = LATERAL, Midfielder = MEIO-CAMPO/MEIOCAMPO,
  Forward = ATACANTE). Tersedia 23 formasi (14 empat bek, 6 tiga bek, 3 lima bek); buka
  **Galeri** untuk melihat semuanya.
- **Formasi dari dataset** hanya muncul jika file punya kolom formasi; formasi tidak pernah
  disimpulkan dari distribusi posisi. Tanpa kolom itu, formasi dipilih manual sebagai
  simulasi taktik.
- Jumlah pemain tidak dipaksakan: slot kosong ditandai, kelebihan pemain ditampilkan di area
  *di luar susunan*. Kiper hanya elemen visual karena dataset tidak memuat kategori kiper.
- Peringatan dan keterangan susunan dikumpulkan di tombol **Catatan**.
- **Sumbu stamina**: tampilan alternatif, posisi sepanjang lapangan = estimasi stamina.
""")
        elif part == "format":
            st.markdown(f"""
- 1 baris = 1 pemain × 1 sesi. Kalau export berisi baris per drill/periode, filter dulu hanya
  baris **total sesi**.
- Durasi boleh `hh:mm:ss`, `mm:ss`, atau angka (atur satuannya di *Pengaturan model → Format data*).
- Kolom **tanggal** dan **nama pemain** sangat disarankan: dipakai untuk ACWR, perbandingan ke
  riwayat pemain, dan split latih/uji berbasis waktu.

| Status | Stamina | Arti untuk pelatih |
|---|---|---|
| Siap | ≥ {th['SIAP']}% | Bisa main / latihan penuh |
| Pantau | {th['PANTAU']}–{th['SIAP'] - 1}% | Pertimbangkan pembatasan menit / intensitas |
| Evaluasi | < {th['PANTAU']}% | Beban tinggi: perlu dicek pelatih & tim medis sebelum keputusan |

Ambang status sebaiknya ditentukan bersama dokter tim. Status bukan rekomendasi klinis.
""")
        else:
            st.markdown("""
Angka stamina adalah **estimasi berbasis beban sesi relatif**, bukan ukuran kelelahan yang
tervalidasi. Selama belum ada label asli, aplikasi membuat **label sintetis** dari Player Load,
Heart Rate band 4–5, Distance, dan Accel/Decel. Karena label dibuat dari fitur yang sama
dengan input model, R² tinggi di Training hanya **bukti pipeline berjalan**; **uji ablation**
menunjukkan seberapa besar model hanya meniru rumus, dan hasil yang tidak berasal dari rumus
ada di **Pertandingan berikutnya**.

Label asli yang didukung: **RPE Borg CR-10 (0–10)**, **skala wellness 1–5**, **skala kuesioner
0–10**, atau **stamina 0–100%**.

**Batasan:** stamina di sini adalah kondisi **setelah sesi**, bukan *live*. Ini purwarupa riset,
bukan alat diagnosis medis. ACWR hanya bermakna jika data berisi semua sesi (latihan +
pertandingan). Gunakan ID anonim saat membagikan hasil.
""")


# =============================================================================
# JALANKAN BAGIAN YANG DIPILIH
# =============================================================================
{
    "data": section_data,
    "kolom": section_kolom,
    "setelan": section_setelan,
    "training": section_training,
    "board": lambda: section_results("board"),
    "lapangan": lambda: section_results("lapangan"),
    "analisis": lambda: section_results("analisis"),
    "next": section_next,
    "saved": section_saved,
    "help": section_help,
}[NAV_NOW]()
