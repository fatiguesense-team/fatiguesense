# -*- coding: utf-8 -*-
"""
==============================================================================
 FatigueSense — Formasi untuk "Lapangan Stamina" (lapisan UI, BUKAN logika ML)
==============================================================================
Isi modul ini:
  - Katalog 23 formasi + koordinat setiap slot pemain (lapangan 105 × 68 m,
    tim menyerang ke KANAN, x = panjang lapangan, y = lebar lapangan).
  - Normalisasi kolom posisi dataset ke 4 kategori yang memang ada di data:
    Centre-back (ZAGUEIRO), Full-back (LATERAL), Midfielder (MEIO-CAMPO /
    MEIOCAMPO), Forward (ATACANTE). Tidak ada kategori baru (mis. kiper).
  - Pembacaan teks formasi dari dataset ("4-3-3", "433", "4-4-2 diamond", …).
  - Deteksi dinamis kolom formasi / match-session ID / nama pemain.
  - Penempatan pemain ke slot formasi berdasarkan kategori posisinya.

Prinsip: formasi TIDAK PERNAH disimpulkan dari distribusi posisi pemain.
Formasi hanya berasal dari kolom formasi di dataset, atau dari pilihan manual
pengguna (untuk visualisasi / simulasi taktik).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Kategori posisi (hanya yang tersedia di dataset)
# -----------------------------------------------------------------------------
CATEGORIES = {
    "CB": "Centre-back",
    "FB": "Full-back",
    "MF": "Midfielder",
    "FW": "Forward",
}
CATEGORY_ORDER = ["CB", "FB", "MF", "FW"]

# Kata kunci → kategori. Nilai asli dataset UNIFESP: ZAGUEIRO, LATERAL,
# MEIO-CAMPO / MEIOCAMPO, ATACANTE. Sinonim umum (Inggris / Indonesia) dipetakan
# ke kategori yang SAMA; posisi yang tidak jelas (mis. "DEFENDER" atau kiper)
# dibiarkan tidak terpetakan, bukan dibuatkan kategori baru.
_POS_WORDS = {
    "CB": ("ZAGUEIRO", "CENTREBACK", "CENTERBACK", "BEKTENGAH", "CENTRALDEFENDER"),
    "FB": ("LATERAL", "FULLBACK", "WINGBACK", "BEKSAYAP", "BEKKANAN", "BEKKIRI"),
    "MF": ("MEIOCAMPO", "MIDFIELD", "GELANDANG", "VOLANTE", "MEIA"),
    "FW": ("ATACANTE", "FORWARD", "STRIKER", "PENYERANG", "WINGER", "PONTA", "CENTROAVANTE"),
}
_POS_CODES = {
    "CB": {"CB", "LCB", "RCB", "ZAG"},
    "FB": {"LB", "RB", "FB", "LWB", "RWB", "WB", "LAT"},
    "MF": {"MF", "CM", "DM", "AM", "CDM", "CAM", "LM", "RM", "MC", "MID", "MEI"},
    "FW": {"FW", "ST", "CF", "LW", "RW", "ATA", "FWD"},
}


def position_category(value) -> str | None:
    """Teks posisi asli → 'CB' / 'FB' / 'MF' / 'FW', atau None jika tidak dikenali."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = re.sub(r"[^A-Z]", "", str(value).upper())
    if not s or s in ("NAN", "NONE"):
        return None
    for cat in CATEGORY_ORDER:
        if s in _POS_CODES[cat] or any(w in s for w in _POS_WORDS[cat]):
            return cat
    return None


# -----------------------------------------------------------------------------
# Peran slot (hanya label VISUAL; dataset tidak memuat peran ini)
# -----------------------------------------------------------------------------
# peran → (kategori data yang mengisi slot, label, apakah peran khusus/visual saja)
ROLES = {
    "LB": ("FB", "Bek kiri", False), "RB": ("FB", "Bek kanan", False),
    "LWB": ("FB", "Wing-back kiri", True), "RWB": ("FB", "Wing-back kanan", True),
    "CB": ("CB", "Bek tengah", False),
    "DM": ("MF", "Gelandang bertahan", True), "CM": ("MF", "Gelandang tengah", False),
    "LM": ("MF", "Gelandang kiri", True), "RM": ("MF", "Gelandang kanan", True),
    "AM": ("MF", "Gelandang serang", True),
    "LW": ("FW", "Winger kiri", True), "RW": ("FW", "Winger kanan", True),
    "ST": ("FW", "Penyerang", False), "SS": ("FW", "Second striker", True),
    "F9": ("FW", "False nine", True),
}
GK_SLOT = (5.0, 34.0)   # penjaga gawang: elemen visual statis, bukan data


def _spread(n: int) -> list[float]:
    """Posisi y default untuk n pemain dalam satu garis (dari kiri/atas ke kanan/bawah)."""
    preset = {1: [34], 2: [44, 24], 3: [51, 34, 17], 4: [59, 43, 25, 9],
              5: [61, 48, 34, 20, 7]}
    return [float(v) for v in preset[n]]


def _line(x: float, roles: list[str], ys: list[float] | None = None) -> list[tuple]:
    """Satu garis pemain. x = kedalaman dasar; direntangkan (×1,42 dari garis bek) agar
    susunan memenuhi lapangan: bek ±19 m, penyerang ±85 m dari gawang sendiri."""
    ys = ys or _spread(len(roles))
    xs = 18 + (float(x) - 18) * 1.42
    return [(r, round(xs, 1), float(y)) for r, y in zip(roles, ys)]


_D4 = _line(19, ["LB", "CB", "CB", "RB"])
_D3 = _line(18, ["CB", "CB", "CB"], [50, 34, 18])
_D5 = _line(20, ["LWB", "CB", "CB", "CB", "RWB"], [62, 47, 34, 21, 6])

# Katalog formasi: key = susunan angka (tanpa kiper). Koordinat eksplisit per slot.
FORMATIONS: dict[str, dict] = {
    # ---------------- 4 bek ----------------
    "4-4-2": {"name": "4-4-2 (Flat)", "group": 4,
              "desc": "Dua garis empat yang rata dengan dua penyerang sejajar; seimbang dan rapat.",
              "slots": _D4 + _line(41, ["LM", "CM", "CM", "RM"]) + _line(65, ["ST", "ST"])},
    "4-4-1-1": {"name": "4-4-1-1", "group": 4,
                "desc": "Empat gelandang rata, satu second striker di belakang penyerang tunggal.",
                "slots": _D4 + _line(39, ["LM", "CM", "CM", "RM"]) + _line(54, ["SS"])
                + _line(67, ["ST"])},
    "4-1-2-1-2": {"name": "4-4-2 Diamond (4-1-2-1-2)", "group": 4,
                  "desc": "Lini tengah berbentuk berlian: satu gelandang bertahan, dua tengah, "
                          "satu serang, dua penyerang.",
                  "slots": _D4 + _line(30, ["DM"]) + _line(40, ["CM", "CM"], [47, 21])
                  + _line(52, ["AM"]) + _line(66, ["ST", "ST"], [43, 25])},
    "4-3-3": {"name": "4-3-3", "group": 4,
              "desc": "Tiga gelandang tengah dan trio depan dengan dua winger yang melebar.",
              "slots": _D4 + _line(38, ["CM", "CM", "CM"], [49, 34, 19])
              + _line(64, ["LW", "ST", "RW"], [57, 34, 11])},
    "4-1-2-3": {"name": "4-1-2-3", "group": 4,
                "desc": "Varian 4-3-3 dengan satu gelandang bertahan di depan bek dan dua gelandang "
                        "di depannya.",
                "slots": _D4 + _line(30, ["DM"]) + _line(43, ["CM", "CM"], [46, 22])
                + _line(65, ["LW", "ST", "RW"], [57, 34, 11])},
    "4-2-1-3": {"name": "4-2-1-3", "group": 4,
                "desc": "Dua gelandang bertahan, satu gelandang serang, tiga penyerang.",
                "slots": _D4 + _line(32, ["DM", "DM"], [44, 24]) + _line(47, ["AM"])
                + _line(65, ["LW", "ST", "RW"], [57, 34, 11])},
    "4-2-3-1": {"name": "4-2-3-1", "group": 4,
                "desc": "Poros ganda di depan bek, tiga gelandang serang, satu penyerang.",
                "slots": _D4 + _line(32, ["DM", "DM"], [44, 24])
                + _line(50, ["LM", "AM", "RM"], [56, 34, 12]) + _line(67, ["ST"])},
    "4-1-4-1": {"name": "4-1-4-1", "group": 4,
                "desc": "Satu gelandang bertahan, empat gelandang sejajar, satu penyerang.",
                "slots": _D4 + _line(30, ["DM"]) + _line(45, ["LM", "CM", "CM", "RM"])
                + _line(66, ["ST"])},
    "4-5-1": {"name": "4-5-1", "group": 4,
              "desc": "Lima gelandang dalam satu garis dengan penyerang tunggal; padat di tengah.",
              "slots": _D4 + _line(41, ["LM", "CM", "CM", "CM", "RM"]) + _line(65, ["ST"])},
    "4-3-1-2": {"name": "4-3-1-2", "group": 4,
                "desc": "Tiga gelandang, satu gelandang serang di belakang dua penyerang.",
                "slots": _D4 + _line(37, ["CM", "CM", "CM"], [49, 34, 19]) + _line(51, ["AM"])
                + _line(66, ["ST", "ST"], [43, 25])},
    "4-3-2-1": {"name": "4-3-2-1 (Christmas Tree)", "group": 4,
                "desc": "Bentuk pohon natal: tiga gelandang, dua gelandang serang, satu penyerang.",
                "slots": _D4 + _line(36, ["CM", "CM", "CM"], [49, 34, 19])
                + _line(52, ["AM", "AM"], [45, 23]) + _line(67, ["ST"])},
    "4-2-2-2": {"name": "4-2-2-2 (Box)", "group": 4,
                "desc": "Lini tengah berbentuk kotak: dua gelandang bertahan, dua gelandang serang.",
                "slots": _D4 + _line(32, ["DM", "DM"], [45, 23]) + _line(50, ["AM", "AM"], [52, 16])
                + _line(66, ["ST", "ST"], [43, 25])},
    "4-2-4": {"name": "4-2-4", "group": 4,
              "desc": "Dua gelandang tengah dan empat pemain depan; sangat menyerang.",
              "slots": _D4 + _line(37, ["CM", "CM"], [44, 24])
              + _line(63, ["LW", "ST", "ST", "RW"], [60, 42, 26, 8])},
    "4-6-0": {"name": "4-6-0 (False Nine)", "group": 4,
              "desc": "Tanpa penyerang murni: enam pemain tengah, salah satunya false nine yang "
                      "turun dari posisi depan.",
              "slots": _D4 + _line(36, ["CM", "CM", "CM"], [49, 34, 19])
              + _line(54, ["LM", "RM"], [57, 11]) + _line(57, ["F9"])},
    # ---------------- 3 bek ----------------
    "3-5-2": {"name": "3-5-2", "group": 3,
              "desc": "Tiga bek tengah, dua wing-back, tiga gelandang tengah, dua penyerang.",
              "slots": _D3 + _line(44, ["LWB", "RWB"], [61, 7])
              + _line(38, ["CM", "CM", "CM"], [47, 34, 21]) + _line(66, ["ST", "ST"], [43, 25])},
    "3-4-3": {"name": "3-4-3", "group": 3,
              "desc": "Tiga bek, empat gelandang (termasuk wing-back), trio penyerang.",
              "slots": _D3 + _line(41, ["LWB", "CM", "CM", "RWB"], [60, 43, 25, 8])
              + _line(64, ["LW", "ST", "RW"], [56, 34, 12])},
    "3-4-2-1": {"name": "3-4-2-1", "group": 3,
                "desc": "Tiga bek, empat gelandang, dua gelandang serang di belakang satu penyerang.",
                "slots": _D3 + _line(40, ["LWB", "CM", "CM", "RWB"], [60, 43, 25, 8])
                + _line(54, ["AM", "AM"], [46, 22]) + _line(67, ["ST"])},
    "3-4-1-2": {"name": "3-4-1-2", "group": 3,
                "desc": "Tiga bek, empat gelandang, satu gelandang serang, dua penyerang.",
                "slots": _D3 + _line(40, ["LWB", "CM", "CM", "RWB"], [60, 43, 25, 8])
                + _line(52, ["AM"]) + _line(66, ["ST", "ST"], [43, 25])},
    "3-6-1": {"name": "3-6-1", "group": 3,
              "desc": "Tiga bek dan enam pemain tengah (wing-back, gelandang bertahan, gelandang "
                      "serang) di belakang satu penyerang.",
              "slots": _D3 + _line(33, ["DM", "DM"], [44, 24])
              + _line(46, ["LWB", "AM", "AM", "RWB"], [61, 44, 24, 7]) + _line(67, ["ST"])},
    "3-3-4": {"name": "3-3-4", "group": 3,
              "desc": "Tiga bek, tiga gelandang, empat pemain depan; sangat menyerang.",
              "slots": _D3 + _line(38, ["CM", "CM", "CM"], [49, 34, 19])
              + _line(63, ["LW", "ST", "ST", "RW"], [60, 42, 26, 8])},
    # ---------------- 5 bek ----------------
    "5-3-2": {"name": "5-3-2", "group": 5,
              "desc": "Lima bek (tiga bek tengah + dua wing-back), tiga gelandang, dua penyerang.",
              "slots": _D5 + _line(40, ["CM", "CM", "CM"], [49, 34, 19])
              + _line(65, ["ST", "ST"], [43, 25])},
    "5-4-1": {"name": "5-4-1", "group": 5,
              "desc": "Lima bek dan empat gelandang di belakang satu penyerang; sangat bertahan.",
              "slots": _D5 + _line(41, ["LM", "CM", "CM", "RM"]) + _line(65, ["ST"])},
    "5-2-3": {"name": "5-2-3", "group": 5,
              "desc": "Lima bek, dua gelandang tengah, trio penyerang.",
              "slots": _D5 + _line(37, ["CM", "CM"], [44, 24])
              + _line(63, ["LW", "ST", "RW"], [56, 34, 12])},
}
GROUP_LABEL = {4: "Empat bek", 3: "Tiga bek", 5: "Lima bek"}
GROUP_ORDER = [4, 3, 5]
FORMATION_ORDER = [k for g in GROUP_ORDER for k, f in FORMATIONS.items() if f["group"] == g]


def requirement(key: str) -> dict[str, int]:
    """Jumlah slot per kategori data untuk satu formasi."""
    req = {c: 0 for c in CATEGORY_ORDER}
    for role, _, _ in FORMATIONS[key]["slots"]:
        req[ROLES[role][0]] += 1
    return req


def composition_text(key: str) -> str:
    r = requirement(key)
    return ", ".join(f"{r[c]} {CATEGORIES[c]}" for c in CATEGORY_ORDER if r[c])


# -----------------------------------------------------------------------------
# Membaca teks formasi dari dataset
# -----------------------------------------------------------------------------
_FORMATION_WORDS = {"DIAMOND": "4-1-2-1-2", "LOSANGO": "4-1-2-1-2", "BERLIAN": "4-1-2-1-2",
                    "CHRISTMAS": "4-3-2-1", "NATAL": "4-3-2-1", "BOX": "4-2-2-2",
                    "FALSE": "4-6-0"}


def parse_formation(value) -> str | None:
    """'4-3-3', '433', '4 - 3 - 3', '4-4-2 Diamond', '1-4-3-3' (dengan kiper) → key katalog.
    Mengembalikan None jika tidak bisa dicocokkan ke salah satu dari 23 formasi."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).upper().strip()
    if not s or s in ("NAN", "NONE", "-"):
        return None
    for word, key in _FORMATION_WORDS.items():
        if word in s:
            return key
    digits = re.findall(r"\d", s)
    if digits and digits[0] == "1" and sum(map(int, digits)) == 11:   # kiper ikut ditulis
        digits = digits[1:]
    if not digits or sum(map(int, digits)) != 10:
        return None
    key = "-".join(digits)
    return key if key in FORMATIONS else None


# -----------------------------------------------------------------------------
# Deteksi kolom tambahan secara dinamis
# -----------------------------------------------------------------------------
def _norm(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


_DETECT = {
    "formation": ("formation", "formasi", "formacao", "formao", "esquema", "esquematatico",
                  "tacticalsystem", "system", "sistemadejogo", "lineupshape"),
    "match": ("matchid", "gameid", "idpartida", "idjogo", "partida", "jogo", "match", "fixtureid",
              "fixture", "sessionid", "sesiid", "idsesi", "session", "pertandingan"),
    "name": ("playername", "namapemain", "athletename", "nomedoatleta", "nomeatleta", "nome",
             "fullname", "name", "nama"),
}


def detect_columns(columns, exclude=()) -> dict[str, str | None]:
    """Cari kolom formasi / match-session ID / nama pemain dari nama header (longgar)."""
    excl = {str(c) for c in exclude if c}
    out = {}
    for kind, words in _DETECT.items():
        found = None
        # cocok persis dulu, lalu "mengandung"
        for c in columns:
            if str(c) in excl:
                continue
            if _norm(c) in words:
                found = c
                break
        if found is None:
            for c in columns:
                if str(c) in excl:
                    continue
                n = _norm(c)
                if kind == "name" and (any(w in n for w in ("posi", "team", "club", "time", "equipe",
                                                            "coach", "pelatih", "session", "match"))
                                       or ("id" in n.replace("idade", "") and "name" not in n)):
                    continue
                if kind == "match" and ("type" in n or "date" in n or "data" == n[:4]
                                        or "duration" in n or "durasi" in n):
                    continue
                if any(w in n for w in words if len(w) >= 5):
                    found = c
                    break
        out[kind] = None if found is None else str(found)
    return out


# -----------------------------------------------------------------------------
# Penempatan pemain ke slot formasi
# -----------------------------------------------------------------------------
def assign_players(players: pd.DataFrame, key: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Tempatkan pemain ke slot formasi berdasarkan kategori posisinya.

    players: DataFrame dengan kolom 'player', 'pos_cat' (CB/FB/MF/FW/None), dan opsional
             'total_duration' (urutan pengisian slot: menit main terbanyak dulu).
    Return: (placed, bench, empty_slots)
      placed      = pemain di slot (kolom x, y, role, role_label, role_visual)
      bench       = pemain di luar susunan (kelebihan kategori / posisi tidak dikenali)
      empty_slots = slot yang tidak terisi (formasi belum lengkap)
    Tidak ada pemain yang dibuang dan tidak ada pemain yang dibuat-buat.
    """
    slots = FORMATIONS[key]["slots"]
    p = players.copy()
    order = ["total_duration"] if "total_duration" in p.columns else []
    if order:
        p = p.sort_values(order, ascending=False, na_position="last", kind="stable")
    placed_rows, used = [], set()
    empty = []
    for cat in CATEGORY_ORDER:
        cat_slots = [(i, s) for i, s in enumerate(slots) if ROLES[s[0]][0] == cat]
        cand = p[p["pos_cat"] == cat]
        for (si, (role, x, y)), (_, r) in zip(cat_slots, cand.iterrows()):
            row = r.to_dict()
            row.update(x=x, y=y, role=role, role_label=ROLES[role][1], role_visual=ROLES[role][2],
                       slot=si)
            placed_rows.append(row)
            used.add(r.name)
        for si, (role, x, y) in cat_slots[len(cand):]:
            empty.append({"x": x, "y": y, "role": role, "role_label": ROLES[role][1],
                          "cat": cat, "cat_label": CATEGORIES[cat]})
    placed = pd.DataFrame(placed_rows)
    bench = p[~p.index.isin(used)].copy()
    return placed, bench, empty
