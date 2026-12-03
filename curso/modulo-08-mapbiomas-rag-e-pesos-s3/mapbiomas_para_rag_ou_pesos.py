#!/usr/bin/env python3
"""Módulo 8 (Estrela): Converte CSV ou XLSX do MapBiomas na raiz em Micro-RAG (rag_kb.bin) e/ou Pesos SFT (TNY3)."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import re
import subprocess
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODULE_DIR = pathlib.Path(__file__).resolve().parent
COURSE_DIR = MODULE_DIR.parent
REPO_ROOT = COURSE_DIR.parent
MOD3_DIR = COURSE_DIR / "modulo-03-tokenizador-bpe-embarcado"
MOD5_DIR = COURSE_DIR / "modulo-05-fabrica-dados-destilacao"

for p in (MODULE_DIR, MOD3_DIR, MOD5_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lab01_preparar_dataset_chat import (  # noqa: E402
    build_base_sft_rows,
    build_rag1_bin,
    collect_base_rag_entries,
    export_placeholder_tny3,
    load_custom_qa_groups,
    prepare_vocab_and_header,
    sanitize_pipe,
    strip_accents,
)

STATE_UF: dict[str, str] = {
    "Acre": "AC", "Alagoas": "AL", "Amapá": "AP", "Amazonas": "AM", "Bahia": "BA",
    "Ceará": "CE", "Distrito Federal": "DF", "Espírito Santo": "ES", "Goiás": "GO",
    "Maranhão": "MA", "Mato Grosso": "MT", "Mato Grosso do Sul": "MS", "Minas Gerais": "MG",
    "Pará": "PA", "Paraíba": "PB", "Paraná": "PR", "Pernambuco": "PE", "Piauí": "PI",
    "Rio de Janeiro": "RJ", "Rio Grande do Norte": "RN", "Rio Grande do Sul": "RS",
    "Rondônia": "RO", "Roraima": "RR", "Santa Catarina": "SC", "São Paulo": "SP",
    "Sergipe": "SE", "Tocantins": "TO",
}

LEGEND_PT_FALLBACK: dict[int, str] = {
    0: "Não observado",
    1: "Floresta",
    3: "Formação Florestal",
    4: "Formação Savânica",
    5: "Mangue",
    6: "Floresta Alagável",
    7: "Savana Alagada",
    9: "Silvicultura",
    10: "Vegetação Herbácea e Arbustiva",
    11: "Campo Alagado e Área Pantanosa",
    12: "Formação Campestre",
    13: "Mosaico Herbáceo-Arbustivo",
    14: "Agropecuária",
    15: "Pastagem",
    18: "Agricultura",
    19: "Lavoura Temporária",
    20: "Cana",
    21: "Mosaico de Usos",
    22: "Área não Vegetada",
    23: "Praia, Duna e Areal",
    24: "Área Urbanizada",
    25: "Outras Áreas não Vegetadas",
    26: "Corpo D'água",
    29: "Afloramento Rochoso",
    30: "Mineração",
    31: "Aquicultura",
    32: "Apicum",
    33: "Rio, Lago e Oceano",
    35: "Dendê",
    36: "Lavoura Perene",
    39: "Soja",
    40: "Arroz",
    41: "Outras Lavouras Temporárias",
    46: "Café",
    47: "Citrus",
    48: "Outras Lavouras Perenes",
    49: "Restinga Arbórea",
    50: "Restinga Herbácea ou Arbustiva",
    62: "Algodão",
    75: "Usina Fotovoltaica",
    77: "Formação Herbáceo-Arbustiva",
    84: "Marisma",
    91: "Parque Eólico",
}

LVL1_PT: dict[str, str] = {
    "1. Forest": "Floresta",
    "2. Herbaceous and Shrubby Vegetation": "Vegetação Herbácea e Arbustiva",
    "3. Farming": "Agropecuária",
    "4. Non vegetated area": "Área não Vegetada",
    "5. Water": "Água",
    "7. Not Observed": "Não Observado",
}

KEY_STATE_CLASSES: list[tuple[int, str]] = [
    (3, "Formação Florestal"),
    (15, "Pastagem"),
    (39, "Soja"),
    (30, "Mineração"),
    (24, "Área Urbanizada"),
    (9, "Silvicultura"),
    (20, "Cana"),
]

RANKING_TOPICS: list[tuple[str, int, str]] = [
    ("Floresta", 3, "Formação Florestal"),
    ("Pastagem", 15, "Pastagem"),
    ("Soja", 39, "Soja"),
    ("Mineração", 30, "Mineração"),
    ("Área Urbanizada", 24, "Área Urbanizada"),
    ("Silvicultura", 9, "Silvicultura"),
    ("Cana", 20, "Cana"),
    ("Água", 33, "Rio, Lago e Oceano"),
]


def norm_key(text: str) -> str:
    return strip_accents(text).lower().strip()


def clean_class_name(name: str) -> str:
    """Remove prefixo numérico tipo '3.2.1.1. Soja' -> 'Soja' e sufixo '(beta)'."""
    s = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", name.strip())
    s = re.sub(r"\s*\(beta\)\s*", "", s, flags=re.I)
    return " ".join(s.split())


def fmt_ha(val: float) -> str:
    if abs(val) >= 1_000_000.0:
        return f"{val / 1_000_000.0:.2f}M ha".replace(".", ",")
    if abs(val) >= 100_000.0:
        return f"{val / 1_000.0:.0f}k ha"
    if abs(val) >= 1_000.0:
        return f"{val / 1_000.0:.1f}k ha".replace(".", ",")
    if abs(val) >= 10.0:
        return f"{val:.0f} ha"
    if abs(val) > 0.05:
        return f"{val:.1f} ha".replace(".", ",")
    return "0 ha"


def fmt_pct(v0: float, v1: float) -> str:
    if v0 <= 1e-6:
        return "+0,0%" if v1 <= 1e-6 else "novo"
    pct = ((v1 - v0) / v0) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%".replace(".", ",")


def fit_utf8(text: str, max_bytes: int = 310) -> str:
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    cut = b[: max_bytes - 3]
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    return cut.decode("utf-8", errors="ignore").rstrip(" ,;.") + "..."


def find_root_mapbiomas_file(root: pathlib.Path) -> pathlib.Path:
    """Localiza automaticamente CSV (prioritário) ou XLSX do MapBiomas na raiz do repositório."""
    csv_prio = sorted(root.glob("MAPBIOMAS*.csv")) + sorted(root.glob("mapbiomas*.csv"))
    if csv_prio:
        return csv_prio[0]
    csv_any = [
        p for p in sorted(root.glob("*.csv"))
        if any(k in p.name.lower() for k in ("mapbiomas", "coverage", "col."))
    ]
    if csv_any:
        return csv_any[0]
    xlsx_prio = sorted(root.glob("MAPBIOMAS*.xlsx")) + sorted(root.glob("*mapbiomas*.xlsx"))
    if xlsx_prio:
        return xlsx_prio[0]
    raise FileNotFoundError(
        f"Nenhum CSV ou XLSX do MapBiomas encontrado na raiz ({root}). Use --input <caminho>."
    )


def _col_idx(ref: str) -> int:
    c = 0
    for ch in ref:
        if "A" <= ch <= "Z":
            c = c * 26 + (ord(ch) - 64)
        else:
            break
    return c - 1


def _resolve_xlsx_sheets(z: zipfile.ZipFile) -> dict[str, str]:
    ns_wb = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ns_rel = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    ns_r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    rels: dict[str, str] = {}
    rel_root = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    for el in rel_root.findall(f"{ns_rel}Relationship"):
        tgt = el.attrib.get("Target", "").lstrip("/")
        if not tgt.startswith("xl/"):
            tgt = "xl/" + tgt
        rels[el.attrib["Id"]] = tgt
    wb_root = ET.fromstring(z.read("xl/workbook.xml"))
    out: dict[str, str] = {}
    for sh in wb_root.findall(f".//{ns_wb}sheet"):
        name = sh.attrib.get("name", "")
        rid = sh.attrib.get(ns_r, "")
        if rid in rels:
            out[name] = rels[rid]
    return out


def _iter_xlsx_rows(z: zipfile.ZipFile, sheet_path: str, sst: list[str]):
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with z.open(sheet_path) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag == ns + "row":
                row: list[str | None] = []
                for c in el:
                    ref = c.attrib.get("r", "")
                    idx = _col_idx(ref) if ref else len(row)
                    if idx >= len(row):
                        row.extend([None] * (idx - len(row) + 1))
                    t = c.attrib.get("t")
                    v = c.find(ns + "v")
                    val: str | None = None
                    if v is not None and v.text is not None:
                        val = sst[int(v.text)] if t == "s" else v.text
                    elif t == "inlineStr":
                        is_el = c.find(ns + "is")
                        if is_el is not None:
                            val = "".join(x.text or "" for x in is_el.iter(ns + "t"))
                    row[idx] = val
                yield row
                el.clear()


def stream_mapbiomas_rows(
    input_path: pathlib.Path,
    export_csv_path: pathlib.Path | None = None,
):
    """Itera (header, rows_iter, legend_pt) lendo tanto .csv quanto .xlsx sem carregar tudo em RAM."""
    suffix = input_path.suffix.lower()
    legend_pt = dict(LEGEND_PT_FALLBACK)

    if suffix == ".csv":
        raw_sample = input_path.read_bytes()[:8192]
        enc = "utf-8-sig"
        try:
            sample_txt = raw_sample.decode(enc)
        except UnicodeDecodeError:
            enc = "latin-1"
            sample_txt = raw_sample.decode(enc, errors="replace")
        delim = ";" if sample_txt.count(";") > sample_txt.count(",") else ","

        def gen_csv():
            with input_path.open("r", encoding=enc, newline="") as f:
                reader = csv.reader(f, delimiter=delim)
                header = [str(c).strip() for c in next(reader)]
                writer = None
                out_f = None
                if export_csv_path is not None:
                    export_csv_path.parent.mkdir(parents=True, exist_ok=True)
                    out_f = export_csv_path.open("w", encoding="utf-8", newline="")
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                try:
                    yield ("__HEADER__", header)
                    for row in reader:
                        if writer is not None:
                            writer.writerow(row)
                        yield ("__ROW__", row)
                finally:
                    if out_f is not None:
                        out_f.close()

        return legend_pt, gen_csv()

    if suffix in (".xlsx", ".xlsm"):
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

        def gen_xlsx():
            with zipfile.ZipFile(input_path) as z:
                sheets = _resolve_xlsx_sheets(z)
                sst: list[str] = []
                if "xl/sharedStrings.xml" in z.namelist():
                    with z.open("xl/sharedStrings.xml") as f:
                        for _, el in ET.iterparse(f, events=("end",)):
                            if el.tag == ns + "si":
                                sst.append("".join(t.text or "" for t in el.iter(ns + "t")))
                                el.clear()

                if "LEGEND_CODE" in sheets:
                    for i, r in enumerate(_iter_xlsx_rows(z, sheets["LEGEND_CODE"], sst)):
                        if i >= 3 and len(r) >= 4 and r[3] is not None and r[1]:
                            try:
                                legend_pt[int(float(str(r[3])))] = clean_class_name(str(r[1]))
                            except ValueError:
                                pass

                data_sheet = None
                for cand in ("COVERAGE_11", "COVERAGE_10", "COVERAGE"):
                    if cand in sheets:
                        data_sheet = sheets[cand]
                        break
                if data_sheet is None:
                    for name, spath in sheets.items():
                        if name not in ("READ_ME", "METADATA", "LEGEND_CODE", "PIVOT_COVERAGE"):
                            data_sheet = spath
                            break
                if data_sheet is None:
                    raise ValueError(f"Nenhuma aba de cobertura encontrada em {input_path}")

                out_f = None
                writer = None
                try:
                    header: list[str] = []
                    for i, row in enumerate(_iter_xlsx_rows(z, data_sheet, sst)):
                        if i == 0:
                            header = [str(c).strip() if c is not None else "" for c in row]
                            if export_csv_path is not None:
                                export_csv_path.parent.mkdir(parents=True, exist_ok=True)
                                out_f = export_csv_path.open("w", encoding="utf-8", newline="")
                                writer = csv.writer(out_f)
                                writer.writerow(header)
                            yield ("__HEADER__", header)
                            continue
                        if len(row) < len(header):
                            row = list(row) + [""] * (len(header) - len(row))
                        if writer is not None:
                            writer.writerow(["" if v is None else v for v in row])
                        yield ("__ROW__", row)
                finally:
                    if out_f is not None:
                        out_f.close()

        return legend_pt, gen_xlsx()

    raise ValueError(f"Formato não suportado: {input_path.suffix}. Use .csv ou .xlsx")


@dataclass
class StatsPair:
    y0: float = 0.0
    y1: float = 0.0

    def add(self, a0: float, a1: float) -> None:
        self.y0 += a0
        self.y1 += a1


@dataclass
class MuniAgg:
    geocode: str
    name: str
    state: str
    uf: str
    biomes: set[str] = field(default_factory=set)
    total: StatsPair = field(default_factory=StatsPair)
    forest: StatsPair = field(default_factory=StatsPair)
    agro: StatsPair = field(default_factory=StatsPair)
    by_class: dict[int, StatsPair] = field(default_factory=lambda: defaultdict(StatsPair))


def _col_map(header: list[str]) -> tuple[dict[str, int], list[tuple[int, int]]]:
    idx = {h.lower(): i for i, h in enumerate(header)}
    years: list[tuple[int, int]] = []
    for i, h in enumerate(header):
        m = re.fullmatch(r"y?((?:19|20)\d{2})", h.lower())
        if m:
            years.append((int(m.group(1)), i))
    years.sort()
    if not years:
        raise ValueError(f"Nenhuma coluna de ano (ex: y1985..y2025) encontrada em {header[:20]}")
    return idx, years


def _to_float(val: object) -> float:
    if val is None or val == "":
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return 0.0
    return float(s.replace(",", ".")) if ("," in s and "." not in s) else float(s)


def aggregate_mapbiomas(
    input_path: pathlib.Path,
    export_csv_path: pathlib.Path | None = None,
    filter_state: str | None = None,
    filter_biome: str | None = None,
    filter_muni: str | None = None,
) -> dict[str, object]:
    """Lê e agrega o MapBiomas CSV/XLSX por Brasil, biomas, regiões, estados, classes e municípios."""
    t0 = time.perf_counter()
    legend_pt, row_stream = stream_mapbiomas_rows(input_path, export_csv_path)

    f_state = norm_key(filter_state) if filter_state else ""
    f_biome = norm_key(filter_biome) if filter_biome else ""
    f_muni = norm_key(filter_muni) if filter_muni else ""

    col: dict[str, int] = {}
    years: list[tuple[int, int]] = []
    y0_yr, y0_col = 0, -1
    y1_yr, y1_col = 0, -1

    total_all = StatsPair()
    by_lvl0: dict[str, StatsPair] = defaultdict(StatsPair)
    by_lvl1: dict[str, StatsPair] = defaultdict(StatsPair)
    by_biome: dict[str, StatsPair] = defaultdict(StatsPair)
    biome_lvl1: dict[str, dict[str, StatsPair]] = defaultdict(lambda: defaultdict(StatsPair))
    by_region: dict[str, StatsPair] = defaultdict(StatsPair)
    region_lvl1: dict[str, dict[str, StatsPair]] = defaultdict(lambda: defaultdict(StatsPair))
    by_state: dict[str, StatsPair] = defaultdict(StatsPair)
    state_lvl1: dict[str, dict[str, StatsPair]] = defaultdict(lambda: defaultdict(StatsPair))
    state_class: dict[str, dict[int, StatsPair]] = defaultdict(lambda: defaultdict(StatsPair))
    by_class: dict[int, StatsPair] = defaultdict(StatsPair)
    class_state: dict[int, dict[str, StatsPair]] = defaultdict(lambda: defaultdict(StatsPair))
    class_biome: dict[int, dict[str, StatsPair]] = defaultdict(lambda: defaultdict(StatsPair))
    class_meta_en: dict[int, str] = {}
    munis: dict[str, MuniAgg] = {}

    rows_read = 0
    rows_kept = 0

    for kind, payload in row_stream:
        if kind == "__HEADER__":
            col, years = _col_map(payload)  # type: ignore[arg-type]
            y0_yr, y0_col = years[0]
            y1_yr, y1_col = years[-1]
            continue

        rows_read += 1
        r = payload
        biome = str(r[col["biome"]] or "").strip() if "biome" in col else ""
        region = str(r[col["region"]] or "").strip() if "region" in col else ""
        state = str(r[col["state"]] or "").strip() if "state" in col else ""
        muni = str(r[col["municipality"]] or "").strip() if "municipality" in col else ""
        geocode = str(r[col["geocode"]] or "").strip() if "geocode" in col else muni
        uf = STATE_UF.get(state, state[:2].upper())

        if f_state and norm_key(state) != f_state and norm_key(uf) != f_state:
            continue
        if f_biome and f_biome not in norm_key(biome):
            continue
        if f_muni and f_muni not in norm_key(muni):
            continue

        rows_kept += 1
        cls_raw = r[col["class"]]
        cid = int(float(str(cls_raw))) if cls_raw not in (None, "") else 0
        lvl0 = str(r[col["class_level_0"]] or "").strip() if "class_level_0" in col else ""
        lvl1 = str(r[col["class_level_1"]] or "").strip() if "class_level_1" in col else ""
        lvl4 = str(r[col["class_level_4"]] or "").strip() if "class_level_4" in col else ""
        if cid not in class_meta_en and lvl4:
            class_meta_en[cid] = clean_class_name(lvl4)

        a0 = _to_float(r[y0_col])
        a1 = _to_float(r[y1_col])

        total_all.add(a0, a1)
        if lvl0:
            by_lvl0[lvl0].add(a0, a1)
        if lvl1:
            by_lvl1[lvl1].add(a0, a1)
        if biome:
            by_biome[biome].add(a0, a1)
            if lvl1:
                biome_lvl1[biome][lvl1].add(a0, a1)
        if region:
            by_region[region].add(a0, a1)
            if lvl1:
                region_lvl1[region][lvl1].add(a0, a1)
        if state:
            by_state[state].add(a0, a1)
            if lvl1:
                state_lvl1[state][lvl1].add(a0, a1)
            state_class[state][cid].add(a0, a1)

        by_class[cid].add(a0, a1)
        if state:
            class_state[cid][state].add(a0, a1)
        if biome:
            class_biome[cid][biome].add(a0, a1)

        m_key = f"{geocode}|{state}"
        if m_key not in munis:
            munis[m_key] = MuniAgg(geocode=geocode, name=muni, state=state, uf=uf)
        ma = munis[m_key]
        if biome:
            ma.biomes.add(biome)
        ma.total.add(a0, a1)
        if lvl1 == "1. Forest":
            ma.forest.add(a0, a1)
        elif lvl1 == "3. Farming":
            ma.agro.add(a0, a1)
        ma.by_class[cid].add(a0, a1)

    return {
        "elapsed_s": time.perf_counter() - t0,
        "rows_read": rows_read,
        "rows_kept": rows_kept,
        "y0": y0_yr,
        "y1": y1_yr,
        "legend_pt": legend_pt,
        "total_all": total_all,
        "by_lvl0": by_lvl0,
        "by_lvl1": by_lvl1,
        "by_biome": by_biome,
        "biome_lvl1": biome_lvl1,
        "by_region": by_region,
        "region_lvl1": region_lvl1,
        "by_state": by_state,
        "state_lvl1": state_lvl1,
        "state_class": state_class,
        "by_class": by_class,
        "class_state": class_state,
        "class_biome": class_biome,
        "class_meta_en": class_meta_en,
        "munis": munis,
        "filtered": bool(f_state or f_biome or f_muni),
    }


def build_mapbiomas_rag_and_sft(
    agg: dict[str, object],
    escopo: str = "completo",
    max_pesos_munis: int = 100,
) -> tuple[list[tuple[str, str, str, str, int]], list[dict[str, object]], list[dict[str, object]]]:
    """Constrói fichas RAG (flags=2 macro, flags=1 municípios) e pares SFT + eval do MapBiomas."""
    y0: int = agg["y0"]  # type: ignore[assignment]
    y1: int = agg["y1"]  # type: ignore[assignment]
    legend_pt: dict[int, str] = agg["legend_pt"]  # type: ignore[assignment]
    total_all: StatsPair = agg["total_all"]  # type: ignore[assignment]
    by_lvl0: dict[str, StatsPair] = agg["by_lvl0"]  # type: ignore[assignment]
    by_lvl1: dict[str, StatsPair] = agg["by_lvl1"]  # type: ignore[assignment]
    by_biome: dict[str, StatsPair] = agg["by_biome"]  # type: ignore[assignment]
    biome_lvl1: dict[str, dict[str, StatsPair]] = agg["biome_lvl1"]  # type: ignore[assignment]
    by_region: dict[str, StatsPair] = agg["by_region"]  # type: ignore[assignment]
    region_lvl1: dict[str, dict[str, StatsPair]] = agg["region_lvl1"]  # type: ignore[assignment]
    by_state: dict[str, StatsPair] = agg["by_state"]  # type: ignore[assignment]
    state_lvl1: dict[str, dict[str, StatsPair]] = agg["state_lvl1"]  # type: ignore[assignment]
    state_class: dict[str, dict[int, StatsPair]] = agg["state_class"]  # type: ignore[assignment]
    by_class: dict[int, StatsPair] = agg["by_class"]  # type: ignore[assignment]
    class_state: dict[int, dict[str, StatsPair]] = agg["class_state"]  # type: ignore[assignment]
    class_biome: dict[int, dict[str, StatsPair]] = agg["class_biome"]  # type: ignore[assignment]
    class_meta_en: dict[int, str] = agg["class_meta_en"]  # type: ignore[assignment]
    munis: dict[str, MuniAgg] = agg["munis"]  # type: ignore[assignment]

    rag_docs: list[tuple[str, str, str, str, int]] = []
    sft_rows: list[dict[str, object]] = []
    eval_probes: list[dict[str, object]] = []

    def add_macro(doc_id: str, title: str, kw: str, body: str, qs: list[str], weight: int = 1) -> str:
        b = fit_utf8(sanitize_pipe(body), 310)
        rag_docs.append((doc_id, sanitize_pipe(title), kw, b, 2))
        for i, q in enumerate(qs):
            q_clean = " ".join(q.split())
            q_ascii = strip_accents(q_clean).lower()
            for _ in range(weight):
                sft_rows.append({"ctx": "", "turns": [{"user": q_clean, "assistant": b}]})
                if i == 0 and q_ascii != q_clean.lower():
                    sft_rows.append({"ctx": "", "turns": [{"user": q_ascii, "assistant": b}]})
            sft_rows.append({"ctx": f"[RAG] {b}", "turns": [{"user": q_clean, "assistant": b}]})
        return b

    # 1. Brasil geral + Nível 0 + Nível 1
    nat = by_lvl0.get("Natural", StatsPair())
    ant = by_lvl0.get("Antropic", StatsPair())
    fl = by_lvl1.get("1. Forest", StatsPair())
    ag = by_lvl1.get("3. Farming", StatsPair())
    br_body = (
        f"MapBiomas Col. 11 Brasil ({y0}-{y1}, {len(munis)} municípios): total {fmt_ha(total_all.y1)}. "
        f"Natural {fmt_ha(nat.y1)} ({fmt_pct(nat.y0, nat.y1)}), Antrópico {fmt_ha(ant.y1)} ({fmt_pct(ant.y0, ant.y1)}). "
        f"Floresta {fmt_ha(fl.y1)}, Agropecuária {fmt_ha(ag.y1)}."
    )
    add_macro(
        "mb_brasil_geral",
        "Brasil - MapBiomas Col. 11",
        f"brasil nacional natural antropico floresta agropecuaria mapbiomas col11 {y0} {y1}",
        br_body,
        [
            f"qual o resumo do mapbiomas brasil {y1}?",
            "cobertura natural e antropica no brasil mapbiomas",
        ],
        weight=2,
    )

    for l1_en, sp in by_lvl1.items():
        l1_pt = LVL1_PT.get(l1_en, clean_class_name(l1_en))
        share = (sp.y1 / total_all.y1 * 100.0) if total_all.y1 > 0 else 0.0
        slug = re.sub(r"[^a-z0-9]+", "_", strip_accents(l1_pt).lower()).strip("_")
        share_str = f"{share:.1f}%".replace(".", ",")
        b = add_macro(
            f"mb_br_l1_{slug}",
            f"Brasil - {l1_pt}",
            f"brasil nacional {l1_pt} {l1_en} {y0} {y1} cobertura mapbiomas",
            f"Brasil ({l1_pt}, MapBiomas Col. 11): {fmt_ha(sp.y1)} em {y1} ({share_str} do país). Em {y0} era {fmt_ha(sp.y0)} (variação {fmt_pct(sp.y0, sp.y1)}).",
            [
                f"qual a cobertura de {l1_pt.lower()} no brasil em {y1}?",
                f"quanto o brasil tem de {l1_pt.lower()} no mapbiomas?",
                f"evolucao de {l1_pt.lower()} no brasil {y0} {y1}",
            ],
            weight=2,
        )
        if l1_en == "1. Forest":
            eval_probes.append({"ctx": f"[RAG] {b}", "turns": [{"user": f"cobertura floresta Brasil {y1}", "assistant": b}]})

    # 2. Biomas
    for biome, sp in sorted(by_biome.items()):
        l1s = biome_lvl1[biome]
        fl_b = l1s.get("1. Forest", StatsPair())
        hb_b = l1s.get("2. Herbaceous and Shrubby Vegetation", StatsPair())
        ag_b = l1s.get("3. Farming", StatsPair())
        nv_b = l1s.get("4. Non vegetated area", StatsPair())
        slug = re.sub(r"[^a-z0-9]+", "_", strip_accents(biome).lower()).strip("_")
        b = add_macro(
            f"mb_bioma_{slug}",
            f"Bioma {biome}",
            f"bioma {biome} floresta agropecuaria herbacea {y0} {y1} mapbiomas",
            (
                f"Bioma {biome} ({y0}-{y1}): área {fmt_ha(sp.y1)}. "
                f"Floresta {fmt_ha(fl_b.y0)}->{fmt_ha(fl_b.y1)} ({fmt_pct(fl_b.y0, fl_b.y1)}); "
                f"Agropecuária {fmt_ha(ag_b.y0)}->{fmt_ha(ag_b.y1)} ({fmt_pct(ag_b.y0, ag_b.y1)}); "
                f"Herbácea {fmt_ha(hb_b.y1)}; Não veg. {fmt_ha(nv_b.y1)}."
            ),
            [
                f"dados do bioma {biome.lower()} {y0} {y1}",
                f"quanto de floresta e agropecuaria tem o bioma {biome.lower()}?",
            ],
            weight=2,
        )
        if "amazon" in strip_accents(biome).lower():
            eval_probes.append({"ctx": f"[RAG] {b}", "turns": [{"user": f"bioma Amazonia {y0} {y1}", "assistant": b}]})

    # 3. Regiões
    for reg, sp in sorted(by_region.items()):
        l1s = region_lvl1[reg]
        fl_r = l1s.get("1. Forest", StatsPair())
        ag_r = l1s.get("3. Farming", StatsPair())
        slug = re.sub(r"[^a-z0-9]+", "_", strip_accents(reg).lower()).strip("_")
        add_macro(
            f"mb_reg_{slug}",
            f"Região {reg}",
            f"regiao {reg} floresta agropecuaria {y0} {y1} mapbiomas",
            f"Região {reg} ({y0}-{y1}): área {fmt_ha(sp.y1)}. Floresta {fmt_ha(fl_r.y0)}->{fmt_ha(fl_r.y1)} ({fmt_pct(fl_r.y0, fl_r.y1)}); Agropecuária {fmt_ha(ag_r.y0)}->{fmt_ha(ag_r.y1)} ({fmt_pct(ag_r.y0, ag_r.y1)}).",
            [f"cobertura na regiao {reg.lower()} mapbiomas {y1}"],
            weight=1,
        )

    # 4. Estados + Estado x Classe
    if escopo in ("estados", "completo"):
        for state, sp in sorted(by_state.items()):
            uf = STATE_UF.get(state, state[:2].upper())
            l1s = state_lvl1[state]
            fl_s = l1s.get("1. Forest", StatsPair())
            ag_s = l1s.get("3. Farming", StatsPair())
            nv_s = l1s.get("4. Non vegetated area", StatsPair())
            c_pairs = sorted(state_class[state].items(), key=lambda kv: kv[1].y1, reverse=True)
            top3 = ", ".join(f"{legend_pt.get(cid, str(cid))} {fmt_ha(csp.y1)}" for cid, csp in c_pairs[:3] if csp.y1 > 0)
            slug = uf.lower()
            b = add_macro(
                f"mb_uf_{slug}",
                state,
                f"estado {state} {uf} floresta agropecuaria {y0} {y1} mapbiomas",
                f"{state} ({uf}, {y0}-{y1}): total {fmt_ha(sp.y1)}. Floresta {fmt_ha(fl_s.y0)}->{fmt_ha(fl_s.y1)} ({fmt_pct(fl_s.y0, fl_s.y1)}), Agro {fmt_ha(ag_s.y1)}, Não veg. {fmt_ha(nv_s.y1)}. Top {y1}: {top3}.",
                [
                    f"cobertura no estado {state.lower()} {y1}",
                    f"como esta a floresta e agropecuaria em {state.lower()} ({uf})?",
                ],
                weight=2,
            )
            if uf == "PA":
                eval_probes.append({"ctx": f"[RAG] {b}", "turns": [{"user": "cobertura no Para", "assistant": b}]})

            for cid, cname in KEY_STATE_CLASSES:
                csp = state_class[state].get(cid)
                if not csp or (csp.y1 <= 0.1 and csp.y0 <= 0.1):
                    continue
                cslug = re.sub(r"[^a-z0-9]+", "_", strip_accents(cname).lower()).strip("_")
                bc = add_macro(
                    f"mb_uf_{slug}_{cslug}",
                    f"{state} - {cname}",
                    f"estado {state} {uf} {cname} {y0} {y1} classe {cid}",
                    f"{cname} em {state} ({uf}): {fmt_ha(csp.y1)} em {y1} vs {fmt_ha(csp.y0)} em {y0} (variação {fmt_pct(csp.y0, csp.y1)}).",
                    [f"{cname.lower()} em {state.lower()} {y0} {y1}"],
                    weight=1,
                )
                if uf == "PA" and cid == 30:
                    eval_probes.append({"ctx": f"[RAG] {bc}", "turns": [{"user": "mineracao no Para", "assistant": bc}]})

    # 5. Classes da Legenda Col. 11
    for cid, sp in sorted(by_class.items()):
        cname = legend_pt.get(cid, class_meta_en.get(cid, f"Classe {cid}"))
        top_st = sorted(class_state[cid].items(), key=lambda kv: kv[1].y1, reverse=True)[:3]
        top_st_str = ", ".join(f"{STATE_UF.get(s, s[:2])} ({fmt_ha(v.y1)})" for s, v in top_st if v.y1 > 0) or "n/d"
        top_bio = sorted(class_biome[cid].items(), key=lambda kv: kv[1].y1, reverse=True)[:2]
        top_bio_str = ", ".join(f"{b} ({fmt_ha(v.y1)})" for b, v in top_bio if v.y1 > 0) or "n/d"
        en_name = class_meta_en.get(cid, "")
        b = add_macro(
            f"mb_cls_{cid}",
            f"Classe {cid} {cname}",
            f"classe {cid} codigo pixel legenda {cname} {en_name} {y0} {y1}",
            f"Classe {cid} ({cname}, MapBiomas Col. 11): {fmt_ha(sp.y1)} no Brasil em {y1} vs {fmt_ha(sp.y0)} em {y0} ({fmt_pct(sp.y0, sp.y1)}). Líderes: {top_st_str}. Biomas: {top_bio_str}.",
            [
                f"o que mostra a classe {cid} {cname.lower()} no mapbiomas?",
                f"area de {cname.lower()} no brasil em {y1}",
            ],
            weight=2,
        )
        if cid == 30:
            eval_probes.append({"ctx": f"[RAG] {b}", "turns": [{"user": f"classe {cid} mineracao", "assistant": b}]})

    # 6. Rankings Top-10 Municípios
    muni_list = list(munis.values())
    for topic, cid, cname in RANKING_TOPICS:
        if topic == "Floresta":
            ranked = sorted(muni_list, key=lambda m: m.forest.y1, reverse=True)[:10]
            items = [(m, m.forest.y1) for m in ranked if m.forest.y1 > 0]
        elif topic == "Água":
            ranked = sorted(muni_list, key=lambda m: m.by_class[33].y1 + m.by_class[31].y1, reverse=True)[:10]
            items = [(m, m.by_class[33].y1 + m.by_class[31].y1) for m in ranked if (m.by_class[33].y1 + m.by_class[31].y1) > 0]
        else:
            ranked = sorted(muni_list, key=lambda m: m.by_class[cid].y1, reverse=True)[:10]
            items = [(m, m.by_class[cid].y1) for m in ranked if m.by_class[cid].y1 > 0]
        if not items:
            continue
        top_txt = "; ".join(f"{i+1}) {m.name}/{m.uf} {fmt_ha(val)}" for i, (m, val) in enumerate(items[:8]))
        slug = re.sub(r"[^a-z0-9]+", "_", strip_accents(topic).lower()).strip("_")
        b = add_macro(
            f"mb_rank_{slug}",
            f"Ranking municípios {topic}",
            f"ranking top maiores lideres municipios {topic} {cname} {y1}",
            f"Top municípios em {topic} ({y1}, MapBiomas): {top_txt}.",
            [
                f"ranking municipios {topic.lower()} {y1}",
                f"quais os maiores municipios em {topic.lower()} no brasil?",
            ],
            weight=2,
        )
        if cid == 39:
            eval_probes.append({"ctx": f"[RAG] {b}", "turns": [{"user": "ranking municipios soja", "assistant": b}]})

    # Ranking perda florestal 1985->2025
    fl_loss = sorted(muni_list, key=lambda m: (m.forest.y0 - m.forest.y1), reverse=True)[:8]
    fl_items = [(m, m.forest.y0 - m.forest.y1) for m in fl_loss if (m.forest.y0 - m.forest.y1) > 0]
    if fl_items:
        loss_txt = "; ".join(f"{i+1}) {m.name}/{m.uf} -{fmt_ha(val)}" for i, (m, val) in enumerate(fl_items))
        add_macro(
            "mb_rank_perda_floresta",
            "Ranking perda florestal",
            f"ranking perda desmatamento floresta municipios {y0} {y1}",
            f"Municípios com maior redução de Floresta ({y0}-{y1}): {loss_txt}.",
            [f"municipios com maior perda florestal {y0} {y1}"],
            weight=1,
        )

    # 7. Municípios (RAG completo + seleção estratégica para SFT)
    if escopo == "completo":
        # Seleciona top municípios diversos para SFT nos pesos (RAG tem TODOS!)
        scored_for_sft: list[tuple[float, MuniAgg]] = []
        for m in muni_list:
            s = m.total.y1 + 8.0 * m.by_class[30].y1 + 2.0 * m.by_class[39].y1 + 4.0 * m.by_class[24].y1
            scored_for_sft.append((s, m))
        scored_for_sft.sort(key=lambda t: t[0], reverse=True)
        sft_geo_set = {m.geocode + "|" + m.state for _, m in scored_for_sft[:max_pesos_munis]}

        for m in sorted(muni_list, key=lambda x: (x.state, x.name)):
            bio_str = "/".join(sorted(m.biomes)) if m.biomes else "Brasil"
            top_c = sorted(m.by_class.items(), key=lambda kv: kv[1].y1, reverse=True)
            top_parts = [f"{legend_pt.get(cid, str(cid))} {fmt_ha(csp.y1)}" for cid, csp in top_c[:3] if csp.y1 > 0]
            top_str = ", ".join(top_parts) if top_parts else "n/d"
            top_kw = " ".join(legend_pt.get(cid, "") for cid, csp in top_c[:2] if csp.y1 > 0)

            body = fit_utf8(
                f"{m.name}/{m.uf} ({bio_str}, {y1}): total {fmt_ha(m.total.y1)}. "
                f"Usos: {top_str}. Floresta: {fmt_ha(m.forest.y0)}->{fmt_ha(m.forest.y1)} ({fmt_pct(m.forest.y0, m.forest.y1)}); Agro: {fmt_ha(m.agro.y1)}.",
                305,
            )
            title = f"{m.name} - {m.state}"
            kw = f"{m.uf} {bio_str} municipio {top_kw}"
            rag_docs.append((f"mb_m_{m.geocode}", sanitize_pipe(title), kw, sanitize_pipe(body), 1))

            if (m.geocode + "|" + m.state) in sft_geo_set:
                q1 = f"cobertura em {m.name} {m.uf}"
                q2 = f"dados mapbiomas {m.name} {m.state}"
                sft_rows.append({"ctx": f"[RAG] {body}", "turns": [{"user": q1, "assistant": body}]})
                sft_rows.append({"ctx": "", "turns": [{"user": q2, "assistant": body}]})

            nl = norm_key(m.name)
            if (nl == "breu branco" and m.uf == "PA") or (nl == "altamira" and m.uf == "PA"):
                eval_probes.append({"ctx": f"[RAG] {body}", "turns": [{"user": f"{m.name} {m.uf}", "assistant": body}]})

    return rag_docs, sft_rows, eval_probes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Converte CSV/XLSX do MapBiomas na raiz em Micro-RAG e/ou Pesos TNY3-S3.")
    p.add_argument("--input", type=pathlib.Path, default=None, help="Caminho para CSV ou XLSX do MapBiomas (padrão: auto na raiz)")
    p.add_argument("--export-csv", type=pathlib.Path, default=None, help="Exporta também uma cópia CSV limpa da planilha")
    p.add_argument("--modo", choices=["rag", "pesos", "ambos"], default="ambos", help="Saída desejada (padrão: ambos)")
    p.add_argument("--escopo", choices=["resumo", "estados", "completo"], default="completo", help="Granularidade das fichas (padrão: completo)")
    p.add_argument("--estado", type=str, default=None, help="Filtra por estado ou UF (ex: PA ou Pará)")
    p.add_argument("--bioma", type=str, default=None, help="Filtra por bioma (ex: Amazônia)")
    p.add_argument("--municipio", type=str, default=None, help="Filtra por município (ex: Altamira)")
    p.add_argument("--somente-mapbiomas", action="store_true", help="Não mescla emergências e custom_qa do Módulo 7")
    p.add_argument("--max-pesos-municipios", type=int, default=100, help="Máximo de municípios no treino SFT dos pesos (padrão: 100)")
    p.add_argument("--vocab-size", type=int, default=4096, help="VOCAB BPE caso treine novo vocabulário")
    p.add_argument("--keep-vocab", type=pathlib.Path, default=None, help="Reutiliza tiny_vocab.bin existente")
    p.add_argument("--treinar", action="store_true", help="Executa o lab02_treinar_tny3_chat.py ao final")
    p.add_argument("--preset", choices=["chat_micro", "chat_full_s3"], default="chat_full_s3")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--q4", action="store_true")
    p.add_argument("--resume-from", type=pathlib.Path, default=None, help="Binário TNY3 inicial para fine-tuning")
    p.add_argument("--model", type=pathlib.Path, default=MODULE_DIR / "out" / "tny3_chat.bin")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = MODULE_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    input_path = args.input or find_root_mapbiomas_file(REPO_ROOT)
    print("=" * 88)
    print("MÓDULO 8 — CONVERSOR MAPBIOMAS (CSV/XLSX) -> MICRO-RAG E/OU PESOS TNY3-S3")
    print("=" * 88)
    print(f"Fonte      : {input_path}")
    print(f"Modo/Escopo: modo={args.modo} | escopo={args.escopo}")

    agg = aggregate_mapbiomas(
        input_path,
        export_csv_path=args.export_csv,
        filter_state=args.estado,
        filter_biome=args.bioma,
        filter_muni=args.municipio,
    )
    print(
        f"Agregado   : {agg['rows_kept']:,}/{agg['rows_read']:,} linhas | "
        f"{len(agg['munis']):,} municípios | {len(agg['by_state'])} UFs | "
        f"{len(agg['by_biome'])} biomas | anos {agg['y0']}..{agg['y1']} ({agg['elapsed_s']:.1f}s)"
    )

    mb_rag_docs, mb_sft_rows, mb_eval = build_mapbiomas_rag_and_sft(
        agg, escopo=args.escopo, max_pesos_munis=args.max_pesos_municipios
    )

    qa_groups = [] if args.somente_mapbiomas else load_custom_qa_groups(REPO_ROOT / "data" / "custom_qa.jsonl")
    rag_txt = MOD5_DIR / "data" / "fichas_emergencia_rag.txt"

    if args.modo in ("rag", "ambos"):
        mb_entries_path = out_dir / "mapbiomas_rag_entries.txt"
        mb_lines = [
            f"{doc_id} | {title} | {kw} | {body} | {flags}"
            for doc_id, title, kw, body, flags in mb_rag_docs
        ]
        mb_entries_path.write_text("\n".join(mb_lines) + "\n", encoding="utf-8")

        all_rag = [] if args.somente_mapbiomas else collect_base_rag_entries(rag_txt, qa_groups)
        all_rag.extend(mb_rag_docs)

        rag_blob = build_rag1_bin(all_rag, out_dir / "rag_catalog.txt", out_dir / "rag_kb.bin")
        pct_part = (len(rag_blob) / (4 * 1024 * 1024)) * 100.0
        print(
            f"[RAG] Gerado out/rag_kb.bin: {len(rag_blob):,} B ({pct_part:.1f}% de 4 MB) | "
            f"{len(all_rag):,} fichas ({len(mb_rag_docs):,} do MapBiomas)"
        )
        print(
            "      Gravar RAG em 0xA90000: esptool.exe --chip esp32s3 --port COM11 --baud 921600 "
            f"write-flash 0xA90000 \"{out_dir / 'rag_kb.bin'}\""
        )

    if args.modo in ("pesos", "ambos"):
        mb_sft_path = out_dir / "mapbiomas_sft.jsonl"
        mb_sft_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in mb_sft_rows) + "\n",
            encoding="utf-8",
        )

        if args.somente_mapbiomas:
            train_rows = list(mb_sft_rows)
            eval_rows = list(mb_eval)
            dist_groups: list[tuple[list[str], str]] = []
        else:
            train_rows, eval_rows, _, _, dist_groups = build_base_sft_rows(qa_groups, rag_txt, include_distances=False)
            train_rows.extend(mb_sft_rows)
            eval_rows = mb_eval[:6] + eval_rows

        rng.shuffle(train_rows)
        (out_dir / "dataset_chat_train.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
            encoding="utf-8",
        )
        (out_dir / "dataset_chat_eval.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
            encoding="utf-8",
        )

        keep_vocab = args.keep_vocab
        if keep_vocab is None and args.resume_from is not None:
            for cand in (out_dir / "tiny_vocab.bin", COURSE_DIR / "modulo-07-assistente-conversacional-tny3" / "out" / "tiny_vocab.bin"):
                if cand.exists():
                    keep_vocab = cand
                    break

        corpus_texts: list[str] = []
        if keep_vocab is None:
            corpus_pt = MOD3_DIR / "data" / "corpus_ptbr_dominio.txt"
            if corpus_pt.exists():
                corpus_texts.extend(
                    ln.strip() for ln in corpus_pt.read_text(encoding="utf-8").splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                )
            for r in train_rows + eval_rows:
                if r.get("ctx"):
                    corpus_texts.append(str(r["ctx"]))
                for t in r["turns"]:  # type: ignore[attr-defined]
                    corpus_texts.append(f"{t['user']} {t['assistant']}")
            for qs, ans in dist_groups:
                corpus_texts.append(f"{qs[0]} {ans}")

        tok = prepare_vocab_and_header(
            corpus_texts,
            out_dir / "tiny_vocab.bin",
            MODULE_DIR / "TinyMapBiomasS3" / "tiny_vocab.h",
            args.vocab_size,
            keep_vocab,
        )
        if not (out_dir / "tny3_chat.bin").exists():
            export_placeholder_tny3(out_dir / "tny3_chat_placeholder.bin", vocab_size=tok.vocab_size, seed=args.seed)

        print(
            f"[PESOS] Dataset SFT pronto: {len(train_rows):,} treino ({len(mb_sft_rows):,} MapBiomas) | "
            f"{len(eval_rows)} eval | VOCAB={tok.vocab_size}"
        )

        if args.treinar:
            cmd = [
                sys.executable,
                str(MODULE_DIR / "lab02_treinar_tny3_chat.py"),
                "--preset", args.preset,
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--lr", str(args.lr),
                "--model", str(args.model),
            ]
            if args.q4:
                cmd.append("--q4")
            if args.resume_from is not None:
                cmd.extend(["--resume-from", str(args.resume_from)])
            print(f"[TREINO] Executando: {' '.join(cmd)}")
            res = subprocess.run(cmd, check=False)
            return res.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
