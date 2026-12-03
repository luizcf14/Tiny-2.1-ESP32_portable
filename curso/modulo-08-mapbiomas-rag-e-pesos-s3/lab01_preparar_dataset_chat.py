#!/usr/bin/env python3
"""Módulo 8 (Lab 1): Prepara dataset conversacional, BPE PT-BR e Micro-RAG (base + MapBiomas)."""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import struct
import sys
import unicodedata

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODULE_DIR = pathlib.Path(__file__).resolve().parent
COURSE_DIR = MODULE_DIR.parent
REPO_ROOT = COURSE_DIR.parent
MOD3_DIR = COURSE_DIR / "modulo-03-tokenizador-bpe-embarcado"
MOD5_DIR = COURSE_DIR / "modulo-05-fabrica-dados-destilacao"

for p in (MOD3_DIR, MOD5_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bpe_tokenizer import TinyBPETokenizer  # noqa: E402
from rag_builder import RAG_ENTRY_FMT, RAG_HEADER_FMT, RAG_MAGIC, normalize_search_text  # noqa: E402

TNY3_MAGIC = b"TNY3"
TNY3_VERSION = 1
TNY3_HEADER_FMT = "<4sBBHHHHHHHHHfI"
QUANT_INT8 = 1

CHITCHAT_EXACT = {
    "oi", "oii", "oi!", "ola", "olaa", "ola!", "opa", "e ai", "e ai?", "eae",
    "fala", "salve", "alo", "hi", "hello", "tudo bem", "tudo bem?", "tudo bom",
    "tudo bom?", "tudo certo", "tudo certo?", "tudo joia?", "td bem?", "beleza?",
    "blz?", "como vai", "como vai?", "bom dia", "bom dia!", "boa tarde",
    "boa tarde!", "boa noite", "boa noite!", "tchau", "ate mais", "ate logo",
    "falou", "adeus", "fui", "bye", "obrigado", "obrigada", "valeu", "vlw",
    "muito obrigado", "legal", "muito bom", "top", "show", "bacana", "maneiro",
    "kk", "haha", "hehe", "rs", "teste", "testando", "test", "123", "alou",
    "estou bem", "tudo otimo", "bem obrigado", "to bem", "ameba", "ameba?",
}

MAPBIOMAS_KEYS = (
    "mapbiomas", "garimpo", "mineracao", "mineração", "cfem", "tapajos", "tapajós",
    "pistas de pouso", "apicum", "silvicultura", "mend", "tasso azevedo",
    "julia shimbo", "marcos rosa", "ane alencar", "carlos souza", "laerte ferreira",
    "cesar diniz", "eduardo velez", "washington rocha", "floresta alagavel",
    "formacao savanica", "formacao florestal", "legenda mapbiomas",
)


def strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.split())


def sanitize_pipe(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


def is_distance_group(qs: list[str], ans: str) -> bool:
    al = ans.lower()
    if "em linha reta" in al or "rodoviaria" in al or "rodoviária" in al:
        return True
    return any("distancia" in q.lower() or "distância" in q.lower() for q in qs)


def is_chitchat_or_refusal_group(qs: list[str], ans: str) -> bool:
    al = strip_accents(ans).lower()
    if "nao sei responder isso" in al or "ual isso parece complexo" in al:
        return True
    if "bem vindo ao meu reino" in al:
        return True
    if all(strip_accents(q).lower().strip() in CHITCHAT_EXACT for q in qs):
        return True
    if all(q.lower().startswith("meu nome e ") or q.lower().startswith("meu hardware e ") for q in qs):
        return True
    return False


def is_mapbiomas_group(qs: list[str], ans: str) -> bool:
    blob = strip_accents(" ".join(qs) + " " + ans).lower()
    return any(k in blob for k in MAPBIOMAS_KEYS)


def load_custom_qa_groups(jsonl_path: pathlib.Path) -> list[tuple[list[str], str]]:
    groups: list[tuple[list[str], str]] = []
    if not jsonl_path.exists():
        return groups
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        item = json.loads(s)
        q_val = item["q"]
        qs = [str(q).strip() for q in (q_val if isinstance(q_val, list) else [q_val]) if str(q).strip()]
        ans = str(item["a"]).strip()
        if qs and ans:
            groups.append((qs, ans))
    return groups


def build_multiturn_dialogues() -> list[dict[str, object]]:
    """Diálogos multi-turno em português para continuidade, persona e MapBiomas."""
    return [
        {
            "ctx": "",
            "turns": [
                {"user": "oi, tudo bem?", "assistant": "Olá! Tudo ótimo por aqui no ESP32-S3. Como posso ajudar você hoje?"},
                {"user": "qual é o seu nome?", "assistant": "Eu sou o AMEBA-S3 MapBiomas rodando na arquitetura TNY3-S3 totalmente offline."},
                {"user": "você precisa de internet para responder?", "assistant": "Não! Rodo 100% offline na memória Flash de 16 MB do ESP32-S3."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "bom dia!", "assistant": "Bom dia! Estou pronto para responder sobre MapBiomas Col. 11 e conhecimentos gerais."},
                {"user": "sobre o que posso perguntar?", "assistant": "Sei sobre cobertura e uso da terra do MapBiomas (Brasil, biomas, estados, municípios e classes), geografia e emergências."},
                {"user": "como você entende acentos agora?", "assistant": "Uso um tokenizador BPE em nível de bytes que preserva acentos UTF-8 como ç, ã e é."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "me explica sua arquitetura nova", "assistant": "Uso a arquitetura TNY3-S3 com BPE UTF-8, RoPE, atenção GQA, SwiGLU e pesos mmap na Flash."},
                {"user": "e o Micro-RAG na Flash?", "assistant": "Consulto a partição rag_kb de 4 MB com fichas do MapBiomas Col. 11, Brasil e emergências."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "qual a cotação do dólar hoje?", "assistant": "Não tenho acesso à internet ou cotações em tempo real porque rodo 100% offline no ESP32-S3."},
                {"user": "faz um pix de 50 reais pra mim", "assistant": "Não realizo operações financeiras nem tenho conexão bancária; sou um assistente offline."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "boa noite, me conta uma piada", "assistant": "Por que o ESP32 foi ao médico? Porque estava sem memória heap livre!"},
                {"user": "haha boa!", "assistant": "Haha! Que bom que gostou. Pode mandar a próxima pergunta."},
            ],
        },
    ]


def build_rag_chat_examples(rag_txt_path: pathlib.Path) -> list[dict[str, object]]:
    """Gera turnos conversacionais ancorados nas fichas de emergência do Micro-RAG."""
    examples: list[dict[str, object]] = []
    if not rag_txt_path.exists():
        return examples

    question_templates = {
        "convulsao_agir": ("uma pessoa está tendo convulsão, o que eu faço?", "E o que eu NÃO devo fazer?"),
        "afogamento_socorro": ("alguém se afogou na piscina, como ajudar?", "Posso tentar espremer a barriga?"),
        "picada_cobra": ("uma cobra picou alguém na trilha, qual a conduta?", "Posso fazer torniquete ou cortar?"),
        "enchente_seguranca": ("a rua alagou na enchente, posso atravessar de carro?", "E se o carro parar na água?"),
        "enchente_pos": ("como limpar a lama depois da enchente?", "Quais sintomas de leptospirose observar?"),
        "deslizamento_sinais": ("quais sinais indicam risco de deslizamento de terra?", "Para qual telefone ligar na emergência?"),
        "agua_purificar": ("como purificar água para beber numa emergência?", "Posso usar água sanitária?"),
        "incendio_oleo": ("o óleo pegou fogo na panela, jogo água?", "Então como apagar o fogo da frigideira?"),
        "queimadura_primeiros": ("alguém se queimou no fogão, o que passar na pele?", "Quanto tempo deixar na água corrente?"),
        "hemorragia_estancar": ("como estancar um sangramento forte?", "E se o pano encharcar de sangue?"),
        "energia_emergencia": ("como conseguir 5V com pilhas AA na emergência?", "Qual a polaridade padrão USB?"),
        "soro_caseiro": ("como preparar soro caseiro para desidratação?", "Qual a medida de sal e açúcar?"),
    }

    for raw in rag_txt_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|", 3)]
        if len(parts) != 4:
            continue
        doc_id, title, _kw, body = parts
        q1, q2 = question_templates.get(
            doc_id,
            (f"o que fazer em caso de {title.lower()}?", "Tem algum cuidado extra importante?"),
        )
        sentences = [s.strip() for s in body.split(".") if s.strip()]
        first_ans = (sentences[0] + ".") if sentences else body
        second_ans = (". ".join(sentences[1:]) + ".") if len(sentences) > 1 else body
        examples.append(
            {
                "ctx": f"[RAG] {body}",
                "turns": [
                    {"user": q1, "assistant": first_ans},
                    {"user": q2, "assistant": second_ans},
                ],
            }
        )
    return examples


def collect_base_rag_entries(
    rag_txt_path: pathlib.Path,
    qa_groups: list[tuple[list[str], str]],
) -> list[tuple[str, str, str, str, int]]:
    """Coleta fichas base de emergências + custom_qa no formato (id, title, kw, body, flags)."""
    entries: list[tuple[str, str, str, str, int]] = []
    if rag_txt_path.exists():
        for raw in rag_txt_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in s.split("|", 3)]
            if len(parts) == 4:
                entries.append((
                    sanitize_pipe(parts[0]),
                    sanitize_pipe(parts[1]),
                    sanitize_pipe(parts[2]),
                    sanitize_pipe(parts[3]),
                    0,
                ))

    for idx, (qs, ans) in enumerate(qa_groups, start=1):
        if is_chitchat_or_refusal_group(qs, ans):
            continue
        doc_id = f"qa_{idx:04d}"
        title = sanitize_pipe(qs[0])
        kw_raw = " ".join(qs) + " " + ans
        kw_clean = sanitize_pipe(re.sub(r"[^a-z0-9\s]", " ", strip_accents(kw_raw).lower()))
        body = sanitize_pipe(ans)
        entries.append((doc_id, title, kw_clean, body, 0))
    return entries


def read_rag_entries_file(txt_path: pathlib.Path) -> list[tuple[str, str, str, str, int]]:
    entries: list[tuple[str, str, str, str, int]] = []
    if not txt_path.exists():
        return entries
    for raw in txt_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = [p.strip() for p in s.split("|")]
        if len(parts) == 4:
            entries.append((parts[0], parts[1], parts[2], parts[3], 0))
        elif len(parts) >= 5:
            try:
                fl = int(parts[4])
            except ValueError:
                fl = 0
            entries.append((parts[0], parts[1], parts[2], parts[3], fl))
    return entries


def build_rag1_bin(
    entries: list[tuple[str, str, str, str, int]],
    out_catalog_path: pathlib.Path,
    out_rag_bin_path: pathlib.Path,
) -> bytes:
    """Grava out/rag_catalog.txt e compila out/rag_kb.bin no formato binário RAG1 com flags."""
    if len(entries) > 65535:
        raise ValueError(f"Número de fichas RAG ({len(entries)}) excede uint16 (65535).")

    catalog_lines = [
        "# Catálogo completo do Micro-RAG (Módulo 8 — MapBiomas + Base)",
        "# Formato: id | titulo | palavras_chave | conteudo | flags",
    ]
    pool = bytearray()
    table = bytearray()

    def push_bytes(b: bytes) -> tuple[int, int]:
        off = len(pool)
        pool.extend(b)
        return off, len(b)

    for doc_id, title, keywords, body, flags in entries:
        doc_clean = sanitize_pipe(doc_id)
        title_clean = sanitize_pipe(title)
        body_clean = sanitize_pipe(body)
        kw_tokens = normalize_search_text(
            doc_clean.replace("_", " ") + " " + title_clean + " " + keywords
        ).split()
        # Deduplica tokens de busca preservando ordem para compactar rag_kb.bin
        dedup_kw = " ".join(dict.fromkeys(kw_tokens))
        catalog_lines.append(f"{doc_clean} | {title_clean} | {dedup_kw} | {body_clean} | {flags}")

        t_off, t_len = push_bytes(title_clean.encode("utf-8")[:255])
        k_off, k_len = push_bytes(dedup_kw.encode("utf-8")[:511])
        b_off, b_len = push_bytes(body_clean.encode("utf-8")[:319])
        table.extend(struct.pack(RAG_ENTRY_FMT, t_off, t_len, k_off, k_len, b_off, b_len, flags & 0xFFFF))

    while len(pool) % 4 != 0:
        pool.append(0)

    header = struct.pack(RAG_HEADER_FMT, RAG_MAGIC, len(entries), 0)
    blob = header + bytes(table) + bytes(pool)
    assert len(blob) % 4 == 0

    out_catalog_path.parent.mkdir(parents=True, exist_ok=True)
    out_catalog_path.write_text("\n".join(catalog_lines) + "\n", encoding="utf-8")
    out_rag_bin_path.parent.mkdir(parents=True, exist_ok=True)
    out_rag_bin_path.write_bytes(blob)
    return blob


def make_question_variants(qs: list[str], include_keywords: bool) -> list[str]:
    """Gera variações determinísticas (com/sem ?, com/sem acento e forma curta)."""
    variants: list[str] = []
    seen: set[str] = set()

    def add_v(text: str) -> None:
        t = " ".join(text.split())
        if t and t not in seen:
            seen.add(t)
            variants.append(t)

    for q in qs:
        q_clean = " ".join(q.split())
        add_v(q_clean)
        q_ascii = strip_accents(q_clean).lower()
        add_v(q_ascii)
        q_noq = q_ascii.rstrip("?!. ")
        add_v(q_noq)
        if include_keywords and len(q_noq.split()) >= 3:
            words = [w for w in q_noq.split() if len(w) >= 3 or w in ("es", "pa", "mt", "mg", "am", "sp", "ti", "uc")]
            if len(words) >= 2:
                add_v(" ".join(words[:5]))
    return variants


def _pack_int8_table(arr: np.ndarray) -> bytes:
    rows, cols = arr.shape
    pad = (4 - (cols % 4)) % 4
    big = np.maximum(np.max(np.abs(arr), axis=1), np.float32(1e-20)).astype(np.float32)
    scale = (big / np.float32(127.0)).astype(np.float32)
    v = arr * (np.float32(127.0) / big[:, None])
    q = np.where(v < 0.0, v - 0.5, v + 0.5)
    q_i8 = np.clip(np.trunc(q), -127, 127).astype(np.int8)
    pad_bytes = b"\x00" * pad
    chunks: list[bytes] = []
    for r in range(rows):
        chunks.append(struct.pack("<f", float(scale[r])))
        chunks.append(q_i8[r].tobytes())
        if pad:
            chunks.append(pad_bytes)
    return b"".join(chunks)


def export_placeholder_tny3(out_path: pathlib.Path, vocab_size: int, seed: int = 42) -> int:
    """Exporta um binário TNY3 int8 estruturalmente válido para validar mmap no ESP32-S3."""
    ctx_len, d, layers, q_heads, kv_heads, hid = 256, 128, 4, 4, 2, 256
    kv_dim = kv_heads * (d // q_heads)
    rng = np.random.default_rng(seed)

    body = bytearray()
    body.extend(_pack_int8_table(rng.normal(0.0, 0.02, (vocab_size, d)).astype(np.float32)))
    ones_d = np.ones(d, dtype="<f4").tobytes()
    for _ in range(layers):
        body.extend(ones_d)
        for rows, cols in ((d, d), (kv_dim, d), (kv_dim, d), (d, d)):
            body.extend(_pack_int8_table(rng.normal(0.0, 0.02, (rows, cols)).astype(np.float32)))
        body.extend(ones_d)
        for rows, cols in ((hid, d), (hid, d), (d, hid)):
            body.extend(_pack_int8_table(rng.normal(0.0, 0.02, (rows, cols)).astype(np.float32)))
    body.extend(ones_d)

    total_bytes = struct.calcsize(TNY3_HEADER_FMT) + len(body)
    assert total_bytes % 4 == 0
    header = struct.pack(
        TNY3_HEADER_FMT,
        TNY3_MAGIC,
        TNY3_VERSION,
        QUANT_INT8,
        vocab_size,
        ctx_len,
        d,
        layers,
        q_heads,
        kv_heads,
        hid,
        0,
        0,
        10000.0,
        total_bytes,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + bytes(body))
    return total_bytes


def build_base_sft_rows(
    qa_groups: list[tuple[list[str], str]],
    rag_txt: pathlib.Path,
    include_distances: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]], int, int, list[tuple[list[str], str]]]:
    """Constrói linhas base SFT e eval a partir de custom_qa.jsonl + fichas de emergência."""
    train_rows: list[dict[str, object]] = []
    eval_rows: list[dict[str, object]] = []
    dist_groups: list[tuple[list[str], str]] = []
    non_dist_groups = 0
    mapbiomas_groups = 0

    for qs, ans in qa_groups:
        if is_distance_group(qs, ans):
            dist_groups.append((qs, ans))
            if not include_distances:
                continue

        non_dist_groups += 1
        is_mb = is_mapbiomas_group(qs, ans)
        if is_mb:
            mapbiomas_groups += 1

        variants = make_question_variants(qs, include_keywords=is_mb or len(qs) <= 2)
        is_chat = is_chitchat_or_refusal_group(qs, ans)

        for v in variants[:6]:
            row = {"ctx": "", "turns": [{"user": v, "assistant": ans}]}
            train_rows.append(row)
            if is_mb:
                train_rows.append(row)

        if not is_chat:
            train_rows.append({"ctx": f"[RAG] {ans}", "turns": [{"user": variants[0], "assistant": ans}]})
            if is_mb and len(variants) > 1:
                train_rows.append({"ctx": f"[RAG] {ans}", "turns": [{"user": variants[1], "assistant": ans}]})

    for qs, ans in dist_groups[:40]:
        train_rows.append({"ctx": f"[RAG] {ans}", "turns": [{"user": qs[0], "assistant": ans}]})

    train_rows.extend(build_multiturn_dialogues() * 4)
    train_rows.extend(build_rag_chat_examples(rag_txt) * 3)

    probe_queries = [
        ("o que fazer na insolacao?", "Leve à sombra, tire excesso de roupa, dê água fresca e molhe pele/cabeça; convulsão é grave."),
        ("distancia de florianopolis a brasilia", "Entre Brasília e Florianópolis há cerca de 1315 km em linha reta."),
        ("quantas unidades federativas tem o brasil?", "O Brasil tem 26 estados e o Distrito Federal, totalizando 27 UFs."),
        ("posicao lateral de seguranca", "Se respira normalmente, vire-a de lado (posição lateral de segurança) para manter vias livres."),
        ("regiao de es", "Espírito Santo (ES) fica na região Sudeste do Brasil."),
        ("ane alencar mapbiomas fogo", "Ane Alencar (IPAM) coordena o bioma Cerrado e o tema transversal MapBiomas Fogo (GT Fogo)."),
    ]
    for q_probe, a_probe in probe_queries:
        eval_rows.append({"ctx": f"[RAG] {a_probe}", "turns": [{"user": q_probe, "assistant": a_probe}]})

    for qs, ans in qa_groups:
        if is_chitchat_or_refusal_group(qs, ans):
            continue
        if is_mapbiomas_group(qs, ans) or len(eval_rows) < 80:
            if len(eval_rows) >= 80:
                break
            eval_rows.append({"ctx": f"[RAG] {ans}", "turns": [{"user": qs[-1], "assistant": ans}]})

    return train_rows, eval_rows, non_dist_groups, mapbiomas_groups, dist_groups


def prepare_vocab_and_header(
    corpus_texts: list[str],
    out_vocab_bin: pathlib.Path,
    out_vocab_hdr: pathlib.Path,
    vocab_size: int,
    keep_vocab: pathlib.Path | None = None,
) -> TinyBPETokenizer:
    if keep_vocab is not None and keep_vocab.exists():
        tok = TinyBPETokenizer.load_bin(keep_vocab)
        if keep_vocab.resolve() != out_vocab_bin.resolve():
            out_vocab_bin.parent.mkdir(parents=True, exist_ok=True)
            out_vocab_bin.write_bytes(keep_vocab.read_bytes())
    else:
        tok = TinyBPETokenizer.train(corpus_texts, vocab_size=vocab_size, min_freq=2)
        tok.save_bin(out_vocab_bin)
    tok.export_c_header(out_vocab_hdr)
    return tok


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepara dataset, BPE e Micro-RAG completo (Módulo 8).")
    p.add_argument("--vocab-size", type=int, default=4096, help="Tamanho do vocabulário BPE (padrão: 4096)")
    p.add_argument("--keep-vocab", type=pathlib.Path, default=None, help="Reutiliza tiny_vocab.bin existente")
    p.add_argument("--include-distances", action="store_true", help="Inclui os pares de distância no treino neural")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-placeholder", action="store_true", help="Não gera tny3_chat_placeholder.bin")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = MODULE_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    qa_groups = load_custom_qa_groups(REPO_ROOT / "data" / "custom_qa.jsonl")
    rag_txt = MOD5_DIR / "data" / "fichas_emergencia_rag.txt"
    rag_entries = collect_base_rag_entries(rag_txt, qa_groups)

    mb_rag_file = out_dir / "mapbiomas_rag_entries.txt"
    mb_entries = read_rag_entries_file(mb_rag_file)
    if mb_entries:
        rag_entries.extend(mb_entries)

    rag_catalog = out_dir / "rag_catalog.txt"
    rag_bin = out_dir / "rag_kb.bin"
    rag_blob = build_rag1_bin(rag_entries, rag_catalog, rag_bin)

    train_rows, eval_rows, non_dist_groups, mapbiomas_groups, dist_groups = build_base_sft_rows(
        qa_groups, rag_txt, include_distances=args.include_distances
    )

    mb_sft_file = out_dir / "mapbiomas_sft.jsonl"
    mb_sft_count = 0
    if mb_sft_file.exists():
        for raw in mb_sft_file.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                row = json.loads(raw)
                train_rows.append(row)
                if len(eval_rows) < 120 and mb_sft_count % 7 == 0:
                    eval_rows.append(row)
                mb_sft_count += 1

    rng.shuffle(train_rows)
    train_path = out_dir / "dataset_chat_train.jsonl"
    eval_path = out_dir / "dataset_chat_eval.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    corpus_texts: list[str] = []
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

    vocab_bin = out_dir / "tiny_vocab.bin"
    vocab_hdr = MODULE_DIR / "TinyMapBiomasS3" / "tiny_vocab.h"
    tok = prepare_vocab_and_header(corpus_texts, vocab_bin, vocab_hdr, args.vocab_size, args.keep_vocab)

    print("=" * 88)
    print("MÓDULO 8 (LAB 1) — DATASET + BPE PT-BR + MICRO-RAG (BASE + MAPBIOMAS)")
    print("=" * 88)
    print(f"Grupos Q&A  : total={len(qa_groups)} | treino_neural={non_dist_groups} (MapBiomas={mapbiomas_groups}) | extra_mb_sft={mb_sft_count}")
    print(f"Amostras    : treino={len(train_rows)} | eval={len(eval_rows)}")
    print(f"Vocabulário : VOCAB={tok.vocab_size} ({len(tok.merges)} merges) -> {vocab_bin.name} + TinyMapBiomasS3/tiny_vocab.h")
    print(f"Micro-RAG   : {rag_bin} ({len(rag_blob):,} bytes | {len(rag_entries)} fichas indexadas | mb_extra={len(mb_entries)})")

    trained_bin = out_dir / "tny3_chat.bin"
    if not args.no_placeholder and not trained_bin.exists():
        ph_path = out_dir / "tny3_chat_placeholder.bin"
        ph_size = export_placeholder_tny3(ph_path, vocab_size=tok.vocab_size, seed=args.seed)
        print(f"Placeholder : {ph_path} ({ph_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
