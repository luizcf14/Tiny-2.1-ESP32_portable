#!/usr/bin/env python3
"""Módulo 7 (Lab 1): Prepara dataset conversacional multi-turno, BPE PT-BR e Micro-RAG factual completo."""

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
from rag_builder import build_rag_bin  # noqa: E402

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
    """Diálogos multi-turno em português para ensinar continuidade, persona e recusas seguras."""
    return [
        {
            "ctx": "",
            "turns": [
                {"user": "oi, tudo bem?", "assistant": "Olá! Tudo ótimo por aqui no ESP32-S3. Como posso ajudar você hoje?"},
                {"user": "qual é o seu nome?", "assistant": "Eu sou o AMEBA-S3 rodando na arquitetura TNY3-S3 totalmente offline."},
                {"user": "você precisa de internet para responder?", "assistant": "Não! Rodo 100% offline na memória Flash de 16 MB do ESP32-S3."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "bom dia!", "assistant": "Bom dia! Estou pronto para conversar em português direto da placa."},
                {"user": "sobre o que posso perguntar?", "assistant": "Sei sobre MapBiomas, Mineração Coleção 11, Brasil, sobrevivência e emergências."},
                {"user": "como você entende acentos agora?", "assistant": "Uso um tokenizador BPE em nível de bytes que preserva acentos UTF-8 como ç, ã e é."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "me explica sua arquitetura nova", "assistant": "Uso a arquitetura TNY3-S3 com BPE UTF-8, RoPE, atenção GQA, SwiGLU e pesos mmap na Flash."},
                {"user": "e o Micro-RAG na Flash?", "assistant": "Consulto a partição rag_kb de 4 MB para recuperar fatos exatos do MapBiomas e emergências."},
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


def _sanitize_pipe(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


def build_full_rag_catalog(
    rag_txt_path: pathlib.Path,
    qa_groups: list[tuple[list[str], str]],
    out_catalog_path: pathlib.Path,
    out_rag_bin_path: pathlib.Path,
) -> tuple[int, bytes]:
    """Constrói out/rag_catalog.txt e compila out/rag_kb.bin com emergências + todos os fatos de custom_qa."""
    lines = [
        "# Catálogo completo do Micro-RAG (Emergências + MapBiomas + custom_qa)",
        "# Formato: id | titulo | palavras_chave | conteudo",
    ]
    n_docs = 0

    if rag_txt_path.exists():
        for raw in rag_txt_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in s.split("|", 3)]
            if len(parts) == 4:
                lines.append(" | ".join(_sanitize_pipe(p) for p in parts))
                n_docs += 1

    for idx, (qs, ans) in enumerate(qa_groups, start=1):
        if is_chitchat_or_refusal_group(qs, ans):
            continue
        doc_id = f"qa_{idx:04d}"
        title = _sanitize_pipe(qs[0])
        kw_raw = " ".join(qs) + " " + ans
        kw_clean = _sanitize_pipe(re.sub(r"[^a-z0-9\s]", " ", strip_accents(kw_raw).lower()))
        body = _sanitize_pipe(ans)
        lines.append(f"{doc_id} | {title} | {kw_clean} | {body}")
        n_docs += 1

    out_catalog_path.parent.mkdir(parents=True, exist_ok=True)
    out_catalog_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    blob = build_rag_bin(out_catalog_path, out_rag_bin_path)
    return n_docs, blob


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepara dataset conversacional, BPE e Micro-RAG completo (Módulo 7).")
    p.add_argument("--vocab-size", type=int, default=4096, help="Tamanho do vocabulário BPE (padrão: 4096)")
    p.add_argument("--include-distances", action="store_true", help="Inclui os 261 pares de distância no treino neural")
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
    rag_catalog = out_dir / "rag_catalog.txt"
    rag_bin = out_dir / "rag_kb.bin"
    n_rag_docs, rag_blob = build_full_rag_catalog(rag_txt, qa_groups, rag_catalog, rag_bin)

    train_rows: list[dict[str, object]] = []
    eval_rows: list[dict[str, object]] = []

    dist_groups: list[tuple[list[str], str]] = []
    non_dist_groups = 0
    mapbiomas_groups = 0

    for qs, ans in qa_groups:
        is_dist = is_distance_group(qs, ans)
        if is_dist:
            dist_groups.append((qs, ans))
            if not args.include_distances:
                continue

        non_dist_groups += 1
        is_mb = is_mapbiomas_group(qs, ans)
        if is_mb:
            mapbiomas_groups += 1

        variants = make_question_variants(qs, include_keywords=is_mb or len(qs) <= 2)
        is_chat = is_chitchat_or_refusal_group(qs, ans)

        # Garante que TODAS as respostas estejam no treino com suas variações
        for v in variants[:6]:
            row = {"ctx": "", "turns": [{"user": v, "assistant": ans}]}
            train_rows.append(row)
            if is_mb:
                train_rows.append(row)  # peso 2x para MapBiomas

        # Para fatos, adiciona pares condicionados a <|ctx|>[RAG] para ensinar leitura fiel de contexto
        if not is_chat:
            ctx_row = {"ctx": f"[RAG] {ans}", "turns": [{"user": variants[0], "assistant": ans}]}
            train_rows.append(ctx_row)
            if is_mb and len(variants) > 1:
                train_rows.append({"ctx": f"[RAG] {ans}", "turns": [{"user": variants[1], "assistant": ans}]})

    # Amostra 40 pares de distância com contexto [RAG] para o modelo saber ler qualquer distância recuperada
    for qs, ans in dist_groups[:40]:
        train_rows.append({"ctx": f"[RAG] {ans}", "turns": [{"user": qs[0], "assistant": ans}]})

    mt_rows = build_multiturn_dialogues()
    rag_chat_rows = build_rag_chat_examples(rag_txt)
    train_rows.extend(mt_rows * 4)
    train_rows.extend(rag_chat_rows * 3)
    rng.shuffle(train_rows)

    # Conjunto de avaliação inclui os 6 casos críticos + amostra realista com [RAG]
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
        if is_mapbiomas_group(qs, ans) or len(eval_rows) < 90:
            if len(eval_rows) >= 90:
                break
            eval_rows.append({"ctx": f"[RAG] {ans}", "turns": [{"user": qs[-1], "assistant": ans}]})

    train_path = out_dir / "dataset_chat_train.jsonl"
    eval_path = out_dir / "dataset_chat_eval.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    # Treina tokenizador BPE PT-BR cobrindo corpus do Módulo 3 + conversas + catálogo RAG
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

    tok = TinyBPETokenizer.train(corpus_texts, vocab_size=args.vocab_size, min_freq=2)
    vocab_bin = out_dir / "tiny_vocab.bin"
    vocab_hdr = MODULE_DIR / "TinyChatS3" / "tiny_vocab.h"
    tok.save_bin(vocab_bin)
    tok.export_c_header(vocab_hdr)

    print("=" * 88)
    print("MÓDULO 7 (LAB 1) — DATASET + BPE PT-BR + MICRO-RAG FACTUAL COMPLETO")
    print("=" * 88)
    print(f"Grupos Q&A  : total={len(qa_groups)} | treino_neural={non_dist_groups} (MapBiomas={mapbiomas_groups}) | distâncias_só_RAG={len(dist_groups) if not args.include_distances else 0}")
    print(f"Amostras    : treino={len(train_rows)} (com augmentation + [RAG]) | eval={len(eval_rows)}")
    print(f"Vocabulário : VOCAB={args.vocab_size} ({len(tok.merges)} merges) -> {vocab_bin.name} + TinyChatS3/tiny_vocab.h")
    print(f"Micro-RAG   : {rag_bin} ({len(rag_blob):,} bytes | {n_rag_docs} fichas indexadas)")

    trained_bin = out_dir / "tny3_chat.bin"
    if not args.no_placeholder and not trained_bin.exists():
        ph_path = out_dir / "tny3_chat_placeholder.bin"
        ph_size = export_placeholder_tny3(ph_path, vocab_size=args.vocab_size, seed=args.seed)
        print(f"Placeholder : {ph_path} ({ph_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
