#!/usr/bin/env python3
"""Módulo 7 (Lab 1): Prepara dataset conversacional multi-turno, BPE PT-BR, rag_kb.bin e TNY3 placeholder."""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import struct
import sys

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
                {"user": "como você entende acentos agora?", "assistant": "Uso um tokenizador BPE em nível de bytes que preserva acentos UTF-8 como ç, ã e é."},
                {"user": "isso deixa a resposta mais rápida?", "assistant": "Sim! Subpalavras reduzem cerca de 3 a 4 vezes o número de passos do Transformer."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "me explica sua arquitetura nova", "assistant": "Uso a arquitetura TNY3-S3 com BPE UTF-8, RoPE, atenção GQA, SwiGLU e pesos mmap na Flash."},
                {"user": "e por que você usa GQA?", "assistant": "O GQA compartilha chaves e valores entre cabeças, reduzindo o KV Cache para caber na SRAM."},
                {"user": "legal, e as instruções PIE?", "assistant": "As instruções vetoriais PIE do ESP32-S3 aceleram o produto escalar int8 em 128 bits."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "qual a diferença do TNY2 para o TNY3?", "assistant": "O TNY2 lia letra por letra em ASCII. Já o TNY3 usa subpalavras BPE, RoPE, GQA e SwiGLU."},
                {"user": "qual cabe em mais memória?", "assistant": "O TNY3 mapeia até 8 MB de pesos direto da Flash de 16 MB via esp_partition_mmap."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "olá, você conhece o Brasil?", "assistant": "Sim! Conheço os 26 estados, o Distrito Federal, capitais, biomas e história do Brasil."},
                {"user": "qual é a capital do Pará?", "assistant": "A capital do Pará é Belém."},
                {"user": "e de qual região ele faz parte?", "assistant": "O Pará fica na Região Norte do Brasil."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "qual a capital do Amazonas?", "assistant": "A capital do Amazonas é Manaus."},
                {"user": "qual bioma predomina lá?", "assistant": "No Amazonas predomina o bioma Amazônia."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "quanto é 7 vezes 8?", "assistant": "7 vezes 8 é 56."},
                {"user": "e quanto é 12 mais 15?", "assistant": "12 mais 15 é 27."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "qual a cotação do dólar hoje?", "assistant": "Não tenho acesso à internet ou cotações em tempo real porque rodo 100% offline no ESP32-S3."},
                {"user": "e a previsão do tempo para amanhã?", "assistant": "Também não consigo consultar a previsão online, mas posso responder sobre conhecimentos salvos ou fichas RAG."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "faz um pix de 50 reais pra mim", "assistant": "Não realizo operações financeiras nem tenho conexão bancária; sou um assistente offline embarcado."},
                {"user": "entendi, obrigado!", "assistant": "De nada! Se quiser conversar sobre tecnologia, Brasil ou emergências offline, é só perguntar."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "boa noite, me conta uma piada", "assistant": "Por que o ESP32 foi ao médico? Porque estava sem memória heap livre!"},
                {"user": "haha boa!", "assistant": "Haha! Que bom que gostou. Pode mandar a próxima pergunta."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "o que é o GDG Belém?", "assistant": "O GDG Belém é uma comunidade incrível de desenvolvedores com eventos ricos em tecnologia."},
                {"user": "e o DevFest Belém?", "assistant": "O DevFest do GDG Belém é um grande encontro da comunidade com palestras e troca de conhecimento."},
            ],
        },
        {
            "ctx": "",
            "turns": [
                {"user": "como posso testar você pela rede?", "assistant": "Conecte no Wi-Fi AMEBA-S3-CHAT e abra http://192.168.4.1 no navegador para conversar com streaming."},
                {"user": "e pela porta USB?", "assistant": "Abra o Serial Monitor em 115200 baud e envie qualquer pergunta ou use /status e /bench."},
            ],
        },
    ]


def build_rag_chat_examples(rag_txt_path: pathlib.Path) -> list[dict[str, object]]:
    """Gera turnos conversacionais ancorados nas fichas do Micro-RAG."""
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


def load_custom_qa_chats(jsonl_path: pathlib.Path, max_variants_per_group: int = 4) -> list[dict[str, object]]:
    """Converte pares de data/custom_qa.jsonl em conversas de 1 turno."""
    rows: list[dict[str, object]] = []
    if not jsonl_path.exists():
        return rows
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        item = json.loads(s)
        q_val = item["q"]
        questions = q_val if isinstance(q_val, list) else [q_val]
        ans = str(item["a"]).strip()
        for q in questions[:max_variants_per_group]:
            q_clean = str(q).strip()
            if q_clean and ans:
                rows.append({"ctx": "", "turns": [{"user": q_clean, "assistant": ans}]})
    return rows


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
    """Exporta um binário TNY3 int8 estruturalmente válido (pesos iniciais) para validar mmap no ESP32-S3."""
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
    p = argparse.ArgumentParser(description="Prepara dataset conversacional, BPE e Micro-RAG para o Módulo 7.")
    p.add_argument("--vocab-size", type=int, default=1024, help="Tamanho do vocabulário BPE (padrão: 1024)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-placeholder", action="store_true", help="Não gera tny3_chat_placeholder.bin")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = MODULE_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    qa_rows = load_custom_qa_chats(REPO_ROOT / "data" / "custom_qa.jsonl")
    mt_rows = build_multiturn_dialogues()
    rag_txt = MOD5_DIR / "data" / "fichas_emergencia_rag.txt"
    rag_rows = build_rag_chat_examples(rag_txt)

    all_rows = qa_rows + (mt_rows * 3) + (rag_rows * 2)
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)

    eval_count = max(24, int(0.08 * len(all_rows)))
    eval_rows = all_rows[:eval_count]
    train_rows = all_rows[eval_count:]

    train_path = out_dir / "dataset_chat_train.jsonl"
    eval_path = out_dir / "dataset_chat_eval.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    # Treina tokenizador BPE PT-BR cobrindo corpus do Módulo 3 + conversas + fichas RAG
    corpus_texts: list[str] = []
    corpus_pt = MOD3_DIR / "data" / "corpus_ptbr_dominio.txt"
    if corpus_pt.exists():
        corpus_texts.extend(
            ln.strip() for ln in corpus_pt.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        )
    for r in all_rows:
        if r["ctx"]:
            corpus_texts.append(str(r["ctx"]))
        for t in r["turns"]:  # type: ignore[attr-defined]
            corpus_texts.append(f"{t['user']} {t['assistant']}")

    tok = TinyBPETokenizer.train(corpus_texts, vocab_size=args.vocab_size, min_freq=2)
    vocab_bin = out_dir / "tiny_vocab.bin"
    vocab_hdr = MODULE_DIR / "TinyChatS3" / "tiny_vocab.h"
    tok.save_bin(vocab_bin)
    tok.export_c_header(vocab_hdr)

    rag_bin = out_dir / "rag_kb.bin"
    rag_blob = build_rag_bin(rag_txt, rag_bin)

    print("=" * 88)
    print("MÓDULO 7 (LAB 1) — DATASET CONVERSACIONAL + BPE PT-BR + MICRO-RAG")
    print("=" * 88)
    print(f"Fontes      : custom_qa={len(qa_rows)} | multi-turno={len(mt_rows)}x3 | RAG-chat={len(rag_rows)}x2")
    print(f"Split       : treino={len(train_rows)} | eval={len(eval_rows)}")
    print(f"Vocabulário : VOCAB={args.vocab_size} ({len(tok.merges)} merges) -> {vocab_bin.name} + TinyChatS3/tiny_vocab.h")
    print(f"Micro-RAG   : {rag_bin} ({len(rag_blob):,} bytes)")

    trained_bin = out_dir / "tny3_chat.bin"
    if not args.no_placeholder and not trained_bin.exists():
        ph_path = out_dir / "tny3_chat_placeholder.bin"
        ph_size = export_placeholder_tny3(ph_path, vocab_size=args.vocab_size, seed=args.seed)
        print(f"Placeholder : {ph_path} ({ph_size:,} bytes, TNY3 int8 pronto para validar mmap no ESP32-S3)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
