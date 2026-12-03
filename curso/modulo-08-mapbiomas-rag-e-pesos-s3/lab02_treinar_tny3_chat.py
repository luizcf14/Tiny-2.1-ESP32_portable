#!/usr/bin/env python3
"""Módulo 8 (Lab 2): Treino Answer-Only SFT + fine-tuning (--resume-from) + chat interativo."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODULE_DIR = pathlib.Path(__file__).resolve().parent
COURSE_DIR = MODULE_DIR.parent
MOD3_DIR = COURSE_DIR / "modulo-03-tokenizador-bpe-embarcado"
MOD4_DIR = COURSE_DIR / "modulo-04-arquitetura-tny3-s3"
MOD5_DIR = COURSE_DIR / "modulo-05-fabrica-dados-destilacao"

for p in (MOD3_DIR, MOD4_DIR, MOD5_DIR, MODULE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bpe_tokenizer import ASSISTANT_ID, BOS_ID, CTX_ID, EOS_ID, PAD_ID, USER_ID, TinyBPETokenizer  # noqa: E402
from lab01_preparar_dataset_chat import (  # noqa: E402
    build_multiturn_dialogues,
    build_rag1_bin,
    build_rag_chat_examples,
    collect_base_rag_entries,
    load_custom_qa_groups,
)
from lab03_validar_modulo8 import tiny_rag_search_c_sim as search_rag_c_parity  # noqa: E402
from tny3_model import (  # noqa: E402
    QUANT_INT8,
    QUANT_Q4_0,
    TNY3_HEADER_SIZE,
    QuantizedTny3Runner,
    Tny3Config,
    Tny3Transformer,
    _unpack_int8_table,
    _unpack_q4_table,
    validate_tny3_bin,
)

CHAT_PRESETS: dict[str, Tny3Config] = {
    "chat_micro": Tny3Config(
        vocab_size=1024, ctx_len=256, d=128, layers=4, q_heads=4, kv_heads=2, hid=256
    ),
    "chat_full_s3": Tny3Config(
        vocab_size=4096, ctx_len=256, d=256, layers=8, q_heads=8, kv_heads=2, hid=688
    ),
}


def load_weights_from_tny3(model: Tny3Transformer, tny3_path: pathlib.Path) -> Tny3Config:
    """Desquantiza os pesos de um binário TNY3 existente para continuar o fine-tuning."""
    blob = tny3_path.read_bytes()
    src = validate_tny3_bin(blob)
    c = model.cfg
    if (src.vocab_size, src.d, src.layers, src.q_heads, src.kv_heads, src.hid) != (
        c.vocab_size, c.d, c.layers, c.q_heads, c.kv_heads, c.hid
    ):
        raise ValueError(
            f"Arquitetura incompatível em --resume-from ({src}) vs modelo alvo ({c})."
        )

    off = TNY3_HEADER_SIZE
    (emb_sc, emb_w), off = _unpack_int8_table(blob, off, src.vocab_size, src.d)
    emb_fp = emb_sc[:, None] * emb_w.astype(np.float32)

    def read_layer_mat(rows: int, cols: int) -> np.ndarray:
        nonlocal off
        if src.quant_mode == QUANT_INT8:
            (sc, qw), off = _unpack_int8_table(blob, off, rows, cols)
            return sc[:, None] * qw.astype(np.float32)
        mat, off = _unpack_q4_table(blob, off, rows, cols)
        return mat

    def read_gains() -> np.ndarray:
        nonlocal off
        g = np.frombuffer(blob, dtype=np.float32, count=src.d, offset=off).copy()
        off += 4 * src.d
        return g

    with torch.no_grad():
        device = model.emb.device
        model.emb.copy_(torch.from_numpy(emb_fp).to(device))
        for l in range(c.layers):
            model.g1[l].copy_(torch.from_numpy(read_gains()).to(device))
            model.wq[l].copy_(torch.from_numpy(read_layer_mat(c.d, c.d)).to(device))
            model.wk[l].copy_(torch.from_numpy(read_layer_mat(c.kv_dim, c.d)).to(device))
            model.wv[l].copy_(torch.from_numpy(read_layer_mat(c.kv_dim, c.d)).to(device))
            model.wo[l].copy_(torch.from_numpy(read_layer_mat(c.d, c.d)).to(device))
            model.g2[l].copy_(torch.from_numpy(read_gains()).to(device))
            model.w_gate[l].copy_(torch.from_numpy(read_layer_mat(c.hid, c.d)).to(device))
            model.w_up[l].copy_(torch.from_numpy(read_layer_mat(c.hid, c.d)).to(device))
            model.w_down[l].copy_(torch.from_numpy(read_layer_mat(c.d, c.hid)).to(device))
        model.gf.copy_(torch.from_numpy(read_gains()).to(device))
    assert off == len(blob)
    return src


def encode_multiturn_sample(
    tok: TinyBPETokenizer, item: dict[str, object], ctx_len: int
) -> tuple[list[int], list[int]]:
    """
    Codifica conversa multi-turno:
      <|bos|>[<|ctx|>ctx]<|user|>u1<|assistant|>a1<|eos|><|user|>u2<|assistant|>a2<|eos|>
    Aplica Answer-Only SFT: apenas os tokens de <|assistant|> até <|eos|> entram na loss.
    """
    seq: list[int] = [BOS_ID]
    train_mask: list[bool] = [False]

    ctx = str(item.get("ctx", "")).strip()
    if ctx:
        c_ids = [CTX_ID] + tok.encode(ctx)
        seq.extend(c_ids)
        train_mask.extend([False] * len(c_ids))

    for turn in item["turns"]:  # type: ignore[attr-defined]
        u_ids = [USER_ID] + tok.encode(str(turn["user"]).strip()) + [ASSISTANT_ID]
        a_ids = tok.encode(str(turn["assistant"]).strip(), add_eos=True)
        if len(seq) + len(u_ids) + len(a_ids) > ctx_len:
            break
        seq.extend(u_ids)
        train_mask.extend([False] * len(u_ids))
        seq.extend(a_ids)
        train_mask.extend([True] * len(a_ids))

    if len(seq) < 4:
        return [], []

    x = seq[:-1]
    y_raw = seq[1:]
    y_mask = train_mask[1:]
    y = [y_raw[i] if y_mask[i] else -100 for i in range(len(y_raw))]
    return x, y


def collate_chat(samples: list[tuple[list[int], list[int]]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in samples)
    bsz = len(samples)
    x_np = np.full((bsz, max_len), PAD_ID, dtype=np.int64)
    y_np = np.full((bsz, max_len), -100, dtype=np.int64)
    for i, (inp, tgt) in enumerate(samples):
        x_np[i, : len(inp)] = inp
        y_np[i, : len(tgt)] = tgt
    return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)


def run_interactive_chat(model_path: pathlib.Path, vocab_path: pathlib.Path, rag_path: pathlib.Path) -> int:
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {model_path}. Rode primeiro o treino sem --chat.")
    tok = TinyBPETokenizer.load_bin(vocab_path)
    runner = QuantizedTny3Runner(model_path.read_bytes(), simd_int8_act=True)
    rag_blob = rag_path.read_bytes() if rag_path.exists() else b""
    history: list[tuple[str, str]] = []

    print("=" * 88)
    print(f"CHAT INTERATIVO TNY3-S3 + MAPBIOMAS (D={runner.cfg.d}, L={runner.cfg.layers}, VOCAB={runner.cfg.vocab_size})")
    print("Comandos: /clear (limpa histórico) | /sair (encerra)")
    print("=" * 88)

    while True:
        try:
            user_msg = input("\nVocê> ").strip()
        except EOFError:
            break
        if not user_msg:
            continue
        if user_msg in ("/sair", "/exit", "/quit"):
            break
        if user_msg == "/clear":
            history.clear()
            print("[Histórico limpo]")
            continue

        ctx_snip = ""
        if rag_blob:
            sc, body = search_rag_c_parity(rag_blob, user_msg)
            if sc > 0 and body:
                ctx_snip = f"[RAG] {body[:200]}"

        turns_use = history[-2:]
        prompt_str = "<|bos|>"
        if ctx_snip:
            prompt_str += f"<|ctx|>{ctx_snip}"
        for u_prev, a_prev in turns_use:
            prompt_str += f"<|user|>{u_prev}<|assistant|>{a_prev}<|eos|>"
        prompt_str += f"<|user|>{user_msg}<|assistant|>"

        p_ids = tok.encode(prompt_str)
        while len(p_ids) > runner.cfg.ctx_len - 48 and turns_use:
            turns_use = turns_use[1:]
            prompt_str = "<|bos|>" + (f"<|ctx|>{ctx_snip}" if ctx_snip else "")
            for u_prev, a_prev in turns_use:
                prompt_str += f"<|user|>{u_prev}<|assistant|>{a_prev}<|eos|>"
            prompt_str += f"<|user|>{user_msg}<|assistant|>"
            p_ids = tok.encode(prompt_str)

        gen_ids = runner.generate(p_ids, eos_id=EOS_ID, max_new=80)
        reply = tok.decode(gen_ids, skip_special=True).strip()
        print(f"AMEBA-S3> {reply}")
        history.append((user_msg, reply))
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treina ou faz fine-tuning TNY3-S3 multi-turno (Módulo 8).")
    p.add_argument("--preset", choices=list(CHAT_PRESETS.keys()), default="chat_full_s3")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--q4", action="store_true", help="Quantiza camadas em Q4_0 híbrido (4 bits)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chat", action="store_true", help="Abre chat interativo no terminal com o modelo exportado")
    p.add_argument("--resume-from", type=pathlib.Path, default=None, help="Inicializa pesos a partir de um binário TNY3 já treinado")
    p.add_argument("--model", type=pathlib.Path, default=MODULE_DIR / "out" / "tny3_chat.bin")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = MODULE_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_bin = out_dir / "tiny_vocab.bin"
    rag_bin = out_dir / "rag_kb.bin"

    if args.chat:
        return run_interactive_chat(args.model, vocab_bin, rag_bin)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_jsonl = out_dir / "dataset_chat_train.jsonl"
    eval_jsonl = out_dir / "dataset_chat_eval.jsonl"
    if train_jsonl.exists() and eval_jsonl.exists():
        train_rows = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        eval_rows = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        rag_txt = MOD5_DIR / "data" / "fichas_emergencia_rag.txt"
        qa_groups = load_custom_qa_groups(MODULE_DIR.parent.parent / "data" / "custom_qa.jsonl")
        qa_chats = [
            {"ctx": "", "turns": [{"user": q, "assistant": ans}]}
            for qs, ans in qa_groups
            for q in qs[:4]
        ]
        all_rows = qa_chats + build_multiturn_dialogues() * 3 + build_rag_chat_examples(rag_txt) * 2
        random.shuffle(all_rows)
        cut = max(24, int(0.08 * len(all_rows)))
        eval_rows, train_rows = all_rows[:cut], all_rows[cut:]

    qmode = QUANT_Q4_0 if args.q4 else QUANT_INT8
    if args.resume_from is not None:
        src_cfg = validate_tny3_bin(args.resume_from.read_bytes())
        cfg = Tny3Config(
            vocab_size=src_cfg.vocab_size,
            ctx_len=src_cfg.ctx_len,
            d=src_cfg.d,
            layers=src_cfg.layers,
            q_heads=src_cfg.q_heads,
            kv_heads=src_cfg.kv_heads,
            hid=src_cfg.hid,
            rope_theta=src_cfg.rope_theta,
            quant_mode=qmode,
        )
    else:
        base_cfg = CHAT_PRESETS[args.preset]
        cfg = Tny3Config(
            vocab_size=base_cfg.vocab_size,
            ctx_len=base_cfg.ctx_len,
            d=base_cfg.d,
            layers=base_cfg.layers,
            q_heads=base_cfg.q_heads,
            kv_heads=base_cfg.kv_heads,
            hid=base_cfg.hid,
            rope_theta=base_cfg.rope_theta,
            quant_mode=qmode,
        )

    need_vocab = not vocab_bin.exists()
    if not need_vocab:
        tok = TinyBPETokenizer.load_bin(vocab_bin)
        need_vocab = tok.vocab_size != cfg.vocab_size
    if need_vocab:
        corpus_pt = MOD3_DIR / "data" / "corpus_ptbr_dominio.txt"
        texts = [
            ln.strip() for ln in corpus_pt.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ] if corpus_pt.exists() else []
        for r in train_rows + eval_rows:
            if r.get("ctx"):
                texts.append(str(r["ctx"]))
            for t in r["turns"]:
                texts.append(f"{t['user']} {t['assistant']}")
        tok = TinyBPETokenizer.train(texts, vocab_size=cfg.vocab_size, min_freq=2)
        tok.save_bin(vocab_bin)
    tok.export_c_header(MODULE_DIR / "TinyMapBiomasS3" / "tiny_vocab.h")

    if not rag_bin.exists():
        rag_txt = MOD5_DIR / "data" / "fichas_emergencia_rag.txt"
        qa_groups = load_custom_qa_groups(MODULE_DIR.parent.parent / "data" / "custom_qa.jsonl")
        entries = collect_base_rag_entries(rag_txt, qa_groups)
        build_rag1_bin(entries, out_dir / "rag_catalog.txt", rag_bin)

    samples = [encode_multiturn_sample(tok, item, cfg.ctx_len) for item in train_rows]
    samples = [(x, y) for x, y in samples if x and any(v != -100 for v in y)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print(f"MÓDULO 8 (LAB 2) — TREINO CONVERSACIONAL TNY3-S3 ({args.preset}, {'Q4_0' if args.q4 else 'int8'}, {device})")
    print(f"Amostras SFT: {len(samples)} | Épocas: {args.epochs} | VOCAB: {cfg.vocab_size}")
    if args.resume_from is not None:
        print(f"Resume-from : {args.resume_from}")
    print("=" * 88)

    model = Tny3Transformer(cfg).to(device)
    if args.resume_from is not None:
        load_weights_from_tny3(model, args.resume_from)

    steps_per_ep = max(1, math.ceil(len(samples) / args.batch_size))
    total_steps = args.epochs * steps_per_ep
    warmup = max(1, int(0.1 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        random.shuffle(samples)
        model.train()
        ce_sum = 0.0
        nb = 0
        for i in range(0, len(samples), args.batch_size):
            x_t, y_t = collate_chat(samples[i : i + args.batch_size], device)
            logits = model(x_t, qat=True)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y_t.view(-1), ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ce_sum += float(loss.item())
            nb += 1
        if ep == 1 or ep == args.epochs or ep % max(1, args.epochs // 5) == 0:
            print(f"  Época {ep:2d}/{args.epochs} | Loss SFT: {ce_sum / max(1, nb):.4f}")

    blob = model.export_tny3(args.model)
    print(f"[EXPORT] Salvo em {args.model} ({len(blob):,} bytes) em {time.perf_counter() - t0:.2f}s")

    runner = QuantizedTny3Runner(blob, simd_int8_act=True)
    rag_blob = rag_bin.read_bytes() if rag_bin.exists() else b""
    print("\n[PREVIEW QUANTIZADO NO CONJUNTO DE AVALIAÇÃO]")
    for item in eval_rows[:6]:
        first_u = str(item["turns"][0]["user"])
        ctx_str = str(item.get("ctx", "")).strip()
        if not ctx_str and rag_blob:
            rag_sc, rag_body = search_rag_c_parity(rag_blob, first_u)
            if rag_sc > 0 and rag_body:
                ctx_str = f"[RAG] {rag_body[:200]}"
        p_str = "<|bos|>" + (f"<|ctx|>{ctx_str}" if ctx_str else "") + f"<|user|>{first_u}<|assistant|>"
        gen = runner.generate(tok.encode(p_str), eos_id=EOS_ID, max_new=48)
        tag = " [RAG]" if ctx_str else ""
        print(f"  U{tag}: {first_u}\n  A: {tok.decode(gen, skip_special=True).strip()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
