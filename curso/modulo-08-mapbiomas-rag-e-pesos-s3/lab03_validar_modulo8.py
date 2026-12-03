#!/usr/bin/env python3
"""Módulo 8 (Lab 3): Auditoria TinyMapBiomasS3, paridade BPE Python == C, RAG MapBiomas+Base e TNY3."""

from __future__ import annotations

import bisect
import pathlib
import re
import struct
import sys
import unicodedata

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODULE_DIR = pathlib.Path(__file__).resolve().parent
COURSE_DIR = MODULE_DIR.parent
MOD3_DIR = COURSE_DIR / "modulo-03-tokenizador-bpe-embarcado"
MOD5_DIR = COURSE_DIR / "modulo-05-fabrica-dados-destilacao"

for p in (MOD3_DIR, MOD5_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bpe_tokenizer import BYTE_OFFSET, TinyBPETokenizer, pretokenize_bytes  # noqa: E402
from rag_builder import RAG_ENTRY_FMT, RAG_HEADER_FMT, RAG_MAGIC  # noqa: E402

TNY3_HEADER_FMT = "<4sBBHHHHHHHHHfI"

RAG_STOPWORDS_C = {
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "os", "as", "um", "uma", "uns", "umas", "ou", "ao", "se", "que",
    "qual", "quais", "como", "onde", "quando", "para", "pra", "por",
    "com", "sem", "isso", "esta", "este", "estao", "foi", "ser", "sao",
    "tem", "ter", "fazer", "sobre", "mais", "muito", "voce", "seu",
    "sua", "meu", "minha", "ele", "ela", "nao", "sim", "hoje", "agora",
    "quantos", "quantas", "quem", "entre",
    "area", "hectares", "ha", "dados", "mostre", "quanto", "quanta", "cobertura",
}


def ascii_lower_c(text: str) -> str:
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return "".join(ch if ("a" <= ch <= "z" or "0" <= ch <= "9") else " " for ch in s)


def _query_mentions_state_para(raw_q: str, q_norm: str) -> bool:
    if "Pará" in raw_q or "pará" in raw_q:
        return True
    if re.search(r"(?<=[^A-Za-z0-9])Para(?![A-Za-z0-9])", raw_q):
        return True
    q_words = " ".join(q_norm.split())
    return any(
        f" {p} " in f" {q_words} "
        for p in ("no para", "do para", "em para", "estado para")
    ) or q_words == "para"


def tiny_rag_search_c_sim(blob: bytes, query: str) -> tuple[int, str]:
    """Espelho exato de tiny_rag_search() em TinyMapBiomasS3/tiny_rag.cpp."""
    magic, num_docs, _ = struct.unpack_from(RAG_HEADER_FMT, blob, 0)
    assert magic == RAG_MAGIC
    table_off = struct.calcsize(RAG_HEADER_FMT)
    entry_sz = struct.calcsize(RAG_ENTRY_FMT)
    pool_off = table_off + num_docs * entry_sz

    q_norm = ascii_lower_c(query)[:191]
    para_state = _query_mentions_state_para(query, q_norm)
    qtoks: list[str] = []
    for w in q_norm.split():
        if len(w) >= 2 and (w not in RAG_STOPWORDS_C or (para_state and w == "para")) and w not in qtoks:
            qtoks.append(w)
            if len(qtoks) == 12:
                break
    if not qtoks:
        return 0, ""

    best_idx = -1
    best_score = 0
    for i in range(num_docs):
        toff, tlen, koff, klen, _boff, _blen, flags = struct.unpack_from(
            RAG_ENTRY_FMT, blob, table_off + i * entry_sz
        )
        kw = blob[pool_off + koff : pool_off + koff + min(klen, 511)].decode("utf-8", errors="ignore")
        term_best = [0] * len(qtoks)
        for kp in kw.split():
            for t, qt in enumerate(qtoks):
                pts = 0
                if qt == kp:
                    pts = 14 if len(qt) >= 6 else (10 if len(qt) >= 3 else 7)
                elif len(qt) >= 5 and len(kp) >= 5 and qt[:5] == kp[:5]:
                    pts = 6
                if pts > term_best[t]:
                    term_best[t] = pts

        matched = sum(1 for v in term_best if v > 0)
        if matched > 0:
            score = sum(term_best) + (matched * 14) // len(qtoks)

            traw = blob[pool_off + toff : pool_off + toff + min(tlen, 191)].decode("utf-8", errors="ignore")
            title_rel = 0
            title_hits = 0
            for tp in ascii_lower_c(traw).split():
                if len(tp) >= 2 and tp not in RAG_STOPWORDS_C:
                    title_rel += 1
                    for qt in qtoks:
                        if qt == tp or (len(qt) >= 5 and len(tp) >= 5 and qt[:5] == tp[:5]):
                            title_hits += 1
                            break
            if title_rel > 0 and title_hits > 0:
                score += min(title_hits * 2, 6)
                if title_hits == title_rel:
                    score += 6
                score -= min((title_rel - title_hits) * 2, 4)
            if flags >= 2:
                score += 3

            if score > best_score:
                best_score = score
                best_idx = i

    if best_idx >= 0 and (best_score >= 16 or (len(qtoks) == 1 and best_score >= 10)):
        _toff, _tlen, _koff, _klen, boff, blen, _ = struct.unpack_from(
            RAG_ENTRY_FMT, blob, table_off + best_idx * entry_sz
        )
        body = blob[pool_off + boff : pool_off + boff + min(blen, 319)].decode("utf-8", errors="replace")
        return best_score, body
    return 0, ""


def strip_c_comments_and_strings(src: str) -> str:
    pattern = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
    return pattern.sub(" ", src)


def audit_tinymapbiomas_sources() -> None:
    print("=" * 88)
    print("PARTE 1 — AUDITORIA ESTÁTICA DO FIRMWARE TinyMapBiomasS3")
    print("=" * 88)
    fw_dir = MODULE_DIR / "TinyMapBiomasS3"
    c_files = sorted(fw_dir.glob("*.ino")) + sorted(fw_dir.glob("*.h")) + sorted(fw_dir.glob("*.cpp"))
    assert len(c_files) >= 7, f"Esperado >= 7 arquivos em TinyMapBiomasS3/, encontrados {len(c_files)}"

    for f in c_files:
        raw = f.read_text(encoding="utf-8")
        cleaned = strip_c_comments_and_strings(raw)
        opens, closes = cleaned.count("{"), cleaned.count("}")
        assert opens == closes, f"Chaves desbalanceadas em {f.name}: {{={opens} vs }}={closes}"

    engine_cpp = (fw_dir / "tny3_engine.cpp").read_text(encoding="utf-8")
    engine_clean = strip_c_comments_and_strings(engine_cpp)
    for fn in ("sqrt", "exp", "log", "pow"):
        if re.search(rf"\b{fn}\s*\(", engine_clean):
            raise AssertionError(f"Função double {fn}() encontrada em tny3_engine.cpp (use {fn}f)")
    if re.search(r"\bdouble\b", engine_clean):
        raise AssertionError("Tipo 'double' encontrado em tny3_engine.cpp")
    assert "aligned(16)" in engine_cpp, "Buffers SIMD precisam de __attribute__((aligned(16)))"
    assert "tny3_step_sample" in engine_cpp, "tny3_step_sample() não encontrado em tny3_engine.cpp"

    rag_h = (fw_dir / "tiny_rag.h").read_text(encoding="utf-8")
    assert "tiny_rag_doc_count" in rag_h, "tiny_rag_doc_count() ausente em tiny_rag.h"
    ino_src = (fw_dir / "TinyMapBiomasS3.ino").read_text(encoding="utf-8")
    assert "id='ragmode'" in ino_src, "Seletor web ragmode ausente em TinyMapBiomasS3.ino"
    assert "exact_sz" in ino_src, "Mapeamento MMU exato de rag_kb ausente em TinyMapBiomasS3.ino"
    print(f"[OK] {len(c_files)} arquivos C/C++/INO validados (UTF-8, chaves balanceadas, float32, aligned(16), ragmode).")


def check_bpe_c_parity() -> int:
    print("\n" + "=" * 88)
    print("PARTE 2 — PARIDADE BPE PYTHON == TinyMapBiomasS3/tiny_vocab.h")
    print("=" * 88)
    hdr_path = MODULE_DIR / "TinyMapBiomasS3" / "tiny_vocab.h"
    bin_path = MODULE_DIR / "out" / "tiny_vocab.bin"
    src = hdr_path.read_text(encoding="utf-8")

    m_vocab = re.search(r"#define\s+TINY_BPE_VOCAB_SIZE\s+(\d+)", src)
    m_pool = re.search(r"TINY_VOCAB_POOL\[\d+\]\s+PROGMEM\s*=\s*\{(.*?)\};", src, re.S)
    m_slices = re.search(r"TINY_VOCAB_SLICES\[\d+\]\s+PROGMEM\s*=\s*\{(.*?)\};", src, re.S)
    m_merges = re.search(r"TINY_BPE_MERGES\[\d+\]\s+PROGMEM\s*=\s*\{(.*?)\};", src, re.S)
    assert m_vocab and m_pool and m_slices and m_merges, "Falha ao parsear TinyMapBiomasS3/tiny_vocab.h"
    c_vocab_size = int(m_vocab.group(1))

    pool = bytes(int(h, 16) for h in re.findall(r"0x([0-9A-Fa-f]{2})", m_pool.group(1)))
    slices = [(int(o), int(l)) for o, l in re.findall(r"\{(\d+)u,(\d+)u\}", m_slices.group(1))]
    merges = [
        (int(l), int(r), int(m), int(rk))
        for l, r, m, rk in re.findall(r"\{(\d+)u,(\d+)u,(\d+)u,(\d+)u\}", m_merges.group(1))
    ]
    if merges == [(0, 0, 0, 0)]:
        merges = []
    keys = [(l, r) for l, r, _, _ in merges]
    assert keys == sorted(keys), "TINY_BPE_MERGES não está ordenado para busca binária em C!"
    c_bytes = [pool[o : o + l] for o, l in slices]
    merge_lookup = {(l, r): (m, rk) for l, r, m, rk in merges}

    tok = TinyBPETokenizer.load_bin(bin_path)
    assert tok.vocab_size == c_vocab_size == len(slices)

    phrases = [
        "Oi, tudo bem?",
        "Olá! Qual é a cobertura de floresta no Pará em 2025?",
        "Belém do Pará fica na Região Norte do Brasil.",
        "Acentuação UTF-8: coração, ação, mineração, agropecuária, soja, 29°C.",
        "<|bos|><|ctx|>[RAG] Proteja a cabeca.<|user|>o que fazer?<|assistant|>Vire de lado.<|eos|>",
        "Ane Alencar (IPAM) coordena o bioma Cerrado e o tema transversal MapBiomas Fogo.",
        "Altamira/PA (Amazônia, 2025): total 15,9M ha.",
        "Teste de números: 0, 1, 16MB, 240MHz, 115200 baud, 3.3V.",
    ]

    for sent in phrases:
        py_ids = tok.encode(sent)
        raw = unicodedata.normalize("NFC", sent).encode("utf-8")
        c_ids: list[int] = []
        for kind, val in pretokenize_bytes(raw):
            if kind == 1:
                c_ids.append(int(val))  # type: ignore[arg-type]
                continue
            seq = [b + BYTE_OFFSET for b in val]  # type: ignore[union-attr]
            while len(seq) >= 2:
                best_rank = 0xFFFFFFFF
                best_pair = (0, 0)
                best_merged = 0
                best_pos = -1
                for k in range(len(seq) - 1):
                    pair = (seq[k], seq[k + 1])
                    idx = bisect.bisect_left(keys, pair)
                    if idx < len(keys) and keys[idx] == pair:
                        m, rk = merge_lookup[pair]
                        if rk < best_rank:
                            best_rank, best_pos, best_pair, best_merged = rk, k, pair, m
                if best_pos < 0:
                    break
                nxt: list[int] = []
                i = 0
                while i < len(seq):
                    if i + 1 < len(seq) and (seq[i], seq[i + 1]) == best_pair:
                        nxt.append(best_merged)
                        i += 2
                    else:
                        nxt.append(seq[i])
                        i += 1
                seq = nxt
            c_ids.extend(seq)

        assert py_ids == c_ids, f"Divergência BPE em: {sent!r}"
        decoded = b"".join(c_bytes[t] for t in c_ids).decode("utf-8")
        assert decoded == unicodedata.normalize("NFC", sent)

    print(f"[OK] {len(phrases)}/{len(phrases)} frases idênticas (Python == tiny_vocab.h, VOCAB={c_vocab_size}).")
    return c_vocab_size


def check_rag_and_tny3(expected_vocab: int) -> None:
    print("\n" + "=" * 88)
    print("PARTE 3 — VALIDAÇÃO MICRO-RAG (6 CASOS BASE + 8 CASOS MAPBIOMAS) E TNY3")
    print("=" * 88)
    out_dir = MODULE_DIR / "out"
    rag_path = out_dir / "rag_kb.bin"
    rag_blob = rag_path.read_bytes()
    magic, num_docs, _ = struct.unpack_from(RAG_HEADER_FMT, rag_blob, 0)
    assert magic == RAG_MAGIC
    max_rag_bytes = int(2.8 * 1024 * 1024)
    assert len(rag_blob) <= max_rag_bytes, f"rag_kb.bin ({len(rag_blob):,} B) excede limite MMU seguro de 2.8 MB"
    print(f"[OK] rag_kb.bin tamanho={len(rag_blob):,} B ({len(rag_blob)/1024/1024:.2f} MB <= 2.80 MB) | fichas={num_docs:,}")

    base_cases = [
        ("o que fazer na insolacao?", ("sombra", "hidrate")),
        ("distancia de florianopolis a brasilia", ("florianopolis", "brasilia")),
        ("quantas unidades federativas tem o brasil?", ("26", "27")),
        ("posicao lateral de seguranca", ("lado",)),
        ("regiao de es", ("espirito santo", "sudeste")),
        ("ane alencar mapbiomas fogo", ("ane alencar", "ipam")),
    ]

    mb_cases = [
        ("cobertura floresta Brasil 2025", ("brasil", "floresta", "2025")),
        ("bioma Amazonia 1985 2025", ("bioma amazonia", "1985")),
        ("cobertura no Para", ("para", "pa", "floresta")),
        ("mineracao no Para", ("mineracao", "para")),
        ("Breu Branco Para", ("breu branco",)),
        ("Altamira Para", ("altamira",)),
        ("ranking municipios soja", ("top municipios em soja",)),
        ("classe 30 mineracao", ("classe 30", "mineracao")),
    ]

    for query, expected_terms in base_cases + mb_cases:
        c_score, c_body = tiny_rag_search_c_sim(rag_blob, query)
        body_norm = unicodedata.normalize("NFKD", c_body).encode("ascii", "ignore").decode("ascii").lower()
        assert c_score >= 22, f"Score baixo ({c_score}) para {query!r}: {c_body!r}"
        for term in expected_terms:
            assert term in body_norm, f"Termo {term!r} ausente para {query!r}: {c_body!r}"
        print(f"  [OK] ({c_score:>2d}) {query:<40s} -> {c_body}")

    model_path = out_dir / "tny3_chat.bin"
    if not model_path.exists():
        model_path = out_dir / "tny3_chat_placeholder.bin"
    if model_path.exists():
        blob = model_path.read_bytes()
        assert len(blob) >= 32 and len(blob) % 4 == 0
        magic, ver, qmode, vocab, ctx, d, layers, qh, kvh, hid, _, _, theta, total_bytes = struct.unpack_from(
            TNY3_HEADER_FMT, blob, 0
        )
        assert magic == b"TNY3" and ver == 1
        assert total_bytes == len(blob), f"total_bytes={total_bytes} != {len(blob)}"
        assert vocab == expected_vocab, f"Vocabulário do modelo ({vocab}) != tiny_vocab.h ({expected_vocab})"
        print(
            f"[OK] {model_path.name} válido ({len(blob):,} B | quant={qmode} | V={vocab} | "
            f"CTX={ctx} | D={d} | L={layers} | Q={qh} | KV={kvh} | HID={hid} | theta={theta:.0f})"
        )


def main() -> int:
    audit_tinymapbiomas_sources()
    vocab_sz = check_bpe_c_parity()
    check_rag_and_tny3(vocab_sz)
    print("\nALL MODULE 8 VALIDATIONS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
