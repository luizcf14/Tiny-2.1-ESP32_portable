#include "tiny_rag.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static const uint8_t *g_rag_blob = NULL;
static uint16_t g_rag_docs = 0;

typedef struct {
    const char *kw;
    const char *snippet;
} FallbackFicha;

static const FallbackFicha FALLBACK_FICHAS[] = {
    {"convuls", "[RAG] Proteja a cabeca, vire de lado, nunca segure a lingua. Ligue 192 se passar de 5 min."},
    {"afog",    "[RAG] Retire sem entrar na correnteza. Sem respiracao inicie compressoes e ligue 192."},
    {"oleo",    "[RAG] Nunca jogue agua no oleo quente. Desligue o fogo e abafe com tampa metalica."},
    {"agua",    "[RAG] Filtre agua turva e ferva por 1 min ou use 2 gotas de agua sanitaria por litro (30 min)."},
    {NULL, NULL}
};

static const char *const RAG_STOPWORDS[] = {
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "os", "as", "um", "uma", "uns", "umas", "ou", "ao", "se", "que",
    "qual", "quais", "como", "onde", "quando", "para", "pra", "por",
    "com", "sem", "isso", "esta", "este", "estao", "foi", "ser", "sao",
    "tem", "ter", "fazer", "sobre", "mais", "muito", "voce", "seu",
    "sua", "meu", "minha", "ele", "ela", "nao", "sim", "hoje", "agora",
    "quantos", "quantas", "quem", "entre",
    "area", "hectares", "ha", "dados", "mostre", "quanto", "quanta", "cobertura",
    NULL
};

static bool is_stopword(const char *w) {
    for (int i = 0; RAG_STOPWORDS[i]; i++) {
        if (strcmp(w, RAG_STOPWORDS[i]) == 0) return true;
    }
    return false;
}

static bool has_word_pair(const char *s, const char *pair) {
    size_t plen = strlen(pair);
    for (const char *p = s; (p = strstr(p, pair)) != NULL; p += plen) {
        bool left_ok = (p == s || p[-1] == ' ');
        bool right_ok = (p[plen] == '\0' || p[plen] == ' ');
        if (left_ok && right_ok) return true;
    }
    return false;
}

static bool query_mentions_state_para(const char *raw_q, const char *qnorm) {
    if (!raw_q || !qnorm) return false;
    if (strstr(raw_q, "Par\xC3\xA1") || strstr(raw_q, "par\xC3\xA1")) return true;
    for (const char *p = raw_q; *p; p++) {
        if (p > raw_q && strncmp(p, "Para", 4) == 0 &&
            !isalnum((unsigned char)p[-1]) && !isalnum((unsigned char)p[4])) {
            return true;
        }
    }
    return has_word_pair(qnorm, "no para") || has_word_pair(qnorm, "do para") ||
           has_word_pair(qnorm, "em para") || has_word_pair(qnorm, "estado para") ||
           strcmp(qnorm, "para") == 0;
}

static void ascii_lower(const char *src, char *dst, size_t cap) {
    size_t n = 0;
    for (size_t i = 0; src && src[i] && n + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == 0xC3u && src[i + 1]) {
            unsigned char n2 = (unsigned char)src[i + 1];
            i++;
            if ((n2 >= 0x80u && n2 <= 0x85u) || (n2 >= 0xA0u && n2 <= 0xA5u)) c = 'a';
            else if (n2 == 0x87u || n2 == 0xA7u) c = 'c';
            else if ((n2 >= 0x88u && n2 <= 0x8Bu) || (n2 >= 0xA8u && n2 <= 0xABu)) c = 'e';
            else if ((n2 >= 0x8Cu && n2 <= 0x8Fu) || (n2 >= 0xACu && n2 <= 0xAFu)) c = 'i';
            else if (n2 == 0x91u || n2 == 0xB1u) c = 'n';
            else if ((n2 >= 0x92u && n2 <= 0x96u) || (n2 >= 0xB2u && n2 <= 0xB6u)) c = 'o';
            else if ((n2 >= 0x99u && n2 <= 0x9Cu) || (n2 >= 0xB9u && n2 <= 0xBCu)) c = 'u';
            else c = ' ';
        } else if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c + ('a' - 'A'));
        } else if (!isalnum(c)) {
            c = ' ';
        }
        dst[n++] = (char)c;
    }
    dst[n] = '\0';
}

bool tiny_rag_init_from_blob(const uint8_t *blob, size_t blob_size) {
    if (!blob || blob_size < sizeof(Rag1Header)) return false;
    Rag1Header hdr;
    memcpy(&hdr, blob, sizeof(Rag1Header));
    if (memcmp(hdr.magic, "RAG1", 4) != 0) return false;
    size_t min_bytes = sizeof(Rag1Header) + (size_t)hdr.num_docs * sizeof(Rag1Entry);
    if (blob_size < min_bytes) return false;
    g_rag_blob = blob;
    g_rag_docs = hdr.num_docs;
    return true;
}

uint16_t tiny_rag_doc_count(void) {
    return g_rag_docs;
}

int tiny_rag_search(const char *query_utf8, char *snippet_out, size_t cap) {
    if (!snippet_out || cap == 0) return 0;
    snippet_out[0] = '\0';
    if (!query_utf8) return 0;

    char qnorm[192];
    ascii_lower(query_utf8, qnorm, sizeof(qnorm));

    if (g_rag_blob && g_rag_docs > 0) {
        bool para_state = query_mentions_state_para(query_utf8, qnorm);
        char *qtoks[12];
        int n_qtoks = 0;
        char *p = qnorm;
        while (*p && n_qtoks < 12) {
            while (*p == ' ') p++;
            if (!*p) break;
            char *end = p;
            while (*end && *end != ' ') end++;
            if (*end) *end++ = '\0';
            bool keep = strlen(p) >= 2u && (!is_stopword(p) || (para_state && strcmp(p, "para") == 0));
            if (keep) {
                bool dup = false;
                for (int k = 0; k < n_qtoks; k++) {
                    if (strcmp(qtoks[k], p) == 0) { dup = true; break; }
                }
                if (!dup) qtoks[n_qtoks++] = p;
            }
            p = end;
        }
        if (n_qtoks == 0) return 0;

        size_t table_off = sizeof(Rag1Header);
        size_t pool_off = table_off + (size_t)g_rag_docs * sizeof(Rag1Entry);
        int best_idx = -1;
        int best_score = 0;

        for (uint16_t i = 0; i < g_rag_docs; i++) {
            Rag1Entry ent;
            memcpy(&ent, g_rag_blob + table_off + (size_t)i * sizeof(Rag1Entry), sizeof(Rag1Entry));
            char kw[512];
            size_t kl = ent.kw_len < sizeof(kw) - 1u ? ent.kw_len : sizeof(kw) - 1u;
            memcpy(kw, g_rag_blob + pool_off + ent.kw_off, kl);
            kw[kl] = '\0';

            int term_best[12];
            for (int t = 0; t < n_qtoks; t++) term_best[t] = 0;

            char *kp = kw;
            while (*kp) {
                while (*kp == ' ') kp++;
                if (!*kp) break;
                char *kend = kp;
                while (*kend && *kend != ' ') kend++;
                if (*kend) *kend++ = '\0';
                size_t klen = strlen(kp);
                for (int t = 0; t < n_qtoks; t++) {
                    size_t qlen = strlen(qtoks[t]);
                    int pts = 0;
                    if (strcmp(qtoks[t], kp) == 0) {
                        pts = (qlen >= 6u) ? 14 : ((qlen >= 3u) ? 10 : 7);
                    } else if (qlen >= 5u && klen >= 5u && strncmp(qtoks[t], kp, 5u) == 0) {
                        pts = 6;
                    }
                    if (pts > term_best[t]) term_best[t] = pts;
                }
                kp = kend;
            }

            int score = 0;
            int matched = 0;
            for (int t = 0; t < n_qtoks; t++) {
                if (term_best[t] > 0) {
                    score += term_best[t];
                    matched++;
                }
            }
            if (matched > 0) {
                score += (matched * 14) / n_qtoks;

                /* Bonus de precisao no titulo: evita confundir estado/bioma com municipio */
                char traw[192], tnorm[192];
                size_t tl = ent.title_len < sizeof(traw) - 1u ? ent.title_len : sizeof(traw) - 1u;
                memcpy(traw, g_rag_blob + pool_off + ent.title_off, tl);
                traw[tl] = '\0';
                ascii_lower(traw, tnorm, sizeof(tnorm));

                int title_rel = 0;
                int title_hits = 0;
                char *tp = tnorm;
                while (*tp) {
                    while (*tp == ' ') tp++;
                    if (!*tp) break;
                    char *tend = tp;
                    while (*tend && *tend != ' ') tend++;
                    if (*tend) *tend++ = '\0';
                    size_t tlen = strlen(tp);
                    if (tlen >= 2u && !is_stopword(tp)) {
                        title_rel++;
                        for (int t = 0; t < n_qtoks; t++) {
                            size_t qlen = strlen(qtoks[t]);
                            if (strcmp(qtoks[t], tp) == 0 ||
                                (qlen >= 5u && tlen >= 5u && strncmp(qtoks[t], tp, 5u) == 0)) {
                                title_hits++;
                                break;
                            }
                        }
                    }
                    tp = tend;
                }
                if (title_rel > 0 && title_hits > 0) {
                    int hbonus = title_hits * 2;
                    if (hbonus > 6) hbonus = 6;
                    score += hbonus;
                    if (title_hits == title_rel) score += 6;
                    int pen = (title_rel - title_hits) * 2;
                    if (pen > 4) pen = 4;
                    score -= pen;
                }
                if (ent.flags >= 2u) {
                    score += 3;
                }

                if (score > best_score) {
                    best_score = score;
                    best_idx = (int)i;
                }
            }
        }

        bool ok = (best_idx >= 0) && (best_score >= 16 || (n_qtoks == 1 && best_score >= 10));
        if (ok) {
            Rag1Entry best;
            memcpy(&best, g_rag_blob + table_off + (size_t)best_idx * sizeof(Rag1Entry), sizeof(Rag1Entry));
            char body[320];
            size_t bl = best.body_len < sizeof(body) - 1u ? best.body_len : sizeof(body) - 1u;
            memcpy(body, g_rag_blob + pool_off + best.body_off, bl);
            body[bl] = '\0';
            snprintf(snippet_out, cap, "[RAG] %s", body);
            return best_score;
        }
        return 0;
    }

    for (int i = 0; FALLBACK_FICHAS[i].kw; i++) {
        if (strstr(qnorm, FALLBACK_FICHAS[i].kw) != NULL) {
            snprintf(snippet_out, cap, "%s", FALLBACK_FICHAS[i].snippet);
            return 18;
        }
    }
    return 0;
}
