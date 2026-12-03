/*
 * Módulo 8: TinyMapBiomasS3 — Assistente Conversacional TNY3-S3 + MapBiomas Col. 11 (ESP32-S3 16MB)
 * =================================================================================================
 * - Core 0: Wi-Fi AP (AMEBA-S3-MAPBIOMAS), Captive Portal, Web Chat SSE e Dual-Serial.
 * - Core 1: Tokenizador BPE UTF-8 + Motor TNY3-S3 (RoPE + GQA + SwiGLU + mmap + PIE SIMD).
 * - Histórico multi-turno deslizante + Micro-RAG escalado (emergências + custom_qa + MapBiomas CSV/XLSX).
 */

#include <Arduino.h>
#include <DNSServer.h>
#include <WebServer.h>
#include <WiFi.h>
#include <WiFiClient.h>
#include <esp_heap_caps.h>
#include <esp_partition.h>
#include <esp_system.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tiny_vocab.h"
#include "tiny_tokenizer.h"
#include "tiny_rag.h"
#include "tny3_engine.h"

#if defined(ARDUINO_USB_CDC_ON_BOOT) && ARDUINO_USB_CDC_ON_BOOT
#define CHAT_DUAL_SERIAL 1
#else
#define CHAT_DUAL_SERIAL 0
#endif

static const char *AP_SSID = "AMEBA-S3-MAPBIOMAS";
static const int MAX_HISTORY_TURNS = 2;
static const int MAX_GEN_TOKENS = 64;

WebServer server(80);
DNSServer dnsServer;

static bool g_modelLoaded = false;
static bool g_vocabMismatch = false;
static bool g_ragLoaded = false;
static bool g_ragEnabled = true;
static bool g_ragDirect = true;
static float g_temperature = 0.0f;
static uint32_t g_rngState = 0x13572468u;
static volatile bool g_busy = false;
static volatile bool g_abortGen = false;
static volatile bool g_workerRunning = false;

static float *g_logits = NULL;
static const void *g_modelMmap = NULL;
static esp_partition_mmap_handle_t g_modelHandle;
static const void *g_ragMmap = NULL;
static esp_partition_mmap_handle_t g_ragHandle;

typedef struct {
  char user[160];
  char assistant[320];
} ChatTurn;

static ChatTurn g_history[MAX_HISTORY_TURNS];
static int g_histCount = 0;

typedef struct {
  char prompt[160];
  float temperature;
  bool use_rag;
  bool rag_direct;
  bool clear_history;
} ChatJob;

enum MsgKind {
  MSG_CHUNK = 0,
  MSG_PROGRESS = 1,
  MSG_DONE = 2
};

typedef struct {
  uint8_t kind;
  char text[64];
  int tokens;
  int prog_cur;
  int prog_total;
  uint32_t elapsed_ms;
  bool rag_used;
} StreamMsg;

static QueueHandle_t g_jobQueue = NULL;
static QueueHandle_t g_streamQueue = NULL;

static const char *currentRagModeStr(void) {
  if (!g_ragEnabled) return "off";
  return g_ragDirect ? "hybrid" : "neural";
}

static void conPrintf(const char *fmt, ...) {
  char buf[360];
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);
  if (n <= 0) return;
  size_t len = (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1u;
  Serial.write((const uint8_t *)buf, len);
#if CHAT_DUAL_SERIAL
  Serial0.write((const uint8_t *)buf, len);
#endif
}

static void appendJsonEscaped(String &dst, const char *s) {
  if (!s) return;
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"') dst += "\\\"";
    else if (c == '\\') dst += "\\\\";
    else if (c == '\n') dst += "\\n";
    else if (c == '\r') dst += "\\r";
    else if (c == '\t') dst += "\\t";
    else if (c < 0x20u) dst += ' ';
    else dst += (char)c;
  }
}

static void pushStreamMsg(uint8_t kind, const char *txt, int tokens, uint32_t ms, bool rag_used, int pcur, int ptot) {
  StreamMsg m;
  memset(&m, 0, sizeof(m));
  m.kind = kind;
  if (txt) snprintf(m.text, sizeof(m.text), "%s", txt);
  m.tokens = tokens;
  m.prog_cur = pcur;
  m.prog_total = ptot;
  m.elapsed_ms = ms;
  m.rag_used = rag_used;
  xQueueSend(g_streamQueue, &m, (kind == MSG_DONE) ? pdMS_TO_TICKS(500) : pdMS_TO_TICKS(1500));
}

static void waitWorkerIdle(uint32_t max_wait_ms) {
  uint32_t t0 = millis();
  while (g_workerRunning && (millis() - t0) < max_wait_ms) {
    xQueueReset(g_streamQueue);
    delay(20);
  }
}

static void pushHistoryTurn(const char *u, const char *a) {
  if (!u || !u[0] || !a || !a[0]) return;
  if (g_histCount >= MAX_HISTORY_TURNS) {
    for (int i = 1; i < MAX_HISTORY_TURNS; i++) g_history[i - 1] = g_history[i];
    g_histCount = MAX_HISTORY_TURNS - 1;
  }
  snprintf(g_history[g_histCount].user, sizeof(g_history[g_histCount].user), "%s", u);
  snprintf(g_history[g_histCount].assistant, sizeof(g_history[g_histCount].assistant), "%s", a);
  g_histCount++;
}

static size_t buildPromptTokens(const char *user_msg, const char *rag_ctx, uint16_t *out_ids, size_t max_ids) {
  static char prompt_buf[2048];
  int start_idx = 0;

  while (start_idx <= g_histCount) {
    size_t pos = 0;
    int n = snprintf(prompt_buf + pos, sizeof(prompt_buf) - pos, "<|bos|>");
    if (n > 0) pos += (size_t)n;

    if (rag_ctx && rag_ctx[0] && pos + 8 < sizeof(prompt_buf)) {
      n = snprintf(prompt_buf + pos, sizeof(prompt_buf) - pos, "<|ctx|>%s", rag_ctx);
      if (n > 0 && pos + (size_t)n < sizeof(prompt_buf)) pos += (size_t)n;
    }

    for (int i = start_idx; i < g_histCount; i++) {
      n = snprintf(prompt_buf + pos, sizeof(prompt_buf) - pos,
                   "<|user|>%s<|assistant|>%s<|eos|>",
                   g_history[i].user, g_history[i].assistant);
      if (n <= 0 || pos + (size_t)n >= sizeof(prompt_buf)) break;
      pos += (size_t)n;
    }

    snprintf(prompt_buf + pos, sizeof(prompt_buf) - pos, "<|user|>%s<|assistant|>", user_msg);

    uint16_t tmp_ids[TNY3_MAX_CTX];
    size_t n_tok = tiny_bpe_encode(prompt_buf, tmp_ids, TNY3_MAX_CTX, TINY_BPE_MERGES, TINY_BPE_NUM_MERGES);
    if (n_tok <= max_ids || start_idx == g_histCount) {
      size_t copy_n = n_tok < max_ids ? n_tok : max_ids;
      memcpy(out_ids, tmp_ids, copy_n * sizeof(uint16_t));
      return copy_n;
    }
    start_idx++;
  }
  return 0;
}

/* Tarefa dedicada no Core 1 para inferência conversacional autorregressiva BPE + TNY3-S3 */
static void chatWorkerTask(void *pv) {
  (void)pv;
  ChatJob job;
  static uint16_t prompt_ids[TNY3_MAX_CTX];

  for (;;) {
    if (xQueueReceive(g_jobQueue, &job, portMAX_DELAY) != pdTRUE) continue;
    g_workerRunning = true;

    if (job.clear_history) {
      g_histCount = 0;
      pushStreamMsg(MSG_DONE, "", 0, 0, false, 0, 0);
      g_workerRunning = false;
      continue;
    }

    if (!g_modelLoaded || !g_logits) {
      pushStreamMsg(MSG_CHUNK, "Particao model_bin vazia ou invalida. Grave tny3_chat.bin em 0x290000.", 0, 0, false, 0, 0);
      pushStreamMsg(MSG_DONE, "", 0, 0, false, 0, 0);
      g_workerRunning = false;
      continue;
    }
    if (g_vocabMismatch) {
      char msg[96];
      snprintf(msg, sizeof(msg), "Vocabulario divergente: modelo=%u vs firmware=%u.",
               (unsigned)tny3_get_info()->hdr.vocab_size, (unsigned)TINY_BPE_VOCAB_SIZE);
      pushStreamMsg(MSG_CHUNK, msg, 0, 0, false, 0, 0);
      pushStreamMsg(MSG_DONE, "", 0, 0, false, 0, 0);
      g_workerRunning = false;
      continue;
    }

    uint32_t t0 = millis();
    char rag_snip[320];
    rag_snip[0] = '\0';
    int rag_score = job.use_rag ? tiny_rag_search(job.prompt, rag_snip, sizeof(rag_snip)) : 0;
    bool rag_used = (rag_score > 0);

    if (rag_score >= 22 && job.rag_direct) {
      const char *ans_ptr = (strncmp(rag_snip, "[RAG] ", 6) == 0) ? (rag_snip + 6) : rag_snip;
      size_t alen = strlen(ans_ptr);
      size_t off = 0;
      int ch_toks = 0;
      while (off < alen && !g_abortGen) {
        size_t clen = alen - off;
        if (clen > 48u) {
          clen = 48u;
          while (clen > 1u && (((uint8_t)ans_ptr[off + clen] & 0xC0u) == 0x80u)) {
            clen--;
          }
        }
        char chunk[56];
        memcpy(chunk, ans_ptr + off, clen);
        chunk[clen] = '\0';
        pushStreamMsg(MSG_CHUNK, chunk, ++ch_toks, 0, true, 0, 0);
        off += clen;
      }
      if (!g_abortGen && alen > 0u) {
        pushHistoryTurn(job.prompt, ans_ptr);
      }
      pushStreamMsg(MSG_DONE, "", ch_toks, millis() - t0, true, 0, 0);
      g_workerRunning = false;
      continue;
    }

    const Tny3Info *info = tny3_get_info();
    int ctx_len = info->active_ctx_len;
    size_t max_prompt = (ctx_len > 96) ? (size_t)(ctx_len - 48) : (size_t)(ctx_len / 2);
    if (max_prompt > 96u) max_prompt = 96u;
    if (max_prompt > TNY3_MAX_CTX - 16u) max_prompt = TNY3_MAX_CTX - 16u;

    size_t n_prompt = buildPromptTokens(job.prompt, rag_used ? rag_snip : NULL, prompt_ids, max_prompt);
    if (n_prompt == 0) {
      pushStreamMsg(MSG_CHUNK, "Erro ao codificar prompt BPE.", 0, 0, rag_used, 0, 0);
      pushStreamMsg(MSG_DONE, "", 0, 0, rag_used, 0, 0);
      g_workerRunning = false;
      continue;
    }

    tny3_reset_kv_cache();
    int pos = 0;
    int next_tok = TINY_TOK_EOS;
    for (size_t i = 0; i < n_prompt && pos < ctx_len - 1; i++) {
      if (g_abortGen) break;
      if (i + 1u == n_prompt) {
        next_tok = tny3_step_sample((int)prompt_ids[i], pos, g_logits, job.temperature, 16, &g_rngState);
      } else {
        tny3_step_greedy((int)prompt_ids[i], pos, NULL);
      }
      pos++;
      if (!g_abortGen && (i == 0u || ((i + 1u) & 3u) == 0u || (i + 1u) == n_prompt)) {
        pushStreamMsg(MSG_PROGRESS, "", 0, 0, rag_used, (int)(i + 1u), (int)n_prompt);
      }
      vTaskDelay(1);
    }

    TinyUtf8Stream utf8_st;
    tiny_utf8_init(&utf8_st);
    char reply_buf[320];
    size_t reply_len = 0;
    reply_buf[0] = '\0';
    int gen_count = 0;

    while (!g_abortGen && pos < ctx_len && gen_count < MAX_GEN_TOKENS) {
      if (next_tok == TINY_TOK_EOS || next_tok == TINY_TOK_USER || next_tok == TINY_TOK_BOS) {
        break;
      }

      if (next_tok >= TINY_TOK_RESERVED && next_tok < TINY_BPE_VOCAB_SIZE) {
        TinyTokenSlice sl = TINY_VOCAB_SLICES[next_tok];
        char tok_utf8[64];
        size_t tpos = 0;
        for (uint8_t bi = 0; bi < sl.len; bi++) {
          uint32_t pool_idx = sl.offset + (uint32_t)bi;
          if (pool_idx >= TINY_BPE_POOL_BYTES) break;
          char ch_utf8[8];
          size_t cl = tiny_utf8_feed(&utf8_st, TINY_VOCAB_POOL[pool_idx], ch_utf8);
          if (cl > 0) {
            if (tpos + cl < sizeof(tok_utf8)) {
              memcpy(tok_utf8 + tpos, ch_utf8, cl);
              tpos += cl;
            }
            if (reply_len + cl < sizeof(reply_buf)) {
              memcpy(reply_buf + reply_len, ch_utf8, cl);
              reply_len += cl;
              reply_buf[reply_len] = '\0';
            }
          }
        }
        if (tpos > 0) {
          tok_utf8[tpos] = '\0';
          pushStreamMsg(MSG_CHUNK, tok_utf8, gen_count + 1, 0, rag_used, 0, 0);
        }
      }

      gen_count++;
      if (g_abortGen || pos + 1 >= ctx_len || gen_count >= MAX_GEN_TOKENS) break;
      next_tok = tny3_step_sample(next_tok, pos, g_logits, job.temperature, 16, &g_rngState);
      pos++;
      vTaskDelay(1);
    }

    if (!g_abortGen && reply_len > 0) {
      pushHistoryTurn(job.prompt, reply_buf);
    }
    uint32_t elapsed = millis() - t0;
    pushStreamMsg(MSG_DONE, "", gen_count, elapsed, rag_used, 0, 0);
    g_workerRunning = false;
  }
}

static size_t maxU32(size_t a, size_t b) { return (a > b) ? a : b; }

static void mountFlashPartitions(void) {
  const esp_partition_t *mpart = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x99, "model_bin");
  if (mpart) {
    Tny3Header hdr;
    memset(&hdr, 0, sizeof(hdr));
    if (esp_partition_read(mpart, 0, &hdr, sizeof(hdr)) == ESP_OK &&
        memcmp(hdr.magic, "TNY3", 4) == 0 &&
        hdr.total_bytes >= sizeof(Tny3Header) &&
        hdr.total_bytes <= mpart->size &&
        esp_partition_mmap(mpart, 0, hdr.total_bytes, ESP_PARTITION_MMAP_DATA,
                           &g_modelMmap, &g_modelHandle) == ESP_OK) {
      const char *err = NULL;
      if (tny3_init((const uint8_t *)g_modelMmap, hdr.total_bytes, &err)) {
        const Tny3Info *info = tny3_get_info();
        tny3_set_matvec_mode(TNY3_MATVEC_S3_PIE_SIMD);
        size_t lbytes = (size_t)info->hdr.vocab_size * sizeof(float);
        if (psramFound()) {
          g_logits = (float *)ps_malloc(lbytes);
          if (!g_logits) g_logits = (float *)malloc(lbytes);
        } else {
          g_logits = (float *)malloc(lbytes);
        }
        g_modelLoaded = (g_logits != NULL);
        g_vocabMismatch = (info->hdr.vocab_size != (uint16_t)TINY_BPE_VOCAB_SIZE);
        conPrintf("[TNY3] Modelo mapeado em 0x%08lX (%lu B | V=%u, CTX=%u ativo=%d, D=%u, L=%u, KV=%lu B, PSRAM=%s)\n",
                  (unsigned long)(uintptr_t)g_modelMmap, (unsigned long)hdr.total_bytes,
                  (unsigned)info->hdr.vocab_size, (unsigned)info->hdr.ctx_len, info->active_ctx_len,
                  (unsigned)info->hdr.d, (unsigned)info->hdr.layers,
                  (unsigned long)info->kv_ram_bytes, info->using_psram ? "SIM" : "NAO");
        if (g_vocabMismatch) {
          conPrintf("[AVISO] Vocabulario do modelo (%u) difere de tiny_vocab.h (%u)!\n",
                    (unsigned)info->hdr.vocab_size, (unsigned)TINY_BPE_VOCAB_SIZE);
        }
      } else {
        conPrintf("[TNY3] Particao model_bin sem modelo valido (%s).\n", err ? err : "vazia");
      }
    } else {
      conPrintf("[TNY3] Particao model_bin sem cabecalho TNY3 valido.\n");
    }
  }

  const esp_partition_t *rpart = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x9A, "rag_kb");
  if (rpart) {
    Rag1Header rhdr;
    memset(&rhdr, 0, sizeof(rhdr));
    if (esp_partition_read(rpart, 0, &rhdr, sizeof(rhdr)) == ESP_OK &&
        memcmp(rhdr.magic, "RAG1", 4) == 0 &&
        rhdr.num_docs > 0) {
      size_t pool_off = sizeof(Rag1Header) + (size_t)rhdr.num_docs * sizeof(Rag1Entry);
      size_t exact_sz = pool_off;
      Rag1Entry last;
      memset(&last, 0, sizeof(last));
      size_t last_off = sizeof(Rag1Header) + (size_t)(rhdr.num_docs - 1u) * sizeof(Rag1Entry);
      if (last_off + sizeof(Rag1Entry) <= rpart->size &&
          esp_partition_read(rpart, last_off, &last, sizeof(last)) == ESP_OK) {
        size_t e1 = pool_off + (size_t)last.title_off + (size_t)last.title_len;
        size_t e2 = pool_off + (size_t)last.kw_off + (size_t)last.kw_len;
        size_t e3 = pool_off + (size_t)last.body_off + (size_t)last.body_len;
        exact_sz = maxU32(exact_sz, maxU32(e1, maxU32(e2, e3)));
      } else {
        exact_sz = rpart->size;
      }
      exact_sz = (exact_sz + 3u) & ~3u;
      if (exact_sz > rpart->size) exact_sz = rpart->size;
      if (esp_partition_mmap(rpart, 0, exact_sz, ESP_PARTITION_MMAP_DATA,
                             &g_ragMmap, &g_ragHandle) == ESP_OK) {
        if (tiny_rag_init_from_blob((const uint8_t *)g_ragMmap, exact_sz)) {
          g_ragLoaded = true;
          conPrintf("[RAG1] Base Micro-RAG mapeada em Flash (%u fichas | %lu B exatos).\n",
                    (unsigned)tiny_rag_doc_count(), (unsigned long)exact_sz);
        }
      } else {
        conPrintf("[AVISO] Falha ao mapear rag_kb (%lu B) via MMU. Use --escopo compacto se exceder limite.\n",
                  (unsigned long)exact_sz);
      }
    } else {
      conPrintf("[RAG1] Particao rag_kb vazia (usando fallback embutido).\n");
    }
  }
}

static void handleRoot(void) {
  static const char HTML[] PROGMEM =
      "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
      "<title>AMEBA-S3 MapBiomas (TNY3-S3)</title><style>"
      "*{box-sizing:border-box}body{margin:0;background:#04041c;color:#c9d8f0;font-family:monospace;display:flex;flex-direction:column;height:100vh}"
      "header{padding:10px 14px;background:#090b2e;border-bottom:1px solid #28e7ff;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}"
      "h2{margin:0;color:#28e7ff;font-size:16px}#stats{font-size:12px;color:#78f7b8}"
      "#chat{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}"
      ".msg{max-width:86%;padding:10px 12px;border-radius:8px;white-space:pre-wrap;line-height:1.4}"
      ".u{align-self:flex-end;background:#0f2a4a;border:1px solid #28e7ff;color:#fff}"
      ".a{align-self:flex-start;background:#0a0e29;border:1px solid #35518c}"
      ".bar{padding:10px 14px;background:#090b2e;border-top:1px solid #26396b;display:flex;gap:8px;flex-wrap:wrap;align-items:center}"
      "input[type=text]{flex:1;min-width:180px;padding:10px;background:#04041c;color:#fff;border:1px solid #28e7ff;border-radius:4px}"
      "select{padding:8px;background:#04041c;color:#78f7b8;border:1px solid #28e7ff;border-radius:4px}"
      "button{padding:9px 13px;background:#005179;color:#fff;border:1px solid #28e7ff;border-radius:4px;cursor:pointer}"
      "button:disabled{opacity:.5}label{font-size:12px;display:flex;align-items:center;gap:4px}"
      "</style></head><body>"
      "<header><h2>AMEBA-S3 MAPBIOMAS (TNY3-S3)</h2><div id='stats'>Carregando status...</div></header>"
      "<div id='chat'><div class='msg a'>Ol\u00e1! Sou o assistente TNY3-S3 + MapBiomas Col. 11 rodando offline no ESP32-S3. Pergunte sobre Brasil, biomas, estados, munic\u00edpios, classes ou emerg\u00eancias!</div></div>"
      "<div class='bar'>"
      "<input id='q' type='text' placeholder='Ex.: cobertura de floresta no Brasil em 2025...' onkeydown=\"if(event.key==='Enter')sendMsg()\">"
      "<button id='btn' onclick='sendMsg()'>Enviar</button>"
      "<button onclick='clearChat()'>Limpar</button>"
      "<label>Temp <input id='tmp' type='range' min='0' max='1.2' step='0.1' value='0' oninput='tv.textContent=this.value'><span id='tv'>0</span></label>"
      "<select id='ragmode' title='Modo de resposta'>"
      "<option value='hybrid' selected>H\u00edbrido (RAG+Neural)</option>"
      "<option value='neural'>Neural + RAG</option>"
      "<option value='off'>S\u00f3 Pesos (Sem RAG)</option>"
      "</select>"
      "</div>"
      "<script>"
      "async function refreshStatus(){try{let r=await fetch('/api/status');if(!r.ok)return;let j=await r.json();"
      "document.getElementById('stats').textContent='D='+j.d+' L='+j.layers+' V='+j.vocab+' | RAG='+j.rag_docs+' | Hist='+j.history+' | Heap='+Math.round(j.heap/1024)+'KB';}catch(e){}}"
      "function addMsg(cls,txt){let d=document.createElement('div');d.className='msg '+cls;d.textContent=txt;"
      "let c=document.getElementById('chat');c.appendChild(d);c.scrollTop=c.scrollHeight;return d;}"
      "async function clearChat(){try{let r=await fetch('/api/clear',{method:'POST'});if(r.ok){addMsg('a','[Hist\u00f3rico limpo]');refreshStatus();}}catch(e){}}"
      "function sendMsg(){let inp=document.getElementById('q'),btn=document.getElementById('btn');let q=inp.value.trim();if(!q||btn.disabled)return;"
      "inp.value='';btn.disabled=true;addMsg('u',q);let bot=addMsg('a','Pensando...');let first=true;"
      "let mode=document.getElementById('ragmode').value;"
      "let url='/api/chat?q='+encodeURIComponent(q)+'&temp='+encodeURIComponent(document.getElementById('tmp').value)+'&ragmode='+encodeURIComponent(mode);"
      "let es=new EventSource(url);es.onmessage=(ev)=>{let d=JSON.parse(ev.data);"
      "if(d.t==='p'){if(first)bot.textContent='Pensando ('+d.i+'/'+d.n+')...';}"
      "else if(d.t==='c'){if(first){bot.textContent='';first=false;}bot.textContent+=d.s;let c=document.getElementById('chat');c.scrollTop=c.scrollHeight;}"
      "else if(d.t==='d'){if(first)bot.textContent='(sem resposta)';es.close();btn.disabled=false;refreshStatus();"
      "let tps=d.ms>0?(d.tok*1000/d.ms).toFixed(1):'0';document.getElementById('stats').textContent=d.tok+' tok em '+d.ms+' ms ('+tps+' tok/s)'+(d.rag?' [RAG]':'');}};"
      "es.onerror=()=>{es.close();btn.disabled=false;if(first)bot.textContent='(conex\u00e3o interrompida \u2014 tente novamente)';};}"
      "refreshStatus();"
      "</script></body></html>";
  server.send_P(200, "text/html; charset=utf-8", HTML);
}

static void handleStatus(void) {
  const Tny3Info *info = tny3_get_info();
  char json[400];
  snprintf(json, sizeof(json),
           "{\"model_loaded\":%s,\"vocab_mismatch\":%s,\"rag_loaded\":%s,\"rag_docs\":%u,\"rag_mode\":\"%s\",\"d\":%u,\"layers\":%u,\"vocab\":%u,\"ctx\":%d,\"history\":%d,\"heap\":%lu,\"psram\":%lu}",
           g_modelLoaded ? "true" : "false",
           g_vocabMismatch ? "true" : "false",
           g_ragLoaded ? "true" : "false",
           (unsigned)tiny_rag_doc_count(),
           currentRagModeStr(),
           info ? (unsigned)info->hdr.d : 0u,
           info ? (unsigned)info->hdr.layers : 0u,
           info ? (unsigned)info->hdr.vocab_size : 0u,
           info ? info->active_ctx_len : 0,
           g_histCount,
           (unsigned long)ESP.getFreeHeap(),
           (unsigned long)(psramFound() ? ESP.getFreePsram() : 0));
  server.send(200, "application/json", json);
}

static void handleClear(void) {
  if (g_busy || g_workerRunning) {
    server.send(429, "application/json", "{\"error\":\"busy\"}");
    return;
  }
  g_busy = true;
  g_abortGen = false;
  g_workerRunning = true;
  xQueueReset(g_streamQueue);
  ChatJob job;
  memset(&job, 0, sizeof(job));
  job.clear_history = true;
  xQueueSend(g_jobQueue, &job, portMAX_DELAY);
  StreamMsg m;
  xQueueReceive(g_streamQueue, &m, pdMS_TO_TICKS(2000));
  waitWorkerIdle(2000u);
  g_busy = false;
  server.send(200, "application/json", "{\"ok\":true}");
}

static void handleChatStream(void) {
  if (g_busy || g_workerRunning) {
    server.send(429, "application/json", "{\"error\":\"busy\"}");
    return;
  }
  String q = server.arg("q");
  q.trim();
  if (q.length() == 0) {
    server.send(400, "application/json", "{\"error\":\"empty\"}");
    return;
  }

  float temp = g_temperature;
  if (server.hasArg("temp")) {
    temp = server.arg("temp").toFloat();
    if (temp < 0.0f) temp = 0.0f;
    if (temp > 1.5f) temp = 1.5f;
  }
  bool use_rag = g_ragEnabled;
  bool rag_direct = g_ragDirect;
  if (server.hasArg("ragmode")) {
    String mode = server.arg("ragmode");
    mode.toLowerCase();
    if (mode == "off" || mode == "0") {
      use_rag = false;
      rag_direct = false;
    } else if (mode == "neural") {
      use_rag = true;
      rag_direct = false;
    } else {
      use_rag = true;
      rag_direct = true;
    }
  } else if (server.hasArg("rag")) {
    use_rag = (server.arg("rag") != "0");
    rag_direct = use_rag ? g_ragDirect : false;
  }

  g_busy = true;
  g_abortGen = false;
  g_workerRunning = true;
  xQueueReset(g_streamQueue);

  ChatJob job;
  memset(&job, 0, sizeof(job));
  snprintf(job.prompt, sizeof(job.prompt), "%s", q.c_str());
  job.temperature = temp;
  job.use_rag = use_rag;
  job.rag_direct = rag_direct;
  xQueueSend(g_jobQueue, &job, portMAX_DELAY);

  WiFiClient client = server.client();
  client.setNoDelay(true);
  client.print("HTTP/1.1 200 OK\r\n"
               "Content-Type: text/event-stream; charset=utf-8\r\n"
               "X-Content-Type-Options: nosniff\r\n"
               "Cache-Control: no-cache\r\n"
               "Connection: close\r\n"
               "Access-Control-Allow-Origin: *\r\n\r\n");

  bool got_done = false;
  int out_toks = 0;
  uint32_t out_ms = 0;
  StreamMsg msg;
  while (xQueueReceive(g_streamQueue, &msg, pdMS_TO_TICKS(20000)) == pdTRUE) {
    if (msg.kind == MSG_PROGRESS) {
      if (client.connected()) {
        String pkt = "data: {\"t\":\"p\",\"i\":" + String(msg.prog_cur) +
                     ",\"n\":" + String(msg.prog_total) + "}\n\n";
        client.write((const uint8_t *)pkt.c_str(), pkt.length());
      } else {
        g_abortGen = true;
      }
    } else if (msg.kind == MSG_CHUNK) {
      if (client.connected()) {
        String pkt = "data: {\"t\":\"c\",\"s\":\"";
        appendJsonEscaped(pkt, msg.text);
        pkt += "\"}\n\n";
        client.write((const uint8_t *)pkt.c_str(), pkt.length());
      } else {
        g_abortGen = true;
      }
    } else {
      got_done = true;
      out_toks = msg.tokens;
      out_ms = msg.elapsed_ms;
      if (client.connected()) {
        String pkt = "data: {\"t\":\"d\",\"tok\":" + String(msg.tokens) +
                     ",\"ms\":" + String((unsigned long)msg.elapsed_ms) +
                     ",\"rag\":" + String(msg.rag_used ? "true" : "false") +
                     ",\"heap\":" + String((unsigned long)ESP.getFreeHeap()) + "}\n\n";
        client.write((const uint8_t *)pkt.c_str(), pkt.length());
        client.flush();
      }
      break;
    }
  }
  if (!got_done) {
    g_abortGen = true;
  }
  client.stop();
  waitWorkerIdle(4000u);
  conPrintf("\n[WEB] > %s -> %d tok em %lu ms%s\n> ",
            q.c_str(), out_toks, (unsigned long)out_ms, got_done ? "" : " (abort)");
  g_busy = false;
}

static void printStatus(void) {
  const Tny3Info *info = tny3_get_info();
  conPrintf("\n--- AMEBA-S3-MAPBIOMAS Status (Core %d) ---\n", xPortGetCoreID());
  if (info) {
    conPrintf("Modelo TNY3: D=%u | L=%u | Q=%u | KV=%u | HID=%u | V=%u | CTX=%u (ativo=%d)\n",
              (unsigned)info->hdr.d, (unsigned)info->hdr.layers, (unsigned)info->hdr.q_heads,
              (unsigned)info->hdr.kv_heads, (unsigned)info->hdr.hid,
              (unsigned)info->hdr.vocab_size, (unsigned)info->hdr.ctx_len, info->active_ctx_len);
  } else {
    conPrintf("Modelo TNY3: nao carregado\n");
  }
  conPrintf("BPE Header : TINY_BPE_VOCAB_SIZE=%u (%u merges)\n",
            (unsigned)TINY_BPE_VOCAB_SIZE, (unsigned)TINY_BPE_NUM_MERGES);
  conPrintf("Micro-RAG  : %u fichas | modo=%s\n",
            (unsigned)tiny_rag_doc_count(),
            !g_ragEnabled ? "OFF" : (g_ragDirect ? "HYBRID" : "NEURAL"));
  conPrintf("Chat       : turnos=%d/%d | temp=%.2f\n",
            g_histCount, MAX_HISTORY_TURNS, (double)g_temperature);
  conPrintf("Heap livre : %lu B | PSRAM: %lu B\n",
            (unsigned long)ESP.getFreeHeap(),
            (unsigned long)(psramFound() ? ESP.getFreePsram() : 0));
  conPrintf("Wi-Fi AP   : %s -> http://%s\n", AP_SSID, WiFi.softAPIP().toString().c_str());
}

static void runSerialCommand(const char *line) {
  if (strcmp(line, "/help") == 0) {
    conPrintf("\nComandos: /status | /bench | /clear | /temp 0.4 | /rag on|neural|off | <mensagem>\n");
  } else if (strcmp(line, "/status") == 0) {
    printStatus();
  } else if (strcmp(line, "/bench") == 0) {
    if (!g_modelLoaded) {
      conPrintf("[BENCH] Grave um modelo TNY3 na particao model_bin para medir matvec.\n");
      return;
    }
    uint32_t u0 = 0, u1 = 0, u2 = 0;
    tny3_benchmark_matvec(&u0, &u1, &u2);
    conPrintf("[BENCH matvec W_gate] FP32=%lu us | INT8_MAC4=%lu us | PIE_SIMD=%lu us\n",
              (unsigned long)u0, (unsigned long)u1, (unsigned long)u2);
  } else if (strcmp(line, "/clear") == 0) {
    if (g_busy || g_workerRunning) { conPrintf("[BUSY] Aguarde a geracao atual.\n"); return; }
    g_busy = true;
    g_abortGen = false;
    g_workerRunning = true;
    xQueueReset(g_streamQueue);
    ChatJob job;
    memset(&job, 0, sizeof(job));
    job.clear_history = true;
    xQueueSend(g_jobQueue, &job, portMAX_DELAY);
    StreamMsg m;
    xQueueReceive(g_streamQueue, &m, pdMS_TO_TICKS(2000));
    waitWorkerIdle(2000u);
    g_busy = false;
    conPrintf("[CHAT] Historico multi-turno limpo.\n");
  } else if (strncmp(line, "/temp ", 6) == 0) {
    float t = (float)atof(line + 6);
    if (t < 0.0f) t = 0.0f;
    if (t > 1.5f) t = 1.5f;
    g_temperature = t;
    conPrintf("[CHAT] Temperatura = %.2f\n", (double)g_temperature);
  } else if (strcmp(line, "/rag on") == 0) {
    g_ragEnabled = true;
    g_ragDirect = true;
    conPrintf("[RAG] Modo HYBRID ativado (Micro-RAG direto + TNY3).\n");
  } else if (strcmp(line, "/rag neural") == 0) {
    g_ragEnabled = true;
    g_ragDirect = false;
    conPrintf("[RAG] Modo NEURAL ativado (injeta <|ctx|> no TNY3).\n");
  } else if (strcmp(line, "/rag off") == 0) {
    g_ragEnabled = false;
    conPrintf("[RAG] Micro-RAG desativado (somente pesos).\n");
  } else {
    if (g_busy || g_workerRunning) { conPrintf("[BUSY] Aguarde a geracao atual.\n"); return; }
    g_busy = true;
    g_abortGen = false;
    g_workerRunning = true;
    xQueueReset(g_streamQueue);

    ChatJob job;
    memset(&job, 0, sizeof(job));
    snprintf(job.prompt, sizeof(job.prompt), "%s", line);
    job.temperature = g_temperature;
    job.use_rag = g_ragEnabled;
    job.rag_direct = g_ragDirect;
    xQueueSend(g_jobQueue, &job, portMAX_DELAY);

    conPrintf("AMEBA-S3> ");
    bool got_done = false;
    StreamMsg m;
    while (xQueueReceive(g_streamQueue, &m, pdMS_TO_TICKS(20000)) == pdTRUE) {
      if (m.kind == MSG_PROGRESS) {
        continue;
      } else if (m.kind == MSG_CHUNK) {
        conPrintf("%s", m.text);
      } else {
        got_done = true;
        conPrintf("\n  [%d tokens em %lu ms%s]\n",
                  m.tokens, (unsigned long)m.elapsed_ms, m.rag_used ? " | RAG" : "");
        break;
      }
    }
    if (!got_done) g_abortGen = true;
    waitWorkerIdle(4000u);
    g_busy = false;
  }
}

void setup() {
  Serial.begin(115200);
#if CHAT_DUAL_SERIAL
  Serial.setTxTimeoutMs(0);
  Serial0.begin(115200);
#endif
  uint32_t t0 = millis();
  while (!Serial && (millis() - t0) < 3500u) delay(50);

  mountFlashPartitions();

  g_jobQueue = xQueueCreate(4, sizeof(ChatJob));
  g_streamQueue = xQueueCreate(16, sizeof(StreamMsg));
  xTaskCreatePinnedToCore(chatWorkerTask, "chat_worker", 8192, NULL, 1, NULL, 1);

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);
  WiFi.softAP(AP_SSID);
  dnsServer.start(53, "*", WiFi.softAPIP());

  server.on("/", HTTP_GET, handleRoot);
  server.on("/api/status", HTTP_GET, handleStatus);
  server.on("/api/chat", HTTP_GET, handleChatStream);
  server.on("/api/clear", HTTP_POST, handleClear);
  server.on("/favicon.ico", HTTP_GET, []() { server.send(204); });
  server.on("/generate_204", HTTP_GET, []() {
    server.sendHeader("Location", "http://192.168.4.1/", true);
    server.send(302, "text/plain", "");
  });
  server.on("/hotspot-detect.html", HTTP_GET, handleRoot);
  server.onNotFound(handleRoot);
  server.begin();

  printStatus();
  conPrintf("Digite sua mensagem em portugues ou /help:\n> ");
}

static char s_buf[160];
static size_t s_len = 0;

static void pollSerialInput(Stream &st) {
  while (st.available()) {
    int c = st.read();
    if (c < 0) break;
    if (c == '\n' || c == '\r') {
      if (s_len > 0) {
        s_buf[s_len] = '\0';
        s_len = 0;
        runSerialCommand(s_buf);
        conPrintf("> ");
      }
    } else if (s_len + 1 < sizeof(s_buf)) {
      s_buf[s_len++] = (char)c;
    }
  }
}

void loop() {
  dnsServer.processNextRequest();
  server.handleClient();
  pollSerialInput(Serial);
#if CHAT_DUAL_SERIAL
  pollSerialInput(Serial0);
#endif
  delay(5);
}
