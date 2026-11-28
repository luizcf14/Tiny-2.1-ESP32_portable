/*
 * Módulo 7: TinyChatS3 — Assistente Conversacional TNY3-S3 (ESP32-S3 16MB)
 * =========================================================================
 * - Core 0: Wi-Fi AP (AMEBA-S3-CHAT), Captive Portal, Web Chat SSE e Dual-Serial.
 * - Core 1: Tokenizador BPE UTF-8 + Motor TNY3-S3 (RoPE + GQA + SwiGLU + mmap + PIE SIMD).
 * - Histórico multi-turno deslizante + Micro-RAG opcional na partição rag_kb (4 MB).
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

static const char *AP_SSID = "AMEBA-S3-CHAT";
static const int MAX_HISTORY_TURNS = 4;
static const int MAX_GEN_TOKENS = 96;

WebServer server(80);
DNSServer dnsServer;

static bool g_modelLoaded = false;
static bool g_vocabMismatch = false;
static bool g_ragLoaded = false;
static bool g_ragEnabled = true;
static float g_temperature = 0.0f;
static uint32_t g_rngState = 0x13572468u;
static volatile bool g_busy = false;

static float *g_logits = NULL;
static const void *g_modelMmap = NULL;
static esp_partition_mmap_handle_t g_modelHandle;
static const void *g_ragMmap = NULL;
static esp_partition_mmap_handle_t g_ragHandle;

typedef struct {
  char user[160];
  char assistant[220];
} ChatTurn;

static ChatTurn g_history[MAX_HISTORY_TURNS];
static int g_histCount = 0;

typedef struct {
  char prompt[160];
  float temperature;
  bool use_rag;
  bool clear_history;
} ChatJob;

typedef struct {
  char text[64];
  bool done;
  int tokens;
  uint32_t elapsed_ms;
  bool rag_used;
} StreamMsg;

static QueueHandle_t g_jobQueue = NULL;
static QueueHandle_t g_streamQueue = NULL;

static void conPrintf(const char *fmt, ...) {
  char buf[320];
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

static void pushStreamChunk(const char *txt, bool done, int tokens, uint32_t ms, bool rag_used) {
  StreamMsg m;
  memset(&m, 0, sizeof(m));
  if (txt) snprintf(m.text, sizeof(m.text), "%s", txt);
  m.done = done;
  m.tokens = tokens;
  m.elapsed_ms = ms;
  m.rag_used = rag_used;
  xQueueSend(g_streamQueue, &m, portMAX_DELAY);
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
  static char prompt_buf[1800];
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

    if (job.clear_history) {
      g_histCount = 0;
      pushStreamChunk("", true, 0, 0, false);
      continue;
    }

    if (!g_modelLoaded || !g_logits) {
      pushStreamChunk("Particao model_bin vazia ou invalida. Grave tny3_chat.bin em 0x290000.", false, 0, 0, false);
      pushStreamChunk("", true, 0, 0, false);
      continue;
    }
    if (g_vocabMismatch) {
      char msg[96];
      snprintf(msg, sizeof(msg), "Vocabulario divergente: modelo=%u vs firmware=%u.",
               (unsigned)tny3_get_info()->hdr.vocab_size, (unsigned)TINY_BPE_VOCAB_SIZE);
      pushStreamChunk(msg, false, 0, 0, false);
      pushStreamChunk("", true, 0, 0, false);
      continue;
    }

    uint32_t t0 = millis();
    char rag_snip[180];
    rag_snip[0] = '\0';
    bool rag_used = false;
    if (job.use_rag && tiny_rag_search(job.prompt, rag_snip, sizeof(rag_snip)) > 0) {
      rag_used = true;
    }

    const Tny3Info *info = tny3_get_info();
    int ctx_len = (int)info->hdr.ctx_len;
    size_t max_prompt = (ctx_len > 64) ? (size_t)(ctx_len - 48) : (size_t)(ctx_len - 16);
    if (max_prompt > TNY3_MAX_CTX - 16u) max_prompt = TNY3_MAX_CTX - 16u;

    size_t n_prompt = buildPromptTokens(job.prompt, rag_used ? rag_snip : NULL, prompt_ids, max_prompt);
    if (n_prompt == 0) {
      pushStreamChunk("Erro ao codificar prompt BPE.", false, 0, 0, rag_used);
      pushStreamChunk("", true, 0, 0, rag_used);
      continue;
    }

    tny3_reset_kv_cache();
    int pos = 0;
    int next_tok = TINY_TOK_EOS;
    for (size_t i = 0; i < n_prompt && pos < ctx_len - 1; i++) {
      if (i + 1u == n_prompt) {
        next_tok = tny3_step_sample((int)prompt_ids[i], pos, g_logits, job.temperature, 16, &g_rngState);
      } else {
        tny3_step_greedy((int)prompt_ids[i], pos, g_logits);
      }
      pos++;
      if ((i & 7u) == 7u) vTaskDelay(1);
    }

    TinyUtf8Stream utf8_st;
    tiny_utf8_init(&utf8_st);
    char reply_buf[220];
    size_t reply_len = 0;
    reply_buf[0] = '\0';
    int gen_count = 0;

    while (pos < ctx_len && gen_count < MAX_GEN_TOKENS) {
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
          pushStreamChunk(tok_utf8, false, gen_count + 1, 0, rag_used);
        }
      }

      gen_count++;
      if (pos + 1 >= ctx_len || gen_count >= MAX_GEN_TOKENS) break;
      next_tok = tny3_step_sample(next_tok, pos, g_logits, job.temperature, 16, &g_rngState);
      pos++;
      vTaskDelay(1);
    }

    if (reply_len > 0) {
      pushHistoryTurn(job.prompt, reply_buf);
    }
    uint32_t elapsed = millis() - t0;
    pushStreamChunk("", true, gen_count, elapsed, rag_used);
  }
}

static void mountFlashPartitions(void) {
  const esp_partition_t *mpart = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x99, "model_bin");
  if (mpart && esp_partition_mmap(mpart, 0, mpart->size, ESP_PARTITION_MMAP_DATA,
                                  &g_modelMmap, &g_modelHandle) == ESP_OK) {
    const char *err = NULL;
    if (tny3_init((const uint8_t *)g_modelMmap, mpart->size, &err)) {
      const Tny3Info *info = tny3_get_info();
      tny3_set_matvec_mode(TNY3_MATVEC_S3_PIE_SIMD);
      size_t lbytes = (size_t)info->hdr.vocab_size * sizeof(float);
      if (ESP.getFreeHeap() < 180000u && psramFound()) {
        g_logits = (float *)ps_malloc(lbytes);
      } else {
        g_logits = (float *)malloc(lbytes);
      }
      g_modelLoaded = (g_logits != NULL);
      g_vocabMismatch = (info->hdr.vocab_size != (uint16_t)TINY_BPE_VOCAB_SIZE);
      conPrintf("[TNY3] Modelo mapeado em 0x%08lX (V=%u, CTX=%u, D=%u, L=%u, KV=%lu B)\n",
                (unsigned long)(uintptr_t)g_modelMmap, (unsigned)info->hdr.vocab_size,
                (unsigned)info->hdr.ctx_len, (unsigned)info->hdr.d,
                (unsigned)info->hdr.layers, (unsigned long)info->kv_ram_bytes);
      if (g_vocabMismatch) {
        conPrintf("[AVISO] Vocabulario do modelo (%u) difere de tiny_vocab.h (%u)!\n",
                  (unsigned)info->hdr.vocab_size, (unsigned)TINY_BPE_VOCAB_SIZE);
      }
    } else {
      conPrintf("[TNY3] Particao model_bin sem modelo valido (%s).\n", err ? err : "vazia");
    }
  }

  const esp_partition_t *rpart = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x9A, "rag_kb");
  if (rpart && esp_partition_mmap(rpart, 0, rpart->size, ESP_PARTITION_MMAP_DATA,
                                  &g_ragMmap, &g_ragHandle) == ESP_OK) {
    if (tiny_rag_init_from_blob((const uint8_t *)g_ragMmap, rpart->size)) {
      g_ragLoaded = true;
      conPrintf("[RAG1] Base Micro-RAG mapeada em Flash.\n");
    }
  }
}

static void handleRoot(void) {
  static const char HTML[] PROGMEM =
      "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
      "<title>AMEBA-S3 Chat (TNY3-S3)</title><style>"
      "*{box-sizing:border-box}body{margin:0;background:#04041c;color:#c9d8f0;font-family:monospace;display:flex;flex-direction:column;height:100vh}"
      "header{padding:10px 14px;background:#090b2e;border-bottom:1px solid #28e7ff;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}"
      "h2{margin:0;color:#28e7ff;font-size:16px}#stats{font-size:12px;color:#78f7b8}"
      "#chat{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}"
      ".msg{max-width:86%;padding:10px 12px;border-radius:8px;white-space:pre-wrap;line-height:1.4}"
      ".u{align-self:flex-end;background:#0f2a4a;border:1px solid #28e7ff;color:#fff}"
      ".a{align-self:flex-start;background:#0a0e29;border:1px solid #35518c}"
      ".bar{padding:10px 14px;background:#090b2e;border-top:1px solid #26396b;display:flex;gap:8px;flex-wrap:wrap;align-items:center}"
      "input[type=text]{flex:1;min-width:180px;padding:10px;background:#04041c;color:#fff;border:1px solid #28e7ff;border-radius:4px}"
      "button{padding:9px 13px;background:#005179;color:#fff;border:1px solid #28e7ff;border-radius:4px;cursor:pointer}"
      "button:disabled{opacity:.5}label{font-size:12px;display:flex;align-items:center;gap:4px}"
      "</style></head><body>"
      "<header><h2>AMEBA-S3 CHAT (TNY3-S3)</h2><div id='stats'>Carregando status...</div></header>"
      "<div id='chat'><div class='msg a'>Ol\u00e1! Sou o assistente conversacional TNY3-S3 rodando offline no ESP32-S3.</div></div>"
      "<div class='bar'>"
      "<input id='q' type='text' placeholder='Converse em portugu\u00eas...' onkeydown=\"if(event.key==='Enter')sendMsg()\">"
      "<button id='btn' onclick='sendMsg()'>Enviar</button>"
      "<button onclick='clearChat()'>Limpar</button>"
      "<label>Temp <input id='tmp' type='range' min='0' max='1.2' step='0.1' value='0' oninput='tv.textContent=this.value'><span id='tv'>0</span></label>"
      "<label><input id='rag' type='checkbox' checked> Micro-RAG</label>"
      "</div>"
      "<script>"
      "async function refreshStatus(){let r=await fetch('/api/status');let j=await r.json();"
      "document.getElementById('stats').textContent='D='+j.d+' L='+j.layers+' V='+j.vocab+' | Hist='+j.history+' | Heap='+Math.round(j.heap/1024)+'KB';}"
      "function addMsg(cls,txt){let d=document.createElement('div');d.className='msg '+cls;d.textContent=txt;"
      "let c=document.getElementById('chat');c.appendChild(d);c.scrollTop=c.scrollHeight;return d;}"
      "async function clearChat(){await fetch('/api/clear',{method:'POST'});addMsg('a','[Hist\u00f3rico limpo]');refreshStatus();}"
      "function sendMsg(){let inp=document.getElementById('q'),btn=document.getElementById('btn');let q=inp.value.trim();if(!q||btn.disabled)return;"
      "inp.value='';btn.disabled=true;addMsg('u',q);let bot=addMsg('a','...');let first=true;"
      "let url='/api/chat?q='+encodeURIComponent(q)+'&temp='+encodeURIComponent(document.getElementById('tmp').value)+'&rag='+(document.getElementById('rag').checked?1:0);"
      "let es=new EventSource(url);es.onmessage=(ev)=>{let d=JSON.parse(ev.data);"
      "if(d.t==='c'){if(first){bot.textContent='';first=false;}bot.textContent+=d.s;let c=document.getElementById('chat');c.scrollTop=c.scrollHeight;}"
      "else if(d.t==='d'){if(first)bot.textContent='(sem resposta)';es.close();btn.disabled=false;refreshStatus();"
      "let tps=d.ms>0?(d.tok*1000/d.ms).toFixed(1):'0';document.getElementById('stats').textContent=d.tok+' tok em '+d.ms+' ms ('+tps+' tok/s)'+(d.rag?' [RAG]':'');}};"
      "es.onerror=()=>{es.close();btn.disabled=false;};}"
      "refreshStatus();"
      "</script></body></html>";
  server.send_P(200, "text/html; charset=utf-8", HTML);
}

static void handleStatus(void) {
  const Tny3Info *info = tny3_get_info();
  char json[320];
  snprintf(json, sizeof(json),
           "{\"model_loaded\":%s,\"vocab_mismatch\":%s,\"rag_loaded\":%s,\"d\":%u,\"layers\":%u,\"vocab\":%u,\"ctx\":%u,\"history\":%d,\"heap\":%lu,\"psram\":%lu}",
           g_modelLoaded ? "true" : "false",
           g_vocabMismatch ? "true" : "false",
           g_ragLoaded ? "true" : "false",
           info ? (unsigned)info->hdr.d : 0u,
           info ? (unsigned)info->hdr.layers : 0u,
           info ? (unsigned)info->hdr.vocab_size : 0u,
           info ? (unsigned)info->hdr.ctx_len : 0u,
           g_histCount,
           (unsigned long)ESP.getFreeHeap(),
           (unsigned long)(psramFound() ? ESP.getFreePsram() : 0));
  server.send(200, "application/json", json);
}

static void handleClear(void) {
  if (g_busy) {
    server.send(429, "application/json", "{\"error\":\"busy\"}");
    return;
  }
  g_busy = true;
  xQueueReset(g_streamQueue);
  ChatJob job;
  memset(&job, 0, sizeof(job));
  job.clear_history = true;
  xQueueSend(g_jobQueue, &job, portMAX_DELAY);
  StreamMsg m;
  xQueueReceive(g_streamQueue, &m, pdMS_TO_TICKS(2000));
  g_busy = false;
  server.send(200, "application/json", "{\"ok\":true}");
}

static void handleChatStream(void) {
  if (g_busy) {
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
  if (server.hasArg("rag")) {
    use_rag = (server.arg("rag") != "0");
  }

  g_busy = true;
  xQueueReset(g_streamQueue);

  ChatJob job;
  memset(&job, 0, sizeof(job));
  snprintf(job.prompt, sizeof(job.prompt), "%s", q.c_str());
  job.temperature = temp;
  job.use_rag = use_rag;
  xQueueSend(g_jobQueue, &job, portMAX_DELAY);

  WiFiClient client = server.client();
  client.setNoDelay(true);
  client.print("HTTP/1.1 200 OK\r\n"
               "Content-Type: text/event-stream; charset=utf-8\r\n"
               "X-Content-Type-Options: nosniff\r\n"
               "Cache-Control: no-cache\r\n"
               "Connection: close\r\n"
               "Access-Control-Allow-Origin: *\r\n\r\n");

  StreamMsg msg;
  while (xQueueReceive(g_streamQueue, &msg, pdMS_TO_TICKS(20000)) == pdTRUE) {
    if (!msg.done) {
      if (client.connected()) {
        String pkt = "data: {\"t\":\"c\",\"s\":\"";
        appendJsonEscaped(pkt, msg.text);
        pkt += "\"}\n\n";
        client.write((const uint8_t *)pkt.c_str(), pkt.length());
      }
    } else {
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
  client.stop();
  g_busy = false;
}

static void printStatus(void) {
  const Tny3Info *info = tny3_get_info();
  conPrintf("\n--- AMEBA-S3-CHAT Status (Core %d) ---\n", xPortGetCoreID());
  if (info) {
    conPrintf("Modelo TNY3: D=%u | L=%u | Q=%u | KV=%u | HID=%u | V=%u | CTX=%u\n",
              (unsigned)info->hdr.d, (unsigned)info->hdr.layers, (unsigned)info->hdr.q_heads,
              (unsigned)info->hdr.kv_heads, (unsigned)info->hdr.hid,
              (unsigned)info->hdr.vocab_size, (unsigned)info->hdr.ctx_len);
  } else {
    conPrintf("Modelo TNY3: nao carregado\n");
  }
  conPrintf("BPE Header : TINY_BPE_VOCAB_SIZE=%u (%u merges)\n",
            (unsigned)TINY_BPE_VOCAB_SIZE, (unsigned)TINY_BPE_NUM_MERGES);
  conPrintf("Chat       : turnos=%d/%d | temp=%.2f | rag=%s\n",
            g_histCount, MAX_HISTORY_TURNS, (double)g_temperature, g_ragEnabled ? "ON" : "OFF");
  conPrintf("Heap livre : %lu B | PSRAM: %lu B\n",
            (unsigned long)ESP.getFreeHeap(),
            (unsigned long)(psramFound() ? ESP.getFreePsram() : 0));
  conPrintf("Wi-Fi AP   : %s -> http://%s\n", AP_SSID, WiFi.softAPIP().toString().c_str());
}

static void runSerialCommand(const char *line) {
  if (strcmp(line, "/help") == 0) {
    conPrintf("\nComandos: /status | /bench | /clear | /temp 0.4 | /rag on|off | <mensagem>\n");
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
    if (g_busy) { conPrintf("[BUSY] Aguarde a geracao atual.\n"); return; }
    g_busy = true;
    xQueueReset(g_streamQueue);
    ChatJob job;
    memset(&job, 0, sizeof(job));
    job.clear_history = true;
    xQueueSend(g_jobQueue, &job, portMAX_DELAY);
    StreamMsg m;
    xQueueReceive(g_streamQueue, &m, pdMS_TO_TICKS(2000));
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
    conPrintf("[RAG] Micro-RAG ativado.\n");
  } else if (strcmp(line, "/rag off") == 0) {
    g_ragEnabled = false;
    conPrintf("[RAG] Micro-RAG desativado.\n");
  } else {
    if (g_busy) { conPrintf("[BUSY] Aguarde a geracao atual.\n"); return; }
    g_busy = true;
    xQueueReset(g_streamQueue);

    ChatJob job;
    memset(&job, 0, sizeof(job));
    snprintf(job.prompt, sizeof(job.prompt), "%s", line);
    job.temperature = g_temperature;
    job.use_rag = g_ragEnabled;
    xQueueSend(g_jobQueue, &job, portMAX_DELAY);

    conPrintf("AMEBA-S3> ");
    StreamMsg m;
    while (xQueueReceive(g_streamQueue, &m, pdMS_TO_TICKS(20000)) == pdTRUE) {
      if (!m.done) {
        conPrintf("%s", m.text);
      } else {
        conPrintf("\n  [%d tokens em %lu ms%s]\n",
                  m.tokens, (unsigned long)m.elapsed_ms, m.rag_used ? " | RAG" : "");
        break;
      }
    }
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
  g_streamQueue = xQueueCreate(32, sizeof(StreamMsg));
  xTaskCreatePinnedToCore(chatWorkerTask, "chat_worker", 12288, NULL, 2, NULL, 1);

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);
  WiFi.softAP(AP_SSID);
  dnsServer.start(53, "*", WiFi.softAPIP());

  server.on("/", HTTP_GET, handleRoot);
  server.on("/api/status", HTTP_GET, handleStatus);
  server.on("/api/chat", HTTP_GET, handleChatStream);
  server.on("/api/clear", HTTP_POST, handleClear);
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
