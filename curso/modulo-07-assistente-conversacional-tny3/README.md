# Módulo 7 — Assistente Conversacional `TNY3-S3` (BPE + Multi-Turno + Streaming SSE)

> **Carga horária sugerida:** 5 horas  
> **Hardware padrão:** `ESP32-S3-WROOM-1 (16MB)`  
> **Arquivos de referência do repo:** [`TinyESP32/TinyESP32.ino`](../../TinyESP32/TinyESP32.ino), [`data/custom_qa.jsonl`](../../data/custom_qa.jsonl), [`curso/modulo-03-tokenizador-bpe-embarcado/esp32s3_bpe_demo/tiny_tokenizer.h`](../modulo-03-tokenizador-bpe-embarcado/esp32s3_bpe_demo/tiny_tokenizer.h), [`curso/modulo-06-agente-embarcado-simd/TinyAgentS3/tny3_engine.cpp`](../modulo-06-agente-embarcado-simd/TinyAgentS3/tny3_engine.cpp)

---

## Objetivos de Aprendizagem

Ao concluir este módulo, o aluno será capaz de:
1. Unificar a **arquitetura moderna `TNY3-S3`** (BPE UTF-8, RoPE, GQA, SwiGLU, Flash `mmap` 16 MB, PIE SIMD e Dual-Core) com **inferência conversacional autorregressiva real** no ESP32-S3.
2. Treinar o modelo `TNY3` com **Answer-Only SFT multi-turno** (`<|bos|>...<|user|>...<|assistant|>...<|eos|>`) sobre diálogos em português, conhecimento geral (`data/custom_qa.jsonl`) e fichas de emergência Micro-RAG.
3. Implementar **amostragem com temperatura e Top-K (`tny3_step_sample`)** + decodificação **UTF-8 BPE em streaming** (`TinyUtf8Stream`) para Web UI (SSE) e Serial USB simultaneamente.
4. Manter **histórico deslizante de conversa** dentro da janela `CTX` sem estourar a SRAM ou disparar o Watchdog.

---

## Arquitetura do Assistente Conversacional (`TinyChatS3`)

```mermaid
flowchart LR
    subgraph CORE0["Core 0 - Rede, Web Chat e Serial"]
        WEB["Wi-Fi AP AMEBA-S3-CHAT / Web Chat SSE"]
        SER["Dual-Serial 115200 baud (/temp, /rag, /clear)"]
        STR["g_streamQueue -> tokens UTF-8 ao vivo"]
    end
    subgraph CORE1["Core 1 - chatWorkerTask (TNY3-S3)"]
        RAG["tiny_rag_search -> contexto opcional"]
        BPE["tiny_bpe_encode -> histórico + pergunta"]
        ENG["tny3_step_sample (RoPE + GQA + SwiGLU + PIE)"]
        DEC["TINY_VOCAB_POOL + TinyUtf8Stream"]
    end
    WEB -->|"ChatJob via g_jobQueue"| RAG
    SER -->|"ChatJob via g_jobQueue"| RAG
    RAG --> BPE --> ENG --> DEC --> STR
```

---

## Arquivos Práticos Deste Módulo

| Arquivo na Pasta do Módulo | Tipo | Para Que Serve |
| :--- | :---: | :--- |
| [`lab01_preparar_dataset_chat.py`](./lab01_preparar_dataset_chat.py) | Python | Constrói `out/dataset_chat_train.jsonl` e `out/dataset_chat_eval.jsonl` (com `custom_qa.jsonl` + diálogos multi-turno + Micro-RAG), treina o BPE (`tiny_vocab.bin` + `TinyChatS3/tiny_vocab.h`), gera `out/rag_kb.bin` e exporta `out/tny3_chat_placeholder.bin` |
| [`lab02_treinar_tny3_chat.py`](./lab02_treinar_tny3_chat.py) | Python (PyTorch) | Treina `Tny3Transformer` com Answer-Only SFT multi-turno + QAT (`int8` ou `Q4_0`), exporta `out/tny3_chat.bin` e oferece `--chat` interativo no PC |
| [`lab03_validar_modulo7.py`](./lab03_validar_modulo7.py) | Python | Audita os arquivos C/C++/INO de `TinyChatS3/`, valida paridade BPE Python == `tiny_vocab.h` em PT-BR, testa `rag_kb.bin` e verifica integridade do binário `TNY3` |
| [`TinyChatS3/TinyChatS3.ino`](./TinyChatS3/TinyChatS3.ino) | Arduino C++ | Firmware Dual-Core com histórico multi-turno, inferência real BPE + `tny3_step_sample()`, Web Chat neon com SSE em tempo real e AP `AMEBA-S3-CHAT` |
| [`TinyChatS3/tny3_engine.h`](./TinyChatS3/tny3_engine.h) / [`.cpp`](./TinyChatS3/tny3_engine.cpp) | Motor C/C++ | Motor `TNY3` (`int8`/`Q4_0`, RoPE, GQA, SwiGLU, `PIE` SIMD) estendido com `tny3_step_sample()` (temperatura + Top-K) |
| [`TinyChatS3/tiny_tokenizer.h`](./TinyChatS3/tiny_tokenizer.h) / [`tiny_vocab.h`](./TinyChatS3/tiny_vocab.h) | BPE C | Tokenizador BPE UTF-8 sem `malloc` e tabela `PROGMEM` sincronizada com o modelo |
| [`TinyChatS3/tiny_rag.h`](./TinyChatS3/tiny_rag.h) / [`.cpp`](./TinyChatS3/tiny_rag.cpp) | Micro-RAG C | Busca lexical na partição `rag_kb` (4 MB) |
| [`TinyChatS3/partitions.csv`](./TinyChatS3/partitions.csv) | Partições | Layout 16 MB (`app0` 2,5 MB, `model_bin` 8 MB em `0x290000`, `rag_kb` 4 MB em `0xA90000`) |

---

## Laboratório Prático — Passo a Passo

### Passo 1: Preparar dataset, vocabulário BPE e partição Micro-RAG (sem PyTorch)
```bash
python curso/modulo-07-assistente-conversacional-tny3/lab01_preparar_dataset_chat.py
python curso/modulo-07-assistente-conversacional-tny3/lab03_validar_modulo7.py
```

### Passo 2: Treinar o modelo conversacional `TNY3-S3` (PC com PyTorch ou Google Colab GPU)
```bash
# Preset compacto (rápido em CPU/GPU):
python curso/modulo-07-assistente-conversacional-tny3/lab02_treinar_tny3_chat.py --preset chat_micro --epochs 40

# Preset completo de 16 MB (recomendado em GPU NVIDIA / Colab):
python curso/modulo-07-assistente-conversacional-tny3/lab02_treinar_tny3_chat.py --preset chat_full_s3 --epochs 50

# Testar conversa multi-turno no PC com o modelo quantizado real:
python curso/modulo-07-assistente-conversacional-tny3/lab02_treinar_tny3_chat.py --chat
```
*(Se alterar o `--preset` para `chat_full_s3`, o `lab02` atualiza automaticamente `TinyChatS3/tiny_vocab.h` com `VOCAB=4096`; basta recompilar o sketch uma vez para sincronizar o vocabulário.)*

### Passo 3: Gravar no `ESP32-S3-WROOM-1 (16MB)`
1. **Firmware completo (via `esptool.exe`):**
   ```powershell
   esptool.exe --chip esp32s3 --port COMx --baud 921600 write-flash 0x0 curso/modulo-07-assistente-conversacional-tny3/TinyChatS3/build/TinyChatS3_FULL_16MB.merged.bin
   ```
2. **Atualizar apenas o modelo treinado na partição `model_bin` (sem recompilar):**
   ```powershell
   esptool.exe --chip esp32s3 --port COMx --baud 921600 write-flash 0x290000 curso/modulo-07-assistente-conversacional-tny3/out/tny3_chat.bin
   ```
3. Conecte no Wi-Fi **`AMEBA-S3-CHAT`** (`http://192.168.4.1`) ou abra o Serial Monitor em `115200 baud` (`/help`, `/status`, `/bench`, `/temp 0.4`, `/rag on`, `/clear`).

---

| Anterior | Índice | Próximo |
| :--- | :---: | :--- |
| [← Módulo 6: Projeto Final — SIMD, Dual-Core e Agente Físico](../modulo-06-agente-embarcado-simd/README.md) | [Guia do Curso](../README.md) | [Módulo 8 (Final): Copiloto MapBiomas (CSV → RAG/Pesos) →](../modulo-08-mapbiomas-rag-e-pesos-s3/README.md) |
