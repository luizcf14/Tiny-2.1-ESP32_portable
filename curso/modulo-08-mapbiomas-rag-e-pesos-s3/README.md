# Módulo 8 (Projeto Final) — Copiloto MapBiomas Col. 11 `TNY3-S3` (CSV/XLSX → Micro-RAG & Pesos)

> **Carga horária sugerida:** 6 horas  
> **Hardware padrão:** `ESP32-S3-WROOM-1 (16MB)` (`N16R2` / `N16R8`)  
> **Fonte tabular na raiz:** [`MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.xlsx`](../../MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.xlsx) *(ou qualquer CSV exportado do MapBiomas na raiz do repositório)*

---

## O Que Muda Neste Módulo Final

O **Módulo 8 (`TinyMapBiomasS3`)** herda **100% dos recursos do Módulo 7** (tokenizador BPE UTF-8 PT-BR, motor `TNY3-S3` com RoPE + GQA + SwiGLU + `mmap` + `PIE` SIMD, histórico multi-turno Dual-Core, Wi-Fi AP, Captive Portal, Dual-Serial e streaming SSE) e acrescenta um **pipeline direto de dados tabulares do MapBiomas**:

1. **Script estrela [`mapbiomas_para_rag_ou_pesos.py`](./mapbiomas_para_rag_ou_pesos.py):** lê diretamente o CSV ou XLSX do MapBiomas na raiz, agrega séries 1985–2025 por **Brasil, 6 Biomas, 5 Regiões, 27 Estados (+ Estado×Classe), 34 Classes da Legenda, Rankings Top-10 e todos os 5.572 Municípios** e transforma em:
   - **`--modo rag`** → compila [`out/rag_kb.bin`](./out/rag_kb.bin) (~6.600+ fichas, `< 2,5 MB` na partição `rag_kb` de 4 MB), sem perder as 811 fichas base de emergências e `custom_qa`.
   - **`--modo pesos`** → gera pares SFT (`<|ctx|>[RAG]` + perguntas diretas) e treina/faz fine-tuning (`--treinar`, `--resume-from`) gerando pesos `TNY3` (`out/tny3_chat.bin`).
   - **`--modo ambos`** *(padrão)* → produz os dois juntos!
2. **`tiny_rag.cpp` escalado para >6.000 fichas:** adiciona pontuação por precisão no título (`flags=2` para macro Brasil/Bioma/Estado/Classe/Ranking vs `flags=1` para municípios) para nunca confundir um estado (ex.: *Pará*) com municípios desse estado.
3. **Mapeamento MMU exato de `rag_kb`:** [`TinyMapBiomasS3.ino`](./TinyMapBiomasS3/TinyMapBiomasS3.ino) lê o último `Rag1Entry` antes de chamar `esp_partition_mmap()`, mapeando exatamente o tamanho do binário em vez dos 4 MB inteiros.
4. **Seletor de modo direto na Web UI:** `<select id='ragmode'>` (`Híbrido (RAG+Neural)` / `Neural + RAG` / `Só Pesos (Sem RAG)`), além dos comandos Seriais `/rag on`, `/rag neural` e `/rag off`.

---

## Arquivos do Módulo 8

| Arquivo | Função |
| :--- | :--- |
| [`mapbiomas_para_rag_ou_pesos.py`](./mapbiomas_para_rag_ou_pesos.py) | Lê CSV/XLSX do MapBiomas na raiz e converte em `rag_kb.bin` e/ou dataset/pesos `TNY3` (também exporta CSV limpo com `--export-csv`) |
| [`lab01_preparar_dataset_chat.py`](./lab01_preparar_dataset_chat.py) | Compilador BPE + `RAG1` (com `flags`) e preparação de dataset SFT (compatível com os artefatos gerados pelo conversor) |
| [`lab02_treinar_tny3_chat.py`](./lab02_treinar_tny3_chat.py) | Treino Answer-Only SFT + QAT (`int8`/`Q4_0`), suporte a `--resume-from <tny3.bin>` e modo `--chat` interativo |
| [`lab03_validar_modulo8.py`](./lab03_validar_modulo8.py) | Auditoria C/C++/INO, paridade BPE Python == C e teste dos 6 casos base + 8 consultas reais do MapBiomas Col. 11 |
| [`TinyMapBiomasS3/TinyMapBiomasS3.ino`](./TinyMapBiomasS3/TinyMapBiomasS3.ino) | Firmware Dual-Core completo com Web UI `AMEBA-S3-MAPBIOMAS`, seletor `ragmode` e mmap exato de `rag_kb` |
| [`TinyMapBiomasS3/tiny_rag.h`](./TinyMapBiomasS3/tiny_rag.h) / [`.cpp`](./TinyMapBiomasS3/tiny_rag.cpp) | Motor léxico `RAG1` com bônus de título e prioridade para entidades macro (`flags=2`) |
| [`TinyMapBiomasS3/tny3_engine.h`](./TinyMapBiomasS3/tny3_engine.h) / [`.cpp`](./TinyMapBiomasS3/tny3_engine.cpp) | Motor `TNY3-S3` (`float32` estrito, RoPE on-the-fly, GQA, SwiGLU, PSRAM-first KV Cache, `PIE` SIMD) |

---

## Fluxo Prático — Como Usar

### 1) Converter a planilha/CSV do MapBiomas em Micro-RAG + Dataset SFT (reutilizando vocabulário `VOCAB=4096`)
```powershell
python curso/modulo-08-mapbiomas-rag-e-pesos-s3/mapbiomas_para_rag_ou_pesos.py `
  --modo ambos `
  --escopo completo `
  --keep-vocab curso/modulo-07-assistente-conversacional-tny3/out/tiny_vocab.bin
```
*(Dica: adicione `--export-csv data/mapbiomas_col11.csv` na primeira execução para gerar um CSV reutilizável que lê em menos de 2 segundos nas próximas rodadas!)*

### 2) Validar firmware, BPE e precisão do Micro-RAG nos 14 casos de teste
```powershell
python curso/modulo-08-mapbiomas-rag-e-pesos-s3/lab03_validar_modulo8.py
```

### 3) (Opcional) Incorporar o MapBiomas nos pesos neurais (`fine-tuning` rápido sobre o modelo do Módulo 7)
```powershell
python curso/modulo-08-mapbiomas-rag-e-pesos-s3/mapbiomas_para_rag_ou_pesos.py `
  --modo pesos `
  --escopo estados `
  --treinar `
  --resume-from curso/modulo-07-assistente-conversacional-tny3/out/tny3_chat.bin `
  --epochs 8 `
  --lr 5e-4
```

### 4) Gravar no ESP32-S3 (`COM11`)
Conecte no Wi-Fi **`AMEBA-S3-MAPBIOMAS`** (`http://192.168.4.1`) após gravar:
```powershell
$esptool = "C:\Users\luizc\AppData\Local\Arduino15\packages\esp32\tools\esptool_py\5.3.1\esptool.exe"
$b = "curso\modulo-08-mapbiomas-rag-e-pesos-s3\TinyMapBiomasS3\build"
$o = "curso\modulo-08-mapbiomas-rag-e-pesos-s3\out"

& $esptool --chip esp32s3 --port COM11 --baud 921600 write-flash --flash-mode dio --flash-freq 80m --flash-size 16MB `
  0x0      "$b\TinyMapBiomasS3.ino.bootloader.bin" `
  0x8000   "$b\TinyMapBiomasS3.ino.partitions.bin" `
  0xe000   "$b\boot_app0.bin" `
  0x10000  "$b\TinyMapBiomasS3.ino.bin" `
  0x290000 "curso\modulo-07-assistente-conversacional-tny3\out\tny3_chat.bin" `
  0xA90000 "$o\rag_kb.bin"
```
*(Se você também treinou `out/tny3_chat.bin` no Módulo 8, basta apontar `0x290000` para `"$o\tny3_chat.bin"`.)*

---

| Anterior | Índice | Fim |
| :--- | :---: | :--- |
| [← Módulo 7: Assistente Conversacional `TNY3-S3`](../modulo-07-assistente-conversacional-tny3/README.md) | [Guia do Curso](../README.md) | [README Principal do Repo](../../README.md) |
