# LLM Fine-Tuning & Knowledge Distillation — Qwen2.5-1.5B (Arabic News NLP)

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--1.5B--Instruct-orange.svg)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Fine-Tuning](https://img.shields.io/badge/Fine--Tuning-LLaMA--Factory%20%7C%20LoRA-green.svg)](https://github.com/hiyouga/LLaMA-Factory)
[![Serving](https://img.shields.io/badge/Serving-vLLM%20Multi--LoRA-purple.svg)](https://github.com/vllm-project/vllm)

An end-to-end **Knowledge Distillation, Parameter-Efficient Fine-Tuning (LoRA), and High-Throughput Serving** pipeline that transfers structured Arabic NLP capabilities from **`gpt-4o-mini`** (teacher) into **`Qwen2.5-1.5B-Instruct`** (student).

The fine-tuned adapter performs **schema-enforced Arabic news entity extraction** and **multilingual (EN/FR) JSON translation**, eliminates non-Arabic/CJK token leakage via a custom decoding-time **`LogitsProcessor`**, and serves over **vLLM** OpenAI-compatible APIs with **~25× higher throughput** under concurrent **Locust** load testing.

---

## Architecture & Workflow

```mermaid
flowchart LR
    A["2,400 Arabic News Articles<br/>(news-sample.jsonl)"] --> B["Teacher Distillation<br/>GPT-4o-mini + Pydantic v2"]
    B --> C["SFT Dataset (2,766 samples)<br/>2,700 Train / 66 Val"]
    C --> D["LoRA Fine-Tuning<br/>Qwen2.5-1.5B + LLaMA-Factory<br/>(rank=64, bf16, W&B)"]
    D --> E["Custom LogitsProcessor<br/>CJK Token Masking (-inf)"]
    D --> F["vLLM Multi-LoRA Server<br/>OpenAI-Compatible API"]
    F --> G["Locust Load Testing<br/>20 Users / 60s (~631 tok/s)"]
```

---

## Key Highlights

- **Teacher-Student Knowledge Distillation:** Used `gpt-4o-mini` with strict **Pydantic v2** JSON schemas (`NewsDetails`, `Entity`, `TranslatedStory`) to generate **2,766** structured SFT training/validation records across two tasks:
  1. **Arabic Structured Entity & Metadata Extraction** — title, keywords, 1–5 summary bullets, 9 news categories, and typed entities across 13 entity classes.
  2. **Multilingual JSON Translation** — Arabic-to-English and Arabic-to-French structured JSON translation.
- **Parameter-Efficient LoRA Fine-Tuning:** Trained `Qwen/Qwen2.5-1.5B-Instruct` via **LLaMA-Factory** (`lora_rank: 64`, `lora_target: all`, `bf16`, cosine LR schedule, 3 epochs) — updating only **4.57% of parameters (~73.9M / 1.62B)** with live **Weights & Biases (W&B)** tracking.
- **Custom `LogitsProcessor` (Zero CJK Leakage):** `Qwen2.5` can occasionally emit Chinese (CJK) tokens during Arabic generation. Implemented `ArabicSafeGenerator`, caching a GPU boolean mask across CJK Unicode blocks (`U+4E00–U+9FFF`, `U+3400–U+4DBF`, `U+F900–U+FAFF`) and setting their logits to `-inf` at decoding time.
- **Multi-LoRA Production Serving (vLLM):** Deployed the base model once with `--enable-lora` so multiple task-specific LoRA adapters can share a single GPU instance via OpenAI-compatible endpoints (`/v1/completions`), cutting inference cost while scaling concurrency.
- **Concurrent Load Benchmarking (Locust):** Stress-tested the live vLLM endpoint under **20 concurrent simulated users for 60 seconds** using realistic Arabic prompts generated with `Faker("ar")`.

---

## Inference Benchmark (Google Colab T4 GPU)

| Serving Stack | Workload | Total Tokens Measured | Elapsed Time | Throughput | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Hugging Face `transformers`** (Sequential) | 30 Arabic prompts | 9,821 total tokens | 387.8 s | **~25.3 tok/s** | 1.0× |
| **vLLM (`--enable-lora`) + Locust** (20 Users) | 60s concurrent load | 37,840 output tokens | 60.0 s | **~630.7 output tok/s** | **~25×** |

---

## Repository Structure

```text
.
├── qwen25_arabic_news_finetuning.ipynb  # Complete end-to-end Colab notebook (12 stages)
├── configs/
│   └── news_finetune.yaml               # LLaMA-Factory LoRA training configuration
├── locustfile.py                        # Concurrent Locust load test for vLLM endpoint
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Run the End-to-End Pipeline (Google Colab T4 / A100)
1. Open [`qwen25_arabic_news_finetuning.ipynb`](./qwen25_arabic_news_finetuning.ipynb) in Google Colab with a GPU runtime.
2. Add your secrets in **Colab Secrets** (never hardcode keys):
   - `OPENAI_API_KEY` — for teacher distillation (`gpt-4o-mini`)
   - `HF_TOKEN` — for downloading/pushing Hugging Face models
   - `wandb` — for Weights & Biases experiment tracking
3. Place your raw Arabic news JSONL file at `/drive/MyDrive/llm-finetuning-qwen2.5/datasets/news-sample.jsonl` (or update `DATA_DIR` in Section 2).
4. Execute Sections 1–12 sequentially.

### 2. Train via LLaMA-Factory CLI
```bash
llamafactory-cli train configs/news_finetune.yaml
```

### 3. Serve with vLLM (Multi-LoRA Enabled)
```bash
vllm serve "Qwen/Qwen2.5-1.5B-Instruct" \
  --dtype=half \
  --gpu-memory-utilization 0.8 \
  --max-lora-rank 64 \
  --enable-lora \
  --lora-modules news-lora=/path/to/lora-adapter
```

### 4. Benchmark Throughput with Locust
```bash
locust --headless -f locustfile.py \
  --host=http://localhost:8000 \
  -u 20 -r 1 -t "60s" \
  --html=locust_results.html
```

---

## Tech Stack

- **Models & Fine-Tuning:** `Qwen2.5-1.5B-Instruct`, `GPT-4o-mini`, `LLaMA-Factory`, `LoRA / PEFT`, `Transformers`, `PyTorch`
- **Structured Outputs & Data:** `Pydantic v2`, `json-repair`, `Datasets`, `Faker`
- **Serving, Tracking & Load Testing:** `vLLM` (Multi-LoRA), `Locust`, `Weights & Biases (W&B)`, `Hugging Face Hub`

---

## Author

**Ziad Adel Khalifa** — AI Engineer (Generative AI & Multi-Agent Systems)  
- GitHub: [github.com/ZiadAdelKhalifa](https://github.com/ZiadAdelKhalifa)  
- LinkedIn: [linkedin.com/in/ziad-adel-khalifa-3a6063231](https://www.linkedin.com/in/ziad-adel-khalifa-3a6063231)
