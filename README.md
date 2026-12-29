# dpp-gpt Benchmarks (`bench_suite` & `bench_math`)

*(🇺🇸 English / 🇷🇺 Русский ниже)*

Open evaluation suite used to benchmark the **dpp-gpt** multilingual LLM family (RU / EN / FR) and compare it against small open-weight models (`Gemma 3 270M`, `Qwen2.5 0.5B`, `Qwen3 0.6B`, `SmolLM2`, `Falcon-H1-Tiny`, `PRoX-AI`, etc.).

## Contents
* `bench_suite.py` + `bench_suite/bank_*.json` — 12 domains, **2,450 questions** in Russian, English, and French (each asked twice: `[THINK]` and `[NOTHINK]`, **4,900 answers total**):
  * Code-verified: `instr`, `reading`, `wordmath`, `json`, `tools`, `mcq`, `pysmall` (real Python unit-test execution)
  * LLM-judged (`Gemma 4 26B`): `knowledge`, `pyopen`, `poem`, `essay`, `chat`
* `bench_math.py` + `bench_math_tasks.json` — **2,200 arithmetic & equation tasks** across 25 categories (numbers up to 10^40, fractions, decimals, brackets, logic, equations)

## Usage
```bash
# 1. Run arithmetic benchmark against any OpenAI-compatible server (LM Studio / llama-server)
python bench_math.py --lmstudio --plain --out bench_math_mymodel.json

# 2. Generate answers for the 12-domain suite
python bench_suite.py gen --lmstudio --tag mymodel

# 3. Score answers (deterministic code checks + OpenRouter LLM judge)
# Put your OpenRouter API key in openrouter_key.txt (ignored by git)
python bench_suite.py score --tag mymodel --openrouter
python bench_suite.py report --tag mymodel
```

---

# 🇷🇺 Описание на русском

Открытый набор бенчмарков семейства **dpp-gpt** (RU / EN / FR), на котором сравниваются все версии `dpp-gpt` и открытые малые модели (`Gemma 3 270M`, `Qwen2.5 0.5B`, `Qwen3 0.6B`, `SmolLM2`, `Falcon-H1-Tiny`, `PRoX-AI` и др.).

## Состав
* **`bench_suite.py` + `bench_suite/bank_*.json`** — 12 категорий, **2 450 вопросов** на русском, английском и французском (по 2 прогона: с `[THINK]` и `[NOTHINK]`, итого **4 900 ответов**): 7 категорий проверяются кодом (включая реальный запуск юнит-тестов в `pysmall`), 5 — моделью-судьёй (`Gemma 4 26B`).
* **`bench_math.py` + `bench_math_tasks.json`** — **2 200 задач** по математике и уравнениям в 25 категориях (числа до 10^40, дроби, десятичные, скобки, логика).

## License / Лицензия
Apache 2.0
