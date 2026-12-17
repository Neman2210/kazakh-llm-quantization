# Quantization Hits Kazakh Harder

Code and results for the paper *"Quantization Hits Kazakh Harder: Lessons for Running Small LLMs in Low-Resource Languages on a Consumer GPU"* (submitted to IEEE DG 2027).

Authors: Aleksandr Ermishkin and Dilnura Ali (academic supervisor), Qazaq AI Research University, Astana, Kazakhstan.

## What is measured

Three small instruction-tuned models (Qwen2.5-3B, Llama-3.2-3B, Gemma-3-4B) are quantized with llama.cpp (build b13132) to Q8_0, Q4_K_M, Q3_K_M, and Q2_K. Each k-quant is built without an importance matrix and with importance matrices computed on English, Kazakh, mixed (kk+ru+en), and Kazakh Wikipedia text.

- **Quality:** mean KL divergence from the F16 model on the first 250 parallel sentences of FLORES-200 devtest in Kazakh, Russian, Turkish, and English.
- **Accuracy:** 300 Kazakh and 300 Russian KazMMLU questions (seed 0), exact McNemar test against F16.
- **Tokenization:** tokens per word and per character.
- **Speed and energy:** llama-bench token generation (256 tokens) with GPU power sampled by nvidia-smi every 200 ms on an RTX 5060 Laptop GPU (8 GB).

## Main results

| | Kazakh / English KLD ratio at Q4_K_M |
|---|---|
| per token | 3.1 to 3.6 |
| per character | 6.0 to 10.2 |

- Russian (same script, high-resource) stays at 1.3 to 1.7 times English per token.
- Kazakh calibration lowers Kazakh KLD to 0.92 of the English-calibrated value on average (9 of 9 model and format combinations); Kazakh Wikipedia calibration gives 0.91, so the gain is not a domain effect.
- Q4_K_M generates 2.2 to 2.4 times faster than F16; Q3_K_M is slower, less energy-efficient, and less accurate than Q4_K_M.

Full tables: `results/tables/`. Paper: `paper/paper.pdf`.

## Repository layout

| Path | Content |
|---|---|
| `00_check_env.py` … `07_wiki_calib.py` | experiment steps (see below) |
| `common.py`, `config.json` | shared helpers and settings |
| `analyze.py` | builds `results/tables/*.csv` and `results/figures/*.png` |
| `results/` | raw CSV results and all llama.cpp logs |
| `anomaly_q3/` | CPU re-runs and tensor ablations for the Qwen2.5-3B Q3_K_M anomaly (Section IV-E) |
| `paper/` | paper PDF and figures |

## Reproducing

Requirements: Windows or Linux, an NVIDIA GPU with 8 GB, Python 3.10+, `pip install huggingface_hub pandas matplotlib scipy`, and a llama.cpp release build with CUDA. Set `llama_bin_dir` in `config.json`.

```
python 00_check_env.py      # environment check
python 01_download.py       # FLORES-200, KazMMLU, F16 GGUF models
python 02_build.py          # importance matrices and quantized models
python 03_kld.py            # KL divergence and perplexity
python 05_kazmmlu.py        # KazMMLU accuracy
python 06_tokens.py         # tokenization (full devtest)
python 06b_tokens_eval.py   # tokens per character on the 250 evaluation sentences
python 07a_wiki_text.py     # Kazakh Wikipedia calibration text
python 07_wiki_calib.py     # Wikipedia-calibrated quantizations
python 04_speed_energy.py   # speed and energy (run last, on AC power, machine idle)
python analyze.py           # tables and figures
```

Each step skips results that already exist, so it can be interrupted and restarted. Datasets and models are downloaded by the scripts and are not included here; KazMMLU is distributed under CC BY-NC 4.0.

## Notes

- Energy is measured for the GPU board only, with the Windows Balanced power plan; values are meant for relative comparison.
- Code comments and console messages are partly in Russian.
