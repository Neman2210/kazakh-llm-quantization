#!/bin/sh
# Диагностика аномалии Qwen Q3_K_M: тот же KLD, но на CPU (-ngl 0), язык en.
B=/c/kk-quant/llama.cpp
M=/c/kk-quant/kk-quant/models/qwen25-3b
D=/c/kk-quant/kk-quant/diag
"$B/llama-perplexity.exe" -m $M/f16.gguf -f data/eval_en.txt --kl-divergence-base $D/base_en_cpu.kld -ngl 0 -c 512 > $D/base_en_cpu.log 2>&1
for v in Q3_K_M_en Q2_K_en Q4_K_M_en; do
  "$B/llama-perplexity.exe" -m $M/$v.gguf -f data/eval_en.txt --kl-divergence-base $D/base_en_cpu.kld --kl-divergence -ngl 0 -c 512 > $D/kld_cpu_$v.log 2>&1
  echo "$v done"; grep -E "^Mean +KLD|Mean    KLD|Same top" $D/kld_cpu_$v.log
done
