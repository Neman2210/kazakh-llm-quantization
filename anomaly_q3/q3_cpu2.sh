#!/bin/sh
# Чистый CPU: --device none (без op-offload на GPU).
B=/c/kk-quant/llama.cpp
M=/c/kk-quant/kk-quant/models/qwen25-3b
D=/c/kk-quant/kk-quant/diag
"$B/llama-perplexity.exe" -m $M/f16.gguf -f data/eval_en.txt --kl-divergence-base $D/base_en_pure.kld --device none -c 512 > $D/base_en_pure.log 2>&1
for v in Q3_K_M_en Q2_K_en; do
  "$B/llama-perplexity.exe" -m $M/$v.gguf -f data/eval_en.txt --kl-divergence-base $D/base_en_pure.kld --kl-divergence --device none -c 512 > $D/kld_pure_$v.log 2>&1
  echo "$v"; grep -E "Mean    KLD|Same top" $D/kld_pure_$v.log
done
