#!/bin/sh
# Локализация аномалии Qwen Q3_K_M: заменяем группы тензоров, KLD на чистом CPU, en.
B=/c/kk-quant/llama.cpp
M=/c/kk-quant/kk-quant/models/qwen25-3b
D=/c/kk-quant/kk-quant/diag
q() { name=$1; shift
  "$B/llama-quantize.exe" --imatrix $M/imatrix_en.dat "$@" $M/f16.gguf $D/$name.gguf Q3_K_M > $D/quant_$name.log 2>&1
  "$B/llama-perplexity.exe" -m $D/$name.gguf -f data/eval_en.txt --kl-divergence-base $D/base_en_pure.kld --kl-divergence --device none -c 512 > $D/kld_pure_$name.log 2>&1
  echo "$name: $(grep -E 'Mean    KLD' $D/kld_pure_$name.log)"; rm -f $D/$name.gguf; }
q attnqk_q4K  --tensor-type attn_q=q4_K --tensor-type attn_k=q4_K
q attnqk_q2K  --tensor-type attn_q=q2_K --tensor-type attn_k=q2_K
q ffnupgate_q4K --tensor-type ffn_up=q4_K --tensor-type ffn_gate=q4_K
q ffnupgate_q2K --tensor-type ffn_up=q2_K --tensor-type ffn_gate=q2_K
