"""Шаг 7: проверка утечки домена. imatrix на казахской Википедии (calib_wiki.txt, шаг 7a)
вместо FLORES dev; оценка как в шаге 3 (FLORES devtest), языки kk и en."""
from common import (CFG, DATA, OUT, append_row, exe, f16_path, model_dir, parse_kld,
                    read_rows, run, ngl_for)

CSV = OUT / "kld_wiki.csv"
QUANTS = CFG["quants_calib"]
LANGS = ["kk", "en"]
done = {(r["model"], r["quant"], r["calib"], r["lang"]) for r in read_rows(CSV)}

for m in CFG["models"]:
    base, d = f16_path(m), model_dir(m)
    im = d / "imatrix_wiki.dat"
    if not im.exists():
        run([exe("llama-imatrix"), "-m", base, "-f", DATA / "calib_wiki.txt", "-o", im,
             "-ngl", ngl_for(m, "F16")], log=f"imatrix_{m['name']}_wiki")
    for q in QUANTS:
        out = d / f"{q}_wiki.gguf"
        if not out.exists():
            run([exe("llama-quantize"), "--imatrix", im, base, out, q], log=f"quant_{m['name']}_{q}_wiki")
    for lang in LANGS:
        todo = [q for q in QUANTS if (m["name"], q, "wiki", lang) not in done]
        if not todo:
            continue
        evalf, kb = DATA / f"eval_{lang}.txt", d / f"base_{lang}.kld"
        run([exe("llama-perplexity"), "-m", base, "-f", evalf, "--kl-divergence-base", kb,
             "-ngl", ngl_for(m, "F16"), "-c", 512], log=f"kldbase_{m['name']}_{lang}_wiki")
        for q in todo:
            txt = run([exe("llama-perplexity"), "-m", d / f"{q}_wiki.gguf", "-f", evalf,
                       "--kl-divergence-base", kb, "--kl-divergence", "-ngl", m["ngl"], "-c", 512],
                      log=f"kld_{m['name']}_{q}_wiki_{lang}")
            append_row(CSV, {"model": m["name"], "quant": q, "calib": "wiki", "lang": lang, **parse_kld(txt)})
            print(m["name"], q, lang, parse_kld(txt))
        kb.unlink(missing_ok=True)
print("Готово ->", CSV)
