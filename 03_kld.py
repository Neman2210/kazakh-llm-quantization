"""Шаг 3: качество. KL-дивергенция и перплексия каждой квантизации относительно F16, по языкам."""
from common import (CFG, DATA, OUT, append_row, exe, f16_path, model_dir, parse_final_ppl,
                    parse_kld, read_rows, run, variants, ngl_for)

CSV = OUT / "kld.csv"
done = {(r["model"], r["quant"], r["calib"], r["lang"]) for r in read_rows(CSV)}

for m in CFG["models"]:
    if not f16_path(m).exists():
        continue
    for lang in CFG["langs"]:
        todo = [(q, c, fn) for q, c, fn in variants()
                if q != "F16" and (m["name"], q, c, lang) not in done
                and (model_dir(m) / fn).exists()]
        if not todo:
            continue
        evalf = DATA / f"eval_{lang}.txt"
        base = model_dir(m) / f"base_{lang}.kld"
        txt = run([exe("llama-perplexity"), "-m", f16_path(m), "-f", evalf,
                   "--kl-divergence-base", base, "-ngl", ngl_for(m, "F16"), "-c", 512],
                  log=f"kldbase_{m['name']}_{lang}")
        if (m["name"], "F16", "none", lang) not in done:
            append_row(CSV, {"model": m["name"], "quant": "F16", "calib": "none", "lang": lang,
                             "ppl_q": parse_final_ppl(txt), "ppl_base": parse_final_ppl(txt),
                             "kld": 0.0, "same_top": 100.0})
        for q, c, fn in todo:
            txt = run([exe("llama-perplexity"), "-m", model_dir(m) / fn, "-f", evalf,
                       "--kl-divergence-base", base, "--kl-divergence",
                       "-ngl", m["ngl"], "-c", 512], log=f"kld_{m['name']}_{q}_{c}_{lang}")
            r = parse_kld(txt)
            if r["kld"] is None:
                print("!! не смог разобрать вывод, смотри лог kld_", m["name"], q, c, lang)
            append_row(CSV, {"model": m["name"], "quant": q, "calib": c, "lang": lang, **r})
        base.unlink(missing_ok=True)  # файл с логитами очень большой, удаляем
print("Готово ->", CSV)
