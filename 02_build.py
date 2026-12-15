"""Шаг 2: для каждой модели посчитать imatrix (en/kk/mix) и сделать все квантизации."""
from common import CFG, DATA, exe, f16_path, model_dir, ngl_for, run

for m in CFG["models"]:
    base = f16_path(m)
    if not base.exists():
        print("нет", base, "- пропускаю")
        continue
    d = model_dir(m)
    need = [c for c in CFG["calibs"] if c != "none"]
    for c in need:
        im = d / f"imatrix_{c}.dat"
        if not im.exists():
            run([exe("llama-imatrix"), "-m", base, "-f", DATA / f"calib_{c}.txt",
                 "-o", im, "-ngl", ngl_for(m, "F16")], log=f"imatrix_{m['name']}_{c}")
    for q in CFG["quants_plain"]:
        out = d / f"{q}_none.gguf"
        if not out.exists():
            run([exe("llama-quantize"), base, out, q], log=f"quant_{m['name']}_{q}_none")
    for q in CFG["quants_calib"]:
        for c in CFG["calibs"]:
            out = d / f"{q}_{c}.gguf"
            if out.exists():
                continue
            cmd = [exe("llama-quantize")]
            if c != "none":
                cmd += ["--imatrix", d / f"imatrix_{c}.dat"]
            cmd += [base, out, q]
            run(cmd, log=f"quant_{m['name']}_{q}_{c}")
print("Готово")
