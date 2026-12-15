"""Шаг 6b: токены на символ ровно на тех 250 предложениях, на которых считался KLD (eval_*.txt).
Нужно для точной нормировки KLD на символ (CPU, видеокарта не нужна)."""
import ast, subprocess
from common import CFG, DATA, OUT, append_row, exe, f16_path, read_rows

CSV = OUT / "tokens_eval250.csv"
done = {(r["model"], r["lang"]) for r in read_rows(CSV)}
for m in CFG["models"]:
    for lang in CFG["langs"]:
        if (m["name"], lang) in done:
            continue
        f = DATA / f"eval_{lang}.txt"
        txt = f.read_text(encoding="utf-8")
        out = subprocess.run([exe("llama-tokenize"), "-m", str(f16_path(m)), "-f", str(f), "--ids",
                              "--log-disable", "--device", "none"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace").stdout
        ids = ast.literal_eval(out[out.index("["): out.rindex("]") + 1])
        chars = len(txt)
        append_row(CSV, {"model": m["name"], "lang": lang, "chars": chars, "tokens": len(ids),
                         "tokens_per_char": len(ids) / chars})
        print(m["name"], lang, len(ids), chars, round(len(ids) / chars, 4))
