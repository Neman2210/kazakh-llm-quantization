"""Шаг 6: сколько токенов уходит на один и тот же (параллельный) текст в разных языках."""
from common import CFG, DATA, OUT, append_row, f16_path, post_json, read_rows, server

CSV = OUT / "tokens.csv"
done = {(r["model"], r["lang"]) for r in read_rows(CSV)}

for m in CFG["models"]:
    if not f16_path(m).exists():
        continue
    todo = [l for l in CFG["langs"] if (m["name"], l) not in done]
    if not todo:
        continue
    with server(f16_path(m), 0) as base:  # токенизатору GPU не нужен
        for lang in todo:
            lines = [x for x in (DATA / f"eval_full_{lang}.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
            toks = words = chars = 0
            for line in lines:
                r = post_json(base + "/tokenize", {"content": line, "add_special": False})
                toks += len(r["tokens"]); words += len(line.split()); chars += len(line)
            append_row(CSV, {"model": m["name"], "lang": lang, "sentences": len(lines),
                             "words": words, "chars": chars, "tokens": toks,
                             "tokens_per_word": toks / words, "tokens_per_char": toks / chars})
            print(m["name"], lang, round(toks / words, 2), "токенов на слово")
print("Готово ->", CSV)
