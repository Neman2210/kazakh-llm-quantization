"""Шаг 5: точность на KazMMLU (вопросы с выбором ответа), казахский и русский."""
import random
import re
import sys

import pandas as pd

from common import CFG, DATA, OUT, append_row, f16_path, model_dir, post_json, read_rows, server, variants, ngl_for

SUM = OUT / "kazmmlu.csv"
ITEMS = OUT / "kazmmlu_items.csv"
LETTERS = "ABCDE"


def detect(df):
    low = {c: str(c).lower().strip() for c in df.columns}
    q = next((c for c in df.columns if any(w in low[c] for w in ("question", "вопрос", "сұрақ"))), None)
    ans = next((c for c in df.columns if low[c] in ("answer", "answer key", "label", "correct", "correct_answer", "key")), None)
    opts = [c for c in df.columns if re.fullmatch(r"(option|choice|opt)?[ _\-]*[a-e1-5]", low[c])]
    return q, opts, ans


def load():
    root = DATA / "kazmmlu"
    pools = {"kk": [], "ru": []}
    for f in sorted(root.rglob("test.csv")):
        df = pd.read_csv(f)
        q, opts, ans = detect(df)
        if not q or len(opts) < 2 or not ans:
            print("Не смог определить колонки в", f)
            print(df.head(2).to_string())
            sys.exit("Проверь названия колонок и поправь detect().")
        for _, r in df.iterrows():
            lang = str(r.get("Language", f.parent.name)).lower()
            key = "kk" if ("kaz" in lang or "in kaz" in lang) else "ru" if ("rus" in lang or "in rus" in lang) else None
            if key is None:
                continue
            options = [("" if pd.isna(r[o]) else str(r[o]).strip()) for o in opts]
            while options and not options[-1]:
                options.pop()
            if len(options) < 2 or not all(options):
                continue
            a = str(r[ans]).strip().upper()
            if a not in LETTERS[:len(options)]:
                continue
            pools[key].append((str(r[q]).strip(), options, LETTERS.index(a)))
    rnd = random.Random(CFG["seed"])
    return {k: rnd.sample(v, min(len(v), CFG["kazmmlu_per_lang"])) for k, v in pools.items()}


def prompt(q, options):
    body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return ("The following is a multiple choice question. Reply with only the letter "
            f"of the correct answer.\n\n{q}\n{body}\nAnswer:")


samples = load()
print({k: len(v) for k, v in samples.items()})
done = {(r["model"], r["quant"], r["calib"], r["lang"]) for r in read_rows(SUM)}

for m in CFG["models"]:
    if not f16_path(m).exists():
        continue
    for q, c, fn in variants():
        path = model_dir(m) / fn
        todo = [l for l in samples if (m["name"], q, c, l) not in done]
        if not path.exists() or not todo:
            continue
        with server(path, ngl_for(m, q)) as base:
            for lang in todo:
                ok = 0
                for i, (question, options, idx) in enumerate(samples[lang]):
                    letters = LETTERS[:len(options)]
                    out = post_json(base + "/completion", {
                        "prompt": prompt(question, options), "n_predict": 1, "temperature": 0,
                        "grammar": f"root ::= [{letters}]", "cache_prompt": False})
                    hit = int(out["content"].strip().upper() == letters[idx])
                    ok += hit
                    append_row(ITEMS, {"model": m["name"], "quant": q, "calib": c,
                                       "lang": lang, "item": i, "correct": hit})
                append_row(SUM, {"model": m["name"], "quant": q, "calib": c, "lang": lang,
                                 "n": len(samples[lang]), "acc": ok / len(samples[lang])})
                print(m["name"], q, c, lang, ok / len(samples[lang]))
print("Готово ->", SUM)
