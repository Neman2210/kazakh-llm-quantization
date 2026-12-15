"""Шаг 7a: калибровочный текст из казахской Википедии (другой домен, не FLORES).
Источник: HF wikimedia/wikipedia, срез 20231101.kk, случайные статьи (seed из config)."""
import json, random, re, time, urllib.request
from common import CFG, DATA

N_ROWS = 238615
TARGET = len((DATA / "calib_kk.txt").read_text(encoding="utf-8"))  # тот же объём, что FLORES-калибровка
URL = "https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia&config=20231101.kk&split=train&offset={}&length=10"
cyr = re.compile(r"[А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]")

rnd = random.Random(CFG["seed"])
paras, total, seen, keys = [], 0, set(), set()
while total < TARGET:
    off = rnd.randrange(0, N_ROWS - 10)
    for _ in range(5):
        try:
            with urllib.request.urlopen(URL.format(off), timeout=60) as r:
                rows = json.loads(r.read().decode("utf-8"))["rows"]
            break
        except Exception:
            time.sleep(3)
    else:
        continue
    for row in rows:
        t = row["row"]
        if t["id"] in seen:
            continue
        seen.add(t["id"])
        for p in t["text"].split("\n"):
            p = p.strip()
            # только нормальные абзацы: длинные, в основном кириллица
            key = re.sub(r"\d+", "#", p)  # шаблонные абзацы ботов отличаются только числами
            if len(p) >= 120 and len(cyr.findall(p)) / len(p) > 0.6 and key not in keys:
                keys.add(key)
                paras.append(p); total += len(p) + 1
                if total >= TARGET:
                    break
        if total >= TARGET:
            break
(DATA / "calib_wiki.txt").write_text("\n".join(paras) + "\n", encoding="utf-8")
print("статей:", len(seen), "абзацев:", len(paras), "символов:", total, "цель:", TARGET)
