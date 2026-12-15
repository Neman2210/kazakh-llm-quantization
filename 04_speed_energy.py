"""Шаг 4: скорость и энергия видеокарты. Запускай при подключённом питании, режим
"максимальная производительность", закрой всё лишнее, ноутбук не трогай."""
import json
import time

from common import (CFG, OUT, PowerSampler, append_row, exe, f16_path, model_dir, read_rows, run,
                    summarize_power, variants, ngl_for)

CSV = OUT / "speed_energy.csv"
done = {(r["model"], r["quant"], r["phase"]) for r in read_rows(CSV)}
# калибровка скорость не меняет, берём только варианты с calib == none
VARS = [(q, fn) for q, c, fn in variants() if c == "none"]


def bench(path, ngl, pp, tg, tag):
    out = run([exe("llama-bench"), "-m", path, "-p", pp, "-n", tg, "-r", CFG["bench_reps"],
               "-ngl", ngl, "-o", "json"], log=f"bench_{tag}", stdout_only=True)
    data = json.loads(out[out.index("["): out.rindex("]") + 1])
    return data[0]["avg_ts"]


for m in CFG["models"]:
    if not f16_path(m).exists():
        continue
    s = PowerSampler()
    s.start(); time.sleep(10); s.stop()
    idle = summarize_power(s.samples)["p_avg_w"]
    print(m["name"], "простой, Вт:", idle)
    for q, fn in VARS:
        path = model_dir(m) / fn
        if not path.exists():
            continue
        for phase, (pp, tg) in {"pp512": (512, 0), "tg256": (0, 256)}.items():
            if (m["name"], q, phase) in done:
                continue
            time.sleep(CFG["cooldown_s"])
            s = PowerSampler(); s.start(); time.sleep(0.5)
            t0 = time.time()
            ts = bench(path, ngl_for(m, q), pp, tg, f"{m['name']}_{q}_{phase}")
            t1 = time.time(); s.stop()
            p = summarize_power(s.window(t0, t1))
            gross = p["p_avg_w"] / ts if p["p_avg_w"] is not None else None
            net = (p["p_avg_w"] - idle) / ts if p["p_avg_w"] is not None and idle is not None else None
            append_row(CSV, {"model": m["name"], "quant": q, "phase": phase, "tok_per_s": ts,
                             "p_avg_w": p["p_avg_w"], "p_idle_w": idle,
                             "j_per_tok_gross": gross, "j_per_tok_net": net,
                             "temp_max": p["temp_max"], "sm_clock_mean": p["sm_clock_mean"],
                             "mem_mb": p["mem_mb"], "ngl": ngl_for(m, q)})
print("Готово ->", CSV)
