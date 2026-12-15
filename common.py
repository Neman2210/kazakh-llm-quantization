"""Общие функции для всех скриптов."""
import contextlib
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DATA, MODELS, OUT = ROOT / "data", ROOT / "models", ROOT / "results"
LOGS = OUT / "logs"
for _d in (DATA, MODELS, OUT, LOGS):
    _d.mkdir(parents=True, exist_ok=True)


def exe(name):
    p = Path(CFG["llama_bin_dir"]) / (name + (".exe" if os.name == "nt" else ""))
    if not p.exists():
        sys.exit(f"Не найден {p}. Проверь llama_bin_dir в config.json")
    return str(p)


def run(cmd, log=None, check=True, stdout_only=False):
    cmd = [str(c) for c in cmd]
    print(">", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    full = (r.stdout or "") + "\n" + (r.stderr or "")
    if log:
        (LOGS / f"{log}.log").write_text(full, encoding="utf-8")
    if check and r.returncode != 0:
        print(full[-2000:])
        sys.exit(f"Команда упала (код {r.returncode}). Лог: results/logs/{log}.log")
    return (r.stdout or "") if stdout_only else full


def model_dir(m):
    return MODELS / m["name"]


def ngl_for(m, quant):
    """F16-базу большой модели можно держать с частичной выгрузкой на GPU."""
    return m.get("ngl_f16", m["ngl"]) if quant == "F16" else m["ngl"]


def f16_path(m):
    return model_dir(m) / "f16.gguf"


def variants():
    """(quant, calib, filename). Первым идёт базовый F16."""
    v = [("F16", "none", "f16.gguf")]
    for q in CFG["quants_plain"]:
        v.append((q, "none", f"{q}_none.gguf"))
    for q in CFG["quants_calib"]:
        for c in CFG["calibs"]:
            v.append((q, c, f"{q}_{c}.gguf"))
    return v


def read_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_row(path, row):
    p = Path(path)
    new = not p.exists()
    with p.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def parse_kld(text):
    def g(pat):
        m = re.search(pat, text)
        return float(m.group(1)) if m else None
    return {
        "ppl_q": g(r"Mean\s+PPL\(Q\)\s*:\s*([0-9.]+)"),
        "ppl_base": g(r"Mean\s+PPL\(base\)\s*:\s*([0-9.]+)"),
        "kld": g(r"Mean\s+KLD:\s*([0-9.]+)"),
        "same_top": g(r"Same top p:\s*([0-9.]+)"),
    }


def parse_final_ppl(text):
    m = re.search(r"Final estimate: PPL\s*=\s*([0-9.]+)", text)
    return float(m.group(1)) if m else None


class PowerSampler:
    """Читает nvidia-smi каждые interval мс. Энергия считается только по видеокарте."""

    def __init__(self, interval_ms=200):
        self.interval = interval_ms
        self.samples = []  # (t, power_w|None, temp, sm_clock, mem_mb)
        self.proc = None
        self.thread = None

    @staticmethod
    def _f(x):
        try:
            return float(x)
        except ValueError:
            return None

    def _read(self):
        for line in self.proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4:
                self.samples.append((time.time(), *[self._f(p) for p in parts]))

    def start(self):
        self.samples = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,clocks.sm,memory.used",
             "--format=csv,noheader,nounits", "-lms", str(self.interval)],
            stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def stop(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except Exception:
                self.proc.kill()
        if self.thread:
            self.thread.join(2)

    def window(self, t0, t1):
        return [s for s in self.samples if t0 <= s[0] <= t1]


def summarize_power(samples):
    pw = [s[1] for s in samples if s[1] is not None]
    if not pw:
        return {"p_avg_w": None, "temp_max": None, "sm_clock_mean": None, "mem_mb": None}
    tmp = [s[2] for s in samples if s[2] is not None]
    clk = [s[3] for s in samples if s[3] is not None]
    mem = [s[4] for s in samples if s[4] is not None]
    return {
        "p_avg_w": sum(pw) / len(pw),
        "temp_max": max(tmp) if tmp else None,
        "sm_clock_mean": sum(clk) / len(clk) if clk else None,
        "mem_mb": max(mem) if mem else None,
    }


def post_json(url, payload, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


@contextlib.contextmanager
def server(model_path, ngl, port=8089, ctx=2048):
    model_path = Path(model_path)
    log = open(LOGS / f"server_{model_path.parent.name}_{model_path.stem}.log", "w")
    cmd = [exe("llama-server"), "-m", str(model_path), "-ngl", str(ngl), "-c", str(ctx),
           "--host", "127.0.0.1", "--port", str(port)]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            if p.poll() is not None:
                sys.exit("llama-server завершился при старте, смотри results/logs/server_*.log")
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(1)
        else:
            sys.exit("llama-server не поднялся за 4 минуты")
        yield base
    finally:
        p.terminate()
        try:
            p.wait(15)
        except Exception:
            p.kill()
        log.close()
