"""Шаг 0: проверка окружения. Запусти первым и проверь вывод."""
import shutil
import subprocess
import sys

from common import CFG, ROOT, exe, run

print("Python:", sys.version.split()[0])

for name in ["llama-quantize", "llama-imatrix", "llama-perplexity", "llama-bench", "llama-server"]:
    print("OK  ", exe(name))

print("\n--- nvidia-smi ---")
try:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.draw,power.limit",
         "--format=csv"], capture_output=True, text=True).stdout
    print(out)
    if out.strip().split("\n")[1].split(",")[3].strip().startswith("[N/A"):
        print("ВНИМАНИЕ: power.draw недоступен -> энергию через nvidia-smi не измерить.")
except FileNotFoundError:
    print("nvidia-smi не найден")

print("--- llama-bench (проверка, что CUDA-сборка запускается) ---")
txt = run([exe("llama-bench"), "--help"], check=False)
print(txt[:300])

free = shutil.disk_usage(ROOT).free / 1e9
print(f"\nСвободно на диске: {free:.0f} ГБ (нужно ~40 ГБ под модели + временные файлы)")
