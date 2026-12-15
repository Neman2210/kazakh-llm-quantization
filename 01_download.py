"""Шаг 1: скачать FLORES-200, модели (F16 GGUF) и KazMMLU. Нужно: pip install huggingface_hub"""
import tarfile
import urllib.request

from common import CFG, DATA, f16_path, model_dir

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
N = CFG["eval_sentences"]


def flores():
    tgz = DATA / "flores200.tar.gz"
    root = DATA / "flores200_dataset"
    if not root.exists():
        if not tgz.exists():
            print("Скачиваю FLORES-200...")
            urllib.request.urlretrieve(FLORES_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(DATA)
    texts = {}
    for k, code in CFG["langs"].items():
        dev = (root / "dev" / f"{code}.dev").read_text(encoding="utf-8").splitlines()
        test = (root / "devtest" / f"{code}.devtest").read_text(encoding="utf-8").splitlines()
        (DATA / f"calib_{k}.txt").write_text("\n".join(dev) + "\n", encoding="utf-8")
        (DATA / f"eval_full_{k}.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
        (DATA / f"eval_{k}.txt").write_text("\n".join(test[:N]) + "\n", encoding="utf-8")
        texts[k] = dev
    mix = []
    for a, b, c in zip(texts["kk"], texts["ru"], texts["en"]):
        mix += [a, b, c]
    (DATA / "calib_mix.txt").write_text("\n".join(mix) + "\n", encoding="utf-8")
    print("FLORES готов:", ", ".join(CFG["langs"]))


def models():
    from huggingface_hub import hf_hub_download, list_repo_files
    for m in CFG["models"]:
        dst = f16_path(m)
        if dst.exists():
            print("уже есть:", dst)
            continue
        files = [f for f in list_repo_files(m["repo"])
                 if f.lower().endswith(".gguf") and m["pattern"] in f.lower() and "/" not in f]
        if not files:
            print(f"!! В {m['repo']} не нашёл файл с '{m['pattern']}'. Поправь config.json")
            continue
        fn = sorted(files, key=len)[0]
        print("Скачиваю", m["repo"], fn)
        model_dir(m).mkdir(parents=True, exist_ok=True)
        p = hf_hub_download(m["repo"], fn, local_dir=model_dir(m))
        __import__("pathlib").Path(p).replace(dst)


def kazmmlu():
    from huggingface_hub import snapshot_download
    snapshot_download("MBZUAI/KazMMLU", repo_type="dataset", local_dir=DATA / "kazmmlu",
                      allow_patterns=["**/test.csv", "README.md"])
    print("KazMMLU готов")


if __name__ == "__main__":
    flores()
    kazmmlu()
    models()
