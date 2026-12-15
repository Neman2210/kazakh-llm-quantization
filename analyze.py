"""Анализ результатов: таблицы и графики для статьи. Запуск: python analyze.py
Читает results/*.csv и results/logs/kld_*.log, пишет results/tables/*.csv и results/figures/*.png.
Всё, что ещё не посчитано (kazmmlu, speed_energy), пропускается без ошибки."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TAB = RES / "tables"; FIG = RES / "figures"
TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
LANGS = ["en", "ru", "tr", "kk"]
LNAME = {"en": "English", "ru": "Russian", "tr": "Turkish", "kk": "Kazakh"}
MODELS = ["qwen25-3b", "llama32-3b", "gemma3-4b"]
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})


def kld_with_se():
    """Берёт ± (стандартную ошибку) среднего KLD из сохранённых логов llama-perplexity."""
    d = pd.read_csv(RES / "kld.csv")
    rows = []
    pat = re.compile(r"kld_(?P<model>[^_]+)_(?P<quant>.+)_(?P<calib>none|en|kk|mix)_(?P<lang>kk|ru|en|tr)\.log$")
    for f in (RES / "logs").glob("kld_*.log"):
        m = pat.match(f.name)
        if not m:
            continue
        t = f.read_text(encoding="utf-8", errors="replace")
        s = re.search(r"Mean\s+KLD:\s*([0-9.]+)\s*±\s*([0-9.]+)", t)
        if s:
            rows.append({**m.groupdict(), "kld_se": float(s.group(2))})
    se = pd.DataFrame(rows)
    if len(se):
        d = d.merge(se, on=["model", "quant", "calib", "lang"], how="left")
    else:
        d["kld_se"] = float("nan")
    return d


def main():
    d = kld_with_se()
    d.to_csv(TAB / "kld_with_se.csv", index=False)
    tok = pd.read_csv(RES / "tokens.csv")
    en_tok = tok[tok.lang == "en"].set_index("model")["tokens_per_word"]
    tok["ratio_to_en"] = tok.apply(lambda r: r.tokens_per_word / en_tok[r.model], axis=1)
    tok.to_csv(TAB / "tokens_ratio.csv", index=False)
    print(tok.pivot(index="model", columns="lang", values="ratio_to_en").round(2)[LANGS], "\n")

    # ---- fig 1: токены на слово
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    w = 0.2
    for i, l in enumerate(LANGS):
        v = [tok[(tok.model == m) & (tok.lang == l)].tokens_per_word.iloc[0] for m in MODELS]
        ax.bar([x + (i - 1.5) * w for x in range(len(MODELS))], v, w, label=LNAME[l])
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS)
    ax.set_ylabel("tokens per word"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig1_tokens.png"); plt.close(fig)

    # ---- нормировка на символ: KLD за токен * токенов на символ (приблизительно, токены считались на всём devtest)
    tpc = tok.set_index(["model", "lang"])["tokens_per_char"]
    if (RES / "tokens_eval250.csv").exists():  # точно по тем же 250 предложениям, что и KLD
        tpc = pd.read_csv(RES / "tokens_eval250.csv").set_index(["model", "lang"])["tokens_per_char"]
    d["kld_per_char"] = d.apply(lambda r: r.kld * tpc[(r.model, r.lang)], axis=1)

    # ---- таблица: отношение к английскому при одной и той же квантизации
    base = d[d.lang == "en"].set_index(["model", "quant", "calib"])["kld"]
    d["ratio_to_en"] = d.apply(lambda r: r.kld / base[(r.model, r.quant, r.calib)] if r.kld > 0 else float("nan"), axis=1)
    d["kld_ci95"] = 1.96 * d["kld_se"]
    d.to_csv(TAB / "kld_full.csv", index=False)
    pc = q_ = d[d.quant != "F16"]
    pcb = pc[pc.lang == "en"].set_index(["model", "quant", "calib"])["kld_per_char"]
    pc = pc.assign(per_char_ratio_to_en=pc.apply(lambda r: r.kld_per_char / pcb[(r.model, r.quant, r.calib)], axis=1))
    pc.pivot_table(index=["model", "quant", "calib"], columns="lang", values="per_char_ratio_to_en")[LANGS].round(2).to_csv(TAB / "kld_per_char_ratio_to_en.csv")
    print("Q4_K_M, калибровка en: отношение к английскому ПОСЛЕ нормировки на символ")
    print(pc[(pc.quant == "Q4_K_M") & (pc.calib == "en")].pivot_table(index="model", columns="lang", values="per_char_ratio_to_en")[LANGS].round(2), "\n")
    q = d[(d.quant != "F16")]
    piv = q.pivot_table(index=["model", "quant", "calib"], columns="lang", values="kld")[LANGS]
    piv.round(4).to_csv(TAB / "kld_pivot.csv")
    rat = q.pivot_table(index=["model", "quant", "calib"], columns="lang", values="ratio_to_en")[LANGS]
    rat.round(2).to_csv(TAB / "kld_ratio_to_en.csv")
    print("Q4_K_M, калибровка en: KLD и отношение к английскому")
    print(piv.xs("Q4_K_M", level="quant").xs("en", level="calib").round(4))
    print(rat.xs("Q4_K_M", level="quant").xs("en", level="calib").round(2), "\n")

    # ---- fig 2: KLD по языкам при Q4_K_M (калибровка mix) и Q3/Q2 (где нет аномалий)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=False)
    for ax, qn in zip(axs, ["Q4_K_M", "Q3_K_M", "Q2_K"]):
        s = d[(d.quant == qn) & (d.calib == "mix")]
        for i, l in enumerate(LANGS):
            v = [s[(s.model == m) & (s.lang == l)].kld.iloc[0] for m in MODELS]
            ax.bar([x + (i - 1.5) * 0.2 for x in range(len(MODELS))], v, 0.2, label=LNAME[l])
        ax.set_title(f"{qn} (calib: mix)"); ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([m.split("-")[0] for m in MODELS], fontsize=7)
    axs[0].set_ylabel("mean KL divergence vs F16"); axs[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "fig2_kld_by_lang.png"); plt.close(fig)

    # ---- эффект калибровки: KLD(calib)/KLD(en-calib) для каждого языка
    eff = []
    for (m, qn, l), g in q[q.quant.isin(["Q4_K_M", "Q3_K_M", "Q2_K"])].groupby(["model", "quant", "lang"]):
        g = g.set_index("calib")["kld"]
        for c in ["kk", "mix", "none"]:
            eff.append({"model": m, "quant": qn, "lang": l, "calib": c, "rel_to_en_calib": g[c] / g["en"]})
    eff = pd.DataFrame(eff); eff.to_csv(TAB / "calibration_effect.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, qn in zip(axs, ["Q4_K_M", "Q3_K_M", "Q2_K"]):
        s = eff[(eff.quant == qn) & (eff.calib.isin(["kk", "mix"])) & (eff.model != "qwen25-3b" if qn == "Q3_K_M" else True)]
        for i, c in enumerate(["kk", "mix"]):
            v = [s[(s.lang == l) & (s.calib == c)].rel_to_en_calib.mean() for l in LANGS]
            ax.bar([x + (i - 0.5) * 0.35 for x in range(4)], v, 0.35, label=f"calib: {c}")
        ax.axhline(1, color="k", lw=0.6); ax.set_title(qn)
        ax.set_xticks(range(4)); ax.set_xticklabels(LANGS)
    axs[0].set_ylabel("KLD relative to English-calibrated"); axs[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "fig3_calibration_effect.png"); plt.close(fig)
    print("Эффект калибровки (среднее по моделям; <1 = лучше, чем с английской калибровкой):")
    print(eff[eff.calib != "none"].groupby(["quant", "calib", "lang"]).rel_to_en_calib.mean().unstack().round(3)[LANGS], "\n")

    # ---- KazMMLU
    if (RES / "kazmmlu.csv").exists():
        a = pd.read_csv(RES / "kazmmlu.csv")
        a.pivot_table(index=["model", "quant", "calib"], columns="lang", values="acc").round(3).to_csv(TAB / "kazmmlu_acc.csv")
        print("KazMMLU (доля верных):")
        print(a[a.calib.isin(["none", "mix"])].pivot_table(index=["model", "quant", "calib"], columns="lang", values="acc").round(3), "\n")

        kazmmlu_stats()

    # ---- калибровка на Википедии (проверка утечки домена)
    if (RES / "kld_wiki.csv").exists():
        w = pd.concat([d[d.quant.isin(["Q4_K_M", "Q3_K_M", "Q2_K"]) & d.lang.isin(["kk", "en"])], pd.read_csv(RES / "kld_wiki.csv")])
        t = w.pivot_table(index=["model", "quant", "lang"], columns="calib", values="kld")[["none", "en", "kk", "mix", "wiki"]]
        t["kk_rel_en"] = t.kk / t.en; t["wiki_rel_en"] = t.wiki / t.en
        t.round(4).to_csv(TAB / "calibration_wiki.csv")
        print("Калибровка wiki vs kk(FLORES), относительно en-калибровки (среднее):")
        print(t.groupby(level="lang")[["kk_rel_en", "wiki_rel_en"]].mean().round(3), "\n")

    # ---- скорость и энергия
    if (RES / "speed_energy.csv").exists():
        e = pd.read_csv(RES / "speed_energy.csv")
        e.to_csv(TAB / "speed_energy.csv", index=False)
        print(e.pivot_table(index=["model", "quant"], columns="phase", values=["tok_per_s", "j_per_tok_net"]).round(3))
        pareto(d, e)


def kazmmlu_stats():
    """Wilson 95% CI для точности и McNemar (точный) F16 против каждой квантизации."""
    from scipy.stats import binomtest
    it = pd.read_csv(RES / "kazmmlu_items.csv").drop_duplicates(["model", "quant", "calib", "lang", "item"], keep="last")
    rows = []
    for (m, qn, c, l), g in it.groupby(["model", "quant", "calib", "lang"]):
        k, n = int(g.correct.sum()), len(g)
        ci = binomtest(k, n).proportion_ci(method="wilson")
        f = it[(it.model == m) & (it.quant == "F16") & (it.lang == l)].set_index("item").correct
        x = g.set_index("item").correct.reindex(f.index)
        b, cc = int(((f == 1) & (x == 0)).sum()), int(((f == 0) & (x == 1)).sum())
        p = binomtest(b, b + cc).pvalue if b + cc else 1.0
        rows.append({"model": m, "quant": qn, "calib": c, "lang": l, "n": n, "acc": k / n,
                     "ci_lo": ci.low, "ci_hi": ci.high, "delta_vs_f16": k / n - f.mean(),
                     "f16_only": b, "quant_only": cc, "p_mcnemar": p})
    r = pd.DataFrame(rows)
    r.round(4).to_csv(TAB / "kazmmlu_stats.csv", index=False)
    print("KazMMLU, калибровка en: изменение к F16 и p (McNemar):")
    print(r[r.calib.isin(["en"]) | (r.quant == "Q8_0")].pivot_table(index=["model", "quant"], columns="lang", values=["delta_vs_f16", "p_mcnemar"]).round(3), "\n")


def pareto(d, e):
    """Качество (KLD на казахском, калибровка mix; Q8_0 без калибровки) против энергии генерации."""
    tg = e[e.phase == "tg256"].copy()
    k = d[(d.lang == "kk") & ((d.calib == "mix") | (d.quant.isin(["Q8_0", "F16"])))]
    k = k[~((k.quant.isin(["Q8_0", "F16"])) & (k.calib != "none"))][["model", "quant", "kld"]]
    x = tg.merge(k, on=["model", "quant"])
    x = x[~((x.model == "gemma3-4b") & (x.quant == "F16"))]  # F16 Gemma с частичной выгрузкой, не сопоставимо
    x.to_csv(TAB / "pareto_kk.csv", index=False)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for m, mk in zip(MODELS, "osD"):
        s = x[x.model == m].sort_values("j_per_tok_net")
        ax.plot(s.j_per_tok_net, s.kld + 1e-3, marker=mk, label=m, lw=0.8)
        for _, r in s.iterrows():
            ax.annotate(r.quant.replace("_K_M", "").replace("_K", ""), (r.j_per_tok_net, r.kld + 1e-3), fontsize=6,
                        xytext=(2, 2), textcoords="offset points")
    ax.set_yscale("log"); ax.set_xlabel("GPU energy per generated token, J (net of idle)")
    ax.set_ylabel("Kazakh KLD vs F16 (+0.001)"); ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "fig4_pareto_kk.png"); plt.close(fig)


if __name__ == "__main__":
    main()
