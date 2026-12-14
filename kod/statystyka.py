import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as rozklad_t
from scipy.stats import wilcoxon

from porownaj import poprawka_holma, przedzial_bootstrap

MODELE = ["mlp", "mlp_ln", "mlp_dopasowany", "fastkan", "fastkan_bez_bazy"]
ETYKIETY = {"mlp": "MLP", "mlp_ln": "MLP + LayerNorm", "mlp_dopasowany": "MLP dopasowany",
            "fastkan": "FastKAN", "fastkan_bez_bazy": "FastKAN bez bazy"}
KOLORY = {"mlp": "#0072B2", "mlp_ln": "#56B4E9", "mlp_dopasowany": "#004C7A",
          "fastkan": "#D55E00", "fastkan_bez_bazy": "#E69F00"}
PARY = [("mlp", "fastkan"), ("mlp_dopasowany", "fastkan"), ("mlp", "mlp_ln"), ("fastkan", "fastkan_bez_bazy")]
ZBIORY = [("koniq", "KonIQ-10k (test)"), ("clive", "CLIVE"), ("kadid", "KADID-10k")]
METRYKI = ["srcc", "plcc", "krcc"]


def wczytaj(sciezka, zbior, metryka):
    with open(sciezka, encoding="utf-8") as plik:
        wyniki = sorted(json.load(plik)["wyniki"], key=lambda w: w["podzial"])
    if zbior == "koniq":
        return np.array([w["test"][metryka] for w in wyniki])
    return np.array([w["zewnetrzne"][zbior][metryka] for w in wyniki])


def test_nadeau_bengio(roznice, stosunek):
    k = len(roznice)
    wariancja = roznice.var(ddof=1)
    if wariancja == 0:
        return 0.0, 1.0, (0.0, 0.0)
    blad = np.sqrt((1.0 / k + stosunek) * wariancja)
    statystyka = roznice.mean() / blad
    p = float(2 * rozklad_t.sf(abs(statystyka), df=k - 1))
    kwantyl = rozklad_t.ppf(0.975, df=k - 1)
    return float(statystyka), p, (float(roznice.mean() - kwantyl * blad), float(roznice.mean() + kwantyl * blad))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--katalog", required=True)
    parser.add_argument("--wyjscie", required=True)
    parser.add_argument("--stosunek", type=float, default=0.2 / 0.7)
    parser.add_argument("--ekstraktor", default="ResNet50")
    argumenty = parser.parse_args()
    katalog = Path(argumenty.katalog)
    wyjscie = Path(argumenty.wyjscie)
    wyjscie.mkdir(parents=True, exist_ok=True)

    raport = {"stosunek_test_do_treningu": argumenty.stosunek, "metryki": {}}
    for metryka in METRYKI:
        dane = {z: {m: wczytaj(katalog / (m + ".json"), z, metryka) for m in MODELE} for z, _ in ZBIORY}
        wpisy = []
        for z, nazwa_zbioru in ZBIORY:
            for a, b in PARY:
                x, y = dane[z][a], dane[z][b]
                roznice = x - y
                p_wilcoxon = float(wilcoxon(x, y).pvalue) if np.any(roznice != 0) else 1.0
                statystyka, p_nb, przedzial_nb = test_nadeau_bengio(roznice, argumenty.stosunek)
                wpisy.append({
                    "zbior": z, "a": a, "b": b,
                    "srednia_a": float(x.mean()), "srednia_b": float(y.mean()),
                    "roznica": float(roznice.mean()),
                    "wygrane_a": int(np.sum(roznice > 0)), "wygrane_b": int(np.sum(roznice < 0)),
                    "przedzial_bootstrap": przedzial_bootstrap(roznice),
                    "przedzial_nadeau_bengio": przedzial_nb,
                    "t_nadeau_bengio": statystyka,
                    "p_wilcoxon": p_wilcoxon, "p_nadeau_bengio": p_nb})
        for klucz in ["p_wilcoxon", "p_nadeau_bengio"]:
            holm = poprawka_holma(np.array([w[klucz] for w in wpisy]))
            for wpis, wartosc in zip(wpisy, holm):
                wpis[klucz + "_holm"] = float(wartosc)
        raport["metryki"][metryka] = {
            "srednie": {z: {m: float(dane[z][m].mean()) for m in MODELE} for z, _ in ZBIORY},
            "odchylenia": {z: {m: float(dane[z][m].std(ddof=1)) for m in MODELE} for z, _ in ZBIORY},
            "pary": wpisy}

    with open(wyjscie / "statystyka.json", "w", encoding="utf-8") as plik:
        json.dump(raport, plik, indent=2)

    linie = ["Rodzina testow Holma: %d porownan (3 zbiory x %d pary) osobno dla kazdej metryki." % (3 * len(PARY), len(PARY)),
             "Test Nadeau-Bengio, stosunek test/trening = %.4f, 10 podzialow, df = 9." % argumenty.stosunek, ""]
    for metryka in METRYKI:
        linie.append("== %s" % metryka.upper())
        linie.append("%-8s %-17s %-17s %8s %-19s %6s %9s %9s %9s %9s" % (
            "zbior", "A", "B", "roznica", "95% przedzial N-B", "A:B", "p_wilc", "p_wilcH", "p_NB", "p_NB_H"))
        for w in raport["metryki"][metryka]["pary"]:
            linie.append("%-8s %-17s %-17s %+8.4f [%+.4f,%+.4f] %3d:%-2d %9.4f %9.4f %9.4f %9.4f" % (
                w["zbior"], ETYKIETY[w["a"]], ETYKIETY[w["b"]], w["roznica"], *w["przedzial_nadeau_bengio"],
                w["wygrane_a"], w["wygrane_b"], w["p_wilcoxon"], w["p_wilcoxon_holm"],
                w["p_nadeau_bengio"], w["p_nadeau_bengio_holm"]))
        linie.append("")
    tekst = "\n".join(linie)
    with open(wyjscie / "statystyka.txt", "w", encoding="utf-8") as plik:
        plik.write(tekst)
    print(tekst)

    srednie = raport["metryki"]["srcc"]["srednie"]
    odchylenia = raport["metryki"]["srcc"]["odchylenia"]
    figura, osie = plt.subplots(1, 3, figsize=(10.5, 4.2), dpi=200, sharey=False)
    for os, (z, nazwa_zbioru) in zip(osie, ZBIORY):
        y = np.arange(len(MODELE))[::-1]
        wartosci = np.array([srednie[z][m] for m in MODELE])
        bledy = np.array([odchylenia[z][m] for m in MODELE])
        for pozycja, wartosc, blad, model in zip(y, wartosci, bledy, MODELE):
            os.errorbar(wartosc, pozycja, xerr=blad, fmt="o", color=KOLORY[model], ecolor=KOLORY[model],
                        markersize=8, capsize=3, linewidth=1.5, markeredgecolor="white", markeredgewidth=1)
            os.text(wartosc + blad + 0.003, pozycja, "%.3f" % wartosc, va="center", fontsize=8)
        szerokosc = (wartosci.max() - wartosci.min()) + 2 * bledy.max()
        os.set_xlim(wartosci.min() - bledy.max() - 0.3 * szerokosc, wartosci.max() + bledy.max() + 0.45 * szerokosc)
        os.set_title(nazwa_zbioru, fontsize=10)
        os.set_yticks(y)
        os.set_yticklabels([ETYKIETY[m] for m in MODELE] if z == "koniq" else [])
        os.set_xlabel("SRCC")
        os.grid(True, axis="x", color="#DDDDDD", linewidth=0.7)
        os.set_axisbelow(True)
        for krawedz in ("top", "right"):
            os.spines[krawedz].set_visible(False)
    figura.suptitle("Trening na KonIQ-10k, zamrożony %s (średnia z 10 podziałów, słupek błędu to odchylenie standardowe)" % argumenty.ekstraktor, fontsize=9)
    figura.tight_layout()
    figura.savefig(wyjscie / "srcc_zbiory.png")
    print("Zapisano:", wyjscie / "srcc_zbiory.png")


if __name__ == "__main__":
    main()
