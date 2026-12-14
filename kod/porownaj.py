import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def wczytaj_metryki(sciezka, zbior, metryka):
    with open(sciezka, encoding="utf-8") as plik:
        wyniki = json.load(plik)["wyniki"]
    return np.array([w[zbior][metryka] for w in sorted(wyniki, key=lambda w: w["podzial"])])


def przedzial_bootstrap(roznice, powtorzenia=10000, ziarno=0):
    generator = np.random.default_rng(ziarno)
    probki = generator.choice(roznice, size=(powtorzenia, len(roznice)), replace=True).mean(axis=1)
    return float(np.percentile(probki, 2.5)), float(np.percentile(probki, 97.5))


def poprawka_holma(wartosci_p):
    kolejnosc = np.argsort(wartosci_p)
    m = len(wartosci_p)
    poprawione = np.empty(m)
    maksimum = 0.0
    for miejsce, indeks in enumerate(kolejnosc):
        maksimum = max(maksimum, (m - miejsce) * wartosci_p[indeks])
        poprawione[indeks] = min(1.0, maksimum)
    return poprawione


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--katalog", required=True)
    parser.add_argument("--modele", nargs="+", required=True)
    parser.add_argument("--zbior", default="test")
    parser.add_argument("--wyjscie", default=None)
    argumenty = parser.parse_args()

    katalog = Path(argumenty.katalog)
    raport = {}
    for metryka in ["srcc", "plcc", "krcc", "rmse"]:
        dane = {m: wczytaj_metryki(katalog / (m + ".json"), argumenty.zbior, metryka) for m in argumenty.modele}
        print("\n== %s (%s)" % (metryka.upper(), argumenty.zbior))
        for model, wartosci in dane.items():
            print("  %-18s srednia %.4f  odch.std. %.4f  n=%d" % (model, wartosci.mean(), wartosci.std(ddof=1), len(wartosci)))
        pary = list(combinations(argumenty.modele, 2))
        wartosci_p, wpisy = [], []
        for a, b in pary:
            roznice = dane[a] - dane[b]
            p = float(wilcoxon(dane[a], dane[b]).pvalue) if np.any(roznice != 0) else 1.0
            wartosci_p.append(p)
            wpisy.append({"a": a, "b": b, "srednia_roznica_a_minus_b": float(roznice.mean()),
                          "przedzial_95_bootstrap": przedzial_bootstrap(roznice), "p": p})
        for wpis, p_holm in zip(wpisy, poprawka_holma(np.array(wartosci_p))):
            wpis["p_holm"] = float(p_holm)
            print("  %s - %s: roznica %+.4f, 95%% przedzial [%+.4f, %+.4f], p=%.4f, p(Holm)=%.4f" % (
                wpis["a"], wpis["b"], wpis["srednia_roznica_a_minus_b"], *wpis["przedzial_95_bootstrap"], wpis["p"], wpis["p_holm"]))
        raport[metryka] = {"srednie": {m: float(w.mean()) for m, w in dane.items()}, "pary": wpisy}
    if argumenty.wyjscie:
        with open(argumenty.wyjscie, "w", encoding="utf-8") as plik:
            json.dump(raport, plik, indent=2)


if __name__ == "__main__":
    main()
