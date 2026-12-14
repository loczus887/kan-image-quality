import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from porownaj import poprawka_holma, przedzial_bootstrap

KOLOR_MLP = "#0072B2"
KOLOR_KAN = "#D55E00"


def wczytaj(sciezka):
    with open(sciezka, encoding="utf-8") as plik:
        wyniki = sorted(json.load(plik)["wyniki"], key=lambda w: w["podzial"])
    return {
        "parametry": wyniki[0]["parametry"],
        "srcc": np.array([w["test"]["srcc"] for w in wyniki]),
        "czas_treningu": float(np.mean([w["czas_treningu_s"] for w in wyniki])),
        "czas_wnioskowania_ms": float(1000 * np.mean([w["czas_wnioskowania_test_s"] for w in wyniki])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--katalog", required=True)
    parser.add_argument("--wyjscie", required=True)
    argumenty = parser.parse_args()
    katalog = Path(argumenty.katalog)

    rozmiary = [32, 64, 128, 256, 512]
    dopasowane = [281, 546, 1040, 1925, 3446]
    mlp_ten_sam_ksztalt = [wczytaj(katalog / ("mlp_h%d.json" % h)) for h in rozmiary]
    mlp_dopasowany = [wczytaj(katalog / ("mlp_dopasowany_%d.json" % h)) for h in dopasowane]
    kan = [wczytaj(katalog / ("fastkan_h%d.json" % h)) for h in rozmiary]

    wartosci_p, wpisy = [], []
    for h, a, b in zip(rozmiary, kan, mlp_dopasowany):
        roznice = a["srcc"] - b["srcc"]
        p = float(wilcoxon(a["srcc"], b["srcc"]).pvalue)
        wartosci_p.append(p)
        wpisy.append({"ukryte_fastkan": h, "parametry_fastkan": a["parametry"], "parametry_mlp": b["parametry"],
                      "srcc_fastkan": float(a["srcc"].mean()), "srcc_mlp_dopasowany": float(b["srcc"].mean()),
                      "roznica_fastkan_minus_mlp": float(roznice.mean()),
                      "przedzial_95_bootstrap": przedzial_bootstrap(roznice), "p": p,
                      "czas_treningu_fastkan_s": a["czas_treningu"], "czas_treningu_mlp_s": b["czas_treningu"],
                      "wnioskowanie_fastkan_ms": a["czas_wnioskowania_ms"], "wnioskowanie_mlp_ms": b["czas_wnioskowania_ms"]})
    for wpis, p_holm in zip(wpisy, poprawka_holma(np.array(wartosci_p))):
        wpis["p_holm"] = float(p_holm)
        print("FastKAN %4d (%9d par.) %.4f | MLP dopasowany (%9d par.) %.4f | roznica %+.4f [%+.4f, %+.4f] | p(Holm) %.4f" % (
            wpis["ukryte_fastkan"], wpis["parametry_fastkan"], wpis["srcc_fastkan"], wpis["parametry_mlp"],
            wpis["srcc_mlp_dopasowany"], wpis["roznica_fastkan_minus_mlp"], *wpis["przedzial_95_bootstrap"], wpis["p_holm"]))

    Path(argumenty.wyjscie).parent.mkdir(parents=True, exist_ok=True)
    with open(Path(argumenty.wyjscie).with_suffix(".json"), "w", encoding="utf-8") as plik:
        json.dump(wpisy, plik, indent=2)

    figura, os = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    seria = [
        ("MLP, ten sam kształt co FastKAN", mlp_ten_sam_ksztalt, KOLOR_MLP, "o", "--"),
        ("MLP dopasowany parametrami do FastKAN", mlp_dopasowany, KOLOR_MLP, "s", "-"),
        ("FastKAN", kan, KOLOR_KAN, "^", "-"),
    ]
    for nazwa, dane, kolor, znacznik, styl in seria:
        x = np.array([d["parametry"] for d in dane])
        y = np.array([d["srcc"].mean() for d in dane])
        blad = np.array([d["srcc"].std(ddof=1) for d in dane])
        os.plot(x, y, color=kolor, marker=znacznik, linestyle=styl, linewidth=2, markersize=7,
                markeredgecolor="white", markeredgewidth=1, label=nazwa)
        os.fill_between(x, y - blad, y + blad, color=kolor, alpha=0.10, linewidth=0)
    os.set_xscale("log")
    os.set_xlabel("Liczba parametrów głowicy (skala logarytmiczna)")
    os.set_ylabel("SRCC na zbiorze testowym")
    os.set_title("KonIQ-10k, zamrożony ResNet50: wynik a liczba parametrów\n(średnia z 10 podziałów, pas to odchylenie standardowe)", fontsize=10)
    os.grid(True, which="major", color="#DDDDDD", linewidth=0.7)
    os.set_axisbelow(True)
    for krawedz in ("top", "right"):
        os.spines[krawedz].set_visible(False)
    os.legend(frameon=False, fontsize=9, loc="center right")
    figura.tight_layout()
    figura.savefig(argumenty.wyjscie)
    print("Zapisano:", argumenty.wyjscie)


if __name__ == "__main__":
    main()
