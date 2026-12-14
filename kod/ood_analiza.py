import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from porownaj import poprawka_holma
from statystyka import test_nadeau_bengio

MODELE = ["mlp", "mlp_dopasowany", "fastkan"]
ETYKIETY = {"mlp": "MLP", "mlp_dopasowany": "MLP dopasowany", "fastkan": "FastKAN"}
KOLORY = {"mlp": "#0072B2", "mlp_dopasowany": "#004C7A", "fastkan": "#D55E00"}
PARY = [("mlp", "fastkan"), ("mlp_dopasowany", "fastkan")]
NAZWY_GRUP = {"brak": "nic (in-dataset)", "rozmycie": "rozmycie", "kolor": "kolor", "kompresja": "kompresja",
              "szum": "szum", "jasnosc": "jasność", "przestrzenne": "przestrzenne", "ostrosc_kontrast": "ostrość/kontrast"}


def wczytaj(sciezka):
    with open(sciezka, encoding="utf-8") as plik:
        wyniki = json.load(plik)["wyniki"]
    grupy = list(dict.fromkeys(w["pominieta_grupa"] for w in wyniki))
    tabela = {}
    for grupa in grupy:
        wybrane = sorted([w for w in wyniki if w["pominieta_grupa"] == grupa], key=lambda w: w["podzial"])
        tabela[grupa] = {
            "niewidziane": np.array([w["test"]["srcc"] for w in wybrane]),
            "widziane": np.array([w["zewnetrzne"]["widziane"]["srcc"] for w in wybrane]),
            "stosunek": float(np.mean([w["liczba_test_niewidziane"] / w["liczba_tren"] for w in wybrane])),
        }
    return grupy, tabela


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--katalog", required=True)
    parser.add_argument("--ekstraktor", required=True)
    argumenty = parser.parse_args()
    katalog = Path(argumenty.katalog)

    dane = {}
    for model in MODELE:
        grupy, dane[model] = wczytaj(katalog / (model + ".json"))

    wpisy = []
    for grupa in grupy:
        for a, b in PARY:
            roznice = dane[a][grupa]["niewidziane"] - dane[b][grupa]["niewidziane"]
            _, p, przedzial = test_nadeau_bengio(roznice, dane[a][grupa]["stosunek"])
            wpisy.append({"grupa": grupa, "a": a, "b": b, "roznica": float(roznice.mean()),
                          "przedzial_nadeau_bengio": przedzial, "p_nadeau_bengio": p,
                          "wygrane_a": int(np.sum(roznice > 0)), "wygrane_b": int(np.sum(roznice < 0))})
    for wpis, p_holm in zip(wpisy, poprawka_holma(np.array([w["p_nadeau_bengio"] for w in wpisy]))):
        wpis["p_nadeau_bengio_holm"] = float(p_holm)

    linie = ["Ekstraktor: %s. SRCC na niewidzianych typach (srednia z 10 podzialow po obrazach referencyjnych)." % argumenty.ekstraktor,
             "%-18s %8s %8s %8s | %8s %8s %8s" % ("pominieta grupa", "MLP", "MLP dop.", "FastKAN", "MLP wid.", "dop.wid.", "KAN wid.")]
    srednie = {}
    for grupa in grupy:
        srednie[grupa] = {m: {"niewidziane": float(dane[m][grupa]["niewidziane"].mean()),
                              "niewidziane_odch": float(dane[m][grupa]["niewidziane"].std(ddof=1)),
                              "widziane": float(dane[m][grupa]["widziane"].mean())} for m in MODELE}
        linie.append("%-18s %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f" % (
            grupa, *[srednie[grupa][m]["niewidziane"] for m in MODELE], *[srednie[grupa][m]["widziane"] for m in MODELE]))
    linie += ["", "Roznice (Holm na %d testach, test Nadeau-Bengio, stosunek = test niewidziany / trening)" % len(wpisy)]
    for w in wpisy:
        linie.append("%-18s %-15s - %-8s %+.4f [%+.4f, %+.4f] %2d:%-2d p %.4f p(Holm) %.4f" % (
            w["grupa"], ETYKIETY[w["a"]], ETYKIETY[w["b"]], w["roznica"], *w["przedzial_nadeau_bengio"],
            w["wygrane_a"], w["wygrane_b"], w["p_nadeau_bengio"], w["p_nadeau_bengio_holm"]))
    tekst = "\n".join(linie)
    print(tekst)
    with open(katalog / "analiza.txt", "w", encoding="utf-8") as plik:
        plik.write(tekst)
    with open(katalog / "analiza.json", "w", encoding="utf-8") as plik:
        json.dump({"srednie": srednie, "pary": wpisy}, plik, indent=2)

    figura, os = plt.subplots(figsize=(9, 4.4), dpi=200)
    x = np.arange(len(grupy))
    szerokosc = 0.26
    for przesuniecie, model in zip((-szerokosc, 0, szerokosc), MODELE):
        y = [srednie[g][model]["niewidziane"] for g in grupy]
        blad = [srednie[g][model]["niewidziane_odch"] for g in grupy]
        os.errorbar(x + przesuniecie, y, yerr=blad, fmt="o", color=KOLORY[model], markersize=6, capsize=2.5,
                    linewidth=1.2, markeredgecolor="white", markeredgewidth=0.8, label=ETYKIETY[model])
    os.set_xticks(x)
    os.set_xticklabels([NAZWY_GRUP[g] for g in grupy], rotation=20, ha="right", fontsize=8.5)
    os.set_ylabel("SRCC na typach pominiętych w treningu")
    os.set_title("KADID-10k, pominięta grupa zniekształceń, %s (średnia z 10 podziałów, słupek to odch. std.)" % argumenty.ekstraktor, fontsize=9.5)
    os.grid(True, axis="y", color="#DDDDDD", linewidth=0.7)
    os.set_axisbelow(True)
    for krawedz in ("top", "right"):
        os.spines[krawedz].set_visible(False)
    os.legend(frameon=False, fontsize=8.5)
    figura.tight_layout()
    figura.savefig(katalog / "ood_grupy.png")


if __name__ == "__main__":
    main()
