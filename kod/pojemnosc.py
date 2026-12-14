import argparse
import json

import torch
from torch.utils.flop_counter import FlopCounterMode

from modele import policz_parametry, zbuduj_glowice


def flopy_macierzowe(model, wejscie):
    model.eval()
    x = torch.zeros(1, wejscie)
    with FlopCounterMode(display=False) as licznik:
        with torch.no_grad():
            model(x)
    return licznik.get_total_flops()


def opisz(nazwa, ukryte, wejscie=2048, liczba_siatek=8):
    model = zbuduj_glowice(nazwa, wejscie, ukryte, 0.0, liczba_siatek)
    return {"model": nazwa, "ukryte": list(ukryte), "liczba_siatek": liczba_siatek,
            "parametry": policz_parametry(model), "flopy_macierzowe_na_obraz": flopy_macierzowe(model, wejscie)}


def dopasuj_mlp(docelowe_parametry, stosunek, wejscie=2048):
    najlepszy = None
    for h1 in range(8, 4096):
        h2 = max(1, int(round(h1 * stosunek)))
        parametry = wejscie * h1 + h1 + h1 * h2 + h2 + h2 + 1
        odleglosc = abs(parametry - docelowe_parametry)
        if najlepszy is None or odleglosc < najlepszy[0]:
            najlepszy = (odleglosc, h1, h2)
    return [najlepszy[1], najlepszy[2]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ukryte_kan", type=int, nargs="+", default=[256, 64])
    parser.add_argument("--wyjscie", default=None)
    argumenty = parser.parse_args()

    tabela = []
    fastkan = opisz("fastkan", argumenty.ukryte_kan)
    tabela.append(fastkan)
    tabela.append(opisz("fastkan_bez_bazy", argumenty.ukryte_kan))
    tabela.append(opisz("mlp", argumenty.ukryte_kan))
    tabela.append(opisz("mlp_ln", argumenty.ukryte_kan))
    stosunek = argumenty.ukryte_kan[1] / argumenty.ukryte_kan[0]
    dopasowane = dopasuj_mlp(fastkan["parametry"], stosunek)
    wpis = opisz("mlp", dopasowane)
    wpis["uwaga"] = "MLP z liczba parametrow dopasowana do FastKAN"
    tabela.append(wpis)
    for wpis in tabela:
        print("%-18s ukryte %-12s parametry %10d | FLOPy (tylko operacje macierzowe) %12d %s" % (
            wpis["model"], wpis["ukryte"], wpis["parametry"], wpis["flopy_macierzowe_na_obraz"], wpis.get("uwaga", "")))
    if argumenty.wyjscie:
        with open(argumenty.wyjscie, "w", encoding="utf-8") as plik:
            json.dump(tabela, plik, indent=2)


if __name__ == "__main__":
    main()
