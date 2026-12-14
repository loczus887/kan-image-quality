import argparse
import csv
import itertools
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from trenuj import trenuj_jeden_podzial

SIATKA = {"lr": [1e-4, 3e-4, 1e-3], "zanik_wag": [0.1, 1.0], "dropout": [0.5]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cechy", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--podzialy", required=True)
    parser.add_argument("--model", required=True, choices=["mlp", "mlp_ln", "fastkan", "fastkan_bez_bazy"])
    parser.add_argument("--ukryte", type=int, nargs="+", required=True)
    parser.add_argument("--liczba_siatek", type=int, default=8)
    parser.add_argument("--partia", type=int, default=128)
    parser.add_argument("--epoki", type=int, default=200)
    parser.add_argument("--cierpliwosc", type=int, default=20)
    parser.add_argument("--podzialy_strojenia", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--nazwa", required=True)
    parser.add_argument("--katalog_wynikow", required=True)
    argumenty = parser.parse_args()

    urzadzenie = "cuda" if torch.cuda.is_available() else "cpu"
    dane = np.load(argumenty.cechy)
    podzialy = np.load(argumenty.podzialy)
    with open(argumenty.csv, newline="", encoding="utf-8") as plik:
        wiersze = list(csv.DictReader(plik))
    if list(dane["nazwy"]) != [w["image_name"] for w in wiersze] or list(podzialy["nazwy"]) != list(dane["nazwy"]):
        raise SystemExit("Kolejnosc obrazow w cechach, CSV i podzialach nie zgadza sie")
    cechy = dane["cechy"].astype(np.float32)
    mos = np.array([float(w["MOS"]) for w in wiersze], dtype=np.float32)

    def uruchom(ustawienia, numer):
        parametry = Namespace(model=argumenty.model, ukryte=argumenty.ukryte, liczba_siatek=argumenty.liczba_siatek,
                              partia=argumenty.partia, epoki=argumenty.epoki, cierpliwosc=argumenty.cierpliwosc,
                              **ustawienia)
        return trenuj_jeden_podzial(
            cechy, mos, podzialy["trening"][numer], podzialy["walidacja"][numer], podzialy["test"][numer],
            parametry, ziarno=numer, urzadzenie=urzadzenie)

    strojenie = []
    klucze = list(SIATKA)
    for wartosci in itertools.product(*SIATKA.values()):
        ustawienia = dict(zip(klucze, wartosci))
        walidacyjne = [uruchom(ustawienia, numer)[0]["walidacja"]["srcc"] for numer in argumenty.podzialy_strojenia]
        strojenie.append({"ustawienia": ustawienia, "walidacja_srcc": float(np.mean(walidacyjne))})
    najlepszy = max(strojenie, key=lambda w: w["walidacja_srcc"])
    print(argumenty.nazwa, "| najlepsze:", najlepszy["ustawienia"], "walidacja %.4f" % najlepszy["walidacja_srcc"], flush=True)

    wyniki = []
    for numer in range(podzialy["trening"].shape[0]):
        wynik, _ = uruchom(najlepszy["ustawienia"], numer)
        wynik["podzial"] = numer
        wyniki.append(wynik)
    srcc = np.array([w["test"]["srcc"] for w in wyniki])
    print(argumenty.nazwa, "| test SRCC %.4f (odch. %.4f) | parametry %d" % (srcc.mean(), srcc.std(ddof=1), wyniki[0]["parametry"]), flush=True)

    katalog = Path(argumenty.katalog_wynikow)
    katalog.mkdir(parents=True, exist_ok=True)
    with open(katalog / (argumenty.nazwa + ".json"), "w", encoding="utf-8") as plik:
        json.dump({"argumenty": vars(argumenty), "siatka": SIATKA, "strojenie": strojenie,
                   "najlepszy": najlepszy, "wyniki": wyniki}, plik, indent=2)


if __name__ == "__main__":
    main()
