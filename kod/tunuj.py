import argparse
import csv
import itertools
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from trenuj import trenuj_jeden_podzial

SIATKA = {
    "lr": [1e-4, 3e-4, 1e-3],
    "zanik_wag": [1e-4, 1e-2],
    "dropout": [0.0, 0.2, 0.5],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cechy", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--podzialy", required=True)
    parser.add_argument("--model", required=True, choices=["mlp", "mlp_ln", "fastkan", "fastkan_bez_bazy"])
    parser.add_argument("--ukryte", type=int, nargs="+", default=[256, 64])
    parser.add_argument("--liczba_siatek", type=int, default=8)
    parser.add_argument("--partia", type=int, default=128)
    parser.add_argument("--epoki", type=int, default=200)
    parser.add_argument("--cierpliwosc", type=int, default=20)
    parser.add_argument("--podzialy_strojenia", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--siatka", default=None)
    parser.add_argument("--pomin", default=None)
    parser.add_argument("--wyjscie", required=True)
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

    siatka = json.loads(argumenty.siatka) if argumenty.siatka else SIATKA
    pominiete = []
    if argumenty.pomin:
        with open(argumenty.pomin, encoding="utf-8") as plik:
            pominiete = [w["ustawienia"] for w in json.load(plik)["wszystkie"]]
    wyniki = []
    klucze = list(siatka)
    for wartosci in itertools.product(*siatka.values()):
        ustawienia = dict(zip(klucze, wartosci))
        if ustawienia in pominiete:
            continue
        parametry = Namespace(model=argumenty.model, ukryte=argumenty.ukryte, liczba_siatek=argumenty.liczba_siatek,
                              partia=argumenty.partia, epoki=argumenty.epoki, cierpliwosc=argumenty.cierpliwosc,
                              **ustawienia)
        walidacyjne = []
        for numer in argumenty.podzialy_strojenia:
            wynik, _ = trenuj_jeden_podzial(
                cechy, mos, podzialy["trening"][numer], podzialy["walidacja"][numer], podzialy["test"][numer],
                parametry, ziarno=numer, urzadzenie=urzadzenie)
            walidacyjne.append(wynik["walidacja"]["srcc"])
        srednia = float(np.mean(walidacyjne))
        wyniki.append({"ustawienia": ustawienia, "walidacja_srcc": srednia, "walidacja_srcc_podzialy": walidacyjne})
        print("%s | walidacja SRCC %.4f" % (ustawienia, srednia), flush=True)

    najlepszy = max(wyniki, key=lambda w: w["walidacja_srcc"])
    print("NAJLEPSZE:", najlepszy["ustawienia"], "walidacja SRCC %.4f" % najlepszy["walidacja_srcc"])
    wyjscie = Path(argumenty.wyjscie)
    wyjscie.parent.mkdir(parents=True, exist_ok=True)
    with open(wyjscie, "w", encoding="utf-8") as plik:
        json.dump({"model": argumenty.model, "ukryte": argumenty.ukryte, "siatka": siatka,
                   "podzialy_strojenia": argumenty.podzialy_strojenia, "najlepszy": najlepszy, "wszystkie": wyniki},
                  plik, indent=2)


if __name__ == "__main__":
    main()
