import argparse
import csv
import itertools
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from trenuj import trenuj_jeden_podzial

GRUPY = {
    "rozmycie": [1, 2, 3],
    "kolor": [4, 5, 6, 7, 8],
    "kompresja": [9, 10],
    "szum": [11, 12, 13, 14, 15],
    "jasnosc": [16, 17, 18],
    "przestrzenne": [19, 20, 21, 22, 23],
    "ostrosc_kontrast": [24, 25],
}
SIATKA = {"lr": [1e-4, 3e-4, 1e-3], "zanik_wag": [1e-4, 1e-2, 1.0], "dropout": [0.0, 0.3, 0.5, 0.7]}


def wczytaj(sciezka_cech, sciezka_csv):
    dane = np.load(sciezka_cech)
    with open(sciezka_csv, newline="", encoding="utf-8") as plik:
        wiersze = list(csv.DictReader(plik))
    if list(dane["nazwy"]) != [w["dist_img"] for w in wiersze]:
        raise SystemExit("Kolejnosc obrazow w cechach i CSV nie zgadza sie")
    referencje = np.array([w["ref_img"] for w in wiersze])
    typy = np.array([int(w["dist_img"].split("_")[1]) for w in wiersze])
    mos = np.array([float(w["dmos"]) for w in wiersze], dtype=np.float32)
    return dane["cechy"].astype(np.float32), mos, referencje, typy


def podzialy_referencji(referencje, liczba, ziarno):
    unikalne = np.array(sorted(set(referencje)))
    generator = np.random.default_rng(ziarno)
    wynik = []
    for _ in range(liczba):
        kolejnosc = generator.permutation(unikalne)
        n_tren = int(round(0.7 * len(unikalne)))
        n_walid = int(round(0.1 * len(unikalne)))
        wynik.append((set(kolejnosc[:n_tren]), set(kolejnosc[n_tren:n_tren + n_walid]), set(kolejnosc[n_tren + n_walid:])))
    return wynik


def indeksy(referencje, typy, zbior_referencji, dozwolone_typy):
    maska = np.isin(referencje, list(zbior_referencji)) & np.isin(typy, list(dozwolone_typy))
    return np.flatnonzero(maska)


def parametry_modelu(argumenty, ustawienia):
    return Namespace(model=argumenty.model, ukryte=argumenty.ukryte, liczba_siatek=argumenty.liczba_siatek,
                     partia=argumenty.partia, epoki=argumenty.epoki, cierpliwosc=argumenty.cierpliwosc, **ustawienia)


def zapisz_strojenie(wyjscie, argumenty, siatki, wyniki, czesciowe):
    poprawne = [w for w in wyniki if np.isfinite(w["walidacja_srcc"])]
    najlepszy = max(poprawne, key=lambda w: w["walidacja_srcc"]) if poprawne else None
    sciezka = wyjscie.with_suffix(".czesciowe.json") if czesciowe else wyjscie
    with open(sciezka, "w", encoding="utf-8") as plik:
        json.dump({"model": argumenty.model, "ukryte": argumenty.ukryte, "siatka": SIATKA, "siatki": siatki,
                   "podzialy_strojenia": argumenty.podzialy_strojenia, "najlepszy": najlepszy, "wszystkie": wyniki},
                  plik, indent=2)
    if not czesciowe and sciezka.with_suffix(".czesciowe.json").exists():
        sciezka.with_suffix(".czesciowe.json").unlink()
    return najlepszy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cechy", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--tryb", required=True, choices=["strojenie", "ood"])
    parser.add_argument("--model", required=True, choices=["mlp", "mlp_ln", "fastkan", "fastkan_bez_bazy"])
    parser.add_argument("--ukryte", type=int, nargs="+", default=[256, 64])
    parser.add_argument("--liczba_siatek", type=int, default=8)
    parser.add_argument("--partia", type=int, default=128)
    parser.add_argument("--epoki", type=int, default=200)
    parser.add_argument("--cierpliwosc", type=int, default=20)
    parser.add_argument("--liczba_podzialow", type=int, default=10)
    parser.add_argument("--ziarno_podzialow", type=int, default=2000)
    parser.add_argument("--podzialy_strojenia", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--strojenie", default=None)
    parser.add_argument("--siatki", default=None)
    parser.add_argument("--poprzednie", default=None)
    parser.add_argument("--wyjscie", required=True)
    argumenty = parser.parse_args()

    urzadzenie = "cuda" if torch.cuda.is_available() else "cpu"
    cechy, mos, referencje, typy = wczytaj(argumenty.cechy, argumenty.csv)
    if sorted(set(typy)) != list(range(1, 26)) or sorted(t for g in GRUPY.values() for t in g) != list(range(1, 26)):
        raise SystemExit("Typy znieksztalcen nie zgadzaja sie z oczekiwanymi 1-25")
    podzialy = podzialy_referencji(referencje, argumenty.liczba_podzialow, argumenty.ziarno_podzialow)
    wszystkie_typy = set(range(1, 26))
    wyjscie = Path(argumenty.wyjscie)
    wyjscie.parent.mkdir(parents=True, exist_ok=True)

    if argumenty.tryb == "strojenie":
        siatki = json.loads(argumenty.siatki) if argumenty.siatki else [SIATKA]
        wyniki = []
        if argumenty.poprzednie:
            with open(argumenty.poprzednie, encoding="utf-8") as plik:
                poprzednie = json.load(plik)
            if poprzednie["model"] != argumenty.model or poprzednie["ukryte"] != argumenty.ukryte:
                raise SystemExit("Poprzednie strojenie dotyczy innego modelu")
            wyniki = list(poprzednie["wszystkie"])
            siatki = [poprzednie["siatka"]] + siatki
        sprawdzone = {json.dumps(w["ustawienia"], sort_keys=True) for w in wyniki}
        kandydaci = []
        for siatka in siatki[1:] if argumenty.poprzednie else siatki:
            for wartosci in itertools.product(*siatka.values()):
                ustawienia = dict(zip(siatka, wartosci))
                klucz = json.dumps(ustawienia, sort_keys=True)
                if klucz not in sprawdzone:
                    sprawdzone.add(klucz)
                    kandydaci.append(ustawienia)
        for ustawienia in kandydaci:
            walidacyjne = []
            for numer in argumenty.podzialy_strojenia:
                tren, walid, test = podzialy[numer]
                wynik, _ = trenuj_jeden_podzial(
                    cechy, mos, indeksy(referencje, typy, tren, wszystkie_typy), indeksy(referencje, typy, walid, wszystkie_typy),
                    indeksy(referencje, typy, test, wszystkie_typy), parametry_modelu(argumenty, ustawienia),
                    ziarno=numer, urzadzenie=urzadzenie)
                walidacyjne.append(wynik["walidacja"]["srcc"])
            wyniki.append({"ustawienia": ustawienia, "walidacja_srcc": float(np.mean(walidacyjne))})
            print("%s | walidacja SRCC %.4f" % (ustawienia, wyniki[-1]["walidacja_srcc"]), flush=True)
            zapisz_strojenie(wyjscie, argumenty, siatki, wyniki, czesciowe=True)
        najlepszy = zapisz_strojenie(wyjscie, argumenty, siatki, wyniki, czesciowe=False)
        print("NAJLEPSZE:", najlepszy["ustawienia"], "walidacja SRCC %.4f" % najlepszy["walidacja_srcc"])
        return

    with open(argumenty.strojenie, encoding="utf-8") as plik:
        ustawienia = json.load(plik)["najlepszy"]["ustawienia"]
    foldy = [("brak", set())] + [(nazwa, set(t)) for nazwa, t in GRUPY.items()]
    wyniki = []
    for nazwa, pominiete in foldy:
        widziane = wszystkie_typy - pominiete
        for numer, (tren, walid, test) in enumerate(podzialy):
            test_niewidziane = indeksy(referencje, typy, test, pominiete if pominiete else wszystkie_typy)
            test_widziane = indeksy(referencje, typy, test, widziane)
            wynik, _ = trenuj_jeden_podzial(
                cechy, mos, indeksy(referencje, typy, tren, widziane), indeksy(referencje, typy, walid, widziane),
                test_niewidziane, parametry_modelu(argumenty, ustawienia), ziarno=numer, urzadzenie=urzadzenie,
                zewnetrzne={"widziane": (cechy[test_widziane], mos[test_widziane])})
            wynik.update({"pominieta_grupa": nazwa, "podzial": numer,
                          "liczba_tren": int(len(indeksy(referencje, typy, tren, widziane))),
                          "liczba_test_niewidziane": int(len(test_niewidziane))})
            wyniki.append(wynik)
            print("%-16s podzial %d | niewidziane SRCC %.4f | widziane SRCC %.4f | epoka %d | %.1f s" % (
                nazwa, numer, wynik["test"]["srcc"], wynik["zewnetrzne"]["widziane"]["srcc"],
                wynik["najlepsza_epoka"], wynik["czas_treningu_s"]), flush=True)
    with open(wyjscie, "w", encoding="utf-8") as plik:
        json.dump({"argumenty": vars(argumenty), "ustawienia": ustawienia, "grupy": GRUPY, "wyniki": wyniki}, plik, indent=2)


if __name__ == "__main__":
    main()
