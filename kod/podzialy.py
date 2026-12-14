import argparse
import csv
from pathlib import Path

import numpy as np


def zrob_podzialy(liczba_probek, powtorzenia, udzial_treningu, udzial_walidacji, ziarno_bazowe):
    n_tren = int(round(liczba_probek * udzial_treningu))
    n_walid = int(round(liczba_probek * udzial_walidacji))
    treningowe, walidacyjne, testowe = [], [], []
    for powtorzenie in range(powtorzenia):
        generator = np.random.default_rng(ziarno_bazowe + powtorzenie)
        kolejnosc = generator.permutation(liczba_probek)
        treningowe.append(np.sort(kolejnosc[:n_tren]))
        walidacyjne.append(np.sort(kolejnosc[n_tren:n_tren + n_walid]))
        testowe.append(np.sort(kolejnosc[n_tren + n_walid:]))
    return np.stack(treningowe), np.stack(walidacyjne), np.stack(testowe)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--wyjscie", required=True)
    parser.add_argument("--powtorzenia", type=int, default=10)
    parser.add_argument("--trening", type=float, default=0.7)
    parser.add_argument("--walidacja", type=float, default=0.1)
    parser.add_argument("--ziarno", type=int, default=1000)
    argumenty = parser.parse_args()

    with open(argumenty.csv, newline="", encoding="utf-8") as plik:
        nazwy = [wiersz["image_name"] for wiersz in csv.DictReader(plik)]
    tren, walid, test = zrob_podzialy(len(nazwy), argumenty.powtorzenia, argumenty.trening,
                                      argumenty.walidacja, argumenty.ziarno)
    wyjscie = Path(argumenty.wyjscie)
    wyjscie.parent.mkdir(parents=True, exist_ok=True)
    np.savez(wyjscie, nazwy=np.array(nazwy), trening=tren, walidacja=walid, test=test,
             ziarno=np.array(argumenty.ziarno))
    print("Zapisano:", wyjscie, "| trening", tren.shape, "walidacja", walid.shape, "test", test.shape)


if __name__ == "__main__":
    main()
