import argparse
import json
from pathlib import Path


def wczytaj(sciezka):
    with open(sciezka, encoding="utf-8") as plik:
        return json.load(plik)["wszystkie"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--katalog", required=True)
    parser.add_argument("--modele", nargs="+", default=["mlp", "mlp_ln", "fastkan"])
    parser.add_argument("--wyjscie", required=True)
    argumenty = parser.parse_args()

    katalog = Path(argumenty.katalog)
    wybrane = {}
    for model in argumenty.modele:
        wszystkie = []
        for plik in [katalog / (model + ".json"), katalog / (model + "_rozszerzona.json"),
                     katalog / (model + "_rozszerzona2.json")]:
            if plik.exists():
                wszystkie += wczytaj(plik)
        wszystkie.sort(key=lambda w: -w["walidacja_srcc"])
        najlepszy = wszystkie[0]
        wartosci = {}
        for wpis in wszystkie:
            for klucz, wartosc in wpis["ustawienia"].items():
                wartosci.setdefault(klucz, set()).add(wartosc)
        na_brzegu = [klucz for klucz, wartosc in najlepszy["ustawienia"].items()
                     if wartosc in (min(wartosci[klucz]), max(wartosci[klucz]))]
        wybrane[model] = {"ustawienia": najlepszy["ustawienia"], "walidacja_srcc": najlepszy["walidacja_srcc"],
                          "liczba_sprawdzonych": len(wszystkie), "na_brzegu_siatki": na_brzegu}
        print("== %s (%d ustawien)" % (model, len(wszystkie)))
        for wpis in wszystkie[:5]:
            print("  ", wpis["ustawienia"], "%.4f" % wpis["walidacja_srcc"])
        print("   najlepsze na brzegu siatki:", na_brzegu if na_brzegu else "nie")
    with open(argumenty.wyjscie, "w", encoding="utf-8") as plik:
        json.dump(wybrane, plik, indent=2)


if __name__ == "__main__":
    main()
