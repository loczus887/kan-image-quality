import csv
import json
from pathlib import Path

import numpy as np

from porownaj import poprawka_holma
from statystyka import test_nadeau_bengio

KATALOG = Path(__file__).resolve().parent.parent / "wyniki"
WYJSCIE = KATALOG / "zbiorcze"
STOSUNEK = 0.2 / 0.7
EKSTRAKTORY = [("ResNet50", KATALOG / "miedzyzbiorowe", KATALOG / "statystyka"),
               ("CLIP ViT-B/32", KATALOG / "clip" / "glowne", KATALOG / "clip" / "statystyka")]
MODELE = ["mlp", "mlp_ln", "mlp_dopasowany", "fastkan", "fastkan_bez_bazy"]
ETYKIETY = {"mlp": "MLP", "mlp_ln": "MLP + LayerNorm", "mlp_dopasowany": "MLP dopasowany",
            "fastkan": "FastKAN", "fastkan_bez_bazy": "FastKAN bez bazy"}
ZBIORY = {"koniq": "KonIQ", "clive": "CLIVE", "kadid": "KADID"}
ROZMIARY = [(32, 281), (64, 546), (128, 1040), (256, 1925), (512, 3446)]
ROZMIAR_GLOWNY = 256
GRUPY_OOD = ["brak", "rozmycie", "kolor", "kompresja", "szum", "jasnosc", "przestrzenne", "ostrosc_kontrast"]
NAZWY_GRUP = {"brak": "nic (w obrębie zbioru)", "rozmycie": "rozmycie", "kolor": "kolor", "kompresja": "kompresja",
              "szum": "szum", "jasnosc": "jasność", "przestrzenne": "przestrzenne", "ostrosc_kontrast": "ostrość i kontrast"}


def liczba(x, miejsca=3):
    return ("%.*f" % (miejsca, x)).replace(".", ",")


def roznica(x, miejsca=3):
    return ("%+.*f" % (miejsca, x)).replace(".", ",")


def p_tekst(p):
    return "<0,001" if p < 0.001 else liczba(p, 3)


def wczytaj_json(sciezka):
    with open(sciezka, encoding="utf-8") as plik:
        return json.load(plik)


def wyniki_podzialow(sciezka):
    return sorted(wczytaj_json(sciezka)["wyniki"], key=lambda w: w["podzial"])


def tabela_markdown(naglowek, wiersze):
    linie = ["| " + " | ".join(naglowek) + " |", "|" + "|".join("---" for _ in naglowek) + "|"]
    linie += ["| " + " | ".join(str(k) for k in w) + " |" for w in wiersze]
    return "\n".join(linie)


def zapisz_csv(nazwa, naglowek, wiersze):
    with open(WYJSCIE / nazwa, "w", newline="", encoding="utf-8-sig") as plik:
        zapis = csv.writer(plik, delimiter=";")
        zapis.writerow(naglowek)
        zapis.writerows(wiersze)


def tabela_glowna():
    naglowek = ["Ekstraktor", "Głowica", "Parametry", "lr / zanik wag / dropout", "KonIQ SRCC", "KonIQ PLCC",
                "KonIQ KRCC", "KonIQ RMSE", "CLIVE SRCC", "CLIVE PLCC", "KADID SRCC", "KADID PLCC",
                "Trening [s]", "Wnioskowanie [ms]"]
    wiersze = []
    for nazwa, katalog, _ in EKSTRAKTORY:
        for model in MODELE:
            sciezka = katalog / (model + ".json")
            argumenty = wczytaj_json(sciezka)["argumenty"]
            wyniki = wyniki_podzialow(sciezka)

            def statystyka(pobierz):
                wartosci = np.array([pobierz(w) for w in wyniki])
                return "%s ± %s" % (liczba(wartosci.mean()), liczba(wartosci.std(ddof=1)))

            wiersze.append([
                nazwa, ETYKIETY[model], "{:,}".format(wyniki[0]["parametry"]).replace(",", " "),
                ("%g / %g / %g" % (argumenty["lr"], argumenty["zanik_wag"], argumenty["dropout"])).replace(".", ","),
                statystyka(lambda w: w["test"]["srcc"]), statystyka(lambda w: w["test"]["plcc"]),
                statystyka(lambda w: w["test"]["krcc"]), statystyka(lambda w: w["test"]["rmse"]),
                statystyka(lambda w: w["zewnetrzne"]["clive"]["srcc"]), statystyka(lambda w: w["zewnetrzne"]["clive"]["plcc"]),
                statystyka(lambda w: w["zewnetrzne"]["kadid"]["srcc"]), statystyka(lambda w: w["zewnetrzne"]["kadid"]["plcc"]),
                liczba(np.mean([w["czas_treningu_s"] for w in wyniki]), 1),
                liczba(1000 * np.mean([w["czas_wnioskowania_test_s"] for w in wyniki]), 1)])
    return naglowek, wiersze


def tabela_par():
    naglowek = ["Ekstraktor", "Metryka", "Para (A - B)", "Zbiór", "Różnica A - B", "95% przedział N-B",
                "Wygrane A:B", "p N-B", "p N-B (Holm)"]
    wiersze = []
    for nazwa, _, katalog_statystyki in EKSTRAKTORY:
        raport = wczytaj_json(katalog_statystyki / "statystyka.json")
        for metryka in ["srcc", "plcc"]:
            for w in raport["metryki"][metryka]["pary"]:
                wiersze.append([
                    nazwa, metryka.upper(), "%s - %s" % (ETYKIETY[w["a"]], ETYKIETY[w["b"]]), ZBIORY[w["zbior"]],
                    roznica(w["roznica"]), "[%s; %s]" % tuple(roznica(x) for x in w["przedzial_nadeau_bengio"]),
                    "%d:%d" % (w["wygrane_a"], w["wygrane_b"]), p_tekst(w["p_nadeau_bengio"]),
                    p_tekst(w["p_nadeau_bengio_holm"])])
    return naglowek, wiersze


def tabela_serii():
    katalog = KATALOG / "seria"
    wpisy = []
    for ukryte, dopasowane in ROZMIARY:
        fastkan = wyniki_podzialow(katalog / ("fastkan_h%d.json" % ukryte))
        mlp = wyniki_podzialow(katalog / ("mlp_h%d.json" % ukryte))
        mlp_dop = wyniki_podzialow(katalog / ("mlp_dopasowany_%d.json" % dopasowane))
        srcc = {k: np.array([w["test"]["srcc"] for w in v]) for k, v in
                [("fastkan", fastkan), ("mlp", mlp), ("mlp_dopasowany", mlp_dop)]}
        for odniesienie in ["mlp_dopasowany", "mlp"]:
            roznice = srcc["fastkan"] - srcc[odniesienie]
            _, p, przedzial = test_nadeau_bengio(roznice, STOSUNEK)
            wpisy.append({"ukryte_fastkan": ukryte, "odniesienie": odniesienie,
                          "parametry_fastkan": fastkan[0]["parametry"],
                          "parametry_odniesienia": (mlp_dop if odniesienie == "mlp_dopasowany" else mlp)[0]["parametry"],
                          "srcc_fastkan": float(srcc["fastkan"].mean()), "srcc_odniesienia": float(srcc[odniesienie].mean()),
                          "roznica_fastkan_minus_odniesienie": float(roznice.mean()), "przedzial_nadeau_bengio": przedzial,
                          "wygrane_fastkan": int(np.sum(roznice > 0)), "wygrane_odniesienia": int(np.sum(roznice < 0)),
                          "p_nadeau_bengio": p})
    glowne = {w["a"]: w for w in wczytaj_json(KATALOG / "statystyka" / "statystyka.json")["metryki"]["srcc"]["pary"]
              if w["zbior"] == "koniq" and w["b"] == "fastkan"}
    rodzina = [w for w in wpisy if w["ukryte_fastkan"] != ROZMIAR_GLOWNY]
    for wpis, p_holm in zip(rodzina, poprawka_holma(np.array([w["p_nadeau_bengio"] for w in rodzina]))):
        wpis["p_nadeau_bengio_holm"] = float(p_holm)
        wpis["rodzina"] = "seria"
    for wpis in wpisy:
        if wpis["ukryte_fastkan"] == ROZMIAR_GLOWNY:
            wpis["p_nadeau_bengio_holm"] = glowne[wpis["odniesienie"]]["p_nadeau_bengio_holm"]
            wpis["rodzina"] = "tabela 2"
    with open(WYJSCIE / "seria_nadeau_bengio.json", "w", encoding="utf-8") as plik:
        json.dump({"stosunek": STOSUNEK, "rodzina_holma_serii": len(rodzina), "pary": wpisy}, plik, indent=2)

    naglowek = ["FastKAN ukryte", "Porównanie", "Parametry FastKAN", "Parametry MLP", "SRCC FastKAN", "SRCC MLP",
                "Różnica FastKAN - MLP", "95% przedział N-B", "Wygrane FastKAN:MLP", "p N-B", "p N-B (Holm)"]
    wiersze = [["[%d, %d]" % (w["ukryte_fastkan"], w["ukryte_fastkan"] // 4),
                "MLP dopasowany" if w["odniesienie"] == "mlp_dopasowany" else "MLP tej samej architektury",
                "{:,}".format(w["parametry_fastkan"]).replace(",", " "), "{:,}".format(w["parametry_odniesienia"]).replace(",", " "),
                liczba(w["srcc_fastkan"]), liczba(w["srcc_odniesienia"]), roznica(w["roznica_fastkan_minus_odniesienie"]),
                "[%s; %s]" % tuple(roznica(x) for x in w["przedzial_nadeau_bengio"]),
                "%d:%d" % (w["wygrane_fastkan"], w["wygrane_odniesienia"]), p_tekst(w["p_nadeau_bengio"]),
                p_tekst(w["p_nadeau_bengio_holm"]) + (" (z Tabeli 2)" if w["rodzina"] == "tabela 2" else "")]
               for w in wpisy]
    return naglowek, wiersze


def tabela_ood():
    naglowek = ["Ekstraktor", "Strojenie", "Pominięta grupa", "MLP", "MLP dopasowany", "FastKAN",
                "MLP - FastKAN (p Holm)", "MLP dop. - FastKAN (p Holm)"]
    wiersze = []
    for katalog_ekstraktora, nazwa in [("resnet50_v1", "ResNet50"), ("clip_b32", "CLIP ViT-B/32")]:
        for podkatalog, wersja in [("", "A: 36 ustawień"), ("rozszerzona", "B: 80 ustawień")]:
            analiza = wczytaj_json(KATALOG / "ood_kadid" / katalog_ekstraktora / podkatalog / "analiza.json")
            pary = {(w["grupa"], w["a"]): w for w in analiza["pary"]}
            for grupa in GRUPY_OOD:
                srednie = analiza["srednie"][grupa]
                wiersze.append([nazwa, wersja, NAZWY_GRUP[grupa]] +
                               [liczba(srednie[m]["niewidziane"]) for m in ["mlp", "mlp_dopasowany", "fastkan"]] +
                               ["%s (%s)" % (roznica(pary[(grupa, a)]["roznica"]), p_tekst(pary[(grupa, a)]["p_nadeau_bengio_holm"]))
                                for a in ["mlp", "mlp_dopasowany"]])
    return naglowek, wiersze


def main():
    WYJSCIE.mkdir(parents=True, exist_ok=True)
    tabele = [
        ("1_wyniki_glowne.csv", "Tabela 1. Trening na KonIQ-10k, 10 podziałów, średnia ± odchylenie standardowe. "
         "CLIVE i KADID oceniane w całości (cross-dataset). Czasy: średni trening i wnioskowanie na 2015 obrazach testowych KonIQ.",
         tabela_glowna()),
        ("2_testy_par.csv", "Tabela 2. Porównania par (różnica średnich z 10 podziałów). Test Nadeau-Bengio, poprawka Holma "
         "na 12 porównaniach (4 pary × 3 zbiory) osobno dla każdego ekstraktora i metryki.", tabela_par()),
        ("3_seria_rozmiarow.csv", "Tabela 3. Seria rozmiarów, ResNet50, KonIQ-10k test, 10 podziałów. Test Nadeau-Bengio, "
         "poprawka Holma na 8 porównaniach (4 rozmiary × 2 odniesienia). Rozmiar [256, 64] to te same przebiegi co w Tabeli 2, "
         "więc nie jest testowany drugi raz: podane p pochodzi z Tabeli 2.", tabela_serii()),
        ("4_ood_kadid.csv", "Tabela 4. KADID-10k, pominięta grupa zniekształceń, SRCC na typach niewidzianych w treningu, "
         "średnia z 10 podziałów po obrazach referencyjnych. Poprawka Holma na 16 testach w każdej kombinacji ekstraktora i wersji strojenia.",
         tabela_ood()),
    ]
    tekst = ["# Wyniki zbiorcze", "",
             "Plik wygenerowany przez kod/zbiorcze.py z plików w wyniki/. Nie edytować ręcznie.", ""]
    for plik, opis, (naglowek, wiersze) in tabele:
        zapisz_csv(plik, naglowek, wiersze)
        tekst += ["## " + opis.split(". ", 1)[0], "", opis.split(". ", 1)[1], "", tabela_markdown(naglowek, wiersze), ""]
    with open(WYJSCIE / "tabele.md", "w", encoding="utf-8") as plik:
        plik.write("\n".join(tekst))
    print("\n".join(tekst))


if __name__ == "__main__":
    main()
