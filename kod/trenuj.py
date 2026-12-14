import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch import nn

from modele import policz_parametry, zbuduj_glowice


def metryki(przewidziane, prawdziwe):
    return {
        "srcc": float(spearmanr(przewidziane, prawdziwe)[0]),
        "plcc": float(pearsonr(przewidziane, prawdziwe)[0]),
        "krcc": float(kendalltau(przewidziane, prawdziwe)[0]),
        "rmse": float(np.sqrt(np.mean((przewidziane - prawdziwe) ** 2))),
    }


def przewiduj(model, x, rozmiar_partii=2048):
    model.eval()
    wyniki = []
    with torch.inference_mode():
        for poczatek in range(0, len(x), rozmiar_partii):
            wyniki.append(model(x[poczatek:poczatek + rozmiar_partii]))
    return torch.cat(wyniki).cpu().numpy()


def trenuj_jeden_podzial(cechy, mos, tren, walid, test, argumenty, ziarno, urzadzenie, zewnetrzne=None):
    torch.manual_seed(ziarno)
    np.random.seed(ziarno)
    srednia = cechy[tren].mean(axis=0)
    odchylenie = cechy[tren].std(axis=0) + 1e-6
    mos_srednia = float(mos[tren].mean())
    mos_odchylenie = float(mos[tren].std())

    x = torch.tensor((cechy - srednia) / odchylenie, dtype=torch.float32, device=urzadzenie)
    y = torch.tensor((mos - mos_srednia) / mos_odchylenie, dtype=torch.float32, device=urzadzenie)
    indeksy_tren = torch.tensor(tren, device=urzadzenie)

    model = zbuduj_glowice(argumenty.model, cechy.shape[1], argumenty.ukryte, argumenty.dropout, argumenty.liczba_siatek).to(urzadzenie)
    optymalizator = torch.optim.AdamW(model.parameters(), lr=argumenty.lr, weight_decay=argumenty.zanik_wag)
    strata = nn.MSELoss()

    najlepszy_wynik = -np.inf
    najlepszy_stan = None
    najlepsza_epoka = 0
    start = time.time()
    for epoka in range(1, argumenty.epoki + 1):
        model.train()
        kolejnosc = indeksy_tren[torch.randperm(len(indeksy_tren), device=urzadzenie)]
        for poczatek in range(0, len(kolejnosc), argumenty.partia):
            partia = kolejnosc[poczatek:poczatek + argumenty.partia]
            if len(partia) < 2:
                continue
            optymalizator.zero_grad(set_to_none=True)
            strata(model(x[partia]), y[partia]).backward()
            optymalizator.step()
        przewidziane_walid = przewiduj(model, x[walid])
        wynik = spearmanr(przewidziane_walid, mos[walid])[0]
        if wynik > najlepszy_wynik:
            najlepszy_wynik = float(wynik)
            najlepszy_stan = copy.deepcopy(model.state_dict())
            najlepsza_epoka = epoka
        elif epoka - najlepsza_epoka >= argumenty.cierpliwosc:
            break
    czas_treningu = time.time() - start

    model.load_state_dict(najlepszy_stan)
    if urzadzenie == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    przewidziane_test = przewiduj(model, x[test]) * mos_odchylenie + mos_srednia
    if urzadzenie == "cuda":
        torch.cuda.synchronize()
    czas_wnioskowania = time.time() - start
    przewidziane_walid = przewiduj(model, x[walid]) * mos_odchylenie + mos_srednia

    wyniki_zewnetrzne = {}
    for nazwa_zbioru, (cechy_zewnetrzne, mos_zewnetrzne) in (zewnetrzne or {}).items():
        x_zewnetrzne = torch.tensor((cechy_zewnetrzne - srednia) / odchylenie, dtype=torch.float32, device=urzadzenie)
        przewidziane_zewnetrzne = przewiduj(model, x_zewnetrzne)
        wyniki_zewnetrzne[nazwa_zbioru] = {
            k: v for k, v in metryki(przewidziane_zewnetrzne, mos_zewnetrzne).items() if k != "rmse"}

    return {
        "zewnetrzne": wyniki_zewnetrzne,
        "test": metryki(przewidziane_test, mos[test]),
        "walidacja": metryki(przewidziane_walid, mos[walid]),
        "najlepsza_epoka": najlepsza_epoka,
        "przetrenowane_epoki": epoka,
        "czas_treningu_s": czas_treningu,
        "czas_wnioskowania_test_s": czas_wnioskowania,
        "parametry": policz_parametry(model),
    }, przewidziane_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cechy", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--podzialy", required=True)
    parser.add_argument("--model", required=True, choices=["mlp", "mlp_ln", "fastkan", "fastkan_bez_bazy"])
    parser.add_argument("--ukryte", type=int, nargs="+", default=[256, 64])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--liczba_siatek", type=int, default=8)
    parser.add_argument("--zanik_wag", type=float, default=1e-4)
    parser.add_argument("--partia", type=int, default=128)
    parser.add_argument("--epoki", type=int, default=200)
    parser.add_argument("--cierpliwosc", type=int, default=20)
    parser.add_argument("--liczba_podzialow", type=int, default=0)
    parser.add_argument("--zewnetrzne", nargs="*", default=[])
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

    zewnetrzne = {}
    for opis in argumenty.zewnetrzne:
        nazwa_zbioru, plik_cech, plik_csv, kolumna_nazw, kolumna_mos = opis.split(",")
        dane_zewn = np.load(plik_cech)
        with open(plik_csv, newline="", encoding="utf-8") as plik:
            wiersze_zewn = list(csv.DictReader(plik))
        if list(dane_zewn["nazwy"]) != [w[kolumna_nazw] for w in wiersze_zewn]:
            raise SystemExit("Kolejnosc obrazow w zbiorze zewnetrznym nie zgadza sie: " + nazwa_zbioru)
        zewnetrzne[nazwa_zbioru] = (dane_zewn["cechy"].astype(np.float32),
                                    np.array([float(w[kolumna_mos]) for w in wiersze_zewn], dtype=np.float32))

    liczba = podzialy["trening"].shape[0]
    if argumenty.liczba_podzialow > 0:
        liczba = min(liczba, argumenty.liczba_podzialow)

    wyniki, predykcje = [], []
    for numer in range(liczba):
        wynik, przewidziane = trenuj_jeden_podzial(
            cechy, mos, podzialy["trening"][numer], podzialy["walidacja"][numer], podzialy["test"][numer],
            argumenty, ziarno=numer, urzadzenie=urzadzenie, zewnetrzne=zewnetrzne)
        wynik["podzial"] = numer
        wyniki.append(wynik)
        predykcje.append(przewidziane)
        print("Podzial %d | test SRCC %.4f PLCC %.4f RMSE %.4f | walid SRCC %.4f | epoka %d/%d | %.1f s | parametry %d" % (
            numer, wynik["test"]["srcc"], wynik["test"]["plcc"], wynik["test"]["rmse"], wynik["walidacja"]["srcc"],
            wynik["najlepsza_epoka"], wynik["przetrenowane_epoki"], wynik["czas_treningu_s"], wynik["parametry"]),
            flush=True)

    katalog = Path(argumenty.katalog_wynikow)
    katalog.mkdir(parents=True, exist_ok=True)
    with open(katalog / (argumenty.nazwa + ".json"), "w", encoding="utf-8") as plik:
        json.dump({"argumenty": vars(argumenty), "wyniki": wyniki}, plik, indent=2)
    np.savez(katalog / (argumenty.nazwa + "_predykcje.npz"), test=np.stack(predykcje))
    for klucz in ["srcc", "plcc", "krcc", "rmse"]:
        wartosci = np.array([w["test"][klucz] for w in wyniki])
        print("%s: srednia %.4f, odch. std. %.4f" % (klucz.upper(), wartosci.mean(), wartosci.std(ddof=1) if len(wartosci) > 1 else 0.0))


if __name__ == "__main__":
    main()
