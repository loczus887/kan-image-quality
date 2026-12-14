import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "zewnetrzne" / "fastkan"))
from fastkan import FastKANLayer


class MLP(nn.Module):
    def __init__(self, wejscie, ukryte, normalizacja_wejscia=False, dropout=0.0):
        super().__init__()
        warstwy = []
        if normalizacja_wejscia:
            warstwy.append(nn.LayerNorm(wejscie))
        poprzednia = wejscie
        for rozmiar in ukryte:
            warstwy.append(nn.Linear(poprzednia, rozmiar))
            warstwy.append(nn.ReLU())
            if dropout > 0:
                warstwy.append(nn.Dropout(dropout))
            poprzednia = rozmiar
        warstwy.append(nn.Linear(poprzednia, 1))
        self.siec = nn.Sequential(*warstwy)

    def forward(self, x):
        return self.siec(x).squeeze(-1)


class GlowicaFastKAN(nn.Module):
    def __init__(self, wejscie, ukryte, liczba_siatek=8, galaz_bazowa=True, dropout=0.0):
        super().__init__()
        wymiary = [wejscie] + list(ukryte) + [1]
        self.warstwy = nn.ModuleList([
            FastKANLayer(we, wy, num_grids=liczba_siatek, use_base_update=galaz_bazowa)
            for we, wy in zip(wymiary[:-1], wymiary[1:])
        ])
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        ostatnia = len(self.warstwy) - 1
        for numer, warstwa in enumerate(self.warstwy):
            x = warstwa(x)
            if numer < ostatnia:
                x = self.dropout(x)
        return x.squeeze(-1)


def zbuduj_glowice(nazwa, wejscie, ukryte, dropout=0.0, liczba_siatek=8):
    if nazwa == "mlp":
        return MLP(wejscie, ukryte, normalizacja_wejscia=False, dropout=dropout)
    if nazwa == "mlp_ln":
        return MLP(wejscie, ukryte, normalizacja_wejscia=True, dropout=dropout)
    if nazwa == "fastkan":
        return GlowicaFastKAN(wejscie, ukryte, liczba_siatek=liczba_siatek, galaz_bazowa=True, dropout=dropout)
    if nazwa == "fastkan_bez_bazy":
        return GlowicaFastKAN(wejscie, ukryte, liczba_siatek=liczba_siatek, galaz_bazowa=False, dropout=dropout)
    raise ValueError("Nieznany model: " + nazwa)


def policz_parametry(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
