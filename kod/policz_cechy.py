import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50


class ZbiorObrazow(Dataset):
    def __init__(self, katalog, nazwy, transformacja):
        self.katalog = Path(katalog)
        self.nazwy = nazwy
        self.transformacja = transformacja

    def __len__(self):
        return len(self.nazwy)

    def __getitem__(self, indeks):
        with Image.open(self.katalog / self.nazwy[indeks]) as obraz:
            return self.transformacja(obraz.convert("RGB"))


def wczytaj_nazwy(sciezka_csv, kolumna):
    with open(sciezka_csv, newline="", encoding="utf-8") as plik:
        return [wiersz[kolumna] for wiersz in csv.DictReader(plik)]


def zbuduj_model(wersja_wag):
    if wersja_wag == "brak":
        model = resnet50(weights=None)
        transformacja = ResNet50_Weights.IMAGENET1K_V1.transforms()
    else:
        wagi = ResNet50_Weights[wersja_wag]
        model = resnet50(weights=wagi)
        transformacja = wagi.transforms()
    model.fc = torch.nn.Identity()
    model.eval()
    for parametr in model.parameters():
        parametr.requires_grad_(False)
    return model, transformacja


class KoderCLIP(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.encode_image(x)


def zbuduj_clip(plik_wag):
    import open_clip

    model, _, transformacja = open_clip.create_model_and_transforms("ViT-B-32", pretrained=plik_wag)
    koder = KoderCLIP(model)
    koder.eval()
    for parametr in koder.parameters():
        parametr.requires_grad_(False)
    return koder, transformacja


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obrazy", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--kolumna", default="image_name")
    parser.add_argument("--wyjscie", required=True)
    parser.add_argument("--wagi", default="IMAGENET1K_V1", choices=["IMAGENET1K_V1", "IMAGENET1K_V2", "brak"])
    parser.add_argument("--ekstraktor", default="resnet50", choices=["resnet50", "clip_vit_b32"])
    parser.add_argument("--plik_wag_clip", default=None)
    parser.add_argument("--partia", type=int, default=64)
    parser.add_argument("--procesy", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    argumenty = parser.parse_args()

    nazwy = wczytaj_nazwy(argumenty.csv, argumenty.kolumna)
    if argumenty.limit > 0:
        nazwy = nazwy[:argumenty.limit]
    brakujace = [n for n in nazwy if not (Path(argumenty.obrazy) / n).is_file()]
    if brakujace:
        raise SystemExit("Brakuje obrazow: %d, np. %s" % (len(brakujace), brakujace[:3]))

    urzadzenie = "cuda" if torch.cuda.is_available() else "cpu"
    if argumenty.ekstraktor == "clip_vit_b32":
        if not argumenty.plik_wag_clip:
            raise SystemExit("Dla clip_vit_b32 podaj --plik_wag_clip")
        model, transformacja = zbuduj_clip(argumenty.plik_wag_clip)
        argumenty.wagi = "clip_vit_b32_openai"
    else:
        model, transformacja = zbuduj_model(argumenty.wagi)
    model.to(urzadzenie)
    print("Urzadzenie:", urzadzenie, "| ekstraktor:", argumenty.ekstraktor, "| wagi:", argumenty.wagi, "| obrazow:", len(nazwy))
    print(transformacja)

    zbior = ZbiorObrazow(argumenty.obrazy, nazwy, transformacja)
    ladowarka = DataLoader(zbior, batch_size=argumenty.partia, shuffle=False,
                           num_workers=argumenty.procesy, persistent_workers=argumenty.procesy > 0)

    wyniki = []
    start = time.time()
    with torch.inference_mode():
        for numer, partia in enumerate(ladowarka, 1):
            wyniki.append(model(partia.to(urzadzenie)).cpu().numpy().astype(np.float32))
            if numer % 20 == 0:
                print("Partii:", numer, "z", len(ladowarka), "| minut:", round((time.time() - start) / 60, 1), flush=True)

    cechy = np.concatenate(wyniki, axis=0)
    if not np.isfinite(cechy).all():
        raise SystemExit("W cechach sa wartosci NaN lub inf")
    wyjscie = Path(argumenty.wyjscie)
    wyjscie.parent.mkdir(parents=True, exist_ok=True)
    np.savez(wyjscie, nazwy=np.array(nazwy), cechy=cechy, wagi=np.array(argumenty.wagi))
    print("Zapisano:", wyjscie, "ksztalt:", cechy.shape, "srednia:", float(cechy.mean()), "czas s:", round(time.time() - start, 1))


if __name__ == "__main__":
    main()
