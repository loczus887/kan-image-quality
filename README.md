# Sieci KAN w bezreferencyjnej ocenie jakości obrazów

Kod i wyniki do pracy inżynierskiej "Badanie skuteczności zastosowania sieci Kolmogorova-Arnolda (KAN) w bezreferencyjnej ocenie jakości obrazów" (Politechnika Krakowska, Informatyka).

Porównano głowice regresyjne MLP i FastKAN na zamrożonych ekstraktorach cech ResNet50 i CLIP ViT-B/32.

## Zawartość

| Folder | Co w nim jest |
|---|---|
| `kod/` | skrypty Pythona i pliki `.sh` uruchamiające serie eksperymentów |
| `kod/zewnetrzne/fastkan/` | warstwa FastKAN Ziyao Li, bez zmian, licencja Apache 2.0 |
| `wyniki/` | wybrane ustawienia, wyniki z 10 podziałów, testy statystyczne, tabele i wykresy |
| `wyniki/zbiorcze/` | tabele zbiorcze (`tabele.md` i pliki CSV) |

Repozytorium nie zawiera obrazów ze zbiorów danych, wyliczonych cech ani wag modeli.

## Środowisko

Python 3.13, Windows 11, karta NVIDIA z CUDA 12.8. Skrypty `.sh` uruchamia się w Git Bash z głównego folderu repozytorium.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Przed uruchomieniem skryptów aktywuj środowisko:

```powershell
.venv\Scripts\Activate.ps1
```

## Dane

Zbiory trzeba pobrać samodzielnie, zgodnie z ich warunkami:

- KonIQ-10k: http://database.mmsp-kn.de/koniq-10k-database.html
- LIVE In the Wild (CLIVE): https://www.colorado.edu/lab/live/live-wild-image-quality-challenge-database
- KADID-10k: http://database.mmsp-kn.de/kadid-10k-database.html

Baza LIVE In the Wild pochodzi z Laboratory for Image and Video Engineering (LIVE) na University of Texas at Austin.

Oczekiwany układ plików:

```
dane/koniq10k/koniq10k_scores.csv          kolumny image_name, MOS
dane/koniq10k/obrazy/                      obrazy 1024x768
dane/clive/clive_oceny.csv                 kolumny image_name, MOS
dane/clive/rozpakowane/ChallengeDB_release/Images/
dane/kadid10k/rozpakowane/kadid10k/images/
dane/kadid10k/rozpakowane/kadid10k/dmos.csv
```

Plik `clive_oceny.csv` powstał z `AllImages_release.mat` i `AllMOS_release.mat` po pominięciu 7 pierwszych obrazów (treningowych).

## Wagi modeli

- ResNet50 (`IMAGENET1K_V1`) pobiera się sam przez torchvision do folderu `modele/`, gdy ustawiona jest zmienna `TORCH_HOME=modele`.
- CLIP ViT-B/32: plik `open_clip_model.safetensors` z https://huggingface.co/timm/vit_base_patch32_clip_224.openai należy zapisać w `modele/clip/`.

## Kolejność uruchamiania

Uwaga: skrypty zapisują wyniki do `wyniki/`, więc nadpisują pliki z repozytorium.

Polecenia poniżej są dla Git Bash.

### 1. Cechy

ResNet50:

```bash
export TORCH_HOME=modele
python kod/policz_cechy.py --obrazy dane/koniq10k/obrazy --csv dane/koniq10k/koniq10k_scores.csv --wyjscie cechy/koniq10k_resnet50_v1.npz
python kod/policz_cechy.py --obrazy dane/clive/rozpakowane/ChallengeDB_release/Images --csv dane/clive/clive_oceny.csv --wyjscie cechy/clive_resnet50_v1.npz
python kod/policz_cechy.py --obrazy dane/kadid10k/rozpakowane/kadid10k/images --csv dane/kadid10k/rozpakowane/kadid10k/dmos.csv --kolumna dist_img --wyjscie cechy/kadid10k_resnet50_v1.npz
```

CLIP:

```bash
bash kod/cechy_clip.sh
```

### 2. Podziały KonIQ-10k

```bash
python kod/podzialy.py --csv dane/koniq10k/koniq10k_scores.csv --wyjscie cechy/podzialy_koniq10k.npz
```

### 3. Strojenie (ResNet50)

Przykład dla jednej głowicy z podstawową siatką:

```bash
python kod/tunuj.py --cechy cechy/koniq10k_resnet50_v1.npz --csv dane/koniq10k/koniq10k_scores.csv --podzialy cechy/podzialy_koniq10k.npz --model mlp --wyjscie wyniki/strojenie/mlp.json
```

Rozszerzone siatki zapisane są w plikach JSON w `wyniki/strojenie/` (pole `siatka`). Można je podać przez `--siatka`. Wybór najlepszych ustawień:

```bash
python kod/wybierz_najlepsze.py --katalog wyniki/strojenie --wyjscie wyniki/strojenie/wybrane.json
```

Dodatkowe strojenie FastKAN i wariantu bez gałęzi bazowej:

```bash
bash kod/dociag_fastkan.sh
bash kod/ablacja_bez_bazy.sh
```

### 4. Seria rozmiarów

Jedno wywołanie na jeden rozmiar i model, na przykład:

```bash
python kod/seria_rozmiarow.py --cechy cechy/koniq10k_resnet50_v1.npz --csv dane/koniq10k/koniq10k_scores.csv --podzialy cechy/podzialy_koniq10k.npz --model mlp --ukryte 32 8 --nazwa mlp_h32 --katalog_wynikow wyniki/seria
```

### 5. Trening główny i ocena na innych zbiorach

```bash
bash kod/miedzyzbiorowe.sh
bash kod/clip_potok.sh
bash kod/clip_dociag_fastkan.sh
```

### 6. Eksperyment OOD na KADID-10k

```bash
bash kod/ood_potok.sh
python kod/ood_analiza.py --katalog wyniki/ood_kadid/clip_b32 --ekstraktor "CLIP ViT-B/32"
python kod/ood_analiza.py --katalog wyniki/ood_kadid/resnet50_v1 --ekstraktor ResNet50
bash kod/ood_rozszerzona.sh
```

### 7. Testy statystyczne i tabele

```bash
python kod/statystyka.py --katalog wyniki/miedzyzbiorowe --wyjscie wyniki/statystyka
python kod/statystyka.py --katalog wyniki/clip/glowne --wyjscie wyniki/clip/statystyka --ekstraktor "CLIP ViT-B/32"
python kod/zbiorcze.py
```

## Cytowane zbiory i kod

- V. Hosu, H. Lin, T. Sziranyi, D. Saupe, "KonIQ-10k: An Ecologically Valid Database for Deep Learning of Blind Image Quality Assessment", IEEE Transactions on Image Processing, 2020.
- D. Ghadiyaram, A. C. Bovik, "Massive Online Crowdsourced Study of Subjective and Objective Picture Quality", IEEE Transactions on Image Processing, 2016.
- D. Ghadiyaram, A. C. Bovik, "LIVE In the Wild Image Quality Challenge Database", https://www.colorado.edu/lab/live/live-wild-image-quality-challenge-database
- H. Lin, V. Hosu, D. Saupe, "KADID-10k: A Large-scale Artificially Distorted IQA Database", QoMEX, 2019.
- FastKAN: https://github.com/ZiyaoLi/fast-kan
