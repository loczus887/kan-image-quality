# Wyniki zbiorcze

Plik wygenerowany przez kod/zbiorcze.py z plików w wyniki/. Nie edytować ręcznie.

## Tabela 1

Trening na KonIQ-10k, 10 podziałów, średnia ± odchylenie standardowe. CLIVE i KADID oceniane w całości (cross-dataset). Czasy: średni trening i wnioskowanie na 2015 obrazach testowych KonIQ.

| Ekstraktor | Głowica | Parametry | lr / zanik wag / dropout | KonIQ SRCC | KonIQ PLCC | KonIQ KRCC | KonIQ RMSE | CLIVE SRCC | CLIVE PLCC | KADID SRCC | KADID PLCC | Trening [s] | Wnioskowanie [ms] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet50 | MLP | 541 057 | 0,0001 / 0,1 / 0,5 | 0,805 ± 0,007 | 0,834 ± 0,007 | 0,614 ± 0,007 | 0,304 ± 0,004 | 0,709 ± 0,008 | 0,736 ± 0,005 | 0,499 ± 0,006 | 0,517 ± 0,008 | 5,3 | 1,3 |
| ResNet50 | MLP + LayerNorm | 545 153 | 0,0001 / 0,0001 / 0,7 | 0,806 ± 0,009 | 0,832 ± 0,007 | 0,614 ± 0,009 | 0,310 ± 0,005 | 0,712 ± 0,007 | 0,735 ± 0,007 | 0,497 ± 0,006 | 0,511 ± 0,006 | 9,0 | 1,8 |
| ResNet50 | MLP dopasowany | 4 871 213 | 0,0001 / 0,1 / 0,5 | 0,805 ± 0,010 | 0,834 ± 0,007 | 0,614 ± 0,009 | 0,305 ± 0,006 | 0,711 ± 0,006 | 0,737 ± 0,003 | 0,491 ± 0,005 | 0,511 ± 0,005 | 21,1 | 17,0 |
| ResNet50 | FastKAN | 4 871 681 | 0,0003 / 1 / 0,5 | 0,790 ± 0,011 | 0,820 ± 0,009 | 0,597 ± 0,011 | 0,334 ± 0,015 | 0,701 ± 0,004 | 0,721 ± 0,004 | 0,479 ± 0,009 | 0,496 ± 0,008 | 48,6 | 29,8 |
| ResNet50 | FastKAN bez bazy | 4 330 624 | 0,0003 / 1 / 0,5 | 0,793 ± 0,013 | 0,818 ± 0,011 | 0,601 ± 0,012 | 0,366 ± 0,042 | 0,687 ± 0,005 | 0,707 ± 0,006 | 0,476 ± 0,008 | 0,502 ± 0,014 | 71,0 | 28,8 |
| CLIP ViT-B/32 | MLP | 147 841 | 0,0003 / 1 / 0,7 | 0,842 ± 0,005 | 0,870 ± 0,005 | 0,655 ± 0,005 | 0,273 ± 0,005 | 0,742 ± 0,004 | 0,777 ± 0,004 | 0,598 ± 0,009 | 0,592 ± 0,006 | 17,2 | 4,2 |
| CLIP ViT-B/32 | MLP + LayerNorm | 148 865 | 0,0003 / 1 / 0,7 | 0,842 ± 0,005 | 0,870 ± 0,005 | 0,655 ± 0,006 | 0,274 ± 0,005 | 0,739 ± 0,005 | 0,773 ± 0,005 | 0,596 ± 0,009 | 0,593 ± 0,006 | 18,7 | 4,3 |
| CLIP ViT-B/32 | MLP dopasowany | 1 329 475 | 0,001 / 0,0001 / 0,7 | 0,842 ± 0,004 | 0,870 ± 0,005 | 0,655 ± 0,004 | 0,274 ± 0,006 | 0,740 ± 0,005 | 0,776 ± 0,006 | 0,604 ± 0,011 | 0,594 ± 0,007 | 10,5 | 2,8 |
| CLIP ViT-B/32 | FastKAN | 1 329 665 | 0,001 / 1 / 0,3 | 0,827 ± 0,006 | 0,858 ± 0,006 | 0,638 ± 0,007 | 0,311 ± 0,022 | 0,736 ± 0,006 | 0,767 ± 0,008 | 0,587 ± 0,012 | 0,576 ± 0,011 | 29,5 | 9,7 |
| CLIP ViT-B/32 | FastKAN bez bazy | 1 181 824 | 0,0003 / 1 / 0,5 | 0,833 ± 0,008 | 0,857 ± 0,008 | 0,646 ± 0,009 | 0,384 ± 0,027 | 0,739 ± 0,003 | 0,750 ± 0,012 | 0,564 ± 0,017 | 0,565 ± 0,012 | 56,3 | 8,9 |

## Tabela 2

Porównania par (różnica średnich z 10 podziałów). Test Nadeau-Bengio, poprawka Holma na 12 porównaniach (4 pary × 3 zbiory) osobno dla każdego ekstraktora i metryki.

| Ekstraktor | Metryka | Para (A - B) | Zbiór | Różnica A - B | 95% przedział N-B | Wygrane A:B | p N-B | p N-B (Holm) |
|---|---|---|---|---|---|---|---|---|
| ResNet50 | SRCC | MLP - FastKAN | KonIQ | +0,016 | [+0,006; +0,025] | 10:0 | 0,005 | 0,053 |
| ResNet50 | SRCC | MLP dopasowany - FastKAN | KonIQ | +0,016 | [+0,004; +0,028] | 10:0 | 0,015 | 0,145 |
| ResNet50 | SRCC | MLP - MLP + LayerNorm | KonIQ | -0,001 | [-0,007; +0,005] | 3:7 | 0,803 | 1,000 |
| ResNet50 | SRCC | FastKAN - FastKAN bez bazy | KonIQ | -0,004 | [-0,015; +0,008] | 3:7 | 0,494 | 1,000 |
| ResNet50 | SRCC | MLP - FastKAN | CLIVE | +0,008 | [-0,002; +0,017] | 9:1 | 0,093 | 0,621 |
| ResNet50 | SRCC | MLP dopasowany - FastKAN | CLIVE | +0,009 | [+0,002; +0,017] | 10:0 | 0,015 | 0,145 |
| ResNet50 | SRCC | MLP - MLP + LayerNorm | CLIVE | -0,003 | [-0,010; +0,004] | 3:7 | 0,384 | 1,000 |
| ResNet50 | SRCC | FastKAN - FastKAN bez bazy | CLIVE | +0,014 | [+0,006; +0,022] | 10:0 | 0,003 | 0,036 |
| ResNet50 | SRCC | MLP - FastKAN | KADID | +0,021 | [+0,003; +0,039] | 10:0 | 0,026 | 0,207 |
| ResNet50 | SRCC | MLP dopasowany - FastKAN | KADID | +0,012 | [-0,002; +0,027] | 7:3 | 0,089 | 0,621 |
| ResNet50 | SRCC | MLP - MLP + LayerNorm | KADID | +0,003 | [-0,009; +0,015] | 7:3 | 0,614 | 1,000 |
| ResNet50 | SRCC | FastKAN - FastKAN bez bazy | KADID | +0,003 | [-0,016; +0,022] | 5:5 | 0,723 | 1,000 |
| ResNet50 | PLCC | MLP - FastKAN | KonIQ | +0,014 | [+0,006; +0,022] | 10:0 | 0,004 | 0,039 |
| ResNet50 | PLCC | MLP dopasowany - FastKAN | KonIQ | +0,014 | [+0,004; +0,023] | 10:0 | 0,011 | 0,087 |
| ResNet50 | PLCC | MLP - MLP + LayerNorm | KonIQ | +0,002 | [-0,001; +0,006] | 9:1 | 0,137 | 0,686 |
| ResNet50 | PLCC | FastKAN - FastKAN bez bazy | KonIQ | +0,002 | [-0,008; +0,012] | 6:4 | 0,654 | 1,000 |
| ResNet50 | PLCC | MLP - FastKAN | CLIVE | +0,015 | [+0,006; +0,023] | 10:0 | 0,004 | 0,039 |
| ResNet50 | PLCC | MLP dopasowany - FastKAN | CLIVE | +0,017 | [+0,009; +0,024] | 10:0 | <0,001 | 0,011 |
| ResNet50 | PLCC | MLP - MLP + LayerNorm | CLIVE | +0,001 | [-0,006; +0,008] | 5:5 | 0,777 | 1,000 |
| ResNet50 | PLCC | FastKAN - FastKAN bez bazy | CLIVE | +0,014 | [+0,005; +0,022] | 10:0 | 0,006 | 0,050 |
| ResNet50 | PLCC | MLP - FastKAN | KADID | +0,021 | [+0,004; +0,037] | 10:0 | 0,020 | 0,137 |
| ResNet50 | PLCC | MLP dopasowany - FastKAN | KADID | +0,015 | [+0,003; +0,027] | 9:1 | 0,022 | 0,137 |
| ResNet50 | PLCC | MLP - MLP + LayerNorm | KADID | +0,006 | [-0,005; +0,017] | 7:3 | 0,266 | 1,000 |
| ResNet50 | PLCC | FastKAN - FastKAN bez bazy | KADID | -0,006 | [-0,026; +0,014] | 2:8 | 0,526 | 1,000 |
| CLIP ViT-B/32 | SRCC | MLP - FastKAN | KonIQ | +0,015 | [+0,011; +0,019] | 10:0 | <0,001 | <0,001 |
| CLIP ViT-B/32 | SRCC | MLP dopasowany - FastKAN | KonIQ | +0,015 | [+0,009; +0,020] | 10:0 | <0,001 | 0,003 |
| CLIP ViT-B/32 | SRCC | MLP - MLP + LayerNorm | KonIQ | +0,000 | [-0,002; +0,003] | 6:4 | 0,863 | 1,000 |
| CLIP ViT-B/32 | SRCC | FastKAN - FastKAN bez bazy | KonIQ | -0,006 | [-0,012; -0,000] | 0:10 | 0,042 | 0,380 |
| CLIP ViT-B/32 | SRCC | MLP - FastKAN | CLIVE | +0,006 | [-0,004; +0,015] | 8:2 | 0,224 | 1,000 |
| CLIP ViT-B/32 | SRCC | MLP dopasowany - FastKAN | CLIVE | +0,003 | [-0,004; +0,010] | 7:3 | 0,321 | 1,000 |
| CLIP ViT-B/32 | SRCC | MLP - MLP + LayerNorm | CLIVE | +0,002 | [-0,001; +0,006] | 9:1 | 0,175 | 1,000 |
| CLIP ViT-B/32 | SRCC | FastKAN - FastKAN bez bazy | CLIVE | -0,003 | [-0,013; +0,008] | 4:6 | 0,609 | 1,000 |
| CLIP ViT-B/32 | SRCC | MLP - FastKAN | KADID | +0,010 | [-0,005; +0,026] | 8:2 | 0,151 | 1,000 |
| CLIP ViT-B/32 | SRCC | MLP dopasowany - FastKAN | KADID | +0,017 | [-0,001; +0,034] | 10:0 | 0,056 | 0,450 |
| CLIP ViT-B/32 | SRCC | MLP - MLP + LayerNorm | KADID | +0,001 | [-0,008; +0,011] | 7:3 | 0,751 | 1,000 |
| CLIP ViT-B/32 | SRCC | FastKAN - FastKAN bez bazy | KADID | +0,023 | [+0,007; +0,039] | 10:0 | 0,009 | 0,091 |
| CLIP ViT-B/32 | PLCC | MLP - FastKAN | KonIQ | +0,012 | [+0,008; +0,017] | 10:0 | <0,001 | 0,002 |
| CLIP ViT-B/32 | PLCC | MLP dopasowany - FastKAN | KonIQ | +0,012 | [+0,005; +0,019] | 10:0 | 0,003 | 0,038 |
| CLIP ViT-B/32 | PLCC | MLP - MLP + LayerNorm | KonIQ | +0,000 | [-0,001; +0,001] | 6:4 | 0,873 | 1,000 |
| CLIP ViT-B/32 | PLCC | FastKAN - FastKAN bez bazy | KonIQ | +0,001 | [-0,005; +0,007] | 6:4 | 0,628 | 1,000 |
| CLIP ViT-B/32 | PLCC | MLP - FastKAN | CLIVE | +0,010 | [-0,003; +0,023] | 9:1 | 0,119 | 0,716 |
| CLIP ViT-B/32 | PLCC | MLP dopasowany - FastKAN | CLIVE | +0,008 | [-0,005; +0,022] | 8:2 | 0,199 | 0,996 |
| CLIP ViT-B/32 | PLCC | MLP - MLP + LayerNorm | CLIVE | +0,004 | [-0,001; +0,010] | 8:2 | 0,096 | 0,697 |
| CLIP ViT-B/32 | PLCC | FastKAN - FastKAN bez bazy | CLIVE | +0,018 | [-0,003; +0,038] | 9:1 | 0,087 | 0,697 |
| CLIP ViT-B/32 | PLCC | MLP - FastKAN | KADID | +0,016 | [-0,002; +0,033] | 10:0 | 0,077 | 0,696 |
| CLIP ViT-B/32 | PLCC | MLP dopasowany - FastKAN | KADID | +0,018 | [+0,002; +0,035] | 10:0 | 0,035 | 0,350 |
| CLIP ViT-B/32 | PLCC | MLP - MLP + LayerNorm | KADID | -0,002 | [-0,011; +0,007] | 3:7 | 0,682 | 1,000 |
| CLIP ViT-B/32 | PLCC | FastKAN - FastKAN bez bazy | KADID | +0,011 | [-0,008; +0,031] | 8:2 | 0,230 | 0,996 |

## Tabela 3

Seria rozmiarów, ResNet50, KonIQ-10k test, 10 podziałów. Test Nadeau-Bengio, poprawka Holma na 8 porównaniach (4 rozmiary × 2 odniesienia). Rozmiar [256, 64] to te same przebiegi co w Tabeli 2, więc nie jest testowany drugi raz: podane p pochodzi z Tabeli 2.

| FastKAN ukryte | Porównanie | Parametry FastKAN | Parametry MLP | SRCC FastKAN | SRCC MLP | Różnica FastKAN - MLP | 95% przedział N-B | Wygrane FastKAN:MLP | p N-B | p N-B (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| [32, 8] | MLP dopasowany | 596 417 | 595 580 | 0,789 | 0,806 | -0,017 | [-0,029; -0,006] | 0:10 | 0,009 | 0,009 |
| [32, 8] | MLP tej samej architektury | 596 417 | 65 841 | 0,789 | 0,802 | -0,013 | [-0,020; -0,007] | 0:10 | 0,001 | 0,005 |
| [64, 16] | MLP dopasowany | 1 193 345 | 1 193 283 | 0,788 | 0,806 | -0,018 | [-0,028; -0,009] | 0:10 | 0,002 | 0,006 |
| [64, 16] | MLP tej samej architektury | 1 193 345 | 132 193 | 0,788 | 0,803 | -0,015 | [-0,021; -0,009] | 0:10 | <0,001 | 0,002 |
| [128, 32] | MLP dopasowany | 2 401 025 | 2 401 881 | 0,784 | 0,804 | -0,021 | [-0,029; -0,013] | 0:10 | <0,001 | 0,002 |
| [128, 32] | MLP tej samej architektury | 2 401 025 | 266 433 | 0,784 | 0,806 | -0,022 | [-0,029; -0,016] | 0:10 | <0,001 | <0,001 |
| [256, 64] | MLP dopasowany | 4 871 681 | 4 871 213 | 0,790 | 0,805 | -0,016 | [-0,028; -0,004] | 0:10 | 0,015 | 0,145 (z Tabeli 2) |
| [256, 64] | MLP tej samej architektury | 4 871 681 | 541 057 | 0,790 | 0,805 | -0,016 | [-0,025; -0,006] | 0:10 | 0,005 | 0,053 (z Tabeli 2) |
| [512, 128] | MLP dopasowany | 10 034 177 | 10 033 031 | 0,792 | 0,804 | -0,013 | [-0,020; -0,006] | 0:10 | 0,003 | 0,006 |
| [512, 128] | MLP tej samej architektury | 10 034 177 | 1 114 881 | 0,792 | 0,807 | -0,015 | [-0,022; -0,008] | 0:10 | <0,001 | 0,004 |

## Tabela 4

KADID-10k, pominięta grupa zniekształceń, SRCC na typach niewidzianych w treningu, średnia z 10 podziałów po obrazach referencyjnych. Poprawka Holma na 16 testach w każdej kombinacji ekstraktora i wersji strojenia.

| Ekstraktor | Strojenie | Pominięta grupa | MLP | MLP dopasowany | FastKAN | MLP - FastKAN (p Holm) | MLP dop. - FastKAN (p Holm) |
|---|---|---|---|---|---|---|---|
| ResNet50 | A: 36 ustawień | nic (w obrębie zbioru) | 0,594 | 0,590 | 0,564 | +0,030 (1,000) | +0,026 (1,000) |
| ResNet50 | A: 36 ustawień | rozmycie | 0,431 | 0,451 | 0,417 | +0,014 (1,000) | +0,034 (1,000) |
| ResNet50 | A: 36 ustawień | kolor | 0,432 | 0,419 | 0,406 | +0,027 (1,000) | +0,013 (1,000) |
| ResNet50 | A: 36 ustawień | kompresja | 0,711 | 0,715 | 0,701 | +0,010 (1,000) | +0,014 (1,000) |
| ResNet50 | A: 36 ustawień | szum | 0,530 | 0,534 | 0,429 | +0,101 (0,840) | +0,105 (0,801) |
| ResNet50 | A: 36 ustawień | jasność | 0,328 | 0,330 | 0,274 | +0,054 (1,000) | +0,056 (1,000) |
| ResNet50 | A: 36 ustawień | przestrzenne | 0,303 | 0,302 | 0,290 | +0,012 (1,000) | +0,011 (1,000) |
| ResNet50 | A: 36 ustawień | ostrość i kontrast | 0,399 | 0,366 | 0,349 | +0,050 (1,000) | +0,017 (1,000) |
| ResNet50 | B: 80 ustawień | nic (w obrębie zbioru) | 0,583 | 0,596 | 0,563 | +0,020 (1,000) | +0,033 (1,000) |
| ResNet50 | B: 80 ustawień | rozmycie | 0,432 | 0,423 | 0,360 | +0,072 (1,000) | +0,063 (1,000) |
| ResNet50 | B: 80 ustawień | kolor | 0,436 | 0,419 | 0,423 | +0,013 (1,000) | -0,004 (1,000) |
| ResNet50 | B: 80 ustawień | kompresja | 0,705 | 0,696 | 0,710 | -0,006 (1,000) | -0,015 (1,000) |
| ResNet50 | B: 80 ustawień | szum | 0,499 | 0,521 | 0,515 | -0,016 (1,000) | +0,006 (1,000) |
| ResNet50 | B: 80 ustawień | jasność | 0,319 | 0,331 | 0,316 | +0,003 (1,000) | +0,015 (1,000) |
| ResNet50 | B: 80 ustawień | przestrzenne | 0,306 | 0,304 | 0,320 | -0,014 (1,000) | -0,017 (1,000) |
| ResNet50 | B: 80 ustawień | ostrość i kontrast | 0,352 | 0,390 | 0,401 | -0,050 (0,644) | -0,011 (1,000) |
| CLIP ViT-B/32 | A: 36 ustawień | nic (w obrębie zbioru) | 0,762 | 0,748 | 0,724 | +0,038 (1,000) | +0,024 (1,000) |
| CLIP ViT-B/32 | A: 36 ustawień | rozmycie | 0,805 | 0,793 | 0,757 | +0,048 (0,203) | +0,036 (0,588) |
| CLIP ViT-B/32 | A: 36 ustawień | kolor | 0,591 | 0,570 | 0,544 | +0,047 (0,370) | +0,025 (1,000) |
| CLIP ViT-B/32 | A: 36 ustawień | kompresja | 0,750 | 0,742 | 0,739 | +0,011 (1,000) | +0,003 (1,000) |
| CLIP ViT-B/32 | A: 36 ustawień | szum | 0,592 | 0,572 | 0,538 | +0,054 (0,211) | +0,034 (1,000) |
| CLIP ViT-B/32 | A: 36 ustawień | jasność | 0,377 | 0,347 | 0,304 | +0,073 (0,203) | +0,043 (1,000) |
| CLIP ViT-B/32 | A: 36 ustawień | przestrzenne | 0,594 | 0,588 | 0,549 | +0,045 (1,000) | +0,039 (1,000) |
| CLIP ViT-B/32 | A: 36 ustawień | ostrość i kontrast | 0,621 | 0,616 | 0,602 | +0,018 (1,000) | +0,013 (1,000) |
| CLIP ViT-B/32 | B: 80 ustawień | nic (w obrębie zbioru) | 0,762 | 0,765 | 0,724 | +0,038 (0,632) | +0,041 (0,632) |
| CLIP ViT-B/32 | B: 80 ustawień | rozmycie | 0,805 | 0,796 | 0,757 | +0,048 (0,165) | +0,039 (0,555) |
| CLIP ViT-B/32 | B: 80 ustawień | kolor | 0,591 | 0,591 | 0,544 | +0,047 (0,285) | +0,046 (0,506) |
| CLIP ViT-B/32 | B: 80 ustawień | kompresja | 0,750 | 0,745 | 0,739 | +0,011 (0,632) | +0,006 (0,644) |
| CLIP ViT-B/32 | B: 80 ustawień | szum | 0,592 | 0,603 | 0,538 | +0,054 (0,166) | +0,065 (0,009) |
| CLIP ViT-B/32 | B: 80 ustawień | jasność | 0,377 | 0,381 | 0,304 | +0,073 (0,165) | +0,077 (0,110) |
| CLIP ViT-B/32 | B: 80 ustawień | przestrzenne | 0,594 | 0,579 | 0,549 | +0,045 (0,632) | +0,030 (0,632) |
| CLIP ViT-B/32 | B: 80 ustawień | ostrość i kontrast | 0,621 | 0,646 | 0,602 | +0,018 (0,632) | +0,044 (0,129) |
