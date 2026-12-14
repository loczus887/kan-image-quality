import os
import struct
import sys
import zlib
from pathlib import Path, PurePosixPath


class PolaczonePliki:
    def __init__(self, sciezki):
        self.pliki = [open(s, "rb") for s in sciezki]
        self.rozmiary = [os.path.getsize(s) for s in sciezki]
        self.poczatki = [sum(self.rozmiary[:i]) for i in range(len(sciezki))]

    def czytaj(self, pozycja, ile):
        wynik = bytearray()
        while ile > 0:
            indeks = max(k for k, p in enumerate(self.poczatki) if p <= pozycja)
            wewnatrz = pozycja - self.poczatki[indeks]
            zostalo = self.rozmiary[indeks] - wewnatrz
            if zostalo <= 0:
                break
            porcja = min(ile, zostalo)
            self.pliki[indeks].seek(wewnatrz)
            wynik += self.pliki[indeks].read(porcja)
            pozycja += porcja
            ile -= porcja
        return bytes(wynik)

    def zamknij(self):
        for plik in self.pliki:
            plik.close()


def wczytaj_katalog_centralny(dane):
    ostatni = len(dane.rozmiary) - 1
    ogon_dlugosc = min(dane.rozmiary[ostatni], 70000)
    ogon_start = dane.poczatki[ostatni] + dane.rozmiary[ostatni] - ogon_dlugosc
    ogon = dane.czytaj(ogon_start, ogon_dlugosc)
    pozycja_eocd = ogon.rfind(b"PK\x05\x06")
    if pozycja_eocd < 0:
        raise ValueError("Brak rekordu konca archiwum")
    (_, nr_dysku, dysk_katalogu, _, liczba_wpisow, rozmiar_katalogu,
     przesuniecie_katalogu, _) = struct.unpack("<IHHHHIIH", ogon[pozycja_eocd:pozycja_eocd + 22])
    if przesuniecie_katalogu == 0xFFFFFFFF or liczba_wpisow == 0xFFFF or rozmiar_katalogu == 0xFFFFFFFF:
        lokator = ogon[pozycja_eocd - 20:pozycja_eocd]
        sygnatura, dysk_z64, przesuniecie_z64, _ = struct.unpack("<IIQI", lokator)
        if sygnatura != 0x07064B50:
            raise ValueError("Brak lokatora ZIP64")
        rekord = dane.czytaj(dane.poczatki[dysk_z64] + przesuniecie_z64, 56)
        (sygnatura, _, _, _, _, dysk_katalogu, _, liczba_wpisow, rozmiar_katalogu,
         przesuniecie_katalogu) = struct.unpack("<IQHHIIQQQQ", rekord)
        if sygnatura != 0x06064B50:
            raise ValueError("Uszkodzony rekord ZIP64")
    surowy = dane.czytaj(dane.poczatki[dysk_katalogu] + przesuniecie_katalogu, rozmiar_katalogu)
    wpisy = []
    pozycja = 0
    for _ in range(liczba_wpisow):
        (sygnatura, _, _, flagi, metoda, _, _, crc, rozmiar_skompr, rozmiar_orig,
         dlugosc_nazwy, dlugosc_extra, dlugosc_komentarza, dysk_start, _, _,
         przesuniecie) = struct.unpack("<IHHHHHHIIIHHHHHII", surowy[pozycja:pozycja + 46])
        if sygnatura != 0x02014B50:
            raise ValueError("Uszkodzony katalog centralny")
        nazwa_bajty = surowy[pozycja + 46:pozycja + 46 + dlugosc_nazwy]
        extra = surowy[pozycja + 46 + dlugosc_nazwy:pozycja + 46 + dlugosc_nazwy + dlugosc_extra]
        indeks = 0
        while indeks + 4 <= len(extra):
            id_pola, rozmiar_pola = struct.unpack("<HH", extra[indeks:indeks + 4])
            pole = extra[indeks + 4:indeks + 4 + rozmiar_pola]
            if id_pola == 1:
                p = 0
                if rozmiar_orig == 0xFFFFFFFF:
                    rozmiar_orig = struct.unpack("<Q", pole[p:p + 8])[0]
                    p += 8
                if rozmiar_skompr == 0xFFFFFFFF:
                    rozmiar_skompr = struct.unpack("<Q", pole[p:p + 8])[0]
                    p += 8
                if przesuniecie == 0xFFFFFFFF:
                    przesuniecie = struct.unpack("<Q", pole[p:p + 8])[0]
                    p += 8
                if dysk_start == 0xFFFF:
                    dysk_start = struct.unpack("<I", pole[p:p + 4])[0]
            indeks += 4 + rozmiar_pola
        try:
            nazwa = nazwa_bajty.decode("utf-8")
        except UnicodeDecodeError:
            nazwa = nazwa_bajty.decode("cp437")
        wpisy.append({
            "nazwa": nazwa,
            "metoda": metoda,
            "crc": crc,
            "rozmiar_skompr": rozmiar_skompr,
            "rozmiar_orig": rozmiar_orig,
            "pozycja": dane.poczatki[dysk_start] + przesuniecie,
        })
        pozycja += 46 + dlugosc_nazwy + dlugosc_extra + dlugosc_komentarza
    return wpisy


def wypakuj(dane, wpis, plik_docelowy):
    naglowek = dane.czytaj(wpis["pozycja"], 30)
    sygnatura = struct.unpack("<I", naglowek[:4])[0]
    if sygnatura != 0x04034B50:
        raise ValueError("Uszkodzony naglowek lokalny: " + wpis["nazwa"])
    dlugosc_nazwy, dlugosc_extra = struct.unpack("<HH", naglowek[26:30])
    pozycja = wpis["pozycja"] + 30 + dlugosc_nazwy + dlugosc_extra
    zostalo = wpis["rozmiar_skompr"]
    dekompresor = zlib.decompressobj(-15) if wpis["metoda"] == 8 else None
    if wpis["metoda"] not in (0, 8):
        raise ValueError("Nieobslugiwana metoda kompresji: %d" % wpis["metoda"])
    suma = 0
    with open(plik_docelowy, "wb") as wyjscie:
        while zostalo > 0:
            porcja = dane.czytaj(pozycja, min(1 << 20, zostalo))
            if not porcja:
                raise ValueError("Przedwczesny koniec danych: " + wpis["nazwa"])
            pozycja += len(porcja)
            zostalo -= len(porcja)
            if dekompresor is not None:
                porcja = dekompresor.decompress(porcja)
            suma = zlib.crc32(porcja, suma)
            wyjscie.write(porcja)
        if dekompresor is not None:
            reszta = dekompresor.flush()
            suma = zlib.crc32(reszta, suma)
            wyjscie.write(reszta)
    return (suma & 0xFFFFFFFF) == wpis["crc"]


def main():
    if len(sys.argv) < 3:
        print("Uzycie: rozpakuj_dzielony_zip.py katalog_docelowy czesc1 [czesc2 ...] (ostatnia to plik .zip)")
        sys.exit(1)
    docelowy = Path(sys.argv[1])
    docelowy.mkdir(parents=True, exist_ok=True)
    dane = PolaczonePliki(sys.argv[2:])
    wpisy = wczytaj_katalog_centralny(dane)
    pliki = [w for w in wpisy if not w["nazwa"].endswith("/")]
    print("Wpisow w archiwum:", len(wpisy), "plikow:", len(pliki))
    uzyte = set()
    bledy = []
    for numer, wpis in enumerate(pliki, 1):
        nazwa = PurePosixPath(wpis["nazwa"].replace("\\", "/")).name
        if not nazwa or nazwa in uzyte:
            bledy.append("nazwa: " + wpis["nazwa"])
            continue
        uzyte.add(nazwa)
        if not wypakuj(dane, wpis, docelowy / nazwa):
            bledy.append("crc: " + wpis["nazwa"])
        if numer % 1000 == 0:
            print("Wypakowano", numer, "z", len(pliki), flush=True)
    dane.zamknij()
    print("Gotowe. Wypakowano:", len(uzyte), "Bledy:", len(bledy))
    for b in bledy[:20]:
        print(" ", b)
    sys.exit(0 if not bledy else 2)


if __name__ == "__main__":
    main()
