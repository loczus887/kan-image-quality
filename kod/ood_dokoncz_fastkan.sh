set -e
PY=.venv/Scripts/python.exe
CSV=dane/kadid10k/rozpakowane/kadid10k/dmos.csv
SIATKI='[{"lr":[3e-3],"zanik_wag":[1e-4,1e-2,1.0,3.0,10.0],"dropout":[0.0,0.3,0.5,0.7]},{"lr":[1e-4,3e-4,1e-3],"zanik_wag":[3.0,10.0],"dropout":[0.0,0.3,0.5,0.7]}]'
E=resnet50_v1
O=wyniki/ood_kadid/$E
R=$O/rozszerzona
$PY kod/ood_kadid.py --cechy cechy/kadid10k_$E.npz --csv $CSV --tryb strojenie --model fastkan --ukryte 256 64 \
  --siatki "$SIATKI" --poprzednie $R/strojenie_fastkan_przerwane.json --wyjscie $R/strojenie_fastkan.json > $R/strojenie_fastkan_dokonczenie.log 2>&1
if $PY -c "import json,sys; a=json.load(open(sys.argv[1]))['najlepszy']['ustawienia']; b=json.load(open(sys.argv[2]))['najlepszy']['ustawienia']; sys.exit(0 if a==b else 1)" $O/strojenie_fastkan.json $R/strojenie_fastkan.json; then
  cp $O/fastkan.json $R/fastkan.json
  echo "$E fastkan: bez zmian" >> $R/podsumowanie.txt
else
  $PY kod/ood_kadid.py --cechy cechy/kadid10k_$E.npz --csv $CSV --tryb ood --model fastkan --ukryte 256 64 \
    --strojenie $R/strojenie_fastkan.json --wyjscie $R/fastkan.json > $R/fastkan.log 2>&1
  echo "$E fastkan: nowe ustawienia, OOD powtorzone" >> $R/podsumowanie.txt
fi
