set -e
PY=.venv/Scripts/python.exe
CSV=dane/kadid10k/rozpakowane/kadid10k/dmos.csv
SIATKI='[{"lr":[3e-3],"zanik_wag":[1e-4,1e-2,1.0,3.0,10.0],"dropout":[0.0,0.3,0.5,0.7]},{"lr":[1e-4,3e-4,1e-3],"zanik_wag":[3.0,10.0],"dropout":[0.0,0.3,0.5,0.7]}]'
for E in clip_b32 resnet50_v1; do
  O=wyniki/ood_kadid/$E
  R=$O/rozszerzona
  mkdir -p $R
  if [ $E = clip_b32 ]; then D="1498 374"; else D="1925 481"; fi
  for spec in "mlp mlp 256 64" "mlp_dopasowany mlp $D" "fastkan fastkan 256 64"; do
    set -- $spec
    N=$1; M=$2; shift 2
    $PY kod/ood_kadid.py --cechy cechy/kadid10k_$E.npz --csv $CSV --tryb strojenie --model $M --ukryte "$@" \
      --siatki "$SIATKI" --poprzednie $O/strojenie_$N.json --wyjscie $R/strojenie_$N.json > $R/strojenie_$N.log 2>&1
    if $PY -c "import json,sys; a=json.load(open(sys.argv[1]))['najlepszy']['ustawienia']; b=json.load(open(sys.argv[2]))['najlepszy']['ustawienia']; sys.exit(0 if a==b else 1)" $O/strojenie_$N.json $R/strojenie_$N.json; then
      cp $O/$N.json $R/$N.json
      echo "$E $N: bez zmian" >> $R/podsumowanie.txt
    else
      $PY kod/ood_kadid.py --cechy cechy/kadid10k_$E.npz --csv $CSV --tryb ood --model $M --ukryte "$@" \
        --strojenie $R/strojenie_$N.json --wyjscie $R/$N.json > $R/$N.log 2>&1
      echo "$E $N: nowe ustawienia, OOD powtorzone" >> $R/podsumowanie.txt
    fi
  done
done
