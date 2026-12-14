set -e
PY=.venv/Scripts/python.exe
CSV=dane/kadid10k/rozpakowane/kadid10k/dmos.csv
for E in clip_b32 resnet50_v1; do
O=wyniki/ood_kadid/$E
mkdir -p $O
if [ $E = clip_b32 ]; then D="1498 374"; else D="1925 481"; fi
for spec in "mlp mlp 256 64" "mlp_dopasowany mlp $D" "fastkan fastkan 256 64"; do
set -- $spec
N=$1; M=$2; shift 2
$PY kod/ood_kadid.py --cechy cechy/kadid10k_$E.npz --csv $CSV --tryb strojenie --model $M --ukryte $@ --wyjscie $O/strojenie_$N.json > $O/strojenie_$N.log 2>&1
$PY kod/ood_kadid.py --cechy cechy/kadid10k_$E.npz --csv $CSV --tryb ood --model $M --ukryte $@ --strojenie $O/strojenie_$N.json --wyjscie $O/$N.json > $O/$N.log 2>&1
done
done
