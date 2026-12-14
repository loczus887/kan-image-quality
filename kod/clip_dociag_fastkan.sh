set -e
PY=.venv/Scripts/python.exe
C="--cechy cechy/koniq10k_clip_b32.npz --csv dane/koniq10k/koniq10k_scores.csv --podzialy cechy/podzialy_koniq10k.npz"
S='{"lr":[0.001,0.003],"zanik_wag":[3.0,10.0],"dropout":[0.3,0.5]}'
O=wyniki/clip/strojenie
for m in fastkan fastkan_bez_bazy; do
$PY kod/tunuj.py $C --model $m --ukryte 256 64 --podzialy_strojenia 2 3 --siatka "$S" --pomin $O/$m.json --wyjscie $O/${m}_rozszerzona.json > $O/${m}_rozszerzona.log 2>&1
done
