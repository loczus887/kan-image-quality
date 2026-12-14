set -e
PY=.venv/Scripts/python.exe
C="--cechy cechy/koniq10k_resnet50_v1.npz --csv dane/koniq10k/koniq10k_scores.csv --podzialy cechy/podzialy_koniq10k.npz"
O=wyniki/fastkan_bez_bazy
$PY kod/tunuj.py $C --model fastkan_bez_bazy --podzialy_strojenia 2 3 --siatka '{"lr":[0.0001,0.0003,0.001],"zanik_wag":[1.0,3.0,10.0],"dropout":[0.3,0.5,0.7]}' --wyjscie $O/etap1.json > $O/etap1.log 2>&1
B=$($PY -c "
import json;u=json.load(open('$O/etap1.json'))['najlepszy']['ustawienia'];print('{\"lr\":[%s],\"zanik_wag\":[%s],\"dropout\":[%s]}'%(u['lr'],u['zanik_wag'],u['dropout']))")
for g in 4 8 16; do
$PY kod/tunuj.py $C --model fastkan_bez_bazy --liczba_siatek $g --podzialy_strojenia 2 3 --siatka "$B" --wyjscie $O/etap2_siatki$g.json > $O/etap2_siatki$g.log 2>&1
done
G=$($PY -c "
import json
w={g:json.load(open('$O/etap2_siatki%d.json'%g))['najlepszy']['walidacja_srcc'] for g in (4,8,16)}
print(max(w,key=w.get))")
ARGS=$($PY -c "
import json;u=json.load(open('$O/etap1.json'))['najlepszy']['ustawienia'];print('--lr',u['lr'],'--zanik_wag',u['zanik_wag'],'--dropout',u['dropout'])")
echo "wybrane siatki RBF: $G; ustawienia: $ARGS" > $O/wybor.txt
$PY kod/trenuj.py $C --model fastkan_bez_bazy $ARGS --liczba_siatek $G --nazwa fastkan_bez_bazy --katalog_wynikow $O > $O/etap3.log 2>&1
