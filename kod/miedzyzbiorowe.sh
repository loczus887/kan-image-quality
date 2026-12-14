PY=.venv/Scripts/python.exe
C="--cechy cechy/koniq10k_resnet50_v1.npz --csv dane/koniq10k/koniq10k_scores.csv --podzialy cechy/podzialy_koniq10k.npz"
Z="--zewnetrzne clive,cechy/clive_resnet50_v1.npz,dane/clive/clive_oceny.csv,image_name,MOS kadid,cechy/kadid10k_resnet50_v1.npz,dane/kadid10k/rozpakowane/kadid10k/dmos.csv,dist_img,dmos"
O=wyniki/miedzyzbiorowe
arg() { $PY -c "
import json;u=json.load(open('$1'))$2['ustawienia'];print('--lr',u['lr'],'--zanik_wag',u['zanik_wag'],'--dropout',u['dropout'])"; }
$PY kod/trenuj.py $C $Z --model mlp $(arg wyniki/strojenie/wybrane.json "['mlp']") --nazwa mlp --katalog_wynikow $O > $O/mlp.log 2>&1
$PY kod/trenuj.py $C $Z --model mlp_ln $(arg wyniki/strojenie/wybrane.json "['mlp_ln']") --nazwa mlp_ln --katalog_wynikow $O > $O/mlp_ln.log 2>&1
$PY kod/trenuj.py $C $Z --model mlp --ukryte 1925 481 $(arg wyniki/seria/mlp_dopasowany_1925.json "['najlepszy']") --nazwa mlp_dopasowany --katalog_wynikow $O > $O/mlp_dopasowany.log 2>&1
$PY kod/trenuj.py $C $Z --model fastkan $(arg wyniki/fastkan_dociag/etap1.json "['najlepszy']") --nazwa fastkan --katalog_wynikow $O > $O/fastkan.log 2>&1
$PY kod/trenuj.py $C $Z --model fastkan_bez_bazy $(arg wyniki/fastkan_bez_bazy/etap1.json "['najlepszy']") --nazwa fastkan_bez_bazy --katalog_wynikow $O > $O/fastkan_bez_bazy.log 2>&1
