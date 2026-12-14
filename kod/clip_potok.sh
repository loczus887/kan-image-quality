set -e
PY=.venv/Scripts/python.exe
C="--cechy cechy/koniq10k_clip_b32.npz --csv dane/koniq10k/koniq10k_scores.csv --podzialy cechy/podzialy_koniq10k.npz"
Z="--zewnetrzne clive,cechy/clive_clip_b32.npz,dane/clive/clive_oceny.csv,image_name,MOS kadid,cechy/kadid10k_clip_b32.npz,dane/kadid10k/rozpakowane/kadid10k/dmos.csv,dist_img,dmos"
S='{"lr":[0.0001,0.0003,0.001],"zanik_wag":[0.0001,0.01,1.0],"dropout":[0.0,0.3,0.5,0.7]}'
O=wyniki/clip
mkdir -p $O/strojenie $O/glowne
arg() { $PY -c "
import json;u=json.load(open('$1'))['najlepszy']['ustawienia'];print('--lr',u['lr'],'--zanik_wag',u['zanik_wag'],'--dropout',u['dropout'])"; }
tunuj() { $PY kod/tunuj.py $C --model $1 $2 --podzialy_strojenia 2 3 --siatka "$S" --wyjscie $O/strojenie/$3.json > $O/strojenie/$3.log 2>&1; }
tunuj mlp "--ukryte 256 64" mlp
tunuj mlp_ln "--ukryte 256 64" mlp_ln
tunuj mlp "--ukryte 1498 374" mlp_dopasowany
tunuj fastkan "--ukryte 256 64" fastkan
tunuj fastkan_bez_bazy "--ukryte 256 64" fastkan_bez_bazy
$PY kod/trenuj.py $C $Z --model mlp $(arg $O/strojenie/mlp.json) --nazwa mlp --katalog_wynikow $O/glowne > $O/glowne/mlp.log 2>&1
$PY kod/trenuj.py $C $Z --model mlp_ln $(arg $O/strojenie/mlp_ln.json) --nazwa mlp_ln --katalog_wynikow $O/glowne > $O/glowne/mlp_ln.log 2>&1
$PY kod/trenuj.py $C $Z --model mlp --ukryte 1498 374 $(arg $O/strojenie/mlp_dopasowany.json) --nazwa mlp_dopasowany --katalog_wynikow $O/glowne > $O/glowne/mlp_dopasowany.log 2>&1
$PY kod/trenuj.py $C $Z --model fastkan $(arg $O/strojenie/fastkan.json) --nazwa fastkan --katalog_wynikow $O/glowne > $O/glowne/fastkan.log 2>&1
$PY kod/trenuj.py $C $Z --model fastkan_bez_bazy $(arg $O/strojenie/fastkan_bez_bazy.json) --nazwa fastkan_bez_bazy --katalog_wynikow $O/glowne > $O/glowne/fastkan_bez_bazy.log 2>&1
