set -e
export TORCH_HOME=modele
W="--ekstraktor clip_vit_b32 --plik_wag_clip modele/clip/open_clip_model.safetensors"
python kod/policz_cechy.py $W --obrazy dane/koniq10k/obrazy --csv dane/koniq10k/koniq10k_scores.csv --wyjscie cechy/koniq10k_clip_b32.npz
python kod/policz_cechy.py $W --obrazy dane/clive/rozpakowane/ChallengeDB_release/Images --csv dane/clive/clive_oceny.csv --wyjscie cechy/clive_clip_b32.npz
python kod/policz_cechy.py $W --obrazy dane/kadid10k/rozpakowane/kadid10k/images --csv dane/kadid10k/rozpakowane/kadid10k/dmos.csv --kolumna dist_img --wyjscie cechy/kadid10k_clip_b32.npz
