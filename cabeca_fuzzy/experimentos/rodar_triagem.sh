#!/usr/bin/env bash
# Triagem dos detectores fuzzy em 40% de ruído (36 datasets de desenvolvimento x 5 sementes), em etapas que retomam.
#   bash rodar_triagem.sh CACHE SAIDA
set -u
CACHE=$1; S=$2
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
etapa () {   # etapa NOME PASTA METODOS [extra]
  mkdir -p "$S/$2"
  for p in 1 2; do
    python fuzzy_conhecidos.py "$CACHE" --saida "$S/$2" --ruido 40 --parte $p/2 --metodos "$3" ${4:-} > "$S/log_$1_$p.txt" 2>&1 &
  done
  wait
  echo "etapa $1: $(ls "$S/$2" | wc -l) arquivos"
}
etapa principal riscos gbm,rf,ftree,exfz,l1b3,l1t5,lrb3,fr2
etapa fbag riscos_fbag fbag
etapa flr_cvx riscos2 flr_ls,flr_tk_k,flr_ls_k,cvx_lr_rcv,cvx_gamfz,cvx_tsk2,cvx_tsk3
