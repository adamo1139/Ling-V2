#!/usr/bin/env bash
set -euo pipefail

# Mid-trening Poziomki: ~2,2B tokenów apt4 (PL ~1,0B okna 8192 z niewidzianego HPLT3,
# EN ~0,6B FineWeb-Edu 2025, ABCD/reading/math ~0,6B w 2 renderach), start z merge'a
# poziomka-instruct-2026-09-30-7 (RoPE 640000). Kontekst 8192, 8 GPU: PP8 nierówno
# (3 / 2 / 2 / 2 / 2 / 2 / 2 / 1 = 16 warstw), TP1, DP1. Stałe LR, krótki warmup (świeży Adam).
# Rotacyjne checkpointy wag co 20 kroków w SAVE_CHECKPOINT/non_persistent.
# Megatron przed zapisem zostawia jeden najnowszy katalog; po zapisie są dwa.
# Bez archiwów co 100 kroków; końcowy checkpoint zapisuje się osobno w SAVE_CHECKPOINT.
# RESUME=1 wznawia z najnowszego zapisu (nadal bez stanu Adama i RNG).
# Router: ROUTER_BIAS_UPDATE_RATE=1e-3 po poprawce licznika
# (training/megatron/ROUTER_FIX.md); na nowej maszynie najpierw:
#   bash training/megatron/apply_router_bias_fix.sh
#   python training/megatron/test_router_bias_counts.py -v
# Dane: srodkowy-trening/tokenizuj_miks.py -> DATA_DIR/{pl,en,abcd}_text_document + stats.json.
# Wagi miksu = liczby tokenów części, TRAIN_ITERS = tokeny / (GBS * SEQ), czyli każda
# część przechodzi ~raz. Opis i decyzje: srodkowy-trening/PLAN_miks_2B.md.
#
# Najpierw test wczytania DCP w PP8 i jednego kroku:  TRAIN_ITERS=1 bash run_midtrening_2B.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# RoPE i długość przed source: poziomka_model_args.sh rozwija ${ROTARY_BASE:-84000} przy wczytaniu.
export MAX_POSITION_EMBEDDINGS=8192
# 640000 dla merge'a instruct 2026-09-30-7; Poziomka 5 (topk 4): ROTARY_BASE=84000 MOE_ROUTER_TOPK=4.
export ROTARY_BASE="${ROTARY_BASE:-640000}"
export MOE_ROUTER_TOPK="${MOE_ROUTER_TOPK:-32}"
source "${REPO_DIR}/examples/sft/megatron/poziomka_model_args.sh"

MEGATRON_PATH="${MEGATRON_PATH:-${REPO_DIR}/Megatron-LM-core_v0.13.0}"
DATA_DIR="${DATA_DIR:-/media/nvme_2tb/maked/poziomka_train/miks_2B/megatron}"
LOAD_CHECKPOINT="${LOAD_CHECKPOINT:-/media/nvme_2tb/maked/poziomka_train/poziomka-instruct-2026-09-30-7-dcp}"
SAVE_CHECKPOINT="${SAVE_CHECKPOINT:-/media/nvme_2tb/maked/poziomka_train/poziomka_midtrening_2B_8192}"
SEQ_LENGTH=8192
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"   # 256 x 8192 = 2,1M tokenów na krok, jak pretrening P5-P9
LR="${LR:-3e-4}"
WARMUP_ITERS="${WARMUP_ITERS:-50}"
ROUTER_BIAS_UPDATE_RATE="${ROUTER_BIAS_UPDATE_RATE:-1e-3}"
GPUS=8
LATEST_SAVE_INTERVAL=20
# GPU 0: embedding + dense + 2 MoE; GPU 7: 1 MoE + głowica/loss.
PIPELINE_LAYOUT='Et*3|t*2|t*2|t*2|t*2|t*2|t*2|tL'
# Top-32 przy 8192 tokenach: sam bufor dispatch BF16 zajmuje 1 GiB.
# moe_act zostawia za dużo aktywacji na 24 GB; przeliczamy całe MoE,
# zachowując selective (bez ponownego forward całego attention).
RECOMPUTE_MODULES=(moe layernorm)

[[ " ${POZIOMKA_MODEL_ARGS[*]} " == *" --rotary-base ${ROTARY_BASE} "* ]] || { echo "rotary-base w argumentach != ${ROTARY_BASE}" >&2; exit 1; }
[[ " ${POZIOMKA_MODEL_ARGS[*]} " == *" --moe-router-topk ${MOE_ROUTER_TOPK} "* ]] || { echo "moe-router-topk w argumentach != ${MOE_ROUTER_TOPK}" >&2; exit 1; }
[[ -f "${MEGATRON_PATH}/pretrain_gpt.py" ]] || { echo "Brak Megatrona: ${MEGATRON_PATH}" >&2; exit 1; }
[[ -f "${DATA_DIR}/stats.json" ]] || { echo "Brak ${DATA_DIR}/stats.json (tokenizuj_miks.py)" >&2; exit 1; }

# Wagi = tokeny części; TRAIN_ITERS z sumy (nadpisywalne, np. 1 do testu).
read -r DATA_PATH_ARGS AUTO_ITERS < <(python3 - "${DATA_DIR}" "${GLOBAL_BATCH_SIZE}" "${SEQ_LENGTH}" <<'PY'
import json, sys
d, gbs, seq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cz = json.load(open(f"{d}/stats.json"))["czesci"]
paths = " ".join(f"{c['tokeny']} {d}/{n}_text_document" for n, c in cz.items())
print(paths.replace(" ", ","), sum(c["tokeny"] for c in cz.values()) // (gbs * seq))
PY
)
TRAIN_ITERS="${TRAIN_ITERS:-${AUTO_ITERS}}"
# Megatron wymaga warmup < lr_decay_steps (= TRAIN_ITERS także przy constant); krótkie testy bez warmupu.
if (( WARMUP_ITERS >= TRAIN_ITERS )); then
    echo "WARMUP_ITERS=${WARMUP_ITERS} >= TRAIN_ITERS=${TRAIN_ITERS}: test bez warmupu" >&2
    WARMUP_ITERS=0
fi
IFS=, read -r -a DATA_PATH <<< "${DATA_PATH_ARGS}"
echo "data-path: ${DATA_PATH[*]}"
echo "TRAIN_ITERS=${TRAIN_ITERS} (auto ${AUTO_ITERS}), GBS=${GLOBAL_BATCH_SIZE}, SEQ=${SEQ_LENGTH}, LR=${LR}, router=${ROUTER_BIAS_UPDATE_RATE}, rope=${ROTARY_BASE}, topk=${MOE_ROUTER_TOPK}"

RESUME="${RESUME:-0}"
LOAD_ARGS=(--finetune --no-load-optim --no-load-rng --override-opt_param-scheduler)
if [[ "${RESUME}" == 1 ]]; then
    LOAD_CHECKPOINT="${SAVE_CHECKPOINT}"
    LOAD_ARGS=(--no-load-optim --no-load-rng --override-opt_param-scheduler)
elif [[ -e "${SAVE_CHECKPOINT}" && "${TRAIN_ITERS}" != 1 ]]; then
    echo "Katalog wyjściowy istnieje: ${SAVE_CHECKPOINT} (RESUME=1 albo inny SAVE_CHECKPOINT)" >&2; exit 1
fi

[[ -f "${LOAD_CHECKPOINT}/latest_checkpointed_iteration.txt" || -f "${LOAD_CHECKPOINT}/non_persistent/latest_checkpointed_iteration.txt" ]] || { echo "Brak trackera DCP w ${LOAD_CHECKPOINT} (także non_persistent)" >&2; exit 1; }

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# Ogranicza fragmentację przy zmieniających się rozmiarach buforów MoE.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export NVTE_FLASH_ATTN="${NVTE_FLASH_ATTN:-1}"
export NVTE_FUSED_ATTN="${NVTE_FUSED_ATTN:-0}"
export NVTE_UNFUSED_ATTN="${NVTE_UNFUSED_ATTN:-0}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
case "${OPTIMIZER:-adam}" in
    adam) optimizer_args=(--optimizer adam --use-distributed-optimizer) ;;
    cmuon)
        optimizer_args=(--optimizer cmuon)
        export PYTHONPATH="${REPO_DIR}/training/megatron${PYTHONPATH:+:${PYTHONPATH}}"
        ;;
    *) echo "Nieobsługiwany OPTIMIZER: ${OPTIMIZER}" >&2; exit 1 ;;
esac
export PYTHONPATH="${MEGATRON_PATH}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${SAVE_CHECKPOINT}"
cp "${BASH_SOURCE[0]}" "${SAVE_CHECKPOINT}/"
cp "${DATA_DIR}/stats.json" "${SAVE_CHECKPOINT}/miks_stats.json"

# Jawny podział PP8 uwzględnia embedding i głowicę wyjściową.
torchrun --standalone --nproc_per_node="${GPUS}" "${MEGATRON_PATH}/pretrain_gpt.py" \
    "${POZIOMKA_MODEL_ARGS[@]}" \
    --pipeline-model-parallel-size 8 \
    --pipeline-model-parallel-layout "${PIPELINE_LAYOUT}" \
    --data-path "${DATA_PATH[@]}" --split 9999,1,0 \
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model "${REPO_DIR}/resource/tokenizer/apt4" \
    --seq-length "${SEQ_LENGTH}" --micro-batch-size 1 --global-batch-size "${GLOBAL_BATCH_SIZE}" \
    --train-iters "${TRAIN_ITERS}" --bf16 "${optimizer_args[@]}" \
    --lr "${LR}" --min-lr "${LR}" --lr-decay-style constant --lr-warmup-iters "${WARMUP_ITERS}" \
    --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0 --seed 2026 \
    --moe-router-bias-update-rate "${ROUTER_BIAS_UPDATE_RATE}" \
    --moe-z-loss-coeff 0.0000035 --bias-zero-mean-update \
    --moe-permute-fusion --cross-entropy-loss-fusion --cross-entropy-fusion-impl native \
    --recompute-granularity selective --recompute-modules "${RECOMPUTE_MODULES[@]}" \
    --dataloader-type single --num-workers 2 --eod-mask-loss \
    --no-create-attention-mask-in-dataloader --attention-backend flash \
    --attention-softmax-in-fp32 --no-masked-softmax-fusion \
    --load "${LOAD_CHECKPOINT}" --save "${SAVE_CHECKPOINT}" --ckpt-format torch_dist \
    --no-save-optim --no-save-rng \
    --save-interval "${TRAIN_ITERS}" \
    --non-persistent-save-interval "${LATEST_SAVE_INTERVAL}" --non-persistent-ckpt-type global \
    --eval-interval "${EVAL_INTERVAL:-250}" \
    --eval-iters "${EVAL_ITERS:-2}" --log-interval 1 --log-throughput --no-one-logger \
    --wandb-project "${WANDB_PROJECT:-poziomka}" --wandb-exp-name "${WANDB_NAME:-midtrening_2B_8192_pp8}" \
    "${LOAD_ARGS[@]}" "$@" 2>&1 | tee "${SAVE_CHECKPOINT}/log.txt"
