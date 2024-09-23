#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

# -----------------------------------------------------------------------------
# Chameleon 7B/34B pretraining script
# Paper: https://arxiv.org/pdf/2405.09818
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Configurable parameters
# -----------------------------------------------------------------------------

# Multi-Node configuration
DEVICES_PER_NODE=${HL_DEVICES_PER_NODE:-8}
NUM_NODES=${HL_NUM_NODES:-1}
MASTER_ADDR=${HL_MASTER_ADDR:-localhost}
MASTER_PORT=${HL_MASTER_PORT:-6000}

# scaling configuration
DP=${HL_DP:-2}
TP=${HL_TP:-2}
PP=${HL_PP:-2}
MICRO_BATCH=${HL_MICRO_BATCH:-1}
SEQ_PARALLEL=${HL_SEQ_PARALLEL:-0}
CKP_ACT=${HL_CKP_ACT:-0}

# output path configuration
OUTPUT_DIR=${HL_RESULTS_DIR:-}
CHECKPOINT_PATH=${HL_CHECKPOINTS_DIR:-}
TENSORBOARD_PATH=${HL_TENSORBOARD_DIR:-}
OUTPUT_DIR_PREFIX=${HL_RESULTS_DIR_PREFIX:-.}           # used only if HL_RESULTS_DIR is not configured
EXPERIMENT_NAME=${HL_EXPERIMENT_NAME:-default}          # used only if HL_RESULTS_DIR is not configured

# model configuration, uses 7B model as default
MODEL_NAME=${HL_MODEL_NAME:-chameleon_7b}
NUM_LAYERS=${HL_NUM_LAYERS:-32}                         # must be divisible by PP
NUM_HEADS=${HL_NUM_HEADS:-32}                           # must be divisible by TP
NUM_KV_HEADS=${HL_NUM_KV_HEADS:-32}                     # must be divisible by TP
HIDDEN=${HL_NUM_HIDDEN:-4096}
FFN_HIDDEN_SIZE=${HL_FFN_HIDDEN_SIZE:-11008}
SEQ_LEN=${HL_SEQ_LEN:-4096}
NORM_POST_SUB_BLOCK=${HL_NORM_POST_SUB_BLOCK:-0}

# training regime, uses 7B model as default
GLOBAL_BATCH=${HL_GLOBAL_BATCH:-2048}                   # 2^23 tokens = 2^23 / 4096 seq = 2048 samples
TRAIN_ITERS=${HL_TRAIN_ITERS:-1096725}                  # 9.2T tokens / 2^23 gbs
OPTIMIZER=${HL_OPTIMIZER:-adam}                         # adam implemented by FusedAdam which implements adamw
DROPOUT=${HL_DROPOUT:-0.1}
LR=${HL_LR:-1.e-4}
MIN_LR=${HL_MIN_LR:-0.0}
LR_WARMUP_ITERS=${HL_LR_WARMUP_ITERS:-4000}
ATTENTION_Z_LOSS_COEFF=${HL_ATTENTION_Z_LOSS_COEFF:-1e-5}

# data configuration
TOKENIZER_MODEL=${HL_TOKENIZER_MODEL:-}
MIXED_DATA_PATH=${HL_MIXED_DATA_PATH:-}
DATA_CACHE_PATH=${HL_DATA_CACHE_DIR:-}
SHUFFLE_EACH_EPOCH=${HL_SHUFFLE_EACH_EPOCH:-1}

# checkpoint
CHECKPOINT_SAVE=${HL_SAVE:-1}
SAVE_INTERVAL=${HL_SAVE_INTERVAL:-1000}

# eval & logging
LOG_INTERVAL=${HL_LOG_INTERVAL:-10}
EVAL_INTERVAL=${HL_EVAL_INTERVAL:-1000}
EVAL_ITERS=${HL_EVAL_ITERS:-100}

# misc
MLM_ROOT=${MEGATRON_LM_ROOT:-$(realpath $(dirname $0)/../../../)}
DISTRIBUTED_TIMEOUT_MINUTES=${HL_DISTRIBUTED_TIMEOUT_MINUTES:-10}   # MLM default = 10 min
EXIT_INTERVAL=${HL_EXIT_INTERVAL:-0}

# -----------------------------------------------------------------------------
# END OF USER CONFIGURATION
# -----------------------------------------------------------------------------

WORLD_SIZE=$(($DEVICES_PER_NODE*$NUM_NODES))

# Generate output path names, in case not explicitly configured
RUNTIME=`date +"%Y%m%d_%H%M"`
if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR=${OUTPUT_DIR_PREFIX}/out/${MODEL_NAME}/${EXP_NAME}_nl${N_LAYERS}_hs${NHIDDEN}_ffn${FFN_HIDDEN_SIZE}_gb${GLOBAL_BATCH}_mb${MICRO_BATCH}_sp${SEQ_PARALLEL}_D${DP}_T${TP}_P${PP}_world${WORLD_SIZE}_${RUNTIME}
fi

if [ -z "$CHECKPOINT_PATH" ]; then
    CHECKPOINT_PATH=$OUTPUT_DIR/checkpoints
fi

if [ -z "$TENSORBOARD_PATH" ]; then
    TENSORBOARD_PATH=$OUTPUT_DIR/tensorboard
fi

mkdir -p ${OUTPUT_DIR}
mkdir -p ${TENSORBOARD_PATH}

# optional args
Argument_DATA_CACHE_PATH=""
if [ ! -z "$DATA_CACHE_PATH" ]; then
    Argument_DATA_CACHE_PATH="--data-cache-path ${DATA_CACHE_PATH}"
fi

Argument_SAVE_CHECKPOINT=""
if [ $CHECKPOINT_SAVE -eq 1 ]; then
    mkdir -p ${CHECKPOINT_PATH}
    Argument_SAVE_CHECKPOINT="--save $CHECKPOINT_PATH --save-interval $SAVE_INTERVAL"
fi

Argument_SEQ_PARALLEL=""
if [ $SEQ_PARALLEL -eq 1 ]; then
    Argument_SEQ_PARALLEL="--sequence-parallel"
fi

Argument_RECOMPUTE_GRANULARITY=""
if [ $CKP_ACT -eq 1 ]; then
    Argument_RECOMPUTE_GRANULARITY="--recompute-granularity=full --recompute-num-layers 1 --recompute-method uniform"
elif [ $CKP_ACT -eq 2 ]; then
    Argument_RECOMPUTE_GRANULARITY="--recompute-granularity=selective"
fi

Argument_NORM_POST_SUB_BLOCK=""
if [ $NORM_POST_SUB_BLOCK -eq 1 ]; then
    Argument_NORM_POST_SUB_BLOCK="--apply-norm-post-sub-block"
fi

Argument_SHUFFLE_EACH_EPOCH=""
if [ $SHUFFLE_EACH_EPOCH -eq 1 ]; then
    Argument_SHUFFLE_EACH_EPOCH="--shuffle-each-epoch-separately"
fi

Argument_EXIT_INTERVAL=""
if [ $EXIT_INTERVAL -ne 0 ]; then
    Argument_EXIT_INTERVAL="--exit-interval $EXIT_INTERVAL"
fi

# Argument groups

DISTRIBUTED_ARGS=(
    --nproc_per_node $DEVICES_PER_NODE
    --nnodes $NUM_NODES
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

GPT_MODEL_ARGS=(
    --num-layers $NUM_LAYERS
    --hidden-size $HIDDEN
    --ffn-hidden-size $FFN_HIDDEN_SIZE
    --num-attention-heads $NUM_HEADS
    --group-query-attention
    --num-query-groups $NUM_KV_HEADS
    --seq-length $SEQ_LEN
    --max-position-embeddings $SEQ_LEN
    --qk-layernorm
    --use-rotary-position-embeddings
    --swiglu
    --no-position-embedding
    --disable-bias-linear
    --normalization RMSNorm
    --untie-embeddings-and-output-weights
    $Argument_NORM_POST_SUB_BLOCK
)

TRAINING_ARGS=(
    --global-batch-size $GLOBAL_BATCH
    --train-iters $TRAIN_ITERS
    --optimizer $OPTIMIZER
    --attention-dropout $DROPOUT
    --hidden-dropout $DROPOUT
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --init-method-std 0.02
    --clip-grad 1.0
    --bf16
    --lr $LR
    --lr-decay-style cosine
    --min-lr $MIN_LR
    --lr-warmup-iters $LR_WARMUP_ITERS
    --attention-z-loss-coeff $ATTENTION_Z_LOSS_COEFF
    --no-bias-dropout-fusion
    --use-mcore-models
    --transformer-impl local
    --use-dist-ckpt
    --auto-detect-ckpt-format
    $Argument_EXIT_INTERVAL
)

SCALING_ARGS=(
    --tensor-model-parallel-size $TP
    --pipeline-model-parallel-size $PP
    --micro-batch-size $MICRO_BATCH
    --use-distributed-optimizer
    $Argument_SEQ_PARALLEL
    $Argument_RECOMPUTE_GRANULARITY
    --distributed-timeout-minutes $DISTRIBUTED_TIMEOUT_MINUTES
)

DATA_ARGS=(
    --tokenizer-type ChameleonTokenizer
    --tokenizer-model $TOKENIZER_MODEL
    --data-path "$MIXED_DATA_PATH"
    $Argument_DATA_CACHE_PATH
    $Argument_SHUFFLE_EACH_EPOCH
    --split 90,5,5
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval $LOG_INTERVAL
    --eval-interval $EVAL_INTERVAL
    --eval-iters $EVAL_ITERS
    --load $CHECKPOINT_PATH
    $Argument_SAVE_CHECKPOINT
    --tensorboard-dir $TENSORBOARD_PATH
    --attention-per-layer-logging
)

set -x

torchrun ${DISTRIBUTED_ARGS[@]} $MLM_ROOT/pretrain_gpt.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${SCALING_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]}
