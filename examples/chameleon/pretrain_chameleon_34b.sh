#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company

# ----------------------------------------------------------------------------
# chameleon-34b configuration
# ----------------------------------------------------------------------------

# below example shows the usage of path and need to use valid paths in actual run
# required paths should be accessible from all nodes in multinode run

# cuda specific
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# chameleon data configuration
export HL_TOKENIZER_MODEL=/datasets/chameleon/tokenizer/text_tokenizer.json
export HL_MIXED_DATA_PATH="12 /datasets/chameleon/rp_chameleon/rp_chameleon_text_document 100 /datasets/chameleon/obelics_40m_chameleon/obelics_40m_tokens_document"
export HL_DATA_CACHE_DIR=out/dataset_cache
export HL_SHUFFLE_EACH_EPOCH=1

# scaling configuration
export HL_DP=1
export HL_TP=8
export HL_PP=1
export HL_DEVICES_PER_NODE=$(($HL_DP*HL_TP*HL_PP))
export HL_MICRO_BATCH=1
export HL_SEQ_PARALLEL=0
export HL_CKP_ACT=1
export HL_DISTRIBUTED_TIMEOUT_MINUTES=30   # default=10min. increased when required for initial dataset preprocess

# output path configuration
export HL_RESULTS_DIR=out/results

# model configuration: 34b
export HL_NUM_LAYERS=48                         # must be divisible by PP
export HL_NUM_HEADS=64                          # must be divisible by TP
export HL_NUM_KV_HEADS=8                        # must be divisible by TP
export HL_NUM_HIDDEN=8192
export HL_FFN_HIDDEN_SIZE=22016
export HL_SEQ_LEN=4096
export HL_NORM_POST_SUB_BLOCK=1                 # Used for the 34B, not used for the 7B

# training regime
export HL_GLOBAL_BATCH=3072                   # 3*2^22 tokens = 3*2^22 / 4096 seq = 3072 samples
export HL_TRAIN_ITERS=731150                  # 9.2T tokens / 3*2^22 gbs
export HL_OPTIMIZER=adam                      # adam implemented by FusedAdam which implements adamw
export HL_DROPOUT=0.0
export HL_LR=1.e-4
export HL_MIN_LR=0.0
export HL_LR_WARMUP_ITERS=4000
export HL_ATTENTION_Z_LOSS_COEFF=1e-5
export HL_EXIT_INTERVAL=50000                 # exit after ~5% of full training (full is ~1M steps)

# checkpoint
export HL_SAVE=1
export HL_SAVE_INTERVAL=3000

# eval & logging
export HL_LOG_INTERVAL=10
export HL_EVAL_INTERVAL=1000
export HL_EVAL_ITERS=100

# Run pretrain
script_dir=$(dirname "$0")
pretrain_script="$script_dir/pretrain_chameleon.sh"
now=$(date +%d_%m_%H_%M)
source $pretrain_script 2>&1 | tee ${HL_RESULTS_DIR}/log_$now.txt
