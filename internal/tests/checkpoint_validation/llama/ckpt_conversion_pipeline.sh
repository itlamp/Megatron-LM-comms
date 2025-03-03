#!/bin/bash
# Copyright (C) 2025 Intel Corporation


set -e 
set -o pipefail

# Define directories

if [[ -z "$MEGATRON_LM_ROOT" ]]; then
    MEGATRON_LM_ROOT=$(realpath $(dirname $0)/../../../../)
fi
PYTHONPATH=${MEGATRON_LM_ROOT}:${PYTHONPATH}
cd $MEGATRON_LM_ROOT

RESULT_DIR=${MEGATRON_LM_ROOT}/_results
SRC_MLM_CKPT_DIR=${RESULT_DIR}/checkpoints
HF_CHECKPOINT_DIR=${RESULT_DIR}/hf_checkpoint
CONVERTED_MLM_CKPT_DIR=${RESULT_DIR}/converted_mlm_checkpoint
SRC_CKPT_DIR_ITER_PATH=${SRC_MLM_CKPT_DIR}/iter_0000003

# Delete any existing directory, created during re-runs
rm -rf $RESULT_DIR

# Create a new one
mkdir -p $RESULT_DIR

LOGFILE=$RESULT_DIR/runtime.log

# Redirect all output (stdout and stderr) to log file
exec > >(tee -a "$LOGFILE") 2>&1

echo "checkpoint conversion and validation started at $(date)"

echo "Step 0: Install pre-requisites"
pip install -r $MEGATRON_LM_ROOT/tools/checkpoint/requirements.txt
pip install -r $MEGATRON_LM_ROOT/megatron/core/requirements.txt

echo "Step 1: Train a model, creating checkpoints"
echo "Starting llama pretraining..."
PT_HPU_GPU_MIGRATION=1 \
HL_TOKENIZER_MODEL=/software/data/datasets/red_pajama_1T_llama3tok/llama3_tokenizer/ \
HL_TOKENIZER_TYPE=HuggingFaceTokenizer \
HL_RESULTS_DIR=${RESULT_DIR} \
HL_NUM_LAYERS=2 \
HL_TRANSFORMER_IMPL=transformer_engine \
HL_MICRO_BATCH=1 \
HL_SEQ_LEN=8192 \
HL_GBS=2 \
HL_DATA_FILE_PREFIX=rp1T_llama3tok \
HL_DATA_CACHE_DIR=/qa/llama/dataset_idx/red_pajama_1T_llama3tok \
HL_EXIT_INTERVAL=3 \
HL_LLAMA_MODEL_SIZE=8 \
HL_LLAMA_VER=3.1 \
HL_CKP_ACT=2 \
HL_REDIRECT_LOGS=1 \
HL_DATA_DIR_ROOT=/software/data/datasets/red_pajama_1T_llama3tok \
HL_TP=2 \
HL_PP=2 \
HL_DP=2 \
HL_LOG_INTERVAL=1 \
HL_NUM_NODES=1 \
HL_EVAL_ITERS=2 \
HL_EVAL_INTERVAL=2 \
${MEGATRON_LM_ROOT}/examples/llama/pretrain_llama.sh

echo "Step 2: Converting MLM checkpoint to Hugging Face format..."

# Ensure folder is provided and exists
if [[ -z "$SRC_CKPT_DIR_ITER_PATH" || ! -d "$SRC_CKPT_DIR_ITER_PATH" ]]; then
    echo "Error: Checkpoint iter path $SRC_CKPT_DIR_ITER_PATH is either empty or does not exist." >&2
    exit 1
fi

# Get the basename of the folder
CKPT_ITER_DIR_BASENAME="$(basename "$SRC_CKPT_DIR_ITER_PATH")"
echo "Checkpoint folder basename: $CKPT_ITER_DIR_BASENAME"

PT_HPU_GPU_MIGRATION=1 \
python $MEGATRON_LM_ROOT/tools/checkpoint/convert_mlm_to_hf_checkpoint.py \
--ckpt-dir-name ${CKPT_ITER_DIR_BASENAME} \
--target-params-dtype "bf16" \
--source-model-type "llama3.1" \
--load-path ${SRC_MLM_CKPT_DIR} \
--save-path ${HF_CHECKPOINT_DIR}

echo "Step 3: Converting Hugging Face checkpoint back to MLM format..."

PT_HPU_GPU_MIGRATION=1 \
python $MEGATRON_LM_ROOT/tools/checkpoint/convert.py \
--bf16 \
--model-type GPT \
--loader llama_mistral \
--saver mcore \
--loader-transformer-impl local \
--saver-transformer-impl transformer_engine \
--target-tensor-parallel-size 2 \
--target-pipeline-parallel-size 2 \
--checkpoint-type hf \
--source-margs-file ${HF_CHECKPOINT_DIR}/source_megatron_args.json \
--load-dir ${HF_CHECKPOINT_DIR} \
--save-dir ${CONVERTED_MLM_CKPT_DIR} \
--tokenizer-model ${HF_CHECKPOINT_DIR} \
--model-size llama3-8B

echo "Step 4: Validating checkpoints and metadata..."
python $MEGATRON_LM_ROOT/internal/tests/checkpoint_validation/llama/validate_checkpoint.py \
--src-mlm-ckpt-path "$SRC_MLM_CKPT_DIR" \
--hf-ckpt-path "$HF_CHECKPOINT_DIR" \
--converted-mlm-ckpt-path "$CONVERTED_MLM_CKPT_DIR"

echo "Pipeline completed successfully!"