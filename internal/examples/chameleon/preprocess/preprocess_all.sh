#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

# Common defs
mlm_root=${MEGATRON_LM_ROOT:-}
if [[ -z "$mlm_root" ]]; then
    mlm_root=$(realpath "$(dirname "$0")"/../../../../)
fi
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# below is an example usage of path, need to use proper path

# Red Pajamas
export TOKENIZER_MODEL=/datasets/chameleon/tokenizer/text_tokenizer.json
export RP_PATH=/workdisk/data/red_pajama_1T_jsonl
export OUTPUT_PATH=/datasets/chameleon/rp_chameleon

${mlm_root}/examples/chameleon/preprocess/preprocess_rp.sh

# Laion2B-en-aesthetic
export TOKENIZER_PATH=/datasets/chameleon/tokenizer
export LAION_PATH=/datasets/laion2B-en-aesthetic/webdataset
export OUTPUT_PATH=/datasets/chameleon/laion_chameleon

${mlm_root}/examples/chameleon/preprocess/preprocess_laion.sh

# Obelics
export TOKENIZER_PATH=/datasets/chameleon/tokenizer
export OUTPUT_PATH=/datasets/chameleon/obelics_chameleon
export OBELICS_CACHE_PATH=/datasets/chameleon/obelics_cache

${mlm_root}/examples/chameleon/preprocess/preprocess_obelics.sh
