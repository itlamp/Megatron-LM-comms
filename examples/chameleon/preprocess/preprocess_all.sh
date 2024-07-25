#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

# Common defs
mlm_root=${MEGATRON_LM_ROOT:-}
if [[ -z "$mlm_root" ]]; then
    mlm_root=$(realpath "$(dirname "$0")"/../../../)
fi
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# Red Pajamas
export TOKENIZER_MODEL=/datasets/chameleon/tokenizer/text_tokenizer.json
export RP_PATH=/workdisk/data/red_pajama_1T_jsonl
export OUTPUT_PATH=/datasets/chameleon/rp_chameleon

rp_script=${mlm_root}/examples/chameleon/preprocess/preprocess_rp.sh
chmod +x ${rp_script}
$rp_script

# Laion2B-en-aesthetic
export TOKENIZER_PATH=/datasets/chameleon/tokenizer
export LAION_PATH=/datasets/laion2B-en-aesthetic/webdataset
export OUTPUT_PATH=/datasets/chameleon/laion_chameleon

laion_script=${mlm_root}/examples/chameleon/preprocess/preprocess_laion.sh
chmod +x ${laion_script}
$laion_script

# Obelics
export TOKENIZER_PATH=/datasets/chameleon/tokenizer
export OUTPUT_PATH=/datasets/chameleon/obelics_chameleon
export OBELICS_CACHE_PATH=/datasets/chameleon/obelics_cache

obelics_script=${mlm_root}/examples/chameleon/preprocess/preprocess_obelics.sh
chmod +x ${obelics_script}
$obelics_script
