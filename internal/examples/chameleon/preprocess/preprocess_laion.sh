#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

#----------------------------------------------
# User configurable env vars section
#----------------------------------------------
mlm_root=${MEGATRON_LM_ROOT}
tokenizer_path=${TOKENIZER_PATH}
laion_path=${LAION_PATH}
output_path=${OUTPUT_PATH}

if [[ -z "$mlm_root" ]]; then
    mlm_root=$(realpath $(dirname $0)/../../../../)
fi

if [[ -z "$tokenizer_path" ]] || [[ -z "$laion_path" ]] || [[ -z "$output_path" ]]; then
    echo "Environment variables TOKENIZER_MODEL, LAION_PATH and OUTPUT_PATH must be configured"
    exit 1
fi

#----------------------------------------------
# Tokenize
#----------------------------------------------

# tokenize files to token ids; output in jsonl files
cd ${mlm_root}
python -m examples.chameleon.preprocess.laion.tokenize \
  --input_path ${laion_path} --output_path ${output_path}/jsonl --tokenizer_path ${tokenizer_path}

# merge all jsonl files into a single all.jsonl file
cat ${output_path}/jsonl/*.jsonl > ${output_path}/jsonl/all.jsonl

# binarize for mlm loader the merged all.jsonl file
mkdir -p ${output_path}/final/
python $mlm_root/tools/preprocess_data.py \
   --input ${output_path}/jsonl/all.jsonl \
   --output-prefix ${output_path}/final/ \
   --json-keys tokens \
   --binarize-only \
   --tokenizer-type ChameleonTokenizer \
   --tokenizer-model ${tokenizer_path}/text_tokenizer.json \
   --workers 8 \
   --partitions 1

# move binary results to output path and cleanup
mv ${output_path}/final/_tokens_document.idx ${output_path}/laion_text_document.idx
mv ${output_path}/final/_tokens_document.bin ${output_path}/laion_text_document.bin
rm -rf ${output_path}/final
