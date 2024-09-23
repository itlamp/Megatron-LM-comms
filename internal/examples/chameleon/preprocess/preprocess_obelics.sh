#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

#----------------------------------------------
# User configurable env vars section
#----------------------------------------------
mlm_root=${MEGATRON_LM_ROOT}
tokenizer_path=${TOKENIZER_PATH}
output_path=${OUTPUT_PATH}
obelics_cache_path=${OBELICS_CACHE_PATH:-}
total_samples=${TOTAL_SAMPLES:-25000000}                  # default: 25M
n_samples_in_partition=${N_SAMPLES_IN_PARTITION:-1000000} # default 1M
run_stage=${RUN_STAGE:-all}                               # choices: all, create_urls, fetch_images, tokenize, finalize

if [[ -z "$mlm_root" ]]; then
    mlm_root=$(realpath $(dirname $0)/../../../../)
fi

if [[ -z "$tokenizer_path" ]] || [[ -z "$output_path" ]]; then
    echo "Environment variables TOKENIZER_MODEL and OUTPUT_PATH must be configured"
    exit 1
fi

cache_path_arg=""
if [[ ! -z "$obelics_cache_path" ]]; then
  cache_path_arg="--dataset_cache_path $obelics_cache_path"
fi

#----------------------------------------------
# create files with URLs of images to download
# each file contains URLs from ${n_samples_in_partition} samples
#---------------------------------------------
echo "======================================="
echo "++ Create image URL files"
echo "======================================="
if [ "$run_stage" == "all" ] || [ "$run_stage" == "create_urls" ]; then
    cd ${mlm_root}
    for (( i=0; i<${total_samples}; i+=${n_samples_in_partition} ))
    do
        echo "Create image URLS for samples starting from index ${i}, count ${n_samples_in_partition}"
        python -m examples.chameleon.preprocess.obelics.create_image_urls \
          --target_path ${output_path}/urls \
          --start_index ${i} \
          --max_process ${n_samples_in_partition} \
          ${cache_path_arg} --n_workers 2
        echo "Done for index ${i}"
    done
fi

echo "======================================="
echo "++ GET images from URLs"
echo "======================================="
if [ "$run_stage" == "all" ] || [ "$run_stage" == "fetch_images" ]; then
    cd ${mlm_root}/examples/chameleon/preprocess/obelics
    for (( i=0; i<${total_samples}; i+=${n_samples_in_partition} ))
    do
        echo "Get images for samples starting from index ${i}, count ${n_samples_in_partition}"
        bash ./download_images_from_urls.sh \
          ${output_path}/urls/urls_from_${i}_count_${n_samples_in_partition}.csv \
          ${output_path}/images
        echo "Done for index ${i}"
    done
fi

echo "======================================="
echo "++ Tokenize partitions"
echo "======================================="
if [ "$run_stage" == "all" ] || [ "$run_stage" == "tokenize" ]; then
    cd ${mlm_root}
    for (( i=0; i<${total_samples}; i+=${n_samples_in_partition} ))
    do
        # Tokenize to token-ids; use preloaded images
        # Resulting token-ids are stored in an LMDB database
        echo "Tokenize and write to DB from i=$i"
        python -m examples.chameleon.preprocess.obelics.tokenize \
          --db_path ${output_path}/partitions/db_${i} \
          --tokenizer_path ${tokenizer_path} \
          --start_index ${i} \
          --max_process ${n_samples_in_partition} \
          --image_path ${output_path}/images \
          ${cache_path_arg}

        # Read token-ids from LMDB database and write to jsonl files
        echo "Convert from DB to jsonl from i=$i"
        python -m examples.chameleon.preprocess.obelics.convert_db_to_jsonl \
          --db_path ${output_path}/partitions/db_${i} \
          --jsonl_path ${output_path}/partitions/jsonl/samples_${i}.jsonl
    done
fi

echo "======================================="
echo "++ Finalize"
echo "======================================="
if [ "$run_stage" == "all" ] || [ "$run_stage" == "finalize" ]; then
    # merge all jsonl partition files into a single all.jsonl file
    cd ${mlm_root}
    mkdir -p ${output_path}/jsonl
    cat ${output_path}/partitions/jsonl/*.jsonl > ${output_path}/jsonl/all.jsonl

    # binarize for mlm loader the merged all.jsonl file
    mkdir -p ${output_path}/final/
    python $mlm_root/tools/preprocess_data.py \
       --input ${output_path}/jsonl/all.jsonl \
       --output-prefix ${output_path}/final/ \
       --json-keys tokens --binarize-only \
       --tokenizer-type ChameleonTokenizer \
       --tokenizer-model ${tokenizer_path}/text_tokenizer.json \
       --workers 8 --partitions 1

    # move final results to output path
    mv ${output_path}/final/_tokens_document.idx ${output_path}/obelics_text_document.idx
    mv ${output_path}/final/_tokens_document.bin ${output_path}/obelics_text_document.bin

    # cleanup; by default, not removing downloaded images and LMDB partitions
    # rm -rf ${output_path}/images
    # rm -rf ${output_path}/partitions/lmdb
    rm -rf ${output_path}/partitions/jsonl
    rm -rf ${output_path}/final
fi
