#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

#----------------------------------------------
# User configurable env vars section
#----------------------------------------------
mlm_root=${MEGATRON_LM_ROOT}
tokenizer_model=${TOKENIZER_MODEL}
rp_path=${RP_PATH}
output_path=${OUTPUT_PATH}
n_workers=${N_WORKERS:-64}
n_parts=${N_PARTS:-64}
process_cc_year=${PROCESS_CC_YEAR:-all}

if [[ -z "$mlm_root" ]]; then
    mlm_root=$(realpath $(dirname $0)/../../../../)
fi

if [[ -z "$tokenizer_model" ]] || [[ -z "$rp_path" ]] || [[ -z "$output_path" ]]; then
    echo "Environment variables TOKENIZER_MODEL, RP_PATH and OUTPUT_PATH must be configured"
    exit 1
fi

#----------------------------------------------
# Do tokenize
#----------------------------------------------
script=$mlm_root/tools/preprocess_data.py

echo "Processing arxiv"
python ${script} --input ${rp_path}/arxiv/arxiv --output-prefix ${output_path}/arxiv/ \
--tokenizer-type ChameleonTokenizer --tokenizer-model ${tokenizer_model} --workers ${n_workers} \
--partitions ${n_parts} --read-only-input-path
mv ${output_path}/arxiv/_text_document.bin ${output_path}/arxiv/arxiv_text_document.bin
mv ${output_path}/arxiv/_text_document.idx ${output_path}/arxiv/arxiv_text_document.idx
echo "Processing arxiv - done"

echo "Processing c4"
python ${script} --input ${rp_path}/c4/c4 --output-prefix ${output_path}/c4/ \
--tokenizer-type ChameleonTokenizer --tokenizer-model ${tokenizer_model} --workers ${n_workers} \
--partitions ${n_parts} --read-only-input-path
mv ${output_path}/c4/_text_document.bin ${output_path}/c4/c4_text_document.bin
mv ${output_path}/c4/_text_document.idx ${output_path}/c4/c4_text_document.idx
echo "Processing c4 - done"

echo "Processing github"
python ${script} --input ${rp_path}/github/filtered --output-prefix ${output_path}/github/ \
--tokenizer-type ChameleonTokenizer --tokenizer-model ${tokenizer_model} --workers ${n_workers} \
--partitions ${n_parts} --read-only-input-path
mv ${output_path}/github/_text_document.bin ${output_path}/github/github_text_document.bin
mv ${output_path}/github/_text_document.idx ${output_path}/github/github_text_document.idx
echo "Processing github - done"

echo "Processing stackexchange"
python ${script} --input ${rp_path}/stackexchange/stackexchange --output-prefix ${output_path}/stackexchange/ \
--tokenizer-type ChameleonTokenizer --tokenizer-model ${tokenizer_model} --workers ${n_workers} \
--partitions ${n_parts} --read-only-input-path
mv ${output_path}/stackexchange/_text_document.bin ${output_path}/stackexchange/stackexchange_text_document.bin
mv ${output_path}/stackexchange/_text_document.idx ${output_path}/stackexchange/stackexchange_text_document.idx
echo "Processing stackexchange - done"

echo "Processing wikipedia"
python ${script} --input ${rp_path}/wikipedia/wiki --output-prefix ${output_path}/wikipedia/ \
--tokenizer-type ChameleonTokenizer --tokenizer-model ${tokenizer_model} --workers ${n_workers} \
--partitions ${n_parts} --read-only-input-path
mv ${output_path}/wikipedia/_text_document.bin ${output_path}/wikipedia/wikipedia_text_document.bin
mv ${output_path}/wikipedia/_text_document.idx ${output_path}/wikipedia/wikipedia_text_document.idx
echo "Processing wikipedia -- done"

# Iterate over all .jsonl.zst files in all subdirectories
echo "Processing common_crawl"
rp_cc_path=${rp_path}/common_crawl
extract_out_base_path=${output_path}/common_crawl/cc_temp_${process_cc_year}

find "$rp_cc_path" -type f -name "*.jsonl.zst" | while read -r FILE; do
    filename=$(basename "$FILE")
    date_name=$(basename "$(dirname "$FILE")")

    # Only handle process_cc_year
    if [ $process_cc_year == "all" ] || [[ $date_name == $process_cc_year* ]]; then
        echo "Handling $date_name for $filename"
    else
        echo "Skipping $date_name"
        continue
    fi

    # Extraction paths
    extract_out_path=${extract_out_base_path}/${date_name}
    extracted_jsonl_filename="${filename%.zst}"
    extracted_jsonl_prefix="${filename%%.*}"
    extracted_jsonl_fullname=${extract_out_path}/${extracted_jsonl_filename}
    mkdir -p ${extract_out_path}

    # Preprocessing paths
    pp_out_path=${output_path}/common_crawl/${date_name}/${extracted_jsonl_prefix}
    pp_out_final_idx_filename=${pp_out_path}/${extracted_jsonl_prefix}_text_document.idx
    mkdir -p ${pp_out_path}

    # if final idx file exists, nothing else to do for this zst
    if [ -f "$pp_out_final_idx_filename" ]; then
        echo "Skipping preprocess of $FILE, final idx $pp_out_final_idx_filename exists"
    else
        # Extract required?
        if [ -f "$extracted_jsonl_fullname" ]; then
            echo "Skipping extract of $extracted_jsonl_fullname, extracted file already exists"
        else
            echo "Extracting $FILE to $extracted_jsonl_fullname"
            zstd -d "$FILE" --output-dir-flat "$extract_out_path"
        fi

        # Preprocess extracted json
        echo "Preprocess $extracted_jsonl_filename to ${pp_out_path}"
        python ${script} --input ${extracted_jsonl_fullname} --output-prefix ${pp_out_path}/ \
        --tokenizer-type ChameleonTokenizer --tokenizer-model ${tokenizer_model} --workers ${n_workers} \
        --partitions ${n_parts} --read-only-input-path

        # rename bin and idx final files
        mv ${pp_out_path}/_text_document.idx ${pp_out_path}/${extracted_jsonl_prefix}_text_document.idx
        mv ${pp_out_path}/_text_document.bin ${pp_out_path}/${extracted_jsonl_prefix}_text_document.bin

        # remove interim bin files
        rm ${pp_out_path}/input_*
        rm ${pp_out_path}/output_*

        # delete extracted zst file
        rm ${extracted_jsonl_fullname}
    fi
done

#----------------------------------------------
# Merge all files
#----------------------------------------------
merge_script=$mlm_root/tools/merge_datasets.py
all_tokenized=${output_path}/all_tokenized/
mkdir -p ${all_tokenized}

# MERGE common_crawl files
cc_folders=("2019-30" "2020-05" "2021-04" "2022-05" "2023-06")
for date_name in "${cc_folders[@]}"
do
    echo "$date_name"
    tokenized=${output_path}/tokenized_cc_${date_name}/
    mkdir -p ${tokenized}
    find "$output_path/common_crawl/$date_name" -type f -name "*.idx" -exec cp {} "$tokenized" \;
    find "$output_path/common_crawl/$date_name" -type f -name "*.bin" -exec cp {} "$tokenized" \;
    python ${merge_script} --input ${tokenized} --output-prefix ${all_tokenized}/cc_${date_name}
    rm -rf ${tokenized}
done

mv ${output_path}/arxiv/arxiv_* ${all_tokenized}/.
mv ${output_path}/c4/c4_* ${all_tokenized}/.
mv ${output_path}/github/github_* ${all_tokenized}/.
mv ${output_path}/stackexchange/stackexchange_* ${all_tokenized}/.
mv ${output_path}/wikipedia/wikipedia_* ${all_tokenized}/.

# MERGE all files
echo "Merging all pieces into a single bin/idx "
final=${output_path}/final/
mkdir -p ${final}
python ${merge_script} --input ${all_tokenized} --output-prefix ${final}/rp_chameleon

# Cleanup and move final bin/idx to ${output_path}
echo "Cleanup"
rm -rf ${output_path}/arxiv/ ${output_path}/c4/ ${output_path}/common_crawl/ ${output_path}/github/
rm -rf ${output_path}/stackexchange/ ${output_path}/wikipedia/ ${output_path}/all_tokenized/
mv ${output_path}/final/rp_chameleon.bin ${output_path}/rp_chameleon_text_document.bin
mv ${output_path}/final/rp_chameleon.idx ${output_path}/rp_chameleon_text_document.idx
rm -rf ${output_path}/final

echo "Done"
