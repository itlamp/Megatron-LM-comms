#!/bin/bash

# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

if [ "$#" -ne 2 ] && [ "$#" -ne 3 ]; then
    echo "Usage: $0 <input_csv> <base_path> [debug_mode]"
    exit 1
fi

input_csv=$1
base_path=$2
debug_mode=${3:-0}

export BASE_PATH=$base_path
export DEBUG_MODE=$debug_mode


print_debug_message() {
    local msg=$1
    if [ $DEBUG_MODE -ne 0 ]; then
        echo "$msg"
    fi
}


process_line() {
    local index=$1
    local n=$2
    local url=$3
    print_debug_message "Process index=${index} n=${n} url=${url}"
    dir_name=$(printf "%04d" $((index / 100000)))
    mkdir -p "${BASE_PATH}/${dir_name}"
    filename=${BASE_PATH}/${dir_name}/${index}_${n}
    if [ ! -s ${filename} ]; then
        tmp_filename=${filename}_tmp
        curl -s --output ${tmp_filename} --max-time 3.0 --retry 2 "${url}"
        if [ $? -eq 0 ]; then
            print_debug_message "DOWNLOADED index=${index} n=${n} url=$url"
            mv "$tmp_filename" "$filename"
        else
            print_debug_message "FAILED index=${index} n=${n} url=$url"
            rm -f "$tmp_filename"
        fi
    else
         print_debug_message "Skip ${dir_name}/${index}_${n}: ${url}"
    fi
}

export -f print_debug_message
export -f process_line
cat "$input_csv" | parallel --timeout 3m -j252 --colsep ',' 'process_line {1} {2} {3}'
