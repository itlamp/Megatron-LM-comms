#!/bin/bash
dir=/software/data/datasets/llm_dataset_preprocessing_test
# Configurable parameters
PYTHON=${HL_PYTHON:-python3}
TOKENIZER_TYPE=${HL_TOKENIZER_TYPE:-GPT2BPETokenizer}  # Choose from GPT2BPETokenizer, GPTSentencePieceTokenizer, or HFTokenizer
TOKENIZER_MODEL=${HL_TOKENIZER_MODEL:-}  # Path for GPTSentencePieceTokenizer or HFTokenizer
SEQUENCE_LENGTH=${HL_SEQUENCE_LENGTH:-1000000000000000019884624838656}  # Adjust for HFTokenizer
WORKERS=${HL_WORKERS:-80}  # Adjust based on your system's CPU cores
PARAM=PT_HPU_LAZY_MODE
if [[ -z "$MEGATRON_LM_ROOT" ]]; then
    MEGATRON_LM_ROOT=$(realpath $(dirname $0)/../../../)
fi

# Check for Param
check_variable_in_file() {
    local output_dir="$1"      # Directory parameter
    local param="$2"    # Variable to search for

    # Check if the file exists
    if [[ -f "$output_dir" ]]; then
        # If the file exists, search for the variable using grep
        if grep -q "$param" "$output_dir"; then
            echo "Variable '$param' found in the file."
            exit 1
        else
            echo "Variable '$param' not found in the file."
        fi
    else
        echo "File not found."
    fi
}

# Installation procedure
#Install Megatron-LM
export PYTHONPATH=$MEGATRON_LM_ROOT:$PYTHONPATH
echo "Installing megatron-LM requirements..."
$PYTHON -m pip install -r $MEGATRON_LM_ROOT/examples/llama/requirements_preprocess.txt
# Step 0: Clone the repository and modify the oscar-to-jsonl.py script
echo "Cloning the bigscience repository..."
cd $dir && git clone https://github.com/bigscience-workshop/bigscience.git
echo "Navigating to the oscar directory..."
cd bigscience/data/oscar
echo "Editing the oscar-to-jsonl.py script..."
# Replace the following lines in oscar-to-jsonl.py:
# - Remove the comment from unshuffled_deduplicated_zh
# - Comment out the unshuffled_deduplicated_en
sed -i '/^\s*# "unshuffled_deduplicated_zh"/s/^\s*# //' oscar-to-jsonl.py
sed -i '/^\s*"unshuffled_deduplicated_en"/s/^\s*/# /' oscar-to-jsonl.py
# Step 1: Run the oscar-to-jsonl.py script
echo "Running the oscar-to-jsonl.py script..."
HF_DATASETS_TRUST_REMOTE_CODE=1 $PYTHON oscar-to-jsonl.py
# Step 2: Prepare data for tokenization
echo "Preparing data for tokenization..."
mkdir -p zh
mv oscar*.jsonl zh
# Step 3: Tokenize the dataset using the chosen tokenizer method
echo "Tokenizing the dataset..."
if [ "$TOKENIZER_TYPE" == "GPT2BPETokenizer" ]; then
    # Download GPT2 vocab and merge files
    echo "Downloading GPT2 vocab and merge files..."
    wget https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-vocab.json
    wget https://s3.amazonaws.com/models.huggingface.co/bert/gpt2-merges.txt
    # Tokenize the dataset
    echo "Tokenizing with GPT2BPETokenizer..."
    mkdir zh_tokenized
    for i in $(seq 0 4);
    do
      $PYTHON $MEGATRON_LM_ROOT/tools/preprocess_data.py --input zh/oscar-${i}.jsonl --output-prefix zh_tokenized/tokenized${i} --tokenizer-type GPT2BPETokenizer --vocab-file gpt2-vocab.json --merge-file gpt2-merges.txt --append-eod --workers $WORKERS 2>&1 | tee $dir/output${i].txt
      check_variable_in_file "$dir/output${i].txt" "$PARAM"
    done
elif [ "$TOKENIZER_TYPE" == "GPTSentencePieceTokenizer" ]; then
    # Tokenize using GPTSentencePieceTokenizer
    echo "Tokenizing with GPTSentencePieceTokenizer..."
    mkdir zh_tokenized
    for i in $(seq 0 4);
    do
      $PYTHON $MEGATRON_LM_ROOT/tools/preprocess_data.py --input zh/oscar-${i}.jsonl --output-prefix zh_tokenized/tokenized${i} --tokenizer-type GPTSentencePieceTokenizer --tokenizer-model $TOKENIZER_MODEL --append-eod --workers $WORKERS 2>&1 | tee $dir/output${i].txt
      check_variable_in_file "$dir/output${i].txt" "$PARAM"
    done
elif [ "$TOKENIZER_TYPE" == "HFTokenizer" ]; then
    # Tokenize using HFTokenizer
    echo "Tokenizing with HFTokenizer..."
    mkdir zh_tokenized
    for i in $(seq 0 4);
    do
      $PYTHON $MEGATRON_LM_ROOT/tools/preprocess_data.py --input zh/oscar-${i}.jsonl --output-prefix zh_tokenized/tokenized${i} --tokenizer-type HFTokenizer --tokenizer-model $TOKENIZER_MODEL --append-eod --workers $WORKERS --seq-length 1000000000000000019884624838656 2>&1 | tee $dir/output${i].txt
      check_variable_in_file "$dir/output${i].txt" "$PARAM"
    done
else
    echo "Unsupported tokenizer type: $TOKENIZER_TYPE"
    exit 1
fi
# Step 4: Merge tokenized files into a single file
echo "Merging tokenized files..."
mkdir zh_tokenized_merged
$PYTHON $MEGATRON_LM_ROOT/tools/merge_datasets.py --input zh_tokenized --output-prefix zh_tokenized_merged/tokenized_text_document 2>&1 | tee $dir/merge_output.txt
check_variable_in_file "$dir/merge_output.txt" "$PARAM"
# Final message
echo "Data Preprocessing completed."
# Clean Folder
rm -rf $dir/bigscience
