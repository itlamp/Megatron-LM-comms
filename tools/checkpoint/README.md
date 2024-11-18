# Megatron-LM/Hugging Face Transformers Checkpoint Converter

## [LLaMA] Convert Megatron-LM to Hugging Face checkpoint

This tool converts distributed Megatron-LM checkpoints to the Hugging Face format for LLaMA 2 & 3.1 recipes, allowing easier loading and deployment using the Hugging Face Transformers library.

### Checkpoint conversion process

- Load single/distributed MLM checkpoint for rank0 - `model_optim_rng.pt` as a starting point.
- Use tokenizer metadata from checkpoint to build llama 3 & 3.1 (Llama3Converter) and llama 2 (LlamaTokenizerFast) tokenizer. Add special tokens to retain the state & structure of final tokenizer.
- Prepare `state_dict`, initialize target dtype and populate LlamaConfig with metadata from checkpoint.
- Create an output state dictionary to hold layer details specific to HF llama recipes.
- Translate each layer names and values type conversion from megatron to transformers.
- Collect all distributed layers from tensor parallel and pipeline parallel ranks (traverse through `mp_rank_*`)
- Collate/merge/concatenate and prepare a unified tensor for tensor parallel supported layers in a transformer block.
- Save the merged tensors in output_state_dict.
- Store the output_state_dict as a `safe_tensors` to the output directory using HF_hub along with llama config.


### Prerequisites
Python >= 3.10

```bash
export MEGATRON_LM_ROOT=/path/to/Megatron-LM
pip install $MEGATRON_LM_ROOT
pip install -r $MEGATRON_LM_ROOT/tools/checkpoint/requirements.txt
```

### Usage
To convert the distributed Megatron-LM checkpoints into Hugging Face format, run the following command:

```bash
python $MEGATRON_LM_ROOT/tools/checkpoint/convert_llama_to_hf_checkpoint.py \
--ckpt-dir-name "iter_0000004" \
--target-params-dtype "bf16" \
--llama-version "3.1" \
--load-path "/path/to/mlm_checkpoints/" \
--save-path "/path/to/save/hf_checkpoints/"
```
