# Megatron-LM/Hugging Face Transformers Checkpoint Converter

## [LLaMA] Convert Megatron-LM to Hugging Face Checkpoint

This tool converts distributed Megatron-LM checkpoints to the Hugging Face format for LLaMA 2 & 3.1 recipes, allowing easier loading and deployment using the Hugging Face Transformers library.

### Checkpoint Conversion Process

1. Load single/distributed MLM checkpoint for rank0 - `model_optim_rng.pt` as a starting point.
2. Use tokenizer metadata from checkpoint to build llama 3 & 3.1 (Llama3Converter) and llama 2 (LlamaTokenizerFast) tokenizer. Add special tokens to retain the state & structure of final tokenizer.
3. Prepare `state_dict`, initialize target dtype and populate LlamaConfig with metadata from checkpoint.
4. Create an output state dictionary to hold layer details specific to HF llama recipes.
5. Translate each layer names and values type conversion from megatron to transformers.
6. Collect all distributed layers from tensor parallel and pipeline parallel ranks (traverse through `mp_rank_*`)
7. Collate/merge/concatenate and prepare a unified tensor for tensor parallel supported layers in a transformer block.
8. Save the merged tensors in output_state_dict.
9. Store the output_state_dict as a `safe_tensors` to the output directory using HF_hub along with config.


### Prerequisites
Python >= 3.10

```bash
export MEGATRON_LM_ROOT=/path/to/Megatron-LM
pip install $MEGATRON_LM_ROOT
pip install -r $MEGATRON_LM_ROOT/tools/checkpoint/requirements.txt
```

### Usage
To convert the distributed Megatron-LM checkpoints to the Hugging Face format, run the following command:

```bash
python $MEGATRON_LM_ROOT/tools/checkpoint/convert_llama_to_hf_checkpoint.py \
--ckpt-dir-name "iter_0000004" \
--target-params-dtype "bf16" \
--llama-version "3.1" \
--load-path "/path/to/mlm_checkpoints/" \
--save-path "/path/to/save/hf_checkpoints/"
```

## [LLaMA] Convert Hugging Face to Megatron-LM checkpoint

This tool converts Hugging Face checkpoints to the Megatron-LM for LLaMA recipes.

### Checkpoint conversion process

- Hugging face format supports single-node checkpoint and doesn't have a notion of tensor parallel and pipeline parallel checkpoint shards. Hugging Face format ideally stores model weights and model configuration required for inference, fine-tuning and transfer learning. It doesn't store any details regarding distributed training regime and its configuration as it is not relevant.
- This process undergoes a loader and saver approach, `convert.py` is a connecting link between both the loader and saver module shared by torch multiprocessing queue.
- Queue is a shared object between both the process. loader enqueues the loaded checkpoint states and saver fetches, persists them in a Megatron GPT format.
- Loader expects tensor parallel and pipeline parallel size to be 1 and saver can have any megatron compatible tensor and pipeline parallel ranks. (Easier to go from TP1 PP1 → TP8 PP4)


### Prerequisites
Python >= 3.10

```bash
export MEGATRON_LM_ROOT=/path/to/Megatron-LM
export PT_HPU_GPU_MIGRATION=1

pip install $MEGATRON_LM_ROOT
pip install -r $MEGATRON_LM_ROOT/megatron/core/requirements.txt
pip install -r $MEGATRON_LM_ROOT/tools/checkpoint/requirements.txt
```

### Usage
To convert the distributed Megatron-LM checkpoints into Hugging Face format, run the following command:

```bash
# To get more details on supported arguments.
python $MEGATRON_LM_ROOT/tools/checkpoint/convert.py --help

python $MEGATRON_LM_ROOT/tools/checkpoint/convert.py \
--bf16 \
--model-type GPT \
--loader llama_mistral \
--saver mcore \
--loader-transformer-impl local \
--saver-transformer-impl transformer_engine \
--target-tensor-parallel-size $TP \
--target-pipeline-parallel-size $DP \
--checkpoint-type hf \
--source-margs-file "/path/to/hf/checkpoints/source_megatron_args.json" \
--load-dir "/path/to/hf/checkpoints" \
--save-dir "/path/to/save/mlm/checkpoint" \
--tokenizer-model "/path/to/tokenizer/model" \
--model-size llama3-70B
```
