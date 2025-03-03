# Copyright (C) 2025 Intel Corporation


import torch
import os
import gc
import argparse
from tools.checkpoint.verify_checkpoint_non_tp_consistency import verify_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_checkpoint(file_path: str):
    """Load the checkpoint from a given file path."""
    return torch.load(file_path, map_location="cpu", weights_only=False)


def compare_tensors(ckpt1, ckpt2):

    ckpt1_pk = ckpt1["model"]
    ckpt2_pk = ckpt2["model"]
    ckpt1_keys = set(ckpt1_pk.keys())
    ckpt2_keys = set(ckpt2_pk.keys())

    # Compare keys
    if ckpt1_keys != ckpt2_keys:
        tensor_key_diff = ckpt1_keys.symmetric_difference(ckpt2_keys)
        all_extra_state = all("_extra_state" in s for s in tensor_key_diff)
        if not all_extra_state:
            print(f"Tensor keys mismatch: {tensor_key_diff}")
            return False

    all_close = True

    # Compare each key's value
    for key in ckpt1_keys:
        if "_extra_state" in key:
            continue

        val1 = ckpt1_pk[key]
        val2 = ckpt2_pk[key]

        if isinstance(val1, torch.Tensor) and isinstance(val2, torch.Tensor):
            print("COMPARING TENSOR: ", key)
            if val1.shape != val2.shape:
                print(f"Tensor shape mismatch for {key}: {val1.shape} vs {val2.shape}")
                all_close = False
            elif not torch.allclose(val1, val2, rtol=1e-05, atol=1e-08):
                print(f"Tensor mismatch for {key}")
                all_close = False
        elif val1 != val2:
            print(f"Metadata mismatch for {key}: {val1} vs {val2}")
            all_close = False

    return all_close


def get_iter_dir(folder):
    filename = os.path.join(folder, "latest_checkpointed_iteration.txt")
    if os.path.exists(filename):
        with open(filename, "r") as f:
            latest_checkpointed_iteration = int(f.readline().rstrip())
        folder = os.path.join(folder, f"iter_{latest_checkpointed_iteration:07d}")
        return folder


def compare_directories(dir1, dir2):
    """Compare checkpoint files from two directories."""
    all_match = True
    dir1 = get_iter_dir(dir1)
    dir2 = get_iter_dir(dir2)

    # Traverse through directory structure
    for root, _, files in os.walk(dir1):
        for file in files:
            if file == "model_optim_rng.pt":
                # Build corresponding path for dir2
                relative_path = os.path.relpath(root, dir1)
                file_path1 = os.path.join(root, file)
                file_path2 = os.path.join(dir2, relative_path, file)

                if os.path.exists(file_path2):
                    print(f"Comparing: {file_path1} and {file_path2}")

                    ckpt1 = load_checkpoint(file_path1)
                    ckpt2 = load_checkpoint(file_path2)
                    # arg_match = compare_args(ckpt1, ckpt2)
                    tensor_match = compare_tensors(ckpt1, ckpt2)

                    del ckpt1
                    del ckpt2
                    gc.collect()

                    if not tensor_match:
                        print(f"Tensor mismatch in {file_path1} and {file_path2}")
                        all_match = False

                else:
                    print(f"File missing in {dir2}: {file_path2}")
                    all_match = False

    return all_match


def validate_mlm_ckpt_integrity_and_loading(ckpt_path, args):
    """Validate MLM checkpoint integrity and loading."""

    ckpt_ok = verify_checkpoint(ckpt_path, "LLAMA", args)

    if not ckpt_ok:
        print("Checkpoint verification failed..")
    else:
        print(f"Checkpoint verification successful [ckpt_path: {ckpt_path}]")


def validate_hf_ckpt_integrity_and_loading(ckpt_path):
    """Validate HF checkpoint integrity and loading."""

    try:
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, device_map="cpu", low_cpu_mem_usage=True
        )
        tokenizer = AutoTokenizer.from_pretrained(ckpt_path)

        for k, v in model.named_parameters():
            print(f"Parameter: {k}, shape: {v.shape}")

        print(tokenizer)

        print(f"HF checkpoint {ckpt_path} loaded successful.")
    except Exception as e:
        print(f"Error loading HF checkpoint: {e}")
        raise


def parse_args():
    parser = argparse.ArgumentParser(description="Compare and validate checkpoint directories.")
    parser.add_argument(
        "--src-mlm-ckpt-path",
        type=str,
        required=True,
        help="Path to the source MLM checkpoint directory.",
    )
    parser.add_argument(
        "--hf-ckpt-path",
        type=str,
        required=True,
        help="Path to the converted (MLM -> HF) HuggingFace checkpoint directory.",
    )
    parser.add_argument(
        "--converted-mlm-ckpt-path",
        type=str,
        required=True,
        help="Path to the converted (HF -> MLM) MLM checkpoint directory.",
    )
    parser.add_argument(
        '--use-distributed-optimizer', action='store_true', help='Use distributed optimizer.'
    )
    parser.add_argument('--use-dist-ckpt', action='store_true', help='Use distributed checkpoint.')

    return parser.parse_args()


def checkpoint_compare_validate(args):
    src_ckpt_path = args.src_mlm_ckpt_path
    hf_ckpt_path = args.hf_ckpt_path
    cnvrted_ckpt_path = args.converted_mlm_ckpt_path

    # Iterate over and compare two checkpoints with same TP and PP sharded directories.
    # `source/mp_rank_00_001` compare with `converted/mp_rank_00_001`

    print("Validate checkpoint integrity and loading")
    validate_mlm_ckpt_integrity_and_loading(src_ckpt_path, args)
    validate_hf_ckpt_integrity_and_loading(hf_ckpt_path)
    validate_mlm_ckpt_integrity_and_loading(cnvrted_ckpt_path, args)

    # Compare only if source and destination MLM checkpoint has same 3D config
    all_match = compare_directories(src_ckpt_path, cnvrted_ckpt_path)
    return all_match


def main():
    args = parse_args()
    print(f"args = {args}")

    match = checkpoint_compare_validate(args)
    if match:
        print("Checkpoint tensors match successfully.")
    else:
        print("There are mismatches in the checkpoints.")


if __name__ == "__main__":
    main()
