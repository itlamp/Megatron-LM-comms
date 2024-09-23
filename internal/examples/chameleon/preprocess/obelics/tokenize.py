# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

import os
import json
import base64
import requests
import argparse
import logging
import torch
import multiprocessing as mp
from tqdm import tqdm
from datasets import load_dataset
from chameleon.inference.chameleon import TokenManager
from internal.examples.chameleon.preprocess.dbs.preprocess_database import PreprocessDatabase


def get_args():
    parser = argparse.ArgumentParser(description='Tokenize OBELICS dataset.')
    parser.add_argument('--db_path', required=True,
                        help='Path to the LMDB database directory')
    parser.add_argument('--tokenizer_path', required=True,
                        help='Path to the tokenizer directory. '
                             'Must include the following files: text_tokenizer.json, vqgan.yaml, vqgan.ckpt')
    parser.add_argument('--dataset_cache_path', default=None,
                        help='Path to obelics dataset cache dir provided to load_dataset')
    parser.add_argument('--start_index', type=int, default=None,
                        help='Start index to process. If None, start from highest index processed.')
    parser.add_argument('--max_process', type=int, default=None,
                        help='Maximum number of samples to process')
    parser.add_argument('--image_path', default=None,
                        help='Path to the preloaded images. If exits, do not attempt to download images')
    args = parser.parse_args()
    return args


def config_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def _is_supported_image_format(image_format):
    return image_format in ('jpeg', 'png')


def _encode_image_to_base64(content, image_format):
    base64_bytes = base64.b64encode(content).decode('utf-8')
    image_base64 = f'data:{image_format};base64,' + base64_bytes
    return image_base64


def image_url_to_base64(url, image_format):
    if not _is_supported_image_format(image_format):
        return None, f'Unsupported {image_format=} for {url=}'
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
    except requests.exceptions.RequestException as err:
        return None, f'{url=} -> {err}'
    image_base64 = _encode_image_to_base64(response.content, image_format)
    return image_base64, None


def _get_preloaded_image(image_path, sample_idx, n_image):
    # calculate partition number. each partition has a range of 100,000 indices
    partition = sample_idx // 100000
    partition_name = f'{partition:04}'
    partition_path = os.path.join(image_path, partition_name)
    filename = os.path.join(partition_path, f'{sample_idx}_{n_image}')
    try:
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                return f.read()
    except Exception as e:
        logging.warning(f'Failed to load image {filename}: {str(e)}')
    return None


def preloaded_image_to_base64(image_path, sample_idx, n_image, image_format, url):
    if not _is_supported_image_format(image_format):
        return None, f'Unsupported {image_format=} for {sample_idx=} {n_image=} {url=}'
    image = _get_preloaded_image(image_path, sample_idx, n_image)
    if image is None:
        return None, f'Cannot read pre-downloaded image for {sample_idx=} {n_image=} {url=}'
    image_base64 = _encode_image_to_base64(image, image_format)
    return image_base64, None


def load_obelics_ds(args):
    return load_dataset("HuggingFaceM4/OBELICS", "default", cache_dir=args.dataset_cache_path)


def get_preprocess_db():
    args = get_args()
    preprocess_db = PreprocessDatabase(db_path=args.db_path, max_entries=2**40)
    return preprocess_db


def get_token_manager(args):
    tokenizer_path = os.path.join(args.tokenizer_path, 'text_tokenizer.json')
    vqgan_cfg_path = os.path.join(args.tokenizer_path, 'vqgan.yaml')
    vqgan_ckpt_path = os.path.join(args.tokenizer_path, 'vqgan.ckpt')
    token_manager = TokenManager(
        tokenizer_path=tokenizer_path,
        vqgan_cfg_path=vqgan_cfg_path,
        vqgan_ckpt_path=vqgan_ckpt_path,
        device="cuda",
    )
    return token_manager


def producer(queue, n_consumers):
    args = get_args()
    config_logging()

    ds = load_obelics_ds(args)
    n_ds_samples = len(ds['train'])

    preprocess_db = get_preprocess_db()
    num_ok_entries, num_failed_entries = preprocess_db.get_num_valid_and_failed_entries()
    logging.info(f'Using db={args.db_path} with {num_ok_entries=} {num_failed_entries=}.')

    next_index_to_process = preprocess_db.get_last_key() if args.start_index is None else args.start_index
    next_index_to_process += 1
    last_index_to_process = next_index_to_process + args.max_process if args.max_process is not None else n_ds_samples
    logging.info(f'Start processing from index {next_index_to_process} to index {last_index_to_process}.')

    indices = range(next_index_to_process, last_index_to_process)
    for index in tqdm(indices):
        queue.put(index)

    # signal exit to consumers
    for _ in range(n_consumers):
        queue.put(None)


def consumer(consumer_id, queue, debug=False):
    args = get_args()
    config_logging()
    torch.cuda.set_device(consumer_id)
    ds = load_obelics_ds(args)
    preprocess_db = get_preprocess_db()
    token_manager = get_token_manager(args)

    image_path = args.image_path

    while True:
        index = queue.get()
        if index is None:  # Exit
            logging.info(f'Consumer {consumer_id}: exiting')
            break

        db_entry = preprocess_db.get(index)
        if db_entry is not None and db_entry['tokens'] is not None:
            if debug:
                msg = f'Progress: device={consumer_id} SKIP {index=}'
                logging.info(msg)
            continue

        sample = ds['train'][index]
        texts = sample['texts']
        images = sample['images']
        metadata = json.loads(sample['metadata'])

        prompt_ui = []
        valid, last_error = True, None
        n_image_in_sample = 0
        for text, url, meta in zip(texts, images, metadata):
            is_text, is_image = text is not None, url is not None
            assert is_text ^ is_image, f'Invalid sample at index={index} {sample=}'
            if is_text:
                prompt_ui.append({'type': 'text', 'value': text})
            else:
                image_fmt = meta['format']
                n_image_in_sample += 1
                if image_path is not None:
                    image, last_error = preloaded_image_to_base64(image_path, index, n_image_in_sample, image_fmt, url)
                else:
                    image, last_error = image_url_to_base64(url, image_fmt)
                if image is None:
                    valid = False
                    break
                prompt_ui.append({'type': 'image', 'value': image})

        # try tokenize
        token_ids = None
        if valid:
            try:
                token_ids = token_manager.tokens_from_ui(prompt_ui)
            except Exception as e:
                valid = False
                last_error = str(e)

        preprocess_db.update(key=index, tokens=token_ids, last_error=last_error)

        if debug:
            msg = f'Progress: device={consumer_id} {index=} {valid=}'
            msg += '' if last_error is None else f' {last_error=}'
            logging.info(msg)


def main():
    config_logging()

    n_gpu_devices = torch.cuda.device_count()
    logging.info(f'Using {n_gpu_devices=}')

    # Producer produces the indexes and the consumers fetch them from the queue
    mp.set_start_method('spawn', force=True)
    queue = mp.Queue(maxsize=256)
    producer_process = mp.Process(target=producer, args=(queue, n_gpu_devices))
    producer_process.start()

    consumer_processes = []
    for i in range(n_gpu_devices):
        process = mp.Process(target=consumer, args=(i, queue))
        consumer_processes.append(process)
        process.start()

    producer_process.join()
    for process in consumer_processes:
        process.join()

    preprocess_db = get_preprocess_db()
    num_ok_entries, num_failed_entries = preprocess_db.get_num_valid_and_failed_entries()
    logging.info(f'Final status: {num_ok_entries=} {num_failed_entries=}.')


if __name__ == "__main__":
    main()
