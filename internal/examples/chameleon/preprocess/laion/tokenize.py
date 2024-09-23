# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

import os
import glob
import json
import base64
import shutil
import argparse
import logging
import tarfile
import torch
import multiprocessing as mp
from tqdm import tqdm
from chameleon.inference.chameleon import TokenManager


def get_args():
    parser = argparse.ArgumentParser(description='Tokenize Laion dataset.')
    parser.add_argument('--input_path', required=True,
                        help='Path to Laion-2B data. Expecting tar files.')
    parser.add_argument('--output_path', required=True,
                        help='Path to the output csv directory')
    parser.add_argument('--tokenizer_path', required=True,
                        help='Path to the tokenizer directory. '
                             'Must include the following files: text_tokenizer.json, vqgan.yaml, vqgan.ckpt')
    parser.add_argument('--log-info', action='store_true',
                        help='Enable logging level INFO')
    args = parser.parse_args()
    return args


def config_logging(log_info=False):
    level = logging.INFO if log_info else logging.WARNING
    logging.basicConfig(level=level, format='%(asctime)s - %(levelname)s - %(message)s')


def _encode_image_to_base64(content, image_format):
    base64_bytes = base64.b64encode(content).decode('utf-8')
    image_base64 = f'data:{image_format};base64,' + base64_bytes
    return image_base64


def preloaded_image_to_base64(image_path):
    try:
        with open(image_path, 'rb') as f:
            image = f.read()
    except Exception as e:
        logging.warning(f'Failed to load image {image_path}: {str(e)}')
        return None
    image_base64 = _encode_image_to_base64(image, 'jpg')
    return image_base64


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
    config_logging(args.log_info)

    tar_files = glob.glob(os.path.join(args.input_path, '*.tar'))
    tar_files = sorted(tar_files)
    for filename in tqdm(tar_files, position=0, leave=False):
        queue.put(filename)

    # signal exit to consumers
    for _ in range(n_consumers):
        queue.put(None)


def consumer(consumer_id, queue):
    args = get_args()
    config_logging()
    torch.cuda.set_device(consumer_id)
    token_manager = get_token_manager(args)

    output_path = args.output_path
    untar_root_path = os.path.join(output_path, 'untar')

    while True:
        tar_path = queue.get()
        if tar_path is None:  # Exit
            logging.info(f'Consumer {consumer_id}: exiting')
            break

        tar_name = os.path.basename(tar_path)
        part_name = os.path.splitext(tar_name)[0]
        jsonl_path = os.path.join(output_path, f'{part_name}.jsonl')

        # SKIP if tar file already processed
        if os.path.exists(jsonl_path) and os.path.getsize(jsonl_path) > 0:
            logging.info(f'Progress: device={consumer_id} SKIP {tar_path=} {jsonl_path=}')
            continue

        # UNTAR tar file, if required
        do_untar = True
        untar_path = os.path.join(untar_root_path, part_name)
        if os.path.exists(untar_path):
            items = os.listdir(untar_path)
            files = [item for item in items if os.path.isfile(os.path.join(untar_path, item))]
            if len(files) > 2:
                do_untar = False
                logging.info(f'Progress: device={consumer_id} UNTAR exists for {tar_path=}')
        else:
            os.makedirs(untar_path, exist_ok=True)

        if do_untar:
            with tarfile.open(tar_path, 'r') as tar:
                tar.extractall(path=untar_path)
                logging.info(f'Progress: device={consumer_id} UNTAR done for {tar_path=}')

        # LOOP over all jpg/json pairs
        txt_first = True
        txt_files = glob.glob(os.path.join(untar_path, '*.txt'))
        txt_files = sorted(txt_files)
        for sample_txt in tqdm(txt_files, desc=f'{consumer_id=} tar={part_name}', position=consumer_id+1, leave=False):
            # check that both txt and jpg exists and are not empty
            if os.path.getsize(sample_txt) == 0:
                continue
            sample_idx = os.path.splitext(sample_txt)[0]
            sample_jpg = os.path.join(untar_path, f'{sample_idx}.jpg')
            if not os.path.exists(sample_jpg) or os.path.getsize(sample_txt) == 0:
                continue

            # get text as string and image as base64
            with open(sample_txt, 'r') as f:
                txt_string = f.read()
            img_base64 = preloaded_image_to_base64(sample_jpg)
            if img_base64 is None:
                continue

            # prepare to tokenize
            prompt_ui = []
            txt_prompt = {'type': 'text', 'value': txt_string}
            img_prompt = {'type': 'image', 'value': img_base64}

            if txt_first:
                prompt_ui.append(txt_prompt)
                prompt_ui.append(img_prompt)
            else:
                prompt_ui.append(img_prompt)
                prompt_ui.append(txt_prompt)
            txt_first = not txt_first

            # try tokenize
            token_ids = None
            try:
                token_ids = token_manager.tokens_from_ui(prompt_ui)
            except Exception as e:
                logging.warning(f'Failed to tokenize {sample_idx=} with error {str(e)}')

            if token_ids is not None:
                entry = {
                    'tar': part_name,
                    'idx': sample_idx,
                    'tokens': ','.join(map(str, token_ids)),
                }
                with open(jsonl_path, 'a') as f:
                    f.write(json.dumps(entry) + '\n')

        # DELETE untar file
        shutil.rmtree(untar_path)


def main():
    args = get_args()
    config_logging(args.log_info)

    n_gpu_devices = torch.cuda.device_count()
    logging.info(f'Using {n_gpu_devices=}')

    os.makedirs(args.output_path, exist_ok=True)

    # Producer produces the indexes and the consumers fetch them from the queue
    mp.set_start_method('spawn', force=True)
    queue = mp.Queue(maxsize=16)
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


if __name__ == "__main__":
    main()
