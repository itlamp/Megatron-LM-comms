# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

import os
import json
import argparse
import logging
import pandas as pd
import glob
import multiprocessing as mp
from datasets import load_dataset
from tqdm import tqdm


def get_args():
    parser = argparse.ArgumentParser(description='Create OBELICS image urls.')
    parser.add_argument('--target_path', required=True,
                        help='Path to output image directory')
    parser.add_argument('--dataset_cache_path', default=None,
                        help='Path to obelics dataset cache dir provided to load_dataset')
    parser.add_argument('--start_index', type=int, default=0,
                        help='Start index to process.')
    parser.add_argument('--max_process', type=int, default=1000000,
                        help='Maximum number of samples to process.')
    parser.add_argument('--n_workers', type=int, default=None,
                        help='Maximum number of workers.')
    args = parser.parse_args()
    return args


def config_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_obelics_ds(args):
    return load_dataset("HuggingFaceM4/OBELICS", "default", cache_dir=args.dataset_cache_path)


def producer(queue, n_consumers):
    args = get_args()
    config_logging()

    ds = load_obelics_ds(args)
    n_ds_samples = len(ds['train'])

    next_index_to_process = args.start_index
    last_index_to_process = next_index_to_process + args.max_process
    last_index_to_process = min(last_index_to_process, n_ds_samples-1)
    logging.info(f'Start processing from index {next_index_to_process} to index {last_index_to_process}.')

    indices = range(next_index_to_process, last_index_to_process)
    for index in tqdm(indices):
        queue.put(index)

    # signal exit to consumers
    for _ in range(n_consumers):
        queue.put(None)


def consumer(consumer_id, queue):
    args = get_args()
    config_logging()
    ds = load_obelics_ds(args)

    with open(os.path.join(args.target_path, f'consumer_{consumer_id}.csv'), 'w') as f:
        while True:
            index = queue.get()
            if index is None:  # Exit
                logging.info(f'Consumer {consumer_id}: exiting')
                break

            sample = ds['train'][index]
            texts = sample['texts']
            images = sample['images']
            metadata = json.loads(sample['metadata'])

            n_image = 0
            for text, url, meta in zip(texts, images, metadata):
                is_text, is_image = text is not None, url is not None
                assert is_text ^ is_image, f'Invalid sample at index={index} {sample=}'
                if is_image:
                    n_image += 1
                    f.write(f'{index}, {n_image}, {url}\n')


def main():
    args = get_args()
    config_logging()

    # trigger dataset load to cache before going mp
    load_obelics_ds(args)

    os.makedirs(args.target_path, exist_ok=True)
    logging.info(f'Writing to {args.target_path}')

    cpus = mp.cpu_count()
    n_workers = cpus if args.n_workers is None else min(cpus, args.n_workers)
    logging.info(f'Using {n_workers=}')

    # Producer produces the indexes and the consumers fetch them from the queue
    mp.set_start_method('spawn', force=True)
    queue = mp.Queue(maxsize=256)
    producer_process = mp.Process(target=producer, args=(queue, n_workers))
    producer_process.start()

    consumer_processes = []
    for i in range(n_workers):
        process = mp.Process(target=consumer, args=(i, queue))
        consumer_processes.append(process)
        process.start()

    producer_process.join()
    for process in consumer_processes:
        process.join()

    # concat the output of all workers
    csv_files = glob.glob(os.path.join(args.target_path, 'consumer_*.csv'))
    non_empty_csv_files = [filename for filename in csv_files if os.path.getsize(filename) > 0]
    df_list = [pd.read_csv(file, delimiter=',', dtype={0: int, 1: int, 2: str}, header=None)
               for file in non_empty_csv_files]
    concatenated_df = pd.concat(df_list, ignore_index=True)
    filename = f'urls_from_{args.start_index}_count_{args.max_process}.csv'
    concatenated_df.to_csv(os.path.join(args.target_path, filename), index=False, header=False)
    for filename in csv_files:
        os.remove(filename)


if __name__ == "__main__":
    main()
