# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

import os
import json
import logging
import argparse
from tqdm import tqdm
from internal.examples.chameleon.preprocess.dbs.preprocess_database import PreprocessDatabase


def get_args():
    parser = argparse.ArgumentParser(description='Convert LMDB database to jsonl entries.')
    parser.add_argument('--db_path', required=True,
                        help='Path to the LMDB database directory')
    parser.add_argument('--jsonl_path', required=True,
                        help='Path to the output jsonl file')
    parser.add_argument('--tokens_format', default='csv', choices=['csv', 'array'],
                        help='Format of the "tokens" field in jsonl entries.')
    args = parser.parse_args()
    return args


def config_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def main():
    args = get_args()

    config_logging()

    preprocess_db = PreprocessDatabase(db_path=args.db_path, max_entries=2**40)
    valid_entries, failed_entries = preprocess_db.get_valid_and_failed_entries(do_sort=True, sort_reversed=False)
    n_valid, n_failed = len(valid_entries), len(failed_entries)

    logging.info(f'Loaded database {args.db_path} with {n_valid=} {n_failed=}')
    logging.info(f'Converting tokens using {args.tokens_format} and writing to: {args.jsonl_path}')

    os.makedirs(os.path.dirname(args.jsonl_path), exist_ok=True)
    with open(args.jsonl_path, 'w') as f:
        for entry in tqdm(valid_entries, desc="Convert to JSONL"):
            del entry['error']
            if args.tokens_format == 'csv':
                entry['tokens'] = ','.join(map(str, entry['tokens']))
            f.write(json.dumps(entry) + '\n')

    print('Done.')


if __name__ == "__main__":
    main()
