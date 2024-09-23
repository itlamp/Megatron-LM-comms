# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

import argparse
from internal.examples.chameleon.preprocess.dbs.preprocess_database import PreprocessDatabase


def get_args():
    parser = argparse.ArgumentParser(description='View LMDB database entries.')
    parser.add_argument('--db_path', required=True,
                        help='Path to the LMDB database directory')
    parser.add_argument('--n_ok', type=int, default=0,
                        help='Number of last ok samples to print')
    parser.add_argument('--n_failed', type=int, default=0,
                        help='Number of last failed samples to print')
    args = parser.parse_args()
    return args


def main():
    args = get_args()

    try:
        preprocess_db = PreprocessDatabase(db_path=args.db_path, max_entries=2**40)
        print(f'Using db={args.db_path}')
    except Exception:
        print(f'Invalid database. Exiting')
        return

    num_ok_entries, num_failed_entries = preprocess_db.get_num_valid_and_failed_entries()
    n_total = num_ok_entries + num_failed_entries
    last_processed_index = preprocess_db.get_last_key()
    next_index_to_process = last_processed_index + 1
    print(f'Stats: {n_total=} {num_ok_entries=} {num_failed_entries=} {next_index_to_process=}')

    if args.n_ok == 0 and args.n_failed == 0:
        return

    print('')

    valid_entries, failed_entries = preprocess_db.get_valid_and_failed_entries(args.n_ok, args.n_failed)

    if valid_entries:
        print('Valid entries')
        for entry in valid_entries:
            index = entry['index']
            n_tokens = len(entry['tokens'])
            print(f'{index=} {n_tokens=}')
        print('')

    if failed_entries:
        print('Failed entries')
        for entry in failed_entries:
            index = entry['index']
            error_msg = entry['error']
            print(f'{index=} {error_msg=}')


if __name__ == "__main__":
    main()
