# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

import os
from internal.examples.chameleon.preprocess.dbs.db_lmdb import LMDBDatabase


class PreprocessDatabase:
    def __init__(self, db_path: str, max_entries=None, db_backend_cls=None):
        self.db_path = db_path
        self.max_entries = max_entries
        self.db_backend_cls = db_backend_cls if db_backend_cls is not None else LMDBDatabase
        os.makedirs(self.db_path, exist_ok=True)
        self.db = self.db_backend_cls(self.db_path, max_entries=self.max_entries)

    def update(self, key, tokens, last_error):
        entry = {'index': key, 'tokens': tokens, 'error': last_error}
        self.db.insert(key, entry)

    def get(self, key):
        return self.db.get(key)

    def get_last_key(self):
        all_keys = self.db.get_all_keys() if not self.db.is_empty() else [-1]
        last_key = max(all_keys)
        return last_key

    def get_num_total_entries(self):
        n_entries = self.db.get_num_entries()
        return n_entries

    @staticmethod
    def is_valid_entry(entry):
        return entry['tokens'] is not None

    def get_num_valid_and_failed_entries(self):
        n_valid, n_failed = 0, 0
        if not self.db.is_empty():
            for k, v in self.db.get_iterator():
                if self.is_valid_entry(v):
                    n_valid += 1
                else:
                    n_failed += 1
        return n_valid, n_failed

    def get_valid_and_failed_keys(self):
        valid_keys, failed_keys = [], []
        if not self.db.is_empty():
            for k, v in self.db.get_iterator():
                if self.is_valid_entry(v):
                    valid_keys.append(k)
                else:
                    failed_keys.append(k)
        return valid_keys, failed_keys

    def get_valid_and_failed_entries(self, n_valid=None, n_failed=None, do_sort=True, sort_reversed=True):
        valid_entries, failed_entries = [], []
        if not self.db.is_empty():

            def get_n_entries(_keys, _n, _do_sort):
                entries = []
                if _n > 0:
                    keys = sorted(_keys, reverse=sort_reversed) if _do_sort else _keys
                    keys = keys[:_n]
                    for key in keys:
                        entries.append(self.db.get(key))
                return entries

            valid_keys, failed_keys = self.get_valid_and_failed_keys()
            n_valid = min(n_valid, len(valid_keys)) if n_valid is not None else len(valid_keys)
            valid_entries = get_n_entries(valid_keys, n_valid, do_sort)
            n_failed = min(n_failed, len(failed_keys)) if n_failed is not None else len(failed_keys)
            failed_entries = get_n_entries(failed_keys, n_failed, do_sort)

        return valid_entries, failed_entries
