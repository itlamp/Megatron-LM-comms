# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

import os
import ujson
import lmdb
from internal.examples.chameleon.preprocess.dbs.db_api import DatabaseAPI


class LMDBDatabase(DatabaseAPI):
    def __init__(self, db_path, max_entries=None):
        super().__init__(db_path, max_entries)
        assert self.is_db_exist() or max_entries is not None
        self.env = lmdb.open(path=db_path, map_size=max_entries, create=True)

    def is_db_exist(self):
        if not os.path.isdir(self.db_path):
            return False
        data_file = os.path.join(self.db_path, 'data.mdb')
        return os.path.isfile(data_file)

    def insert(self, key, entry):
        with self.env.begin(write=True) as txn:
            data = ujson.dumps(entry).encode()
            txn.put(str(key).encode(), data)

    def delete(self, key):
        with self.env.begin(write=True) as txn:
            txn.delete(str(key).encode())

    def get(self, key):
        with self.env.begin() as txn:
            data = txn.get(str(key).encode())
            if data:
                return ujson.loads(data.decode())
            else:
                return None

    def is_empty(self):
        with self.env.begin() as txn:
            cursor = txn.cursor()
            return not cursor.first()

    def get_all_keys(self):
        keys = []
        if not self.is_empty():
            with self.env.begin() as txn:
                cursor = txn.cursor()
                for key, _ in cursor:
                    keys.append(int(key.decode()))
        return keys

    def get_num_entries(self):
        count = 0
        if not self.is_empty():
            with self.env.begin() as txn:
                cursor = txn.cursor()
                for _, _ in cursor:
                    count += 1
        return count

    def get_iterator(self):
        with self.env.begin() as txn:
            cursor = txn.cursor()
            for key, value in cursor:
                decoded_key = int(key.decode())
                decoded_value = ujson.loads(value.decode()) if value else None
                yield decoded_key, decoded_value

    def close(self):
        self.env.close()
