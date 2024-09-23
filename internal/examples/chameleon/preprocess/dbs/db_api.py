# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.

class DatabaseAPI:
    def __init__(self, db_path, max_entries):
        self.db_path = db_path
        self.max_entries = max_entries

    def is_db_exist(self):
        raise NotImplementedError

    def get(self, key):
        raise NotImplementedError

    def insert(self, key, entry):
        raise NotImplementedError

    def delete(self, key):
        raise NotImplementedError

    def is_empty(self):
        raise NotImplementedError

    def get_all_keys(self):
        raise NotImplementedError

    def get_num_entries(self):
        raise NotImplementedError

    def get_iterator(self):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError
