from datetime import datetime
import os
from pathlib import Path
import re
import sys
import subprocess
from typing import Union

def is_file_in_ignored_list(paths_to_ignore, file):
    if not paths_to_ignore:
        return False
    for path in paths_to_ignore:
        if (file in path) or (path in file):
            return True
    return False


def is_file_checked(paths_to_check, file):
    if not paths_to_check:
        return True
    for path in paths_to_check:
        if (file in path) or (path in file):
            return True
    return False


def test_experimental_flag_presence(input_file):
    paths_to_ignore = []
    paths_to_check = []
    if is_file_in_ignored_list(paths_to_ignore, input_file) or not is_file_checked(
        paths_to_check, input_file
    ):
        return True
    flag_line_occurences = []
    with open(input_file, errors="ignore") as file:
        for line_number, line in enumerate(file.readlines()):
            if re.search("ENABLE_EXPERIMENTAL_FLAGS", line):
                flag_line_occurences.append(line_number + 1)
        if len(flag_line_occurences) > 0:
            print(
                f"{input_file}: ENABLE_EXPERIMENTAL_FLAGS should no longer be used. "
                f"Occurrences in lines: {flag_line_occurences}"
            )
            return False
    return True


def test_incorrect_gaudi_naming(input_file):
    paths_to_ignore = []
    paths_to_check = []
    if is_file_in_ignored_list(paths_to_ignore, input_file) or not is_file_checked(
        paths_to_check, input_file
    ):
        return True
    incorrect_names = ["Gaudi1", "Gaudi-1", "Gaudi 1", "Gaudi-2"]
    incorrect_names_line_occurences = []
    with open(input_file, errors="ignore") as file:
        for line_number, line in enumerate(file.readlines()):
            for name in incorrect_names:
                if re.search(name, line):
                    incorrect_names_line_occurences.append(line_number + 1)
        if len(incorrect_names_line_occurences) > 0:
            print(
                f"{input_file}: Check naming. Use only 'Gaudi' or 'Gaudi 2' names [not 'Gaudi1', 'Gaudi-2', etc.]. "
                f"Occurrences in lines: {incorrect_names_line_occurences}"
            )
            return False
    return True


def test_incorrect_pytorch_naming(input_file):
    paths_to_ignore = []
    paths_to_check = ["README.md"]
    if is_file_in_ignored_list(paths_to_ignore, input_file) or not is_file_checked(
        paths_to_check, input_file
    ):
        return True
    incorrect_names = ["Pytorch"]
    incorrect_names_line_occurences = []
    with open(input_file, errors="ignore") as file:
        for line_number, line in enumerate(file.readlines()):
            for name in incorrect_names:
                if re.search(name, line):
                    incorrect_names_line_occurences.append(line_number + 1)
        if len(incorrect_names_line_occurences) > 0:
            print(
                f"{input_file}: Check naming. Use 'PyTorch' instead of 'Pytorch'. "
                f"Occurrences in lines: {incorrect_names_line_occurences}"
            )
            return False
    return True


def test_software_data(input_file):
    paths_to_ignore = []
    paths_to_check = []
    if is_file_in_ignored_list(paths_to_ignore, input_file) or not is_file_checked(
        paths_to_check, input_file
    ):
        return True
    software_line_occurences = []
    with open(input_file, errors="ignore") as file:
        for line_number, line in enumerate(file.readlines()):
            if re.search("/software/data", line):
                software_line_occurences.append(line_number + 1)
        if len(software_line_occurences) > 0:
            print(
                f"{input_file}: Do not use /software/data path. "
                f"Occurrences in lines: {software_line_occurences}"
            )
            return False
    return True


def test_private_flags_usage(input_file):
    paths_to_ignore = []
    paths_to_check = []
    if is_file_in_ignored_list(paths_to_ignore, input_file) or not is_file_checked(
        paths_to_check, input_file
    ):
        return True
    flag_line_occurences = []
    flag_name_occurences = []
    not_allowed_flags_patterns = [
        r"\bPT_HPU[A-Z0-9_]*",
        r"\bPT[A-Z0-9_]*HABANA[A-Z0-9_]*",
        r"\bHABANA_[A-Z0-9_]*",
        r"\bPT_SBS",
        r"\bPT_HCCL[A-Z0-9_]*",
        r"\bPT_ENABLE[A-Z0-9_]*",
        r"\bPT_COMPILATION_STATS_PATH",
        r"\bPT_RECIPE[A-Z0-9_]*",
        r"\bPT_USE_MARKSTEP",
        r"\b[A-Z0-9_]+_HABANA_[A-Z0-9_]*",
    ]
    with open(input_file, errors="ignore") as file, open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "pt_allowed_flags.txt")
    ) as allowed_flags_file:
        allowed_flags_list = [line.split()[0] for line in allowed_flags_file]
        for line_number, line in enumerate(file.readlines()):
            for pattern in not_allowed_flags_patterns:
                matches = re.findall(pattern, line)
                matches[:] = [
                    match for match in matches if match not in allowed_flags_list
                ]
                if matches:
                    if line_number + 1 not in flag_line_occurences:
                        flag_line_occurences.append(line_number + 1)
                    for match in matches:
                        if match not in flag_name_occurences:
                            flag_name_occurences.append(match)
        if len(flag_line_occurences) > 0:
            print(
                f"{input_file}: Do not use undocumented flags: {flag_name_occurences} in Megatron LM. "
                f"Occurrences in lines: {flag_line_occurences}"
            )
            return False
    return True


def test_copyright_header(file_path: Union[str, Path], current_year: str, upstream_last_commit: str) -> bool:
    """
    Check if a Python file has a copyright header.

    Args:
        file_path (Union[str, Path]): The path to the Python file to check.
        current_year (str): copyright header check current year

    Returns:
        bool: has copyright header ? True : False

    """

    paths_to_ignore = []
    paths_to_check = []
    if is_file_in_ignored_list(paths_to_ignore, file_path) or not is_file_checked(
        paths_to_check, file_path
    ):
        return True

    # Convert to Path object for easier handling
    path = Path(file_path)

    if upstream_last_commit and path.suffix.lower() in [".py", ".sh"]:
        mlm_root_dir = os.path.join(os.path.dirname(__file__),
                                    os.path.pardir, os.path.pardir)
        relative_file_path = os.path.relpath(os.path.join(os.path.dirname(__file__),
                                      os.path.pardir, os.path.pardir,
                                      file_path))
        subprocess.check_output(f"cd {mlm_root_dir}", shell=True, encoding="ascii")
        cmd = f"git diff {upstream_last_commit} {relative_file_path}"
        out = subprocess.check_output(cmd, shell=True)
        subprocess.check_output(f"cd -", shell=True, encoding="ascii")
        if not out:
            return True

    # Validate if it's a Python or bash script file
    if path.suffix.lower() in [".py", ".sh"]:
        with path.open("r", encoding="utf-8") as file:
            # Read 500 characters.
            content = file.read(500)

            file_has_header = any(
                [
                    # e.g., "Copyright (C) 2025 Intel Corporation"
                    bool(re.match(fr".*Copyright\s\(C\)\s{current_year}\sIntel Corporation", content, re.DOTALL)),

                    # e.g., "© 2008-2025 Intel Corporation"
                    bool(re.match(fr".*©\s\d{{4}}-{current_year}\sIntel Corporation", content, re.DOTALL)),

                    # e.g., "© 2016, 2025 Intel Corporation"
                    bool(re.match(fr".*©\s\d{{4}},\s{current_year}\sIntel Corporation", content, re.DOTALL)),

                    # TODO: Check relevance and remove later.
                    # Not recommended
                    # e.g., Copyright (C) 2025 Habana Labs, Ltd. an Intel Company
                    all(
                        indicator in content.lower()
                        for indicator in ["copyright", "(c)", "habana labs", current_year]
                    ),
                ]
            )

            if not file_has_header:
                print(f"Missing/incorrect copyright header: {path}")

            return file_has_header

    return True


def all_tests_correct():
    correct_all = True
    current_year = str(datetime.now().year)
    upstream_last_commit = ""
    last_commit_path = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                       os.path.pardir, "versions/last_commit.txt"))
    with open(last_commit_path) as f:
        upstream_last_commit = f.readline().strip()

    for path in sys.argv[1:]:

        correct_all = all(
            [
                test_incorrect_gaudi_naming(path),
                test_incorrect_pytorch_naming(path),
                test_experimental_flag_presence(path),
                test_software_data(path),
                test_private_flags_usage(path),
                test_copyright_header(path, current_year, upstream_last_commit),
                correct_all,
            ]
        )
    return correct_all


raise SystemExit(1 if all_tests_correct() is False else 0)
