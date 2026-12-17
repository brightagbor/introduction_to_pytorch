from pathlib import Path

def count_lines(file_path):
    """
    Count the number of records in a text file.
    """

    with open(file_path, "r", encoding="utf-8") as file:
        return sum(1 for _ in file)


def validate_parallel_files(en_path, fr_path):

    en_path = Path(en_path)
    fr_path = Path(fr_path)

    if not en_path.exists() or not fr_path.exists():
        raise FileNotFoundError(
            "One or both parallel corpus files are missing."
        )

    en_count = count_lines(en_path)
    fr_count = count_lines(fr_path)

    return {
        "english_file": str(en_path),
        "french_file": str(fr_path),
        "english_lines": en_count,
        "french_lines": fr_count,
        "aligned": en_count == fr_count
    }

    