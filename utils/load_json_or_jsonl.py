import json
import os


def load_json_or_jsonl(file_path):
    """Load a JSON or JSONL file cleanly.

    - ``.jsonl`` files are always parsed line-by-line and returned as a
      ``list`` of records (including 1-line ``.jsonl`` files, never a bare
      ``dict``).
    - ``.json`` files are parsed with ``json.load`` (returning ``dict`` for
      JSON objects such as reference corpora, or ``list`` for JSON arrays).
      If ``json.load`` raises ``JSONDecodeError``, falls back to line-by-line
      JSONL parsing.
    """
    file_path = os.fspath(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"file {file_path} not found")

    def _parse_jsonl(fh):
        records = []
        for line_num, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: JSON parsing error on line {line_num}: {e}")
                continue
            if isinstance(parsed, list):
                records.extend(parsed)
            else:
                records.append(parsed)
        return records

    with open(file_path, 'r', encoding='utf-8') as f:
        if file_path.lower().endswith('.jsonl'):
            return _parse_jsonl(f)

        try:
            return json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return _parse_jsonl(f)
