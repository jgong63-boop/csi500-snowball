"""Fetch the pinned third-party input locally without redistributing it."""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

BLOB = "69f4325bfa65eb00e6f2edf321a6712ad11602a1"
URL = f"https://api.github.com/repos/15002430024/index/git/blobs/{BLOB}"


def normalize(raw):
    git_blob = f"blob {len(raw)}\0".encode() + raw
    if hashlib.sha1(git_blob).hexdigest() != BLOB:
        raise ValueError("Source bytes do not match the pinned Git object")
    source = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    rows = [(row["Date"], row["中证500"]) for row in source]
    if (len(rows) != 2221 or rows[0][0] != "20170109" or rows[-1][0] != "20260306"
            or any(not (date.isascii() and date.isdecimal() and len(date) == 8)
                   for date, _ in rows)):
        raise ValueError("Unexpected source date coverage")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use a local copy of the pinned source CSV")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/csi500_returns.csv")
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        request = Request(URL, headers={"Accept": "application/vnd.github+json", "User-Agent": "csi500-snowball"})
        with urlopen(request, timeout=30) as response:
            blob = json.load(response)
        raw = base64.b64decode("".join(blob["content"].split()), validate=True)
    rows = normalize(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["date", "return"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} local CSI 500 returns to {args.output}")


if __name__ == "__main__":
    main()
