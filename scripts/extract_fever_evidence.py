
"""
ClaimTrace: Selective FEVER Evidence Corpus Extraction

Extracts only Wikipedia pages referenced by the official FEVER
development set.

Handles Unicode normalization differences between FEVER page IDs
and Wikipedia archive page IDs.

The original archive and dev dataset remain untouched.
"""

import json
import sys
import unicodedata
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

DEV_FILE = ROOT / "data" / "fever_dev_official.jsonl"
ZIP_FILE = ROOT / "data" / "wiki-pages.zip"
OUTPUT_FILE = ROOT / "data" / "raw" / "fever_dev_evidence_corpus.jsonl"


def normalize_page_id(page_id):
    """Normalize Wikipedia page IDs to Unicode NFC."""
    return unicodedata.normalize("NFC", page_id)


def load_required_pages():
    """Collect normalized Wikipedia page IDs referenced by FEVER evidence."""

    required_pages = set()

    with DEV_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            claim = json.loads(line)

            for evidence_group in claim.get("evidence") or []:
                for item in evidence_group:
                    if (
                        isinstance(item, list)
                        and len(item) > 3
                        and item[2] is not None
                    ):
                        required_pages.add(
                            normalize_page_id(item[2])
                        )

    return required_pages


def extract_pages():
    """Scan archive shards and extract all required Wikipedia pages."""

    if not DEV_FILE.exists():
        raise FileNotFoundError(
            f"Missing FEVER dev file: {DEV_FILE}"
        )

    if not ZIP_FILE.exists():
        raise FileNotFoundError(
            f"Missing Wikipedia archive: {ZIP_FILE}"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    required_pages = load_required_pages()

    found_pages = set()
    total_records = 0
    empty_records = 0
    invalid_records = 0

    print("=" * 65)
    print("ClaimTrace: Selective FEVER Evidence Extraction")
    print("=" * 65)

    print(f"Required unique pages: {len(required_pages)}")
    print("Matching mode: Unicode NFC normalization")
    print("Scanning official Wikipedia archive...")

    with zipfile.ZipFile(ZIP_FILE, "r") as archive:

        shard_names = sorted(
            name
            for name in archive.namelist()
            if name.startswith("wiki-pages/wiki-")
            and name.endswith(".jsonl")
        )

        print(f"Wikipedia shards: {len(shard_names)}")

        with OUTPUT_FILE.open("w", encoding="utf-8") as output:

            for shard_index, shard_name in enumerate(
                shard_names, start=1
            ):

                print(
                    f"\n[{shard_index}/{len(shard_names)}] "
                    f"Scanning {shard_name}"
                )

                with archive.open(shard_name, "r") as shard:

                    for raw_line in shard:

                        if not raw_line.strip():
                            continue

                        try:
                            record = json.loads(
                                raw_line.decode("utf-8")
                            )

                        except (
                            UnicodeDecodeError,
                            json.JSONDecodeError
                        ):
                            invalid_records += 1
                            continue

                        page_id = record.get("id")

                        if not page_id:
                            empty_records += 1
                            continue

                        total_records += 1

                        normalized_page_id = normalize_page_id(
                            page_id
                        )

                        if (
                            normalized_page_id in required_pages
                            and normalized_page_id not in found_pages
                        ):

                            # Preserve the original archive record and ID.
                            output.write(
                                json.dumps(
                                    record,
                                    ensure_ascii=False
                                ) + "\n"
                            )

                            found_pages.add(normalized_page_id)

                print(
                    f"Matched pages: {len(found_pages)}/"
                    f"{len(required_pages)}"
                )

    missing_pages = required_pages - found_pages

    print("\n" + "=" * 65)
    print("EXTRACTION SUMMARY")
    print("=" * 65)

    print(f"Required pages: {len(required_pages)}")
    print(f"Extracted pages: {len(found_pages)}")
    print(f"Missing pages: {len(missing_pages)}")
    print(f"Empty records skipped: {empty_records}")
    print(f"Invalid records skipped: {invalid_records}")
    print(f"Valid records scanned: {total_records}")
    print(f"Output: {OUTPUT_FILE}")

    missing_file = (
        OUTPUT_FILE.parent / "missing_evidence_pages.txt"
    )

    if missing_pages:

        with missing_file.open(
            "w",
            encoding="utf-8"
        ) as file:

            for page in sorted(missing_pages):
                file.write(page + "\n")

        print(f"Missing page list: {missing_file}")

    else:

        # Remove the old missing-page report after full recovery.
        if missing_file.exists():
            missing_file.unlink()

    if found_pages == required_pages:

        print(
            "\nSUCCESS: All required evidence pages were extracted."
        )

    else:

        print(
            "\nWARNING: Some evidence pages were not found."
        )


if __name__ == "__main__":

    try:
        extract_pages()

    except Exception as error:

        print(f"\nExtraction failed: {error}")
        sys.exit(1)
