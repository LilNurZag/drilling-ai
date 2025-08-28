from __future__ import annotations

import argparse
from pathlib import Path

from pdf_parser import parse_pdf_to_json


def main():
    ap = argparse.ArgumentParser(description="Parse drilling program PDF to JSON")
    ap.add_argument("pdf", help="Path to PDF file, e.g., data/3486A_ПБ_Программа_бурения.pdf")
    ap.add_argument("--out", default="data/parsed_intervals.json", help="Output JSON path")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats = parse_pdf_to_json(args.pdf, args.out)
    print(f"Parsed layers={stats['layers']} gis_intervals={stats['gis_intervals']}")


if __name__ == "__main__":
    main()

