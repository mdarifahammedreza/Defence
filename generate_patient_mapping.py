#!/usr/bin/env python3
"""
generate_patient_mapping.py

Utility to align a single TCGA case across:
  * Whole-slide images (SVS)
  * RNA-Seq gene-expression TSVs
  * Clinical JSON entry

It consumes the GDC manifests/sample-sheets/metadata that already exist in
this workspace, resolves local file paths, and exports a compact JSON bundle
you can feed into downstream pipelines (wsi_mrna_pipeline, notebooks, etc.).

Example:
    python generate_patient_mapping.py --case TCGA-F4-6854

The script will emit outputs/mappings/TCGA-F4-6854.mapping.json by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

# ------------------ Defaults (update if directory layout changes) ------------------ #
ROOT = Path(__file__).resolve().parent

DEFAULT_SVS_SAMPLE_SHEET = ROOT / r"data/svs/gdc_sample_sheet.2025-05-13.tsv"
DEFAULT_SVS_MANIFEST = ROOT / r"data/svs/gdc_manifest.2025-05-13.133705.txt"
DEFAULT_SVS_METADATA = ROOT / r"data/svs/metadata.repository.2025-05-13.json"
DEFAULT_SVS_BASE = ROOT / r"data/svs/Image"

DEFAULT_MRNA_SAMPLE_SHEET = ROOT / r"data/mrna/gdc_sample_sheet.2025-05-13.tsv"
DEFAULT_MRNA_MANIFEST = ROOT / r"data/mrna/gdc_manifest.2025-05-13.065717.txt"
DEFAULT_MRNA_METADATA = ROOT / r"data/mrna/metadata.repository.2025-05-13.json"
DEFAULT_MRNA_BASE = ROOT / r"data/mrna/DATA"

DEFAULT_CLINICAL_JSON = ROOT / r"data/clinical.json"
DEFAULT_OUTPUT_DIR = ROOT / r"outputs/mappings"

# Metadata fields to keep (avoids dumping the entire huge record)
CORE_METADATA_FIELDS = [
    "data_category",
    "data_type",
    "data_format",
    "experimental_strategy",
    "platform",
    "state",
    "access",
    "file_size",
    "md5sum",
    "submitter_id",
    "analysis",
    "associated_entities",
    "annotations",
]


# ------------------ Helpers ------------------ #
def _load_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        return [dict(row) for row in reader]


def _load_manifest(path: Path) -> Dict[str, Dict[str, str]]:
    manifest: Dict[str, Dict[str, str]] = {}
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline().strip().split("\t")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if not parts or len(parts) < len(header):
                continue
            row = dict(zip(header, parts))
            manifest[row["id"]] = row
    return manifest


def _load_metadata(path: Path) -> Dict[str, Dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = {}
    for entry in data:
        fid = entry.get("file_id")
        if fid:
            meta[fid] = entry
    return meta


def _filter_metadata(entry: Optional[Dict]) -> Optional[Dict]:
    if not entry:
        return None
    return {k: entry[k] for k in CORE_METADATA_FIELDS if k in entry}


def _resolve_case_entries(records: Sequence[Dict[str, str]], case_id: str) -> List[Dict[str, str]]:
    return [
        row
        for row in records
        if row.get("Case ID", "").strip().upper() == case_id.upper().strip()
    ]


def _read_clinical(path: Path) -> Dict[str, Dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return {rec.get("submitter_id", "").upper(): rec for rec in records}


def _ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _build_file_entry(
    row: Dict[str, str],
    base_dir: Path,
    manifest: Dict[str, Dict[str, str]],
    metadata: Dict[str, Dict],
) -> Dict:
    file_id = row["File ID"]
    file_name = row["File Name"]
    folder = base_dir / file_id
    local_path = folder / file_name

    manifest_info = manifest.get(file_id)
    metadata_info = _filter_metadata(metadata.get(file_id))

    entry = {
        "file_id": file_id,
        "file_name": file_name,
        "local_path": str(local_path),
        "file_exists": local_path.exists(),
        "sample_sheet": {
            k: v for k, v in row.items() if k not in {"File ID", "File Name"}
        },
        "manifest": manifest_info,
        "metadata": metadata_info,
    }
    return entry


# ------------------ Main routine ------------------ #
def build_case_bundle(args) -> Dict:
    # Validate required resources
    for path, label in [
        (args.svs_sample_sheet, "SVS sample sheet"),
        (args.svs_manifest, "SVS manifest"),
        (args.svs_metadata, "SVS metadata"),
        (args.svs_base, "SVS base directory"),
        (args.mrna_sample_sheet, "mRNA sample sheet"),
        (args.mrna_manifest, "mRNA manifest"),
        (args.mrna_metadata, "mRNA metadata"),
        (args.mrna_base, "mRNA base directory"),
        (args.clinical_json, "clinical JSON"),
    ]:
        _ensure_exists(path, label)

    svs_rows = _load_tsv(args.svs_sample_sheet)
    mrna_rows = _load_tsv(args.mrna_sample_sheet)
    svs_manifest = _load_manifest(args.svs_manifest)
    mrna_manifest = _load_manifest(args.mrna_manifest)
    svs_metadata = _load_metadata(args.svs_metadata)
    mrna_metadata = _load_metadata(args.mrna_metadata)
    clinical_lookup = _read_clinical(args.clinical_json)

    case_id = args.case.strip()

    svs_matches = _resolve_case_entries(svs_rows, case_id)
    mrna_matches = _resolve_case_entries(mrna_rows, case_id)

    svs_entries = [
        _build_file_entry(row, args.svs_base, svs_manifest, svs_metadata)
        for row in svs_matches
    ]
    mrna_entries = [
        _build_file_entry(row, args.mrna_base, mrna_manifest, mrna_metadata)
        for row in mrna_matches
    ]

    clinical_entry = clinical_lookup.get(case_id.upper())

    bundle = {
        "case_submitter_id": case_id,
        "patient_clinical": clinical_entry,
        "svs_files": svs_entries,
        "mrna_files": mrna_entries,
        "source_files": {
            "svs_sample_sheet": str(args.svs_sample_sheet),
            "svs_manifest": str(args.svs_manifest),
            "svs_metadata": str(args.svs_metadata),
            "svs_base_dir": str(args.svs_base),
            "mrna_sample_sheet": str(args.mrna_sample_sheet),
            "mrna_manifest": str(args.mrna_manifest),
            "mrna_metadata": str(args.mrna_metadata),
            "mrna_base_dir": str(args.mrna_base),
            "clinical_json": str(args.clinical_json),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    missing = []
    if not svs_entries:
        missing.append("SVS sample")
    if not mrna_entries:
        missing.append("mRNA sample")
    if clinical_entry is None:
        missing.append("clinical record")

    if missing:
        bundle["warnings"] = [
            f"No {item} found for case {case_id}."
            for item in missing
        ]

    return bundle


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Match SVS, mRNA, and clinical data for a TCGA case.")
    parser.add_argument("--case", required=True, help="Case submitter ID (e.g., TCGA-F4-6854)")

    parser.add_argument("--svs-sample-sheet", type=Path, default=DEFAULT_SVS_SAMPLE_SHEET)
    parser.add_argument("--svs-manifest", type=Path, default=DEFAULT_SVS_MANIFEST)
    parser.add_argument("--svs-metadata", type=Path, default=DEFAULT_SVS_METADATA)
    parser.add_argument("--svs-base", type=Path, default=DEFAULT_SVS_BASE)

    parser.add_argument("--mrna-sample-sheet", type=Path, default=DEFAULT_MRNA_SAMPLE_SHEET)
    parser.add_argument("--mrna-manifest", type=Path, default=DEFAULT_MRNA_MANIFEST)
    parser.add_argument("--mrna-metadata", type=Path, default=DEFAULT_MRNA_METADATA)
    parser.add_argument("--mrna-base", type=Path, default=DEFAULT_MRNA_BASE)

    parser.add_argument("--clinical-json", type=Path, default=DEFAULT_CLINICAL_JSON)
    parser.add_argument("--output-json", type=Path, default=None,
                        help="Explicit path for output JSON. Defaults to outputs/mappings/<case>.mapping.json")

    args = parser.parse_args(argv)

    if args.output_json is None:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        args.output_json = DEFAULT_OUTPUT_DIR / f"{args.case}.mapping.json"
    else:
        args.output_json = Path(args.output_json)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)

    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        bundle = build_case_bundle(args)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    args.output_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[INFO] saved mapping for {args.case} -> {args.output_json}")

    summary = {
        "svs_count": len(bundle.get("svs_files", [])),
        "mrna_count": len(bundle.get("mrna_files", [])),
        "clinical_found": bundle.get("patient_clinical") is not None,
    }
    print(f"[INFO] summary: {summary}")
    if bundle.get("warnings"):
        for warn in bundle["warnings"]:
            print(f"[WARN] {warn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

