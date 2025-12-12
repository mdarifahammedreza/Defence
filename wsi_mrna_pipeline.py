#!/usr/bin/env python3
"""
run_full_wsi_mrna_pipeline.py

Usage (example):
    python run_full_wsi_mrna_pipeline.py --mapping mapping.json
Or run interactively by editing the PATH constants below.

Requirements:
    pip install torch torchvision openslide-python scikit-learn pandas numpy tqdm pillow
    (OpenSlide binary required for openslide-python - optional, script will warn if missing)

This script:
 - creates outputs/tiles, outputs/embeddings, outputs/models, outputs/results
 - reads mapping JSON or explicit triples (tsv_path, svs_path, clinical_json)
 - robustly loads mRNA TSVs -> builds gene matrix -> PCA latent
 - extracts tiles from .svs (TILE_SIZE default 224)
 - computes patch embeddings with ResNet50 on GPU using AMP
 - mean-pools patch embeddings -> slide embeddings
 - saves artifacts (CSVs, pickles)
"""
import argparse
import json
import os
from pathlib import Path
import random
import pickle
import traceback
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision.transforms as T
# Import Dataset and DataLoader after torch is fully initialized
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---------------- USER CONFIG (edit or use CLI) ----------------
# You can override these with CLI args
MAPPING_JSON = None  # path to mapping JSON that contains entries with fields: caseId, tsv (filename), tsv_file_id (folder), svs (filename), svs_file_id (folder)
# OR you can provide mapping as a list of dicts via --mapping
DEFAULT_MRNA_BASE = Path(r"E:\Research\data\mrna")
DEFAULT_SVS_BASE = Path(r"E:\Research\data\svs")
DEFAULT_CLINICAL_BASE = Path(r"E:\Research\data\clinical")

OUTPUT_ROOT = Path(r"E:\Research\outputs")  # will create outputs/tiles, embeddings, models, results

# Extraction / embedding hyperparams
TILE_SIZE = 224                # <-- you asked to change to 224
MAX_TILES_PER_SLIDE = 300
PATCH_EMBED_DIM = 1024
MRNA_PCA_DIM = 128
BATCH_SIZE = 8                 # for RTX 3050, adjust if OOM
NUM_WORKERS = 4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------------------------------------------------------

# Setup deterministic seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Create output directories
TILE_ROOT = OUTPUT_ROOT / "tiles"
EMB_ROOT = OUTPUT_ROOT / "embeddings"
PATCH_EMB_CACHE = EMB_ROOT / "patch_embs"
MODEL_ROOT = OUTPUT_ROOT / "models"
RESULT_ROOT = OUTPUT_ROOT / "results"
for d in (TILE_ROOT, EMB_ROOT, PATCH_EMB_CACHE, MODEL_ROOT, RESULT_ROOT):
    d.mkdir(parents=True, exist_ok=True)

# Optional: try import OpenSlide
try:
    import openslide
except Exception as e:
    openslide = None
    print("WARNING: openslide not installed or not found. Tile extraction will fail without it.")
    print("Install openslide-python and the OpenSlide binary for your OS.")

# ---------------- Utility: load mapping ----------------
def load_mapping_from_json(json_path: Path, mrna_base: Path, svs_base: Path) -> List[Dict]:
    """
    Expects JSON array of records or a dict that contains a list.
    Each record should include: caseId, tsv, tsv_file_id, svs, svs_file_id
    Builds absolute paths for tsv_path and svs_path.
    """
    data = json.load(open(json_path, "r"))
    if isinstance(data, dict):
        # find first list
        for v in data.values():
            if isinstance(v, list):
                data = v
                break
    records = []
    skipped = 0
    for rec in data:
        # try different field names gracefully
        case = rec.get("caseId") or rec.get("case_id") or rec.get("submitter_id") or rec.get("case_id_tcga")
        tsv_name = rec.get("tsv") or rec.get("rna_file") or rec.get("rna_tsv")
        tsv_folder = rec.get("tsv_file_id") or rec.get("tsv_folder")
        svs_name = rec.get("svs") or rec.get("svs_file") or rec.get("wsi_file")
        svs_folder = rec.get("svs_file_id") or rec.get("svs_folder")
        if not (case and tsv_name and tsv_folder and svs_name and svs_folder):
            skipped += 1
            continue
        tsv_path = (mrna_base / str(tsv_folder) / str(tsv_name)).resolve()
        svs_path = (svs_base / str(svs_folder) / str(svs_name)).resolve()
        records.append({"caseId": str(case), "tsv_path": tsv_path, "svs_path": svs_path})
    print(f"[mapping] loaded {len(records)} records (skipped {skipped} invalid entries)")
    return records

def build_mapping_from_triplets(triplets: List[Dict]) -> List[Dict]:
    """
    Accepts list of dicts with explicit keys: caseId, tsv_path, svs_path (Path or str).
    """
    recs = []
    for t in triplets:
        recs.append({"caseId": str(t["caseId"]), "tsv_path": Path(t["tsv_path"]).resolve(), "svs_path": Path(t["svs_path"]).resolve()})
    return recs

# ---------------- Robust mRNA TSV loader ----------------
def read_mrna_star_tsv(tsv_path: Path):
    """
    Robust STAR RNA-Seq TSV loader:
      - handles optional comment header row (starting with '#')
      - finds gene_id column, strips versions ('.15')
      - removes rows starting with 'N_'
      - selects expression column in priority: tpm_unstranded -> tpm -> fpkm_unstranded -> fpkm -> fpkm_uq_unstranded
      - collapses duplicate gene_ids by mean
      - returns pd.Series indexed by gene_id (no version) of floats
    """
    try:
        # read lines to detect header index
        text = open(tsv_path, "r", encoding="utf-8", errors="ignore").read().splitlines()
        if len(text) == 0:
            print(f"[WARN] empty file: {tsv_path}")
            return None
        header_idx = 1 if text[0].startswith("#") else 0
        df = pd.read_csv(tsv_path, sep="\t", header=header_idx, engine="python")
    except Exception as e:
        print(f"[ERROR] reading {tsv_path}: {e}")
        return None

    candidate_gene_cols = [c for c in df.columns if "gene" in str(c).lower()]
    if len(candidate_gene_cols) == 0:
        print(f"[WARN] no gene-id column in {tsv_path}. Columns: {list(df.columns)[:10]}")
        return None
    gene_col = candidate_gene_cols[0]
    df[gene_col] = df[gene_col].astype(str).str.split(".").str[0]
    # drop QC rows starting with N_
    df = df[~df[gene_col].astype(str).str.startswith("N_")]
    # pick expression column
    possible = ["tpm_unstranded", "tpm", "fpkm_unstranded", "fpkm", "fpkm_uq_unstranded"]
    expr_col = None
    for p in possible:
        if p in df.columns:
            expr_col = p
            break
    if expr_col is None:
        # fallback: find first numeric column excluding gene_col
        for c in df.columns:
            if c == gene_col: continue
            if pd.api.types.is_numeric_dtype(df[c]):
                expr_col = c; break
    if expr_col is None:
        print(f"[WARN] no expression column found in {tsv_path}. Columns: {list(df.columns)[:20]}")
        return None
    # collapse duplicates
    df2 = df[[gene_col, expr_col]].groupby(gene_col, as_index=True).mean()
    s = pd.to_numeric(df2[expr_col], errors="coerce").fillna(0.0)
    return s

def build_mrna_matrix(records: List[Dict], top_genes: int = 8000):
    series_map = {}
    gene_freq = {}
    for rec in tqdm(records, desc="Loading mRNA TSVs"):
        cid = rec["caseId"]; p = rec["tsv_path"]
        if not p.exists():
            # warn but continue
            print(f"[WARN] missing tsv for {cid}: {p}")
            continue
        s = read_mrna_star_tsv(p)
        if s is None:
            continue
        series_map[cid] = s
        for g in s.index:
            gene_freq[g] = gene_freq.get(g, 0) + 1

    if len(series_map) == 0:
        raise RuntimeError("No mRNA samples loaded. Check paths/JSON.")

    # keep most frequent genes
    genes_sorted = sorted(gene_freq.items(), key=lambda x: x[1], reverse=True)
    genes_keep = [g for g, _ in genes_sorted[:top_genes]]

    sample_ids = list(series_map.keys())
    mat = np.zeros((len(sample_ids), len(genes_keep)), dtype=np.float32)
    for i, sid in enumerate(sample_ids):
        vec = series_map[sid]
        # vectorize with get (missing -> 0.0)
        mat[i, :] = np.array([vec.get(g, 0.0) for g in genes_keep], dtype=np.float32)
    mrna_df = pd.DataFrame(mat, index=sample_ids, columns=genes_keep)
    return mrna_df

def preprocess_mrna(df: pd.DataFrame, pca_dim: int = MRNA_PCA_DIM):
    X = np.log1p(df.values)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    pca = PCA(n_components=min(pca_dim, Xs.shape[1])).fit(Xs)
    Xp = pca.transform(Xs)
    latent = pd.DataFrame(Xp, index=df.index)
    meta = {"scaler": scaler, "pca": pca, "kept_genes": df.columns.tolist()}
    return latent, meta

# ---------------- Tile extraction ----------------
def extract_tiles_for_wsi(wsi_path: Path, out_dir: Path, tile_size: int = TILE_SIZE, limit: int = MAX_TILES_PER_SLIDE):
    if openslide is None:
        raise RuntimeError("OpenSlide not available.")
    out_dir.mkdir(parents=True, exist_ok=True)
    slide = openslide.OpenSlide(str(wsi_path))
    w, h = slide.dimensions
    # thumbnail for tissue mask
    thumb = slide.get_thumbnail((max(1, w//64), max(1, h//64))).convert("RGB")
    thumb_np = np.asarray(thumb); gray = thumb_np.mean(axis=2).astype(np.float32)
    mask = gray < (gray.mean() * 0.9)
    positions = []
    # iterate grid
    step = tile_size
    for y in range(0, max(1, h - tile_size), step):
        if len(positions) >= limit: break
        for x in range(0, max(1, w - tile_size), step):
            sx = int(x / max(1, w - 1) * (mask.shape[1] - 1))
            sy = int(y / max(1, h - 1) * (mask.shape[0] - 1))
            if mask[sy, sx]:
                positions.append((x, y))
            if len(positions) >= limit: break
    if len(positions) == 0:
        # fallback uniform grid
        for y in range(0, max(1, h - tile_size), step):
            for x in range(0, max(1, w - tile_size), step):
                positions.append((x, y))
                if len(positions) >= limit: break
            if len(positions) >= limit: break

    # save tiles (as npy)
    for i, (x, y) in enumerate(positions):
        tile = slide.read_region((x, y), 0, (tile_size, tile_size)).convert("RGB")
        arr = np.asarray(tile)
        np.save(out_dir / f"tile_{i:05d}.npy", arr)
    slide.close()
    return len(positions)

def extract_all_tiles(records: List[Dict], tile_root: Path, redo_missing: bool = True, min_tiles_threshold: int = 20, tile_size: int = TILE_SIZE):
    n_extracted = 0
    for rec in tqdm(records, desc="Tiles extraction"):
        cid = rec["caseId"]; out_dir = tile_root / cid
        if out_dir.exists() and len(list(out_dir.glob("*.npy"))) >= min_tiles_threshold:
            continue
        if not rec["svs_path"].exists():
            print(f"[WARN] missing WSI: {rec['svs_path']} (caseId={cid})")
            continue
        try:
            n = extract_tiles_for_wsi(rec["svs_path"], out_dir, tile_size=tile_size, limit=MAX_TILES_PER_SLIDE)
            n_extracted += 1
            print(f"  extracted {n} tiles for {cid}")
        except Exception as e:
            print(f"[ERROR] failed extracting {cid}: {e}")
            traceback.print_exc()
    return n_extracted

# ---------------- Patch embedder (ResNet50) ----------------
class PatchEmbedder(nn.Module):
    def __init__(self, out_dim: int = PATCH_EMBED_DIM):
        super().__init__()
        # Use torchvision ResNet50 instead of timm
        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        # Remove the final fully connected layer and average pooling
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # Remove avgpool and fc
        # ResNet50 feature dimension is 2048
        feat_dim = 2048
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(feat_dim, out_dim)
    def forward(self, x):
        feats = self.backbone(x)  # Shape: [B, 2048, H, W]
        pooled = self.pool(feats).flatten(1)  # Shape: [B, 2048]
        return self.fc(pooled)  # Shape: [B, out_dim]

# ---------------- Dataset to load tiles for a slide ----------------
class TileDataset(Dataset):
    def __init__(self, tile_paths, transform=None):
        self.files = list(tile_paths)
        self.transform = transform
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        path = self.files[idx]
        arr = np.load(str(path))
        img = Image.fromarray(arr)
        if self.transform:
            img = self.transform(img)
        return img, str(path.name)

# ---------------- Compute slide embeddings (uses GPU & AMP) ----------------
def compute_slide_embeddings(records: List[Dict], embedder: PatchEmbedder, tile_root: Path,
                             max_tiles: int = MAX_TILES_PER_SLIDE, cache_patch_emb: bool = False,
                             batch_size: int = BATCH_SIZE, num_workers: int = NUM_WORKERS):
    embedder = embedder.to(DEVICE); embedder.eval()
    slide_emb = {}
    # transform: match timm/resnet50 pretrained input size 224
    transform = T.Compose([
        T.Resize((TILE_SIZE, TILE_SIZE)),
        T.ToTensor(),            # [0,1]
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    for rec in tqdm(records, desc="Computing slide embeddings"):
        cid = rec["caseId"]
        tdir = tile_root / cid
        if not tdir.exists():
            slide_emb[cid] = np.zeros((PATCH_EMBED_DIM,), dtype=np.float32)
            continue
        tile_files = sorted(tdir.glob("*.npy"))[:max_tiles]
        if len(tile_files) == 0:
            slide_emb[cid] = np.zeros((PATCH_EMBED_DIM,), dtype=np.float32)
            continue

        ds = TileDataset(tile_files, transform=transform)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        all_embs = []
        with torch.no_grad():
            for imgs, _names in loader:
                imgs = imgs.to(DEVICE, non_blocking=True)
                # AMP autocast
                with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                    emb = embedder(imgs)
                all_embs.append(emb.cpu())
        if len(all_embs) == 0:
            slide_emb[cid] = np.zeros((PATCH_EMBED_DIM,), dtype=np.float32)
            continue
        all_embs = torch.cat(all_embs, dim=0)
        slide_vec = all_embs.mean(dim=0).numpy()
        slide_emb[cid] = slide_vec
        if cache_patch_emb:
            np.save(PATCH_EMB_CACHE / f"{cid}_patch_embs.npy", all_embs.numpy())
    return slide_emb

# ---------------- Main pipeline ----------------
def main(records: List[Dict], delete_previous_tiles: bool = False, tile_size: int = TILE_SIZE,
         compute_embeddings: bool = True, cache_patch_emb: bool = False):
    print("DEVICE:", DEVICE, "torch.cuda.is_available:", torch.cuda.is_available())
    print("Total records:", len(records))

    # 1) optionally delete tiles
    if delete_previous_tiles:
        print("Deleting previous tiles in", TILE_ROOT)
        for d in TILE_ROOT.iterdir():
            if d.is_dir():
                for f in d.glob("*.npy"):
                    f.unlink()
                try:
                    d.rmdir()
                except Exception:
                    pass

    # 2) extract tiles
    print("Extracting tiles (skips slides with >=20 tiles)...")
    n = extract_all_tiles(records, TILE_ROOT, redo_missing=True, min_tiles_threshold=20, tile_size=tile_size)
    print("Tile extraction attempted for", n, "slides.")

    # 3) load mRNA TSVs -> build matrix -> PCA latent
    print("Building mRNA expression matrix (may take time)...")
    mrna_df = build_mrna_matrix(records, top_genes=8000)
    mrna_csv = EMB_ROOT / "mrna_matrix.csv"
    mrna_df.to_csv(mrna_csv)
    print("Saved raw mRNA matrix to", mrna_csv, "shape:", mrna_df.shape)

    print("Preprocessing mRNA (log1p + StandardScaler + PCA)...")
    mrna_latent, mrna_meta = preprocess_mrna(mrna_df, pca_dim=MRNA_PCA_DIM)
    mrna_latent.to_csv(EMB_ROOT / "mrna_latent.csv")
    with open(EMB_ROOT / "mrna_meta.pkl", "wb") as f:
        pickle.dump(mrna_meta, f)
    print("Saved mRNA latent (shape {}) and meta.".format(mrna_latent.shape))

    # 4) compute slide embeddings (mean pooled)
    if compute_embeddings:
        print("Computing slide embeddings (mean pooling) using ResNet50 backbone...")
        embedder = PatchEmbedder().to(DEVICE)
        # warmup model (load weights into GPU)
        _ = next(embedder.parameters()).device
        slide_emb = compute_slide_embeddings(records, embedder, TILE_ROOT, max_tiles=MAX_TILES_PER_SLIDE,
                                             cache_patch_emb=cache_patch_emb, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
        # save slide embeddings to CSV & pickle
        pd.DataFrame.from_dict(slide_emb, orient="index").to_csv(EMB_ROOT / "slide_emb.csv")
        with open(EMB_ROOT / "slide_emb.pkl", "wb") as f:
            pickle.dump(slide_emb, f)
        print("Saved slide embeddings (count {})".format(len(slide_emb)))
    else:
        print("Skipping slide embedding computation (compute_embeddings=False)")
        slide_emb = {}
        pkl = EMB_ROOT / "slide_emb.pkl"
        if pkl.exists():
            with open(pkl, "rb") as f:
                slide_emb = pickle.load(f)

    # 5) combine features (slide_emb + mrna_latent)
    common_ids = sorted(set(slide_emb.keys()) & set(mrna_latent.index))
    if len(common_ids) == 0:
        print("[WARN] no overlap between slide embeddings and mRNA latent.")
    else:
        S = np.stack([slide_emb[cid] for cid in common_ids], axis=0)
        R = mrna_latent.loc[common_ids].values
        feat_mat = np.concatenate([S, R], axis=1)
        feat_df = pd.DataFrame(feat_mat, index=common_ids)
        feat_df.to_csv(EMB_ROOT / "feature_matrix_slide_mrna.csv")
        print("Saved combined feature matrix for", len(common_ids), "samples to", EMB_ROOT / "feature_matrix_slide_mrna.csv")

    # 6) summary
    summary = {
        "n_records": len(records),
        "n_mrna_samples": mrna_df.shape[0],
        "n_genes_kept": mrna_df.shape[1],
        "mrna_latent_shape": mrna_latent.shape,
        "n_slide_emb": len(slide_emb),
        "common_ids": len(common_ids),
        "device": str(DEVICE)
    }
    with open(RESULT_ROOT / "summary.pkl", "wb") as f:
        pickle.dump(summary, f)
    print("Pipeline complete. Summary:", summary)

# ---------------- CLI & example usage ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", type=str, default=None,
                        help="Path to mapping JSON. If not provided, you can pass --triplet for single case triple (can be repeated).")
    parser.add_argument("--triplet", action="append", nargs=3, metavar=('CASEID','TSVPATH','SVSPATH'),
                        help="Provide one triple: caseId tsv_path svs_path. Can be used multiple times.")
    parser.add_argument("--mrna_base", type=str, default=str(DEFAULT_MRNA_BASE))
    parser.add_argument("--svs_base", type=str, default=str(DEFAULT_SVS_BASE))
    parser.add_argument("--delete_tiles", action="store_true", help="Delete previous tiles before extraction")
    parser.add_argument("--tile_size", type=int, default=TILE_SIZE)
    parser.add_argument("--no_embed", action="store_true", help="Skip computing slide embeddings (if already computed)")
    parser.add_argument("--cache_patch_emb", action="store_true", help="Save per-slide patch embeddings")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()

    if args.mapping:
        recs = load_mapping_from_json(Path(args.mapping), Path(args.mrna_base), Path(args.svs_base))
    elif args.triplet:
        triplets = []
        for t in args.triplet:
            triplets.append({"caseId": t[0], "tsv_path": t[1], "svs_path": t[2]})
        recs = build_mapping_from_triplets(triplets)
    else:
        # fallback: if you want to run against a single example - edit here
        print("No mapping or triplets provided. Exiting. Use --mapping mapping.json or --triplet CASE TSV SVS")
        exit(1)

    # override global batch/worker sizes
    BATCH_SIZE = args.batch_size
    NUM_WORKERS = args.num_workers
    TILE_SIZE = args.tile_size

    main(recs, delete_previous_tiles=args.delete_tiles, tile_size=TILE_SIZE,
         compute_embeddings=(not args.no_embed), cache_patch_emb=args.cache_patch_emb)
