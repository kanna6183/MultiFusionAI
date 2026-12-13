"""NASA/IBM Prithvi-EO 2.0 foundation model integration and Sentinel-2 L2A adapter."""

from __future__ import annotations

from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .config import CFG
from .dataset_builder import _align_scl, _read_satellite_file, _read_scl_file, _resolve_manifest_path
from .feature_engineering import SENTINEL_BAND_NAMES
from .preprocessing import fill_missing_observations, mask_sentinel_clouds


# YieldFusionAI Sentinel-2 L2A band order:
#   ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
# Prithvi-EO 2.0 HLS band order ("B02", "B03", "B04", "B05", "B06", "B07"):
#   Blue (B2), Green (B3), Red (B4), Narrow NIR (B8A), SWIR1 (B11), SWIR2 (B12).
PRITHVI_BAND_MAPPING = (
    ("B2", "HLS_B02_Blue", 0),
    ("B3", "HLS_B03_Green", 1),
    ("B4", "HLS_B04_Red", 2),
    ("B8A", "HLS_B05_NarrowNIR", 7),
    ("B11", "HLS_B06_SWIR1", 8),
    ("B12", "HLS_B07_SWIR2", 9),
)
PRITHVI_S2_BAND_INDICES = tuple(idx for _, _, idx in PRITHVI_BAND_MAPPING)

PRITHVI_DEFAULT_REPO_ID = "ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL"
PRITHVI_CHECKPOINT_FILES = {
    "ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL": "Prithvi_EO_V2_100M_TL.pt",
    "ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL": "Prithvi_EO_V2_tiny_TL.pt",
    "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL": "Prithvi_EO_V2_300M_TL.pt",
}
PRITHVI_DEFAULT_MEAN = np.asarray([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0], dtype=np.float32)
PRITHVI_DEFAULT_STD = np.asarray([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0], dtype=np.float32)


def _parse_iso_dates(dates):
    if not dates:
        return []
    parsed = []
    for item in dates:
        dt = pd.to_datetime(item, utc=True)
        parsed.append(dt)
    return parsed


def _resample_frames_and_dates(stack, parsed_dates, num_frames=4, fallback_year=2020):
    """Sample or linearly align a T x H x W x C stack and dates to fixed `num_frames`."""
    t_raw = stack.shape[0]
    if t_raw == 0:
        raise ValueError("Cannot prepare Prithvi-EO input from zero acquisitions.")

    if parsed_dates and len(parsed_dates) == t_raw:
        years = np.asarray([dt.year for dt in parsed_dates], dtype=np.float32)
        doys = np.asarray([dt.timetuple().tm_yday for dt in parsed_dates], dtype=np.float32)
    else:
        years = np.full(t_raw, float(fallback_year), dtype=np.float32)
        doys = np.linspace(160.0, 275.0, t_raw, dtype=np.float32)

    if t_raw == 1:
        aligned = np.repeat(stack, num_frames, axis=0)
        coords = np.repeat(np.stack([years, doys], axis=-1), num_frames, axis=0)
        return aligned, coords

    if t_raw == num_frames:
        return stack, np.stack([years, doys], axis=-1)

    src_pos = np.linspace(0.0, 1.0, t_raw)
    dst_pos = np.linspace(0.0, 1.0, num_frames)
    aligned = np.empty((num_frames, *stack.shape[1:]), dtype=np.float32)
    coords = np.empty((num_frames, 2), dtype=np.float32)
    for i, pos in enumerate(dst_pos):
        right = int(np.searchsorted(src_pos, pos, side="left"))
        if right == 0:
            aligned[i] = stack[0]
            coords[i] = [years[0], doys[0]]
        elif right >= t_raw:
            aligned[i] = stack[-1]
            coords[i] = [years[-1], doys[-1]]
        else:
            left = right - 1
            frac = (pos - src_pos[left]) / (src_pos[right] - src_pos[left])
            aligned[i] = stack[left] * (1.0 - frac) + stack[right] * frac
            coords[i, 0] = round(float(years[left] * (1.0 - frac) + years[right] * frac))
            coords[i, 1] = float(doys[left] * (1.0 - frac) + doys[right] * frac)
    return aligned, coords


def _resize_patch_bilinear(stack, target_size):
    """Resize T x H x W x C spatially to target_size x target_size."""
    _, height, width, _ = stack.shape
    if height == target_size and width == target_size:
        return stack
    try:
        import cv2

        resized = np.empty((stack.shape[0], target_size, target_size, stack.shape[-1]), dtype=np.float32)
        for t in range(stack.shape[0]):
            resized[t] = cv2.resize(stack[t], (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        return resized
    except Exception:
        # Pure NumPy bilinear fallback
        y_idx = np.linspace(0, height - 1, target_size)
        x_idx = np.linspace(0, width - 1, target_size)
        y0 = np.floor(y_idx).astype(int)
        x0 = np.floor(x_idx).astype(int)
        y1 = np.minimum(y0 + 1, height - 1)
        x1 = np.minimum(x0 + 1, width - 1)
        wy = (y_idx - y0)[:, None, None]
        wx = (x_idx - x0)[None, :, None]
        top = stack[:, y0][:, :, x0] * (1.0 - wx) + stack[:, y0][:, :, x1] * wx
        bot = stack[:, y1][:, :, x0] * (1.0 - wx) + stack[:, y1][:, :, x1] * wx
        return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def prepare_prithvi_sample(
    reflectance,
    scl=None,
    dates=None,
    reflectance_scale=10000.0,
    latitude=np.nan,
    longitude=np.nan,
    year=2020,
    cutoff_date=None,
    num_frames=4,
    target_size=64,
    mean=PRITHVI_DEFAULT_MEAN,
    std=PRITHVI_DEFAULT_STD,
):
    """Convert one Sentinel-2 L2A stack (T x H x W x 10) into Prithvi-EO 2.0 inputs.

    Returns:
        tensor_cthw: float32 array of shape (6, num_frames, target_size, target_size)
        temporal_coords: float32 array of shape (num_frames, 2) with (year, julian_day)
        location_coords: float32 array of shape (2,) with (latitude, longitude)
        used_acquisitions: int number of raw acquisitions on or before cutoff_date
    """
    stack = np.asarray(reflectance, dtype=np.float32)
    if stack.ndim != 4 or stack.shape[-1] != len(SENTINEL_BAND_NAMES):
        raise ValueError("Expected reflectance shaped T x H x W x 10.")

    parsed_dates = _parse_iso_dates(dates)
    if cutoff_date is not None:
        if not parsed_dates or len(parsed_dates) != stack.shape[0]:
            raise ValueError("Acquisition dates are required to enforce a pre-harvest cutoff.")
        cutoff_ts = pd.to_datetime(cutoff_date, utc=True)
        # End-of-day inclusive cutoff when date string has no time component.
        if cutoff_ts.hour == 0 and cutoff_ts.minute == 0 and cutoff_ts.second == 0:
            cutoff_ts = cutoff_ts + pd.Timedelta(hours=23, minutes=59, seconds=59)
        keep = [i for i, dt in enumerate(parsed_dates) if dt <= cutoff_ts]
        if not keep:
            raise ValueError(f"No satellite acquisitions available on or before {cutoff_date}.")
        stack = stack[keep]
        if scl is not None:
            scl = np.asarray(scl)[keep]
        parsed_dates = [parsed_dates[i] for i in keep]

    used_acquisitions = int(stack.shape[0])

    # Select the 6 HLS-equivalent bands and convert reflectance to Prithvi's 0..10000 scale.
    hls_stack = stack[..., PRITHVI_S2_BAND_INDICES]
    scale = float(reflectance_scale)
    if scale <= 10.0:
        # Input was already normalized to ~[0, 1]; convert back to 0..10000 L2A scale.
        hls_stack = hls_stack * 10000.0
    elif abs(scale - 10000.0) > 1e-3:
        hls_stack = (hls_stack / scale) * 10000.0

    if scl is not None:
        hls_stack, _ = mask_sentinel_clouds(hls_stack, scl)
        # Fall back cleanly if all pixels in a rare early single-frame cutout are cloud-masked.
        if np.isfinite(hls_stack).sum() == 0:
            hls_stack = stack[..., PRITHVI_S2_BAND_INDICES]
            if scale <= 10.0:
                hls_stack = hls_stack * 10000.0
            elif abs(scale - 10000.0) > 1e-3:
                hls_stack = (hls_stack / scale) * 10000.0

    hls_stack = fill_missing_observations(hls_stack)
    hls_stack, temporal_coords = _resample_frames_and_dates(
        hls_stack, parsed_dates, num_frames=num_frames, fallback_year=int(year)
    )
    hls_stack = _resize_patch_bilinear(hls_stack, target_size=target_size)

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 1, 6)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 1, 6)
    normalized = (hls_stack - mean_arr) / std_arr

    # (T, H, W, C) -> (C, T, H, W)
    tensor_cthw = np.moveaxis(normalized, -1, 0).astype(np.float32)
    location_coords = np.asarray(
        [
            float(latitude) if np.isfinite(latitude) else 0.0,
            float(longitude) if np.isfinite(longitude) else 0.0,
        ],
        dtype=np.float32,
    )
    return tensor_cthw, temporal_coords.astype(np.float32), location_coords, used_acquisitions


def download_prithvi_checkpoint(
    repo_id=PRITHVI_DEFAULT_REPO_ID,
    cache_dir=None,
):
    """Download official Prithvi-EO 2.0 config, model definition, and weights from HuggingFace."""
    from huggingface_hub import hf_hub_download

    if repo_id not in PRITHVI_CHECKPOINT_FILES:
        raise ValueError(f"Unsupported Prithvi-EO repo_id: {repo_id}")
    ckpt_name = PRITHVI_CHECKPOINT_FILES[repo_id]
    cache_dir = Path(cache_dir) if cache_dir is not None else None

    config_path = Path(
        hf_hub_download(repo_id=repo_id, filename="config.json", cache_dir=cache_dir)
    )
    mae_path = Path(
        hf_hub_download(repo_id=repo_id, filename="prithvi_mae.py", cache_dir=cache_dir)
    )
    weights_path = Path(
        hf_hub_download(repo_id=repo_id, filename=ckpt_name, cache_dir=cache_dir)
    )
    return {
        "repo_id": repo_id,
        "checkpoint_file": ckpt_name,
        "config_path": str(config_path),
        "mae_path": str(mae_path),
        "weights_path": str(weights_path),
        "config": json.loads(config_path.read_text(encoding="utf-8")),
    }


class PrithviEOFeatureExtractor:
    """Frozen pretrained Prithvi-EO 2.0 encoder for geospatial feature extraction."""

    def __init__(
        self,
        repo_id=PRITHVI_DEFAULT_REPO_ID,
        target_size=64,
        batch_size=16,
        device=None,
        cache_dir=None,
        use_location_coords=True,
    ):
        self.repo_id = repo_id
        self.target_size = int(target_size)
        self.batch_size = int(batch_size)
        self.cache_dir = cache_dir
        self.device_name = device
        self.use_location_coords = bool(use_location_coords)
        self.model = None
        self.metadata_ = None

    def load(self):
        import torch

        if self.model is not None:
            return self
        info = download_prithvi_checkpoint(self.repo_id, cache_dir=self.cache_dir)
        cfg = info["config"]["pretrained_cfg"]

        spec = importlib.util.spec_from_file_location("prithvi_mae_hf", info["mae_path"])
        module = importlib.util.module_from_spec(spec)
        sys.modules["prithvi_mae_hf"] = module
        spec.loader.exec_module(module)

        model = module.PrithviMAE(
            img_size=self.target_size,
            patch_size=tuple(cfg["patch_size"]),
            num_frames=int(cfg["num_frames"]),
            in_chans=int(cfg["in_chans"]),
            embed_dim=int(cfg["embed_dim"]),
            depth=int(cfg["depth"]),
            num_heads=int(cfg["num_heads"]),
            decoder_embed_dim=int(cfg["decoder_embed_dim"]),
            decoder_depth=int(cfg["decoder_depth"]),
            decoder_num_heads=int(cfg["decoder_num_heads"]),
            mlp_ratio=float(cfg["mlp_ratio"]),
            coords_encoding=cfg.get("coords_encoding"),
            coords_scale_learn=bool(cfg.get("coords_scale_learn", False)),
            norm_pix_loss=bool(cfg.get("norm_pix_loss", False)),
        )
        state = torch.load(info["weights_path"], map_location="cpu", weights_only=True)
        # Drop fixed pos_embed buffers if target_size differs from pretrained img_size;
        # PrithviViT interpolates pos_embed dynamically on forward_features().
        model_state = model.state_dict()
        filtered_state = {
            k: v
            for k, v in state.items()
            if k in model_state and model_state[k].shape == v.shape
        }
        missing, unexpected = model.load_state_dict(filtered_state, strict=False)
        # Verify only pos_embed buffers differed when resizing img_size.
        non_pos_missing = [k for k in missing if "pos_embed" not in k]
        if non_pos_missing:
            raise RuntimeError(f"Unexpected missing Prithvi weights: {non_pos_missing}")

        if self.device_name is None:
            self.device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(self.device_name)
        model.to(self.device)
        model.eval()
        self.model = model
        self.pretrained_cfg_ = cfg
        self.metadata_ = {
            "repo_id": self.repo_id,
            "checkpoint_file": info["checkpoint_file"],
            "license": "Apache-2.0",
            "paper_id": cfg.get("paper_ids", "arXiv:2412.02732"),
            "embed_dim": int(cfg["embed_dim"]),
            "num_frames": int(cfg["num_frames"]),
            "patch_size": list(cfg["patch_size"]),
            "target_size": self.target_size,
            "bands_mapped": [item[0] + "->" + item[1] for item in PRITHVI_BAND_MAPPING],
            "mean": list(cfg["mean"]),
            "std": list(cfg["std"]),
            "coords_encoding": cfg.get("coords_encoding"),
            "device": self.device_name,
            "unexpected_keys": unexpected,
        }
        return self

    def extract_from_manifest(self, manifest_df, manifest_dir, cutoff_dates=None):
        """Extract frozen Prithvi-EO embeddings for all manifest rows.

        Returns a dict with:
            cls_embeddings: (N, D)
            patch_mean_embeddings: (N, D)
            pooled_embeddings: (N, 2*D) concatenation of [cls, patch_mean]
            temporal_embeddings: (N, T=4, D) spatially pooled per time step
            used_acquisitions: (N,) int counts
            metadata: dict describing checkpoint and preprocessing
        """
        import torch

        self.load()
        cfg = self.pretrained_cfg_
        num_frames = int(cfg["num_frames"])
        mean = np.asarray(cfg["mean"], dtype=np.float32)
        std = np.asarray(cfg["std"], dtype=np.float32)
        manifest_dir = Path(manifest_dir)

        tensors, t_coords, l_coords, acq_counts = [], [], [], []
        for idx, row in manifest_df.reset_index(drop=True).iterrows():
            stack, embedded_scl, embedded_scale, dates = _read_satellite_file(
                _resolve_manifest_path(row["satellite_path"], manifest_dir)
            )
            scl = embedded_scl
            scl_path = row.get("scl_path")
            if pd.notna(scl_path) and str(scl_path).strip():
                scl = _read_scl_file(_resolve_manifest_path(scl_path, manifest_dir))
            if scl is not None:
                scl = _align_scl(scl, stack.shape[0])

            scale_val = row.get("reflectance_scale", np.nan)
            scale = (
                float(scale_val)
                if pd.notna(scale_val)
                else (embedded_scale if embedded_scale is not None else 10000.0)
            )
            if not dates and "satellite_acquisition_dates" in row and pd.notna(row["satellite_acquisition_dates"]):
                dates = json.loads(row["satellite_acquisition_dates"])

            cutoff = cutoff_dates[idx] if cutoff_dates is not None else None
            x_cthw, tc, lc, n_used = prepare_prithvi_sample(
                stack,
                scl=scl,
                dates=dates,
                reflectance_scale=scale,
                latitude=row.get("latitude", np.nan),
                longitude=row.get("longitude", np.nan),
                year=int(row["year"]),
                cutoff_date=cutoff,
                num_frames=num_frames,
                target_size=self.target_size,
                mean=mean,
                std=std,
            )
            tensors.append(x_cthw)
            t_coords.append(tc)
            l_coords.append(lc)
            acq_counts.append(n_used)

        x_all = np.stack(tensors).astype(np.float32)
        tc_all = np.stack(t_coords).astype(np.float32)
        lc_all = np.stack(l_coords).astype(np.float32)

        cls_list, mean_list, temp_list = [], [], []
        has_loc = self.use_location_coords and np.any(lc_all != 0.0)
        with torch.no_grad():
            for start in range(0, len(x_all), self.batch_size):
                end = start + self.batch_size
                xb = torch.from_numpy(x_all[start:end]).to(self.device)
                tcb = torch.from_numpy(tc_all[start:end]).to(self.device)
                lcb = torch.from_numpy(lc_all[start:end]).to(self.device) if has_loc else None
                feats = self.model.encoder.forward_features(
                    xb, temporal_coords=tcb, location_coords=lcb
                )
                last = feats[-1]  # (B, 1 + T*H_p*W_p, D)
                cls_tok = last[:, 0, :].cpu().numpy()
                patch_toks = last[:, 1:, :]
                patch_mean = patch_toks.mean(dim=1).cpu().numpy()
                bsz, n_tok, dim = patch_toks.shape
                temporal = (
                    patch_toks.reshape(bsz, num_frames, n_tok // num_frames, dim)
                    .mean(dim=2)
                    .cpu()
                    .numpy()
                )
                cls_list.append(cls_tok)
                mean_list.append(patch_mean)
                temp_list.append(temporal)

        cls_emb = np.concatenate(cls_list, axis=0).astype(np.float32)
        patch_mean_emb = np.concatenate(mean_list, axis=0).astype(np.float32)
        temporal_emb = np.concatenate(temp_list, axis=0).astype(np.float32)
        pooled_emb = np.concatenate([cls_emb, patch_mean_emb], axis=1).astype(np.float32)

        return {
            "cls_embeddings": cls_emb,
            "patch_mean_embeddings": patch_mean_emb,
            "pooled_embeddings": pooled_emb,
            "temporal_embeddings": temporal_emb,
            "used_acquisitions": np.asarray(acq_counts, dtype=int),
            "metadata": self.metadata_,
        }


def load_or_extract_prithvi_embeddings(
    manifest_df,
    manifest_dir,
    cache_tag="season_end",
    cutoff_dates=None,
    repo_id=PRITHVI_DEFAULT_REPO_ID,
    target_size=64,
    use_location_coords=True,
    cfg=CFG,
    force=False,
):
    """Cache-backed Prithvi-EO embedding extraction keyed by manifest, repo, and cutoff."""
    sig_payload = json.dumps(
        {
            "repo_id": repo_id,
            "target_size": int(target_size),
            "use_location_coords": bool(use_location_coords),
            "cache_tag": cache_tag,
            "samples": manifest_df["sample_id"].astype(str).tolist(),
            "cutoffs": list(cutoff_dates) if cutoff_dates is not None else None,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:12]
    cache_dir = cfg.data_dir / "processed" / "prithvi_eo" / f"{cache_tag}_{digest}"
    npz_path = cache_dir / "embeddings.npz"
    meta_path = cache_dir / "prithvi_metadata.json"

    if not force and npz_path.is_file() and meta_path.is_file():
        with np.load(npz_path, allow_pickle=False) as arc:
            result = {key: arc[key] for key in arc.files}
        result["metadata"] = json.loads(meta_path.read_text(encoding="utf-8"))
        return result

    extractor = PrithviEOFeatureExtractor(
        repo_id=repo_id,
        target_size=target_size,
        use_location_coords=use_location_coords,
    )
    result = extractor.extract_from_manifest(
        manifest_df, manifest_dir, cutoff_dates=cutoff_dates
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        cls_embeddings=result["cls_embeddings"],
        patch_mean_embeddings=result["patch_mean_embeddings"],
        pooled_embeddings=result["pooled_embeddings"],
        temporal_embeddings=result["temporal_embeddings"],
        used_acquisitions=result["used_acquisitions"],
    )
    meta_path.write_text(json.dumps(result["metadata"], indent=2), encoding="utf-8")
    return result
