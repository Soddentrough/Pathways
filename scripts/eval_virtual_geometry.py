#!/usr/bin/env python3
"""
Automated Evaluation Harness for Pathways Virtualized Cluster-DAG + GPU-Driven < 1 px TLAS Cut.

Suites:
  1. L0-Reference Visual Fidelity & Pop-In Continuity Curve (Candidate 1.0 px vs L0 0.0 px)
  2. Image-Space Crack / Seam / Hole Detector along sector borders (--world-cluster-debug 1)
  3. LOD-Level Palette Distribution & Screen-Space Error Responsiveness (0.25 vs 1.0 vs 3.0 px)
  4. Shared Instancing Invariant, Telemetry & Performance Gate (radius 2 vs radius 3)
  5. Visual Triage Diff Strip & JSON Report Scorecard

Usage:
  python scripts/eval_virtual_geometry.py
  python scripts/eval_virtual_geometry.py --quick
  python scripts/eval_virtual_geometry.py --exe build/windows-clang-release/bin/pathways.exe --out-dir output/eval_virtual_geometry
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


VAL_ERR_RE = re.compile(r"Validation\s+Errors?\s*:\s*(\d+)", re.IGNORECASE)

LOD_BUCKET_NAMES = ("L0_green", "L1_cyan", "L2_yellow", "L3_orange", "L4plus_magenta")

GPU_INDEX: int | None = None


def detect_default_exe() -> Path:
    if sys.platform == "win32":
        return Path("build/windows-clang-release/bin/pathways.exe")
    for candidate in (Path("build/linux-release/bin/pathways"), Path("build/bin/pathways")):
        if candidate.exists():
            return candidate
    return Path("build/linux-release/bin/pathways")


@dataclass
class RunResult:
    returncode: int
    elapsed_sec: float
    validation_errors: int
    stdout: str
    stderr: str
    stats: dict[str, Any] | None


def run_pathways(
    exe_path: Path,
    extra_args: list[str],
    dump_frame: Path | None = None,
    dump_stats: Path | None = None,
    timeout_sec: int = 180,
) -> RunResult:
    cmd = [str(exe_path), "--headless", "--scene", "open-world", *extra_args]
    if GPU_INDEX is not None and "--gpu" not in extra_args:
        cmd.extend(["--gpu", str(GPU_INDEX)])
    if dump_frame is not None:
        dump_frame.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--dump-frame", str(dump_frame), "--dump-8bit"])
    if dump_stats is not None:
        dump_stats.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--dump-stats", str(dump_stats)])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    dt = time.perf_counter() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    matches = VAL_ERR_RE.findall(combined)
    val_errors = max((int(m) for m in matches), default=0)

    stats: dict[str, Any] | None = None
    if dump_stats is not None and dump_stats.exists():
        with dump_stats.open("r", encoding="utf-8") as f:
            stats = json.load(f)
        perf_val = stats.get("performance", {}).get("validation_errors")
        if isinstance(perf_val, int):
            val_errors = max(val_errors, perf_val)

    return RunResult(
        returncode=proc.returncode,
        elapsed_sec=dt,
        validation_errors=val_errors,
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
        stats=stats,
    )


def load_rgb_float(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return np.asarray(rgb, dtype=np.float32)


def compute_image_metrics(cand: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    diff = np.abs(cand - ref)
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-8 else 10.0 * math.log10((255.0 * 255.0) / mse)
    mae = float(np.mean(diff))
    rmse = math.sqrt(mse)
    p99 = float(np.percentile(diff, 99.0))
    return {
        "psnr_db": round(psnr, 3),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "p99_abs_err": round(p99, 3),
    }


def rgb_to_hsv_deg(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = rgb_u8.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    hue = np.zeros_like(cmax)

    nz = delta > 1e-5
    rm = nz & (cmax == r)
    gm = nz & (cmax == g)
    bm = nz & (cmax == b)
    hue[rm] = (60.0 * (((g[rm] - b[rm]) / delta[rm]) % 6.0)) % 360.0
    hue[gm] = (60.0 * (((b[gm] - r[gm]) / delta[gm]) + 2.0)) % 360.0
    hue[bm] = (60.0 * (((r[bm] - g[bm]) / delta[bm]) + 4.0)) % 360.0
    return hue, sat, cmax


def classify_lod_palette(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Classifies pixels from --world-cluster-debug 1 into:
      -1 = sky / background
       0 = L0 green  (0.10, 0.88, 0.25)
       1 = L1 cyan   (0.08, 0.78, 0.92)
       2 = L2 yellow (0.95, 0.85, 0.12)
       3 = L3 orange (0.98, 0.45, 0.08)
       4 = L4+ magenta (0.90, 0.16, 0.82)
       5 = horizon/gray (0.42, 0.44, 0.48)
    Returns (class_map[H,W], sky_mask[H,W]).
    """
    hue, sat, val = rgb_to_hsv_deg(rgb_u8)
    arr = rgb_u8.astype(np.float32) / 255.0
    # Procedural sky with --no-world-aerial has neutral-to-warm luminance (R >= G, R >= B)
    # and low saturation, whereas bright sunlit green/cyan/yellow DAG debug pixels have
    # G > R, B > R, or high chroma.
    sky_mask = (
        (val >= 0.62)
        & (val <= 0.89)
        & (sat <= 0.22)
        & (arr[..., 0] >= arr[..., 1] - 0.008)
        & (arr[..., 0] >= arr[..., 2] - 0.030)
    )

    cls = np.full(hue.shape, 5, dtype=np.int32)
    cls[sky_mask] = -1

    dag_mask = (~sky_mask) & (sat >= 0.28) & (val >= 0.08)
    cls[dag_mask & (hue >= 95.0) & (hue < 160.0)] = 0
    cls[dag_mask & (hue >= 160.0) & (hue < 245.0)] = 1
    cls[dag_mask & (hue >= 38.0) & (hue < 95.0)] = 2
    cls[dag_mask & ((hue < 38.0) | (hue >= 345.0))] = 3
    cls[dag_mask & (hue >= 245.0) & (hue < 345.0)] = 4
    return cls, sky_mask


def run_suite1_fidelity_popin(exe: Path, out_dir: Path, quick: bool) -> tuple[bool, dict[str, Any], dict[str, Path]]:
    print("\n[SUITE 1] L0-Reference Visual Fidelity & Pop-In Continuity Curve...")
    # Deterministic dolly-in across Sector (0,0) toward monument center (80, ~18, 80)
    # Default sector size is 160 m, so distances span neighbor sectors -> close monument view.
    distances = [340.0, 220.0, 140.0, 85.0, 48.0, 26.0] if not quick else [320.0, 160.0, 72.0, 28.0]
    target = (80.0, 14.0, 80.0)
    dir_x, dir_y, dir_z = 0.28, 0.24, -0.93
    norm = math.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
    ux, uy, uz = dir_x / norm, dir_y / norm, dir_z / norm

    pose_results: list[dict[str, Any]] = []
    mid_idx = len(distances) // 2
    mid_paths: dict[str, Path] = {}
    val_errs_total = 0

    for idx, dist in enumerate(distances):
        px = target[0] + ux * dist
        py = max(28.0, target[1] + uy * dist + 8.0)
        pz = target[2] + uz * dist
        cam_arg = f"{px:.2f},{py:.2f},{pz:.2f},{target[0]:.2f},{target[1]:.2f},{target[2]:.2f},60"

        cand_png = out_dir / "frames" / f"suite1_pose{idx}_cand.png"
        ref_png = out_dir / "frames" / f"suite1_pose{idx}_ref.png"
        common = [
            "--width", "640", "--height", "360",
            "--frames", "48", "--seed", "1",
            "--world-radius", "2", "--world-cascades", "2",
            "--camera", cam_arg,
        ]
        res_cand = run_pathways(exe, [*common, "--world-lod-error", "1.0"], dump_frame=cand_png)
        res_ref = run_pathways(exe, [*common, "--world-lod-error", "0.0"], dump_frame=ref_png)
        val_errs_total += res_cand.validation_errors + res_ref.validation_errors
        if res_cand.returncode != 0 or res_ref.returncode != 0:
            return False, {"error": f"Pathways exited non-zero on pose {idx}"}, {}

        cand_rgb = load_rgb_float(cand_png)
        ref_rgb = load_rgb_float(ref_png)
        metrics = compute_image_metrics(cand_rgb, ref_rgb)
        metrics["pose_index"] = idx
        metrics["distance_m"] = dist
        pose_results.append(metrics)
        print(
            f"  pose {idx} ({dist:5.1f} m): PSNR={metrics['psnr_db']:6.2f} dB, "
            f"MAE={metrics['mae']:6.3f}, p99={metrics['p99_abs_err']:6.2f}"
        )
        if idx == mid_idx:
            mid_paths["cand"] = cand_png
            mid_paths["ref"] = ref_png
            mid_paths["cam_arg"] = Path(cam_arg)  # stashed as metadata string below

    maes = [p["mae"] for p in pose_results]
    psnrs = [p["psnr_db"] for p in pose_results]
    deltas = [abs(maes[i] - maes[i - 1]) for i in range(1, len(maes))]
    min_psnr = min(psnrs)
    mean_mae = sum(maes) / len(maes)
    max_delta_mae = max(deltas) if deltas else 0.0

    passed = (
        val_errs_total == 0
        and min_psnr >= 26.0
        and mean_mae <= 4.0
        and max_delta_mae <= 2.5
    )
    summary = {
        "passed": passed,
        "validation_errors": val_errs_total,
        "min_psnr_db": round(min_psnr, 3),
        "mean_mae": round(mean_mae, 4),
        "max_delta_mae": round(max_delta_mae, 4),
        "thresholds": {"min_psnr_db": 26.0, "max_mean_mae": 4.0, "max_delta_mae": 2.5},
        "poses": pose_results,
        "triage_cam_arg": str(mid_paths.pop("cam_arg")),
        "triage_distance_m": distances[mid_idx],
    }
    print(
        f"  -> Summary: min_PSNR={summary['min_psnr_db']} dB, "
        f"mean_MAE={summary['mean_mae']}, max_|dMAE|={summary['max_delta_mae']} -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return passed, summary, mid_paths


def run_suite2_crack_detector(exe: Path, out_dir: Path) -> tuple[bool, dict[str, Any]]:
    print("\n[SUITE 2] Image-Space Crack / Seam / Hole Detector along Sector Borders...")
    # Sector boundaries lie on x = 0, 160, 320 and z = 0, 160, 320.
    seam_views = [
        ("east_border_x160", "125.0,44.0,55.0,165.0,12.0,135.0,60"),
        ("north_border_z160", "55.0,44.0,125.0,135.0,12.0,165.0,60"),
    ]
    view_reports: list[dict[str, Any]] = []
    val_errs_total = 0

    for name, cam_arg in seam_views:
        lod_png = out_dir / "frames" / f"suite2_{name}_lod.png"
        cid_png = out_dir / "frames" / f"suite2_{name}_cid.png"
        common_args = [
            "--width", "960", "--height", "540",
            "--frames", "24", "--seed", "1",
            "--world-radius", "2", "--world-cascades", "0",
            "--no-world-aerial", "--world-lod-error", "1.0",
            "--camera", cam_arg,
        ]
        res_lod = run_pathways(exe, [*common_args, "--world-cluster-debug", "1"], dump_frame=lod_png)
        res_cid = run_pathways(exe, [*common_args, "--world-cluster-debug", "2"], dump_frame=cid_png)
        val_errs_total += res_lod.validation_errors + res_cid.validation_errors
        if res_lod.returncode != 0 or res_cid.returncode != 0:
            return False, {"error": f"Pathways failed on seam view {name}"}

        with Image.open(lod_png) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with Image.open(cid_png) as im_cid:
            arr_cid = np.asarray(im_cid.convert("RGB"), dtype=np.uint8)

        # Primary ray misses skip applyClusterDebugOverride() and evaluate the identical
        # procedural sky in both modes; hit pixels differ due to LOD-level vs Cluster-ID albedo.
        sky_mask = np.abs(arr.astype(np.float32) - arr_cid.astype(np.float32)).mean(axis=2) <= 2.5
        cls, _ = classify_lod_palette(arr)
        H, W = sky_mask.shape

        # Horizon row = lowest row with > 50% sky-miss pixels.
        row_sky_frac = sky_mask.mean(axis=1)
        sky_rows = np.where(row_sky_frac > 0.50)[0]
        y_start = int(sky_rows.max() + 16) if len(sky_rows) > 0 else 1
        y_start = min(max(y_start, 1), H - 2)

        sub_sky = sky_mask[y_start:H - 1, 1:W - 1]
        non_sky = ~sky_mask
        n_up = non_sky[y_start - 1:H - 2, 1:W - 1]
        n_dn = non_sky[y_start + 1:H, 1:W - 1]
        n_lt = non_sky[y_start:H - 1, 0:W - 2]
        n_rt = non_sky[y_start:H - 1, 2:W]
        cardinal_geom = n_up.astype(np.int32) + n_dn.astype(np.int32) + n_lt.astype(np.int32) + n_rt.astype(np.int32)

        pinholes = sub_sky & (cardinal_geom >= 3)
        pinhole_count = int(pinholes.sum())
        geom_count = max(1, int(non_sky[y_start:H - 1, 1:W - 1].sum()))
        crack_rate = pinhole_count / geom_count

        # Check how many pinholes straddle >= 2 distinct DAG LOD color bands.
        cross_lod_holes = 0
        if pinhole_count > 0:
            py_idx, px_idx = np.where(pinholes)
            for ry, rx in zip(py_idx, px_idx):
                y = y_start + int(ry)
                x = 1 + int(rx)
                neigh = [int(cls[y - 1, x]), int(cls[y + 1, x]), int(cls[y, x - 1]), int(cls[y, x + 1])]
                dag_neigh = {c for c in neigh if 0 <= c <= 4}
                if len(dag_neigh) >= 2:
                    cross_lod_holes += 1

        rep = {
            "view": name,
            "horizon_scan_start_y": y_start,
            "geometry_pixels": geom_count,
            "pinholes": pinhole_count,
            "cross_lod_seam_holes": cross_lod_holes,
            "crack_rate": round(crack_rate, 6),
        }
        view_reports.append(rep)
        print(
            f"  {name}: y>={y_start}, geom_px={geom_count}, pinholes={pinhole_count}, "
            f"cross_lod_seam_holes={cross_lod_holes}, crack_rate={crack_rate:.6f}"
        )

    max_crack_rate = max(v["crack_rate"] for v in view_reports)
    max_cross_lod = max(v["cross_lod_seam_holes"] for v in view_reports)
    passed = (val_errs_total == 0) and (max_crack_rate < 0.0005) and (max_cross_lod <= 25)
    summary = {
        "passed": passed,
        "validation_errors": val_errs_total,
        "max_crack_rate": max_crack_rate,
        "max_cross_lod_seam_holes": max_cross_lod,
        "thresholds": {"max_crack_rate": 0.0005, "max_cross_lod_seam_holes": 25},
        "views": view_reports,
    }
    print(f"  -> Summary: max_crack_rate={max_crack_rate:.6f}, max_cross_lod_holes={max_cross_lod} -> {'PASS' if passed else 'FAIL'}")
    return passed, summary


def run_suite3_lod_distribution(exe: Path, out_dir: Path) -> tuple[bool, dict[str, Any]]:
    print("\n[SUITE 3] LOD-Level Palette Distribution & Screen-Space Error Responsiveness...")
    cam_arg = "-10.0,62.0,-95.0,80.0,14.0,80.0,60"
    thresholds_px = [0.25, 1.0, 3.0]
    runs: list[dict[str, Any]] = []
    val_errs_total = 0

    for thresh in thresholds_px:
        png = out_dir / "frames" / f"suite3_thresh_{thresh:.2f}.png"
        res = run_pathways(
            exe,
            [
                "--width", "960", "--height", "540",
                "--frames", "24", "--seed", "1",
                "--world-radius", "2", "--world-cascades", "2",
                "--world-cluster-debug", "1", "--no-world-aerial",
                "--world-lod-error", f"{thresh:.2f}",
                "--camera", cam_arg,
            ],
            dump_frame=png,
        )
        val_errs_total += res.validation_errors
        if res.returncode != 0:
            return False, {"error": f"Pathways failed on LOD threshold {thresh}"}

        with Image.open(png) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        cls, _ = classify_lod_palette(arr)

        dag_counts = [int((cls == i).sum()) for i in range(5)]
        total_dag = max(1, sum(dag_counts))
        fracs = {name: round(dag_counts[i] / total_dag, 4) for i, name in enumerate(LOD_BUCKET_NAMES)}
        active_bands = sum(1 for c in dag_counts if (c / total_dag) >= 0.005)
        mean_level = sum(i * dag_counts[i] for i in range(5)) / total_dag

        entry = {
            "error_threshold_px": thresh,
            "dag_pixels": total_dag,
            "active_bands_ge_0_5pct": active_bands,
            "mean_dag_level": round(mean_level, 4),
            "fractions": fracs,
        }
        runs.append(entry)
        print(
            f"  thresh={thresh:4.2f} px: dag_px={total_dag:6d}, active_bands={active_bands}, "
            f"mean_level={mean_level:5.3f}, fracs={fracs}"
        )

    lvl_025, lvl_100, lvl_300 = runs[0]["mean_dag_level"], runs[1]["mean_dag_level"], runs[2]["mean_dag_level"]
    monotonic_coarsening = (lvl_025 < lvl_100 < lvl_300)
    multi_band_ok = runs[1]["active_bands_ge_0_5pct"] >= 3
    passed = (val_errs_total == 0) and monotonic_coarsening and multi_band_ok
    summary = {
        "passed": passed,
        "validation_errors": val_errs_total,
        "monotonic_coarsening_across_thresholds": monotonic_coarsening,
        "active_bands_at_1px": runs[1]["active_bands_ge_0_5pct"],
        "runs": runs,
    }
    print(
        f"  -> Summary: mean_levels=[{lvl_025}, {lvl_100}, {lvl_300}], "
        f"active_bands@1px={runs[1]['active_bands_ge_0_5pct']} -> {'PASS' if passed else 'FAIL'}"
    )
    return passed, summary


def run_suite4_telemetry_perf(exe: Path, out_dir: Path, skip_perf: bool) -> tuple[bool, dict[str, Any]]:
    print("\n[SUITE 4] Shared Instancing Invariant, Telemetry & Performance Gate...")
    if skip_perf:
        print("  -> Skipped (--skip-perf)")
        return True, {"passed": True, "skipped": True}

    radii = [2, 3]
    radius_reports: list[dict[str, Any]] = []
    val_errs_total = 0

    for rad in radii:
        stats_path = out_dir / f"suite4_stats_r{rad}.json"
        res = run_pathways(
            exe,
            [
                "--width", "1280", "--height", "720",
                "--frames", "45", "--seed", "1",
                "--world-radius", str(rad), "--world-cascades", "2",
                "--world-lod-error", "1.0",
            ],
            dump_stats=stats_path,
        )
        val_errs_total += res.validation_errors
        if res.returncode != 0 or res.stats is None:
            return False, {"error": f"Stats run failed at radius={rad}"}

        perf = res.stats.get("performance", {})
        ow = perf.get("open_world", {})
        avg_ms = float(perf.get("avg_frame_time_ms", 999.0))
        avg_fps = float(perf.get("avg_fps", 0.0))
        active_sec = int(ow.get("active_sectors", 0))
        res_sec = int(ow.get("resident_sectors", 0))
        shared_blases = int(ow.get("shared_prototype_blases", 0))
        active_nodes = int(ow.get("active_dag_nodes", 0))
        vram_mb = float(ow.get("tracked_vram_mb", 99999.0))

        rep = {
            "world_radius": rad,
            "avg_frame_time_ms": round(avg_ms, 3),
            "avg_fps": round(avg_fps, 1),
            "active_sectors": active_sec,
            "resident_sectors": res_sec,
            "shared_prototype_blases": shared_blases,
            "active_dag_nodes": active_nodes,
            "tracked_vram_mb": round(vram_mb, 2),
        }
        radius_reports.append(rep)
        print(
            f"  radius={rad}: avg={avg_ms:.3f} ms ({avg_fps:.1f} FPS), "
            f"sectors={res_sec}/{active_sec}, shared_blases={shared_blases}, "
            f"dag_nodes={active_nodes}, vram={vram_mb:.2f} MB"
        )

    r2, r3 = radius_reports[0], radius_reports[1]
    shared_invariant = (r2["shared_prototype_blases"] == 54 and r3["shared_prototype_blases"] == 54)
    residency_ok = (r2["resident_sectors"] == r2["active_sectors"] > 0 and r3["resident_sectors"] == r3["active_sectors"] > 0)
    nodes_scaled = r3["active_dag_nodes"] > r2["active_dag_nodes"]
    perf_ok = r2["avg_frame_time_ms"] < 8.3 and r3["tracked_vram_mb"] < 1024.0

    passed = (val_errs_total == 0) and shared_invariant and residency_ok and nodes_scaled and perf_ok
    summary = {
        "passed": passed,
        "validation_errors": val_errs_total,
        "shared_prototype_blas_invariant_54": shared_invariant,
        "nodes_scaled_with_radius": nodes_scaled,
        "perf_under_8_3ms_r2": r2["avg_frame_time_ms"] < 8.3,
        "runs": radius_reports,
    }
    print(f"  -> Summary: shared_BLAS=54 ({shared_invariant}), r2={r2['avg_frame_time_ms']} ms -> {'PASS' if passed else 'FAIL'}")
    return passed, summary


def run_suite5_mountain_1m_trees(exe: Path, out_dir: Path) -> tuple[bool, dict[str, Any]]:
    print("\n[SUITE 5] 1M+ Viewport Trees & Alpine Mountain Panorama Gate (1280x720)...")
    pano_png = out_dir / "mountain_forest_1m.png"
    pano_lod_png = out_dir / "mountain_forest_1m_lod.png"
    stats_path = out_dir / "suite5_mountain_1m_stats.json"

    res = run_pathways(
        exe,
        [
            "--width", "1280", "--height", "720",
            "--frames", "55", "--seed", "1",
            "--world-radius", "2", "--world-cascades", "6",
            "--world-lod-error", "1.0",
        ],
        dump_frame=pano_png,
        dump_stats=stats_path,
    )
    res_lod = run_pathways(
        exe,
        [
            "--width", "1280", "--height", "720",
            "--frames", "30", "--seed", "1",
            "--world-radius", "2", "--world-cascades", "6",
            "--world-lod-error", "1.0",
            "--world-cluster-debug", "1",
        ],
        dump_frame=pano_lod_png,
    )
    val_errs = res.validation_errors + res_lod.validation_errors
    if res.returncode != 0 or res.stats is None or res_lod.returncode != 0:
        return False, {"error": "Mountain panorama run failed"}

    perf = res.stats.get("performance", {})
    ow = perf.get("open_world", {})
    avg_ms = float(perf.get("avg_frame_time_ms", 999.0))
    avg_fps = float(perf.get("avg_fps", 0.0))
    viewport_trees = int(ow.get("viewport_trees", 0))
    visible_trees = int(ow.get("visible_trees", 0))
    grove_instances = int(ow.get("forest_grove_instances", 0))
    shared_groves = int(ow.get("shared_grove_blases", 0))
    shared_dags = int(ow.get("shared_prototype_blases", 0))
    vram_mb = float(ow.get("tracked_vram_mb", 99999.0))

    passed = (
        val_errs == 0
        and viewport_trees >= 1_000_000
        and shared_groves == 12
        and shared_dags == 54
        and avg_ms < 8.3
        and vram_mb < 1024.0
    )
    summary = {
        "passed": passed,
        "validation_errors": val_errs,
        "viewport_trees": viewport_trees,
        "visible_trees": visible_trees,
        "forest_grove_instances": grove_instances,
        "shared_grove_blases": shared_groves,
        "shared_prototype_blases": shared_dags,
        "avg_frame_time_ms": round(avg_ms, 3),
        "avg_fps": round(avg_fps, 1),
        "tracked_vram_mb": round(vram_mb, 2),
        "panorama_png": str(pano_png),
        "panorama_lod_png": str(pano_lod_png),
    }
    print(
        f"  viewport_trees={viewport_trees:,}, visible_trees={visible_trees:,}, "
        f"grove_instances={grove_instances}, shared_groves={shared_groves}, "
        f"avg={avg_ms:.3f} ms ({avg_fps:.1f} FPS), vram={vram_mb:.2f} MB -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return passed, summary


def build_triage_sheet(
    exe: Path,
    out_dir: Path,
    suite1_summary: dict[str, Any],
    mid_paths: dict[str, Path],
) -> tuple[bool, Path | None]:
    if "cand" not in mid_paths or "ref" not in mid_paths or "triage_cam_arg" not in suite1_summary:
        return False, None

    cam_arg = str(suite1_summary["triage_cam_arg"])
    lod_png = out_dir / "frames" / "triage_lod_levels.png"
    cid_png = out_dir / "frames" / "triage_cluster_ids.png"
    common = [
        "--width", "640", "--height", "360",
        "--frames", "24", "--seed", "1",
        "--world-radius", "2", "--world-cascades", "2",
        "--world-lod-error", "1.0",
        "--camera", cam_arg,
    ]
    r_lod = run_pathways(exe, [*common, "--world-cluster-debug", "1"], dump_frame=lod_png)
    r_cid = run_pathways(exe, [*common, "--world-cluster-debug", "2"], dump_frame=cid_png)
    if r_lod.returncode != 0 or r_cid.returncode != 0 or (r_lod.validation_errors + r_cid.validation_errors) > 0:
        return False, None

    cand_im = Image.open(mid_paths["cand"]).convert("RGB")
    ref_im = Image.open(mid_paths["ref"]).convert("RGB")
    lod_im = Image.open(lod_png).convert("RGB")
    cid_im = Image.open(cid_png).convert("RGB")

    diff_arr = np.clip(np.abs(np.asarray(cand_im, dtype=np.float32) - np.asarray(ref_im, dtype=np.float32)) * 10.0, 0.0, 255.0).astype(np.uint8)
    diff_im = Image.fromarray(diff_arr, mode="RGB")

    panels = [
        ("Candidate (1.0 px)", cand_im),
        ("L0 Ref (0.0 px)", ref_im),
        ("10x Abs Diff", diff_im),
        ("DAG LOD Levels", lod_im),
        ("Cluster IDs", cid_im),
    ]
    pw, ph = cand_im.size
    header_h = 38
    sheet = Image.new("RGB", (pw * len(panels), ph + header_h), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)

    for i, (title, im) in enumerate(panels):
        x0 = i * pw
        sheet.paste(im, (x0, header_h))
        draw.text((x0 + 12, 11), title, fill=(235, 240, 245))

    banner = (
        f"min_PSNR={suite1_summary.get('min_psnr_db')} dB | "
        f"mean_MAE={suite1_summary.get('mean_mae')} | "
        f"max_|dMAE|={suite1_summary.get('max_delta_mae')}"
    )
    draw.text((12, ph + header_h - 22), banner, fill=(170, 245, 180))

    sheet_path = out_dir / "triage_sheet.png"
    sheet.save(sheet_path)
    return True, sheet_path


def main() -> int:
    global GPU_INDEX
    parser = argparse.ArgumentParser(description="Pathways Virtual Geometry Automated Evaluation Harness")
    parser.add_argument(
        "--exe",
        type=Path,
        default=detect_default_exe(),
        help="Path to pathways binary",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=(0 if sys.platform == "win32" else 1),
        help="Vulkan GPU index (default: 0 on Windows, 1 on Linux)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/eval_virtual_geometry"),
        help="Output directory for frames, report.json, and triage_sheet.png",
    )
    parser.add_argument("--quick", action="store_true", help="Run fewer camera poses for faster iteration")
    parser.add_argument("--skip-perf", action="store_true", help="Skip 1280x720 multi-radius perf/instancing suite")
    args = parser.parse_args()
    GPU_INDEX = args.gpu

    exe = args.exe.resolve()
    if not exe.exists():
        print(f"[ERROR] Executable not found: {exe}", file=sys.stderr)
        return 2

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    s1_ok, s1_summary, mid_paths = run_suite1_fidelity_popin(exe, out_dir, args.quick)
    s2_ok, s2_summary = run_suite2_crack_detector(exe, out_dir)
    s3_ok, s3_summary = run_suite3_lod_distribution(exe, out_dir)
    s4_ok, s4_summary = run_suite4_telemetry_perf(exe, out_dir, args.skip_perf)
    s5_ok, s5_summary = run_suite5_mountain_1m_trees(exe, out_dir)
    triage_ok, triage_path = build_triage_sheet(exe, out_dir, s1_summary, mid_paths)

    all_ok = s1_ok and s2_ok and s3_ok and s4_ok and s5_ok and triage_ok

    report = {
        "overall_passed": all_ok,
        "executable": str(exe),
        "triage_sheet": str(triage_path) if triage_path else None,
        "suite1_fidelity_popin": s1_summary,
        "suite2_crack_detector": s2_summary,
        "suite3_lod_distribution": s3_summary,
        "suite4_telemetry_perf": s4_summary,
        "suite5_mountain_1m_trees": s5_summary,
    }
    report_path = out_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n================ VIRTUAL GEOMETRY SCORECARD ================")
    print(f"  Suite 1 (L0 Fidelity & Pop-In) : {'PASS' if s1_ok else 'FAIL'} "
          f"(min_PSNR={s1_summary.get('min_psnr_db')} dB, max_|dMAE|={s1_summary.get('max_delta_mae')})")
    print(f"  Suite 2 (Crack / Seam Holes)   : {'PASS' if s2_ok else 'FAIL'} "
          f"(max_crack_rate={s2_summary.get('max_crack_rate')}, cross_lod={s2_summary.get('max_cross_lod_seam_holes')})")
    print(f"  Suite 3 (LOD Palette & Cut)    : {'PASS' if s3_ok else 'FAIL'} "
          f"(bands@1px={s3_summary.get('active_bands_at_1px')}, monotonic={s3_summary.get('monotonic_coarsening_across_thresholds')})")
    print(f"  Suite 4 (Instancing & Perf)    : {'PASS' if s4_ok else 'FAIL'} "
          f"(shared_54={s4_summary.get('shared_prototype_blas_invariant_54', 'skipped')})")
    print(f"  Suite 5 (1M+ Trees & Alpine)   : {'PASS' if s5_ok else 'FAIL'} "
          f"(viewport_trees={s5_summary.get('viewport_trees', 0):,}, avg={s5_summary.get('avg_frame_time_ms')} ms)")
    print(f"  Triage Sheet                   : {'OK' if triage_ok else 'FAIL'} ({triage_path})")
    print(f"  Report JSON                    : {report_path}")
    print(f"  OVERALL VERDICT                : {'PASS' if all_ok else 'FAIL'}")
    print("============================================================")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
