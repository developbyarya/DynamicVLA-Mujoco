#!/usr/bin/env python3
"""Ekstraksi, reduksi mesh, pengecekan watertight, dan dekomposisi CoACD untuk aset TransCG.

Pemakaian sesuai rencana:
  python tools/reduce_transcg.py assets/transcg/transcg-info.zip --list
  python tools/reduce_transcg.py assets/transcg/transcg-info.zip \
      --objects 0-bottle1 1-cup1 --out assets/transcg_mini --faces 8000 --scale 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


def _list_ply_entries(zf: zipfile.ZipFile) -> list[str]:
    return sorted(
        name for name in zf.namelist()
        if name.lower().endswith(".ply") and not name.startswith("__MACOSX")
    )


def _mesh_name_from_entry(entry: str) -> str:
    return Path(entry).stem


def _infer_unit_hint(max_extent: float) -> str:
    if max_extent > 10.0:
        return "kemungkinan MILIMETER (disarankan --scale 0.001)"
    if max_extent > 1.0:
        return "kemungkinan SENTIMETER/DESIMETER (periksa ukuran fisik)"
    return "kemungkinan METER"


def _inspect_mesh(mesh: Any) -> dict[str, Any]:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    extents = bounds[1] - bounds[0]
    max_ext = float(extents.max())
    return {
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "extents": [float(v) for v in extents],
        "max_extent": max_ext,
        "unit_hint": _infer_unit_hint(max_ext),
        "is_watertight": bool(mesh.is_watertight),
        "is_volume": bool(mesh.is_volume),
        "euler_number": int(mesh.euler_number),
    }


def _repair_watertight_voxel(mesh: Any, target_faces: int = 8000) -> Any:
    """Perbaiki mesh scan non-manifold menjadi shell 2-manifold 100% watertight via voxel marching cubes."""
    import trimesh
    from scipy.ndimage import binary_closing, gaussian_filter
    from skimage.measure import marching_cubes

    area = max(float(mesh.area), 1e-4)
    # Estimasi pitch agar jumlah segitiga marching cubes dekat dengan target_faces (sekitar 8k-14k)
    est_pitch = float(np.sqrt(area / max(float(target_faces) * 0.45, 1000.0)))
    pitch = float(np.clip(est_pitch, 0.0022, 0.0045))

    vg = mesh.voxelized(pitch=pitch)
    mat = binary_closing(vg.matrix, iterations=1)
    pad = np.pad(mat.astype(np.float32), 2, mode="constant", constant_values=0.0)
    smooth = gaussian_filter(pad, sigma=0.8)
    verts, faces, _, _ = marching_cubes(smooth, level=0.45, spacing=(pitch, pitch, pitch))
    origin = vg.transform[:3, 3] - 2.0 * pitch
    verts = verts + origin[None, :]

    rep = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    comps = rep.split(only_watertight=False)
    if comps:
        comps.sort(key=lambda c: len(c.faces), reverse=True)
        rep = comps[0]
    trimesh.repair.fix_normals(rep)
    if rep.is_watertight and rep.volume < 0:
        rep.invert()
    return rep


def _simplify_mesh(mesh: Any, target_faces: int) -> Any:
    import trimesh

    n_faces = len(mesh.faces)
    if target_faces <= 0 or n_faces <= target_faces:
        return mesh

    was_watertight = bool(mesh.is_watertight and mesh.is_volume)
    reduction = 1.0 - (float(target_faces) / float(n_faces))
    reduction = float(np.clip(reduction, 0.01, 0.995))

    try:
        import fast_simplification

        v_out, f_out = fast_simplification.simplify(
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.int32),
            target_reduction=reduction,
            agg=5,
        )
        simplified = trimesh.Trimesh(vertices=v_out, faces=f_out, process=True)
    except Exception:
        simplified = mesh.simplify_quadric_decimation(face_count=target_faces)

    # Coba perbaiki lubang kecil & konsistensi normal
    trimesh.repair.fix_normals(simplified)
    if not simplified.is_watertight:
        trimesh.repair.fill_holes(simplified)
        trimesh.repair.fix_normals(simplified)
    if simplified.is_watertight and simplified.volume < 0:
        simplified.invert()

    # Jangan biarkan penyederhanaan merusak mesh yang sudah watertight
    if was_watertight and not (simplified.is_watertight and simplified.is_volume):
        return mesh
    return simplified


def _run_coacd(mesh: Any, threshold: float = 0.05, max_convex_hull: int = 32) -> list[tuple[np.ndarray, np.ndarray]]:
    import coacd

    cmesh = coacd.Mesh(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int32),
    )
    parts = coacd.run_coacd(
        cmesh,
        threshold=float(threshold),
        max_convex_hull=int(max_convex_hull),
    )
    return [(np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int32)) for v, f in parts]


def _center_mesh_bottom_at_origin(mesh: Any) -> np.ndarray:
    """Pindahkan pusat XY ke 0 dan alas Z ke 0 agar stabil di atas meja, kembalikan offset."""
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    offset = np.array([center_xy[0], center_xy[1], bounds[0, 2]], dtype=np.float64)
    mesh.apply_translation(-offset)
    return offset


def _check_hollow_wall_thickness(mesh: Any) -> dict[str, Any]:
    """Diagnostik sederhana apakah mesh tertutup dan bervolume positif (dinding bertebal)."""
    vol = float(abs(mesh.volume)) if mesh.is_watertight else 0.0
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    bbox_vol = float(np.prod(np.maximum(bounds[1] - bounds[0], 1e-9)))
    fill_ratio = vol / max(bbox_vol, 1e-12)
    return {
        "volume_m3": vol,
        "bbox_fill_ratio": fill_ratio,
        "valid_solid_shell": bool(mesh.is_watertight and vol > 1e-7),
    }


def _verify_mujoco_load(model_dir: Path) -> tuple[bool, str]:
    """Pastikan mesh visual + collision CoACD dapat dikompilasi dan dimuat oleh MuJoCo."""
    try:
        import mujoco

        vis_obj = model_dir / "model.obj"
        col_objs = sorted(model_dir.glob("model_collision_*.obj"))
        if not vis_obj.is_file() or not col_objs:
            return False, "model.obj atau model_collision_*.obj tidak lengkap"

        assets = [f'<mesh name="vis" file="{vis_obj.as_posix()}"/>']
        geoms = ['<geom type="mesh" mesh="vis" contype="0" conaffinity="0" group="2" mass="0"/>']
        for i, c in enumerate(col_objs):
            assets.append(f'<mesh name="c{i}" file="{c.as_posix()}"/>')
            geoms.append(f'<geom type="mesh" mesh="c{i}" group="3" mass="{0.1 / len(col_objs):.6f}"/>')
        xml = (
            "<mujoco><asset>"
            + "".join(assets)
            + "</asset><worldbody><body name='obj'><freejoint/>"
            + "".join(geoms)
            + "</body></worldbody></mujoco>"
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        return True, f"MuJoCo load OK ({len(col_objs)} CoACD submeshes)"
    except Exception as exc:
        return False, f"MuJoCo load FAIL: {type(exc).__name__}: {exc}"


def reduce_objects(
    zip_path: Path,
    object_queries: list[str],
    out_dir: Path,
    *,
    target_faces: int = 8000,
    scale: float = 1.0,
    coacd_threshold: float = 0.05,
    max_convex_hull: int = 32,
    report_path: Path | None = None,
) -> list[dict[str, Any]]:
    import trimesh

    out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = _list_ply_entries(zf)
        by_stem = {_mesh_name_from_entry(e): e for e in entries}

        selected_entries: list[tuple[str, str]] = []
        for q in object_queries:
            q_clean = Path(q).stem
            if q_clean in by_stem:
                selected_entries.append((q_clean, by_stem[q_clean]))
            else:
                matches = [s for s in by_stem if q_clean.lower() in s.lower()]
                if len(matches) == 1:
                    selected_entries.append((matches[0], by_stem[matches[0]]))
                elif len(matches) > 1:
                    raise ValueError(f"Query {q!r} ambigu, cocok dengan: {matches}")
                else:
                    raise ValueError(f"Objek {q!r} tidak ditemukan di {zip_path}. Gunakan --list.")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, entry in selected_entries:
                ply_file = tmp_dir / f"{name}.ply"
                ply_file.write_bytes(zf.read(entry))

                raw = trimesh.load(ply_file, force="mesh")
                raw_info = _inspect_mesh(raw)
                print(
                    f"[transcg] {name}: raw V={raw_info['n_vertices']} F={raw_info['n_faces']} "
                    f"extents={np.round(raw_info['extents'], 4).tolist()} ({raw_info['unit_hint']}) "
                    f"watertight={raw_info['is_watertight']}"
                )

                mesh = raw.copy()
                if abs(scale - 1.0) > 1e-9:
                    mesh.apply_scale(float(scale))

                trimesh.repair.fix_normals(mesh)
                if not mesh.is_watertight:
                    trimesh.repair.fill_holes(mesh)
                    trimesh.repair.fix_normals(mesh)
                if not (mesh.is_watertight and mesh.is_volume):
                    print(f"[transcg] {name}: memperbaiki topologi non-manifold menjadi watertight via voxel remesh ...")
                    mesh = _repair_watertight_voxel(mesh, target_faces=target_faces)

                mesh = _simplify_mesh(mesh, target_faces=target_faces)
                offset = _center_mesh_bottom_at_origin(mesh)
                proc_info = _inspect_mesh(mesh)
                solid_info = _check_hollow_wall_thickness(mesh)

                obj_out = out_dir / name
                obj_out.mkdir(parents=True, exist_ok=True)
                vis_obj_path = obj_out / "model.obj"
                vis_ply_path = obj_out / "model.ply"
                mesh.export(vis_obj_path)
                mesh.export(vis_ply_path)

                print(f"[transcg] {name}: menjalankan CoACD (threshold={coacd_threshold}, max_hulls={max_convex_hull}) ...")
                parts = _run_coacd(mesh, threshold=coacd_threshold, max_convex_hull=max_convex_hull)
                # Hapus file collision lama jika overwrite
                for old in obj_out.glob("model_collision_*.obj"):
                    old.unlink()
                for idx, (verts, faces) in enumerate(parts):
                    part_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                    part_mesh.export(obj_out / f"model_collision_{idx:03d}.obj")

                mj_ok, mj_msg = _verify_mujoco_load(obj_out)
                print(
                    f"[transcg] {name}: selesai -> {obj_out} | F={proc_info['n_faces']} "
                    f"extents_m={np.round(proc_info['extents'], 4).tolist()} "
                    f"watertight={proc_info['is_watertight']} hulls={len(parts)} | {mj_msg}"
                )

                rec = {
                    "name": name,
                    "zip_entry": entry,
                    "scale_applied": float(scale),
                    "center_offset_applied": [float(v) for v in offset],
                    "raw": raw_info,
                    "processed": proc_info,
                    "solid_check": solid_info,
                    "coacd_parts": len(parts),
                    "mujoco_load_ok": mj_ok,
                    "mujoco_load_msg": mj_msg,
                    "out_dir": str(obj_out),
                }
                (obj_out / "mesh_report.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                reports.append(rec)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Laporan Aset TransCG (Tahap T2)",
            "",
            f"Sumber: `{zip_path}`  ",
            f"Lisensi: CC BY-NC-SA 4.0 (turunan mesh & dataset bersifat non-komersial dan share-alike).",
            "",
            "| Objek | Faces (raw → reduced) | Ukuran setelah skala (m) | Petunjuk Satuan | Watertight | CoACD Hulls | MuJoCo Load |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in reports:
            ext = [round(v, 4) for v in r["processed"]["extents"]]
            lines.append(
                f"| `{r['name']}` | {r['raw']['n_faces']} → {r['processed']['n_faces']} | "
                f"`{ext}` | {r['processed']['unit_hint']} | "
                f"{'Ya' if r['processed']['is_watertight'] else 'TIDAK'} | "
                f"{r['coacd_parts']} | {'OK' if r['mujoco_load_ok'] else 'GAGAL'} |"
            )
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[transcg] Laporan ditulis ke {report_path}")

    return reports


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Daftar & reduksi mesh TransCG + CoACD untuk MuJoCo.")
    ap.add_argument("zip_path", type=Path, help="Path ke assets/transcg/transcg-info.zip")
    ap.add_argument("--list", action="store_true", help="Tampilkan daftar seluruh file .ply dan ukurannya")
    ap.add_argument("--objects", nargs="+", default=None, help="Nama objek TransCG yang akan direduksi")
    ap.add_argument("--out", type=Path, default=Path("assets/transcg_mini"), help="Direktori output")
    ap.add_argument("--faces", type=int, default=8000, help="Target jumlah faces setelah reduksi")
    ap.add_argument("--scale", type=float, default=1.0, help="Faktor skala (gunakan 0.001 jika mesh dalam mm)")
    ap.add_argument("--coacd-threshold", type=float, default=0.05, help="Threshold concavity CoACD")
    ap.add_argument("--max-hulls", type=int, default=32, help="Jumlah maksimum convex hull CoACD")
    ap.add_argument("--report", type=Path, default=Path("reports/assets_report.md"), help="Path laporan Markdown T2")
    args = ap.parse_args(argv)

    if not args.zip_path.is_file():
        print(f"[ERROR] File tidak ditemukan: {args.zip_path}", file=sys.stderr)
        return 1

    if args.list:
        import trimesh

        with zipfile.ZipFile(args.zip_path, "r") as zf:
            entries = _list_ply_entries(zf)
            print(f"Ditemukan {len(entries)} mesh .ply di {args.zip_path}:")
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                for e in entries:
                    stem = _mesh_name_from_entry(e)
                    p = tmp_dir / f"{stem}.ply"
                    p.write_bytes(zf.read(e))
                    try:
                        m = trimesh.load(p, force="mesh")
                        info = _inspect_mesh(m)
                        ext = [round(v, 3) for v in info["extents"]]
                        print(
                            f"  - {stem:32s} | F={info['n_faces']:7d} | extents={str(ext):26s} | "
                            f"watertight={str(info['is_watertight']):5s} | {info['unit_hint']}"
                        )
                    except Exception as exc:
                        print(f"  - {stem:32s} | ERROR: {exc}")
        return 0

    if not args.objects:
        print("[ERROR] Berikan --list atau --objects <nama1> <nama2>.", file=sys.stderr)
        return 1

    reports = reduce_objects(
        args.zip_path,
        args.objects,
        args.out,
        target_faces=args.faces,
        scale=args.scale,
        coacd_threshold=args.coacd_threshold,
        max_convex_hull=args.max_hulls,
        report_path=args.report,
    )
    ok_all = all(r["processed"]["is_watertight"] and r["mujoco_load_ok"] for r in reports)
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
