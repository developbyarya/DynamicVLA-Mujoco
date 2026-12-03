"""Raw object mesh extraction, surface sampling, and ray-mesh intersection utilities.

Provides a unified triangle-mesh representation (`RawMesh`) for both:
  1. Raw scanned Wavefront `.obj` meshes (e.g. Google Scanned Objects `model.obj`)
  2. Analytical triangle meshes matching MuJoCo primitive geoms (`box`, `sphere`,
     `cylinder`, `capsule`)

All geometry operations are pure NumPy + SciPy with zero external mesh library
dependencies.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RawMesh:
    """Triangle mesh in object-local coordinates (meters)."""

    name: str
    vertices: np.ndarray          # (V, 3) float64
    faces: np.ndarray             # (F, 3) int32
    face_normals: np.ndarray      # (F, 3) float64 outward unit normals
    face_areas: np.ndarray        # (F,) float64
    centroid: np.ndarray          # (3,) float64 area-weighted surface centroid
    bbox_min: np.ndarray          # (3,) float64
    bbox_max: np.ndarray          # (3,) float64
    tri_aabb_min: np.ndarray      # (F, 3) float64 per-triangle AABB min
    tri_aabb_max: np.ndarray      # (F, 3) float64 per-triangle AABB max
    scale: float = 1.0
    source_path: Path | None = None
    collision_mode: str = "submeshes"
    primitive_kind: str | None = None
    primitive_size: tuple[float, ...] | None = None

    @property
    def extents(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    def cache_key(self, mass: float, friction: tuple[float, ...]) -> str:
        """Deterministic cache identifier for offline grasp-bank caching."""
        h = hashlib.sha256()
        h.update(self.name.encode("utf-8"))
        h.update(f"|scale={self.scale:.6f}|coll={self.collision_mode}".encode("utf-8"))
        h.update(f"|mass={mass:.6f}|fric={','.join(f'{f:.5f}' for f in friction)}".encode("utf-8"))
        if self.source_path is not None:
            h.update(f"|src={self.source_path.name}|nv={len(self.vertices)}|nf={len(self.faces)}".encode("utf-8"))
        elif self.primitive_kind is not None and self.primitive_size is not None:
            h.update(
                f"|prim={self.primitive_kind}|sz={','.join(f'{s:.5f}' for s in self.primitive_size)}".encode("utf-8")
            )
        h.update(self.bbox_min.round(5).tobytes())
        h.update(self.bbox_max.round(5).tobytes())
        safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in self.name)[:48]
        return f"{safe_name}_{h.hexdigest()[:12]}"


def build_raw_mesh(
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    scale: float = 1.0,
    source_path: Path | None = None,
    collision_mode: str = "submeshes",
    primitive_kind: str | None = None,
    primitive_size: tuple[float, ...] | None = None,
    ensure_outward_normals: bool = True,
) -> RawMesh:
    """Construct a validated `RawMesh` with outward unit normals and AABBs."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if len(verts) < 3 or len(tris) < 1:
        raise ValueError(f"Mesh {name!r} has insufficient geometry: V={len(verts)}, F={len(tris)}")

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)

    # Drop degenerate zero-area triangles
    valid = dbl_area > 1e-14
    if not np.all(valid):
        tris = tris[valid]
        v0 = v0[valid]
        v1 = v1[valid]
        v2 = v2[valid]
        cross = cross[valid]
        dbl_area = dbl_area[valid]

    if len(tris) == 0:
        raise ValueError(f"Mesh {name!r} contains only degenerate triangles.")

    if ensure_outward_normals:
        # Check signed volume relative to vertex mean; flip winding if inverted
        center_ref = verts.mean(axis=0)
        signed_vol6 = float(np.sum(np.einsum("ij,ij->i", v0 - center_ref, cross)))
        if signed_vol6 < 0.0:
            tris = tris[:, [0, 2, 1]].copy()
            cross = -cross

    face_areas = 0.5 * dbl_area
    face_normals = cross / dbl_area[:, None]
    tri_centers = (v0 + v1 + v2) / 3.0
    total_area = float(np.sum(face_areas))
    centroid = np.sum(tri_centers * face_areas[:, None], axis=0) / max(total_area, 1e-12)

    tri_verts = verts[tris]  # (F, 3, 3)
    tri_aabb_min = tri_verts.min(axis=1)
    tri_aabb_max = tri_verts.max(axis=1)

    return RawMesh(
        name=name,
        vertices=verts,
        faces=tris,
        face_normals=face_normals,
        face_areas=face_areas,
        centroid=centroid,
        bbox_min=verts.min(axis=0),
        bbox_max=verts.max(axis=0),
        tri_aabb_min=tri_aabb_min,
        tri_aabb_max=tri_aabb_max,
        scale=float(scale),
        source_path=source_path,
        collision_mode=str(collision_mode),
        primitive_kind=primitive_kind,
        primitive_size=primitive_size,
    )


def load_obj_mesh(
    obj_path: str | Path,
    scale: float = 1.0,
    name: str | None = None,
    collision_mode: str = "submeshes",
) -> RawMesh:
    """Parse a raw Wavefront `.obj` file into a scaled `RawMesh`."""
    path = Path(obj_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"OBJ mesh file not found: {path}")

    verts: list[list[float]] = []
    faces: list[list[int]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                if len(parts) < 3:
                    continue
                n_v = len(verts)
                idx: list[int] = []
                for tok in parts:
                    raw_i = int(tok.split("/")[0])
                    idx.append(raw_i - 1 if raw_i > 0 else n_v + raw_i)
                # Fan triangulation for triangles, quads, and polygons
                v_root = idx[0]
                for k in range(1, len(idx) - 1):
                    faces.append([v_root, idx[k], idx[k + 1]])

    v_arr = np.asarray(verts, dtype=np.float64) * float(scale)
    f_arr = np.asarray(faces, dtype=np.int32)
    mesh_name = name or path.parent.name
    return build_raw_mesh(
        name=mesh_name,
        vertices=v_arr,
        faces=f_arr,
        scale=scale,
        source_path=path,
        collision_mode=collision_mode,
        ensure_outward_normals=True,
    )


def primitive_to_mesh(
    kind: str,
    size: np.ndarray | tuple[float, ...],
    name: str | None = None,
    n_seg: int = 24,
) -> RawMesh:
    """Generate an analytical outward-oriented triangle mesh matching a MuJoCo primitive geom."""
    k = str(kind).strip().lower()
    sz = tuple(float(x) for x in size)
    mesh_name = name or f"primitive_{k}"

    if k == "box":
        hx, hy, hz = sz[0], sz[1], sz[2]
        verts = np.array(
            [
                [-hx, -hy, -hz],
                [+hx, -hy, -hz],
                [+hx, +hy, -hz],
                [-hx, +hy, -hz],
                [-hx, -hy, +hz],
                [+hx, -hy, +hz],
                [+hx, +hy, +hz],
                [-hx, +hy, +hz],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 2, 1], [0, 3, 2],  # -Z
                [4, 5, 6], [4, 6, 7],  # +Z
                [0, 1, 5], [0, 5, 4],  # -Y
                [2, 3, 7], [2, 7, 6],  # +Y
                [0, 4, 7], [0, 7, 3],  # -X
                [1, 2, 6], [1, 6, 5],  # +X
            ],
            dtype=np.int32,
        )
        return build_raw_mesh(
            mesh_name, verts, faces, primitive_kind="box", primitive_size=(hx, hy, hz)
        )

    if k == "sphere":
        r = sz[0]
        n_lat = max(10, n_seg // 2)
        n_lon = max(16, n_seg)
        verts_list: list[list[float]] = [[0.0, 0.0, r]]  # north pole = 0
        for i in range(1, n_lat):
            theta = np.pi * i / n_lat
            st, ct = np.sin(theta), np.cos(theta)
            for j in range(n_lon):
                phi = 2.0 * np.pi * j / n_lon
                verts_list.append([r * st * np.cos(phi), r * st * np.sin(phi), r * ct])
        south_idx = len(verts_list)
        verts_list.append([0.0, 0.0, -r])

        faces_list: list[list[int]] = []
        # Top cap
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces_list.append([0, 1 + j, 1 + jn])
        # Rings
        for i in range(n_lat - 2):
            row0 = 1 + i * n_lon
            row1 = 1 + (i + 1) * n_lon
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                faces_list.append([row0 + j, row1 + j, row1 + jn])
                faces_list.append([row0 + j, row1 + jn, row0 + jn])
        # Bottom cap
        last_row = 1 + (n_lat - 2) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces_list.append([last_row + j, south_idx, last_row + jn])

        return build_raw_mesh(
            mesh_name,
            np.asarray(verts_list, dtype=np.float64),
            np.asarray(faces_list, dtype=np.int32),
            primitive_kind="sphere",
            primitive_size=(r,),
        )

    if k == "cylinder":
        r, hh = sz[0], sz[1]
        n_lon = max(16, n_seg)
        verts_list = [[0.0, 0.0, +hh], [0.0, 0.0, -hh]]  # top=0, bottom=1
        top_start = 2
        bot_start = 2 + n_lon
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts_list.append([r * np.cos(phi), r * np.sin(phi), +hh])
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts_list.append([r * np.cos(phi), r * np.sin(phi), -hh])

        faces_list = []
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            # Top cap (+Z)
            faces_list.append([0, top_start + j, top_start + jn])
            # Bottom cap (-Z)
            faces_list.append([1, bot_start + jn, bot_start + j])
            # Side quad
            faces_list.append([top_start + j, bot_start + j, bot_start + jn])
            faces_list.append([top_start + j, bot_start + jn, top_start + jn])

        return build_raw_mesh(
            mesh_name,
            np.asarray(verts_list, dtype=np.float64),
            np.asarray(faces_list, dtype=np.int32),
            primitive_kind="cylinder",
            primitive_size=(r, hh),
        )

    if k == "capsule":
        r, hh = sz[0], sz[1]
        n_hemi = max(5, n_seg // 4)
        n_lon = max(16, n_seg)
        verts_list = [[0.0, 0.0, hh + r]]  # north pole = 0
        # Upper hemisphere rings (1..n_hemi)
        for i in range(1, n_hemi + 1):
            theta = 0.5 * np.pi * i / n_hemi
            st, ct = np.sin(theta), np.cos(theta)
            z = hh + r * ct
            for j in range(n_lon):
                phi = 2.0 * np.pi * j / n_lon
                verts_list.append([r * st * np.cos(phi), r * st * np.sin(phi), z])
        # Lower hemisphere rings (0..n_hemi-1)
        for i in range(0, n_hemi):
            theta = 0.5 * np.pi + 0.5 * np.pi * i / n_hemi
            st, ct = np.sin(theta), np.cos(theta)
            z = -hh + r * ct
            for j in range(n_lon):
                phi = 2.0 * np.pi * j / n_lon
                verts_list.append([r * st * np.cos(phi), r * st * np.sin(phi), z])
        south_idx = len(verts_list)
        verts_list.append([0.0, 0.0, -(hh + r)])

        n_rings = 2 * n_hemi
        faces_list = []
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces_list.append([0, 1 + j, 1 + jn])
        for i in range(n_rings - 1):
            row0 = 1 + i * n_lon
            row1 = 1 + (i + 1) * n_lon
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                faces_list.append([row0 + j, row1 + j, row1 + jn])
                faces_list.append([row0 + j, row1 + jn, row0 + jn])
        last_row = 1 + (n_rings - 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces_list.append([last_row + j, south_idx, last_row + jn])

        return build_raw_mesh(
            mesh_name,
            np.asarray(verts_list, dtype=np.float64),
            np.asarray(faces_list, dtype=np.int32),
            primitive_kind="capsule",
            primitive_size=(r, hh),
        )

    raise ValueError(f"Unsupported primitive kind: {kind!r}")


def extract_env_object_meshes(env: Any) -> dict[int, RawMesh]:
    """Extract the exact raw `RawMesh` for every pool slot `0..env.n_pool-1` in `sim.ConveyorEnv`.

    - For scanned objects (`env.scanned`), loads the raw `model.obj` at `env.object_scale`.
    - For primitive objects, builds the exact analytical mesh from `env.model.geom_type`
      and `env.model.geom_size`.
    """
    import mujoco

    meshes: dict[int, RawMesh] = {}
    scanned_cache: dict[Path, RawMesh] = {}
    m = env.model

    geom_type_map = {
        int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    }

    for i in range(env.n_pool):
        if env.scanned:
            model_dir = env.scanned[i % len(env.scanned)]
            obj_path = model_dir / "model.obj"
            if obj_path not in scanned_cache:
                scanned_cache[obj_path] = load_obj_mesh(
                    obj_path,
                    scale=float(env.object_scale),
                    name=model_dir.name,
                    collision_mode=str(env.collision),
                )
            meshes[i] = scanned_cache[obj_path]
        else:
            gid = int(env.obj_geoms[i][0])
            gtype = int(m.geom_type[gid])
            kind = geom_type_map.get(gtype)
            if kind is None:
                raise ValueError(f"Unsupported MuJoCo geom_type {gtype} for obj{i}")
            size = tuple(float(v) for v in m.geom_size[gid])
            meshes[i] = primitive_to_mesh(kind, size, name=f"obj{i}_{kind}")

    return meshes


def sample_mesh_surface(
    mesh: RawMesh,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-weighted uniform surface sampling on `mesh`.

    Returns:
        points: (n_samples, 3) float64
        normals: (n_samples, 3) float64 outward unit normals
        face_ids: (n_samples,) int32
    """
    cdf = np.cumsum(mesh.face_areas)
    cdf /= cdf[-1]
    u = rng.random(n_samples)
    face_ids = np.searchsorted(cdf, u, side="right")
    face_ids = np.clip(face_ids, 0, len(mesh.faces) - 1).astype(np.int32)

    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    tris = mesh.faces[face_ids]
    v0 = mesh.vertices[tris[:, 0]]
    v1 = mesh.vertices[tris[:, 1]]
    v2 = mesh.vertices[tris[:, 2]]

    points = w0[:, None] * v0 + w1[:, None] * v1 + w2[:, None] * v2
    normals = mesh.face_normals[face_ids]
    return points, normals, face_ids


def ray_mesh_intersections(
    mesh: RawMesh,
    origin: np.ndarray,
    direction: np.ndarray,
    t_min: float = 1e-4,
    t_max: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact AABB-pruned Möller–Trumbore ray-triangle intersections on `mesh`.

    Returns:
        t_hits: (K,) float64 sorted hit distances along `direction`
        face_hits: (K,) int32 triangle face indices corresponding to `t_hits`
    """
    orig = np.asarray(origin, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-12:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)
    d = d / d_norm

    # Fast slab test against per-triangle AABBs (prunes ~98% of triangles in 3 vector ops)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_d = np.where(np.abs(d) > 1e-12, 1.0 / d, np.inf)
    t0 = (mesh.tri_aabb_min - orig) * inv_d
    t1 = (mesh.tri_aabb_max - orig) * inv_d
    # Handle axes where d == 0
    parallel = np.abs(d) <= 1e-12
    if np.any(parallel):
        inside_par = (orig[parallel] >= mesh.tri_aabb_min[:, parallel]) & (
            orig[parallel] <= mesh.tri_aabb_max[:, parallel]
        )
        valid_par = np.all(inside_par, axis=1)
        t0[:, parallel] = -np.inf
        t1[:, parallel] = np.inf
    else:
        valid_par = np.ones(len(mesh.faces), dtype=bool)

    tmin = np.maximum.reduce(np.minimum(t0, t1), axis=1)
    tmax = np.minimum.reduce(np.maximum(t0, t1), axis=1)
    cand_mask = valid_par & (tmax >= np.maximum(tmin, t_min)) & (tmin <= t_max)
    cand_ids = np.flatnonzero(cand_mask)
    if len(cand_ids) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)

    # Exact Möller–Trumbore intersection on surviving candidate triangles
    tris = mesh.faces[cand_ids]
    v0 = mesh.vertices[tris[:, 0]]
    v1 = mesh.vertices[tris[:, 1]]
    v2 = mesh.vertices[tris[:, 2]]

    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pvec)

    non_par = np.abs(det) > 1e-12
    if not np.any(non_par):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)

    cand_ids = cand_ids[non_par]
    v0 = v0[non_par]
    e1 = e1[non_par]
    e2 = e2[non_par]
    pvec = pvec[non_par]
    inv_det = 1.0 / det[non_par]

    tvec = orig - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    mask_u = (u >= -1e-7) & (u <= 1.0 + 1e-7)
    if not np.any(mask_u):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)

    cand_ids = cand_ids[mask_u]
    e1 = e1[mask_u]
    e2 = e2[mask_u]
    tvec = tvec[mask_u]
    inv_det = inv_det[mask_u]
    u = u[mask_u]

    qvec = np.cross(tvec, e1)
    v = np.einsum("j,ij->i", d, qvec) * inv_det
    mask_v = (v >= -1e-7) & ((u + v) <= 1.0 + 1e-7)
    if not np.any(mask_v):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)

    cand_ids = cand_ids[mask_v]
    e2 = e2[mask_v]
    qvec = qvec[mask_v]
    inv_det = inv_det[mask_v]

    t = np.einsum("ij,ij->i", e2, qvec) * inv_det
    mask_t = (t >= t_min) & (t <= t_max)
    if not np.any(mask_t):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)

    t_hits = t[mask_t]
    f_hits = cand_ids[mask_t].astype(np.int32)
    order = np.argsort(t_hits)
    return t_hits[order], f_hits[order]
