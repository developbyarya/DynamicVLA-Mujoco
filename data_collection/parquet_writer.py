"""Minimal, spec-compliant Apache Parquet v1 writer (with automatic PyArrow fast-path).

Uses `pyarrow.parquet` when installed. When `pyarrow` is absent (e.g. minimal
MuJoCo simulation environments), writes a valid Apache Parquet v1 binary file
(Thrift Compact Protocol metadata, UNCOMPRESSED DataPageV1, PLAIN values, RLE
definition/repetition levels, standard 3-level LIST schema for vector columns)
readable by PyArrow, Pandas, DuckDB, HuggingFace Datasets, and LeRobot.

Also provides a pure-Python `read_parquet_columns()` helper for zero-dependency
inspection and round-trip testing.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Thrift Compact Protocol primitives (encoding & decoding)
# ---------------------------------------------------------------------------
_CT_STOP = 0
_CT_I32 = 5
_CT_I64 = 6
_CT_BINARY = 8
_CT_LIST = 9
_CT_STRUCT = 12

# Parquet Thrift enums
_PT_INT64 = 2
_PT_FLOAT = 4
_REP_REQUIRED = 0
_REP_OPTIONAL = 1
_REP_REPEATED = 2
_CONVERTED_LIST = 3
_ENC_PLAIN = 0
_ENC_RLE = 3
_CODEC_UNCOMPRESSED = 0
_PAGE_DATA = 0


def _encode_uvarint(n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Unsigned varint requires n >= 0, got {n}")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _decode_uvarint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _zigzag32(n: int) -> int:
    return ((n << 1) ^ (n >> 31)) & 0xFFFFFFFF


def _zigzag64(n: int) -> int:
    return ((n << 1) ^ (n >> 63)) & 0xFFFFFFFFFFFFFFFF


def _unzigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


class _ThriftCompactWriter:
    """Minimal Thrift Compact Protocol struct serializer."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self._last_fid = 0

    def _write_field_header(self, fid: int, ctype: int) -> None:
        delta = fid - self._last_fid
        if 1 <= delta <= 15:
            self.buf.append((delta << 4) | ctype)
        else:
            self.buf.append(ctype)
            self.buf.extend(_encode_uvarint(_zigzag32(fid)))
        self._last_fid = fid

    def write_i32(self, fid: int, val: int) -> None:
        self._write_field_header(fid, _CT_I32)
        self.buf.extend(_encode_uvarint(_zigzag32(int(val))))

    def write_i64(self, fid: int, val: int) -> None:
        self._write_field_header(fid, _CT_I64)
        self.buf.extend(_encode_uvarint(_zigzag64(int(val))))

    def write_string(self, fid: int, s: str) -> None:
        b = s.encode("utf-8")
        self._write_field_header(fid, _CT_BINARY)
        self.buf.extend(_encode_uvarint(len(b)))
        self.buf.extend(b)

    def write_struct(self, fid: int, payload: bytes) -> None:
        self._write_field_header(fid, _CT_STRUCT)
        self.buf.extend(payload)

    def _write_list_header(self, elem_type: int, length: int) -> None:
        if length < 15:
            self.buf.append((length << 4) | elem_type)
        else:
            self.buf.append(0xF0 | elem_type)
            self.buf.extend(_encode_uvarint(length))

    def write_i32_list(self, fid: int, vals: list[int]) -> None:
        self._write_field_header(fid, _CT_LIST)
        self._write_list_header(_CT_I32, len(vals))
        for v in vals:
            self.buf.extend(_encode_uvarint(_zigzag32(int(v))))

    def write_string_list(self, fid: int, vals: list[str]) -> None:
        self._write_field_header(fid, _CT_LIST)
        self._write_list_header(_CT_BINARY, len(vals))
        for s in vals:
            b = s.encode("utf-8")
            self.buf.extend(_encode_uvarint(len(b)))
            self.buf.extend(b)

    def write_struct_list(self, fid: int, structs: list[bytes]) -> None:
        self._write_field_header(fid, _CT_LIST)
        self._write_list_header(_CT_STRUCT, len(structs))
        for st in structs:
            self.buf.extend(st)

    def finish(self) -> bytes:
        self.buf.append(_CT_STOP)
        return bytes(self.buf)


# ---------------------------------------------------------------------------
# Parquet RLE/Bit-Packing level encoding (for 3-level LIST columns)
# ---------------------------------------------------------------------------
def _encode_rle_runs(runs: list[tuple[int, int]], bit_width: int) -> bytes:
    """Encode `(count, value)` runs using Parquet RLE/Bit-Packing hybrid format."""
    byte_width = max(1, (bit_width + 7) // 8)
    body = bytearray()
    for count, val in runs:
        if count <= 0:
            continue
        # RLE header: (count << 1) | 0
        body.extend(_encode_uvarint(count << 1))
        body.extend(int(val).to_bytes(byte_width, "little"))
    return struct.pack("<I", len(body)) + bytes(body)


def _encode_data_page_header(num_values: int, page_byte_len: int) -> bytes:
    dph = _ThriftCompactWriter()
    dph.write_i32(1, num_values)
    dph.write_i32(2, _ENC_PLAIN)
    dph.write_i32(3, _ENC_RLE)
    dph.write_i32(4, _ENC_RLE)
    dph_bytes = dph.finish()

    ph = _ThriftCompactWriter()
    ph.write_i32(1, _PAGE_DATA)
    ph.write_i32(2, page_byte_len)
    ph.write_i32(3, page_byte_len)
    ph.write_struct(5, dph_bytes)
    return ph.finish()


def _schema_elem_root(num_children: int) -> bytes:
    w = _ThriftCompactWriter()
    w.write_string(4, "schema")
    w.write_i32(5, num_children)
    return w.finish()


def _schema_elem_scalar(name: str, ptype: int) -> bytes:
    w = _ThriftCompactWriter()
    w.write_i32(1, ptype)
    w.write_i32(3, _REP_REQUIRED)
    w.write_string(4, name)
    return w.finish()


def _schema_elem_list_float32(name: str) -> list[bytes]:
    """Standard Parquet 3-level LIST<FLOAT> schema elements (Arrow/LeRobot compatible)."""
    # LogicalType union: field 3 = ListType (empty struct)
    lt = _ThriftCompactWriter()
    lt.write_struct(3, b"\x00")
    lt_bytes = lt.finish()

    outer = _ThriftCompactWriter()
    outer.write_i32(3, _REP_OPTIONAL)
    outer.write_string(4, name)
    outer.write_i32(5, 1)
    outer.write_i32(6, _CONVERTED_LIST)
    outer.write_struct(10, lt_bytes)

    mid = _ThriftCompactWriter()
    mid.write_i32(3, _REP_REPEATED)
    mid.write_string(4, "list")
    mid.write_i32(5, 1)

    leaf = _ThriftCompactWriter()
    leaf.write_i32(1, _PT_FLOAT)
    leaf.write_i32(3, _REP_OPTIONAL)
    leaf.write_string(4, "element")

    return [outer.finish(), mid.finish(), leaf.finish()]


def _write_parquet_pyarrow(columns: dict[str, np.ndarray], path: Path) -> bool:
    """Fast-path writer via PyArrow when installed. Returns False if pyarrow is absent."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return False

    pa_arrays: dict[str, Any] = {}
    for name, arr in columns.items():
        a = np.asarray(arr)
        if a.ndim == 2:
            flat = pa.array(a.astype(np.float32, copy=False).reshape(-1), type=pa.float32())
            offsets = pa.array(np.arange(0, (a.shape[0] + 1) * a.shape[1], a.shape[1], dtype=np.int32))
            pa_arrays[name] = pa.ListArray.from_arrays(offsets, flat)
        elif a.ndim == 1:
            if np.issubdtype(a.dtype, np.integer):
                pa_arrays[name] = pa.array(a.astype(np.int64, copy=False), type=pa.int64())
            else:
                pa_arrays[name] = pa.array(a.astype(np.float32, copy=False), type=pa.float32())
        else:
            raise ValueError(f"Unsupported column {name!r} ndim={a.ndim}; expected 1D or 2D.")

    table = pa.table(pa_arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path))
    return True


def write_parquet(columns: dict[str, np.ndarray], path: str | Path) -> Path:
    """Write a columnar dict to a valid Apache Parquet file (`.parquet`).

    Supported column shapes/dtypes:
      - 1D integer array -> Parquet `INT64` (REQUIRED)
      - 1D float array   -> Parquet `FLOAT` (REQUIRED, float32)
      - 2D float array `(N, D)` -> Parquet 3-level `LIST<FLOAT>` (float32 vectors)
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not columns:
        raise ValueError("Cannot write Parquet file with zero columns.")

    # Verify uniform row count N across all columns
    row_counts = {k: int(np.asarray(v).shape[0]) for k, v in columns.items()}
    unique_counts = set(row_counts.values())
    if len(unique_counts) != 1:
        raise ValueError(f"Mismatched column lengths for Parquet: {row_counts}")
    n_rows = next(iter(unique_counts))

    # Prefer PyArrow when installed
    if _write_parquet_pyarrow(columns, out_path):
        return out_path

    # Pure-Python spec-compliant Apache Parquet v1 writer
    schema_elems: list[bytes] = [_schema_elem_root(len(columns))]
    col_chunks_meta: list[bytes] = []
    total_rg_bytes = 0

    with out_path.open("wb") as f:
        f.write(b"PAR1")

        for col_name, raw_val in columns.items():
            arr = np.asarray(raw_val)
            data_page_offset = f.tell()

            if arr.ndim == 1:
                if np.issubdtype(arr.dtype, np.integer):
                    ptype = _PT_INT64
                    values_bytes = np.ascontiguousarray(arr, dtype="<i8").tobytes()
                else:
                    ptype = _PT_FLOAT
                    values_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
                schema_elems.append(_schema_elem_scalar(col_name, ptype))
                num_values = n_rows
                page_payload = values_bytes
                path_in_schema = [col_name]
                encodings = [_ENC_PLAIN]

            elif arr.ndim == 2:
                ptype = _PT_FLOAT
                n_r, dim = int(arr.shape[0]), int(arr.shape[1])
                if dim < 1:
                    raise ValueError(f"List column {col_name!r} must have dim >= 1, got {dim}")
                schema_elems.extend(_schema_elem_list_float32(col_name))
                num_values = n_r * dim

                # 3-level LIST: max_rep = 1 (bit_width=1), max_def = 3 (bit_width=2)
                rep_runs: list[tuple[int, int]] = []
                for _ in range(n_r):
                    rep_runs.append((1, 0))
                    if dim > 1:
                        rep_runs.append((dim - 1, 1))
                rep_bytes = _encode_rle_runs(rep_runs, bit_width=1)
                def_bytes = _encode_rle_runs([(num_values, 3)], bit_width=2)
                val_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()

                page_payload = rep_bytes + def_bytes + val_bytes
                path_in_schema = [col_name, "list", "element"]
                encodings = [_ENC_PLAIN, _ENC_RLE]
            else:
                raise ValueError(f"Unsupported column {col_name!r} ndim={arr.ndim}; expected 1D or 2D.")

            page_hdr = _encode_data_page_header(num_values, len(page_payload))
            f.write(page_hdr)
            f.write(page_payload)
            chunk_total_size = len(page_hdr) + len(page_payload)
            total_rg_bytes += chunk_total_size

            # ColumnMetaData
            cmd = _ThriftCompactWriter()
            cmd.write_i32(1, ptype)
            cmd.write_i32_list(2, encodings)
            cmd.write_string_list(3, path_in_schema)
            cmd.write_i32(4, _CODEC_UNCOMPRESSED)
            cmd.write_i64(5, num_values)
            cmd.write_i64(6, chunk_total_size)
            cmd.write_i64(7, chunk_total_size)
            cmd.write_i64(9, data_page_offset)
            cmd_bytes = cmd.finish()

            # ColumnChunk
            cc = _ThriftCompactWriter()
            cc.write_i64(2, data_page_offset)
            cc.write_struct(3, cmd_bytes)
            col_chunks_meta.append(cc.finish())

        # RowGroup
        rg = _ThriftCompactWriter()
        rg.write_struct_list(1, col_chunks_meta)
        rg.write_i64(2, total_rg_bytes)
        rg.write_i64(3, n_rows)
        rg_bytes = rg.finish()

        # FileMetaData
        fmd = _ThriftCompactWriter()
        fmd.write_i32(1, 1)  # Parquet format version 1
        fmd.write_struct_list(2, schema_elems)
        fmd.write_i64(3, n_rows)
        fmd.write_struct_list(4, [rg_bytes])
        fmd.write_string(6, "data_collection.parquet_writer (LeRobot v2.1)")
        footer_bytes = fmd.finish()

        f.write(footer_bytes)
        f.write(struct.pack("<I", len(footer_bytes)))
        f.write(b"PAR1")

    return out_path


# ---------------------------------------------------------------------------
# Pure-Python Parquet Validator / Reader (zero-dependency verification)
# ---------------------------------------------------------------------------
def _read_thrift_struct(buf: bytes, pos: int) -> tuple[dict[int, tuple[int, Any]], int]:
    """Decode one Thrift Compact Protocol struct into `{field_id: (ctype, value)}`."""
    fields: dict[int, tuple[int, Any]] = {}
    last_fid = 0
    while True:
        hdr = buf[pos]
        pos += 1
        if hdr == _CT_STOP:
            return fields, pos
        delta = (hdr >> 4) & 0x0F
        ctype = hdr & 0x0F
        if delta != 0:
            fid = last_fid + delta
        else:
            raw_fid, pos = _decode_uvarint(buf, pos)
            fid = _unzigzag(raw_fid)
        last_fid = fid
        val, pos = _read_thrift_value(buf, pos, ctype)
        fields[fid] = (ctype, val)


def _read_thrift_value(buf: bytes, pos: int, ctype: int) -> tuple[Any, int]:
    if ctype in (1, 2):
        return (ctype == 1), pos
    if ctype == 3:
        return buf[pos], pos + 1
    if ctype in (4, _CT_I32, _CT_I64):
        raw, pos = _decode_uvarint(buf, pos)
        return _unzigzag(raw), pos
    if ctype == 7:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if ctype == _CT_BINARY:
        length, pos = _decode_uvarint(buf, pos)
        return buf[pos:pos + length], pos + length
    if ctype in (_CT_LIST, 10):
        lh = buf[pos]
        pos += 1
        size = (lh >> 4) & 0x0F
        elem_type = lh & 0x0F
        if size == 15:
            size, pos = _decode_uvarint(buf, pos)
        items = []
        for _ in range(size):
            item, pos = _read_thrift_value(buf, pos, elem_type)
            items.append(item)
        return items, pos
    if ctype == _CT_STRUCT:
        return _read_thrift_struct(buf, pos)
    raise ValueError(f"Unsupported Thrift Compact type id: {ctype}")


def _decode_rle_levels(buf: bytes, pos: int, num_values: int, bit_width: int) -> tuple[list[int], int]:
    byte_len = struct.unpack_from("<I", buf, pos)[0]
    pos += 4
    end = pos + byte_len
    byte_width = max(1, (bit_width + 7) // 8)
    out: list[int] = []
    while pos < end and len(out) < num_values:
        hdr, pos = _decode_uvarint(buf, pos)
        if hdr & 1:
            # Bit-packed run
            n_groups = hdr >> 1
            n_vals = n_groups * 8
            n_bytes = (n_vals * bit_width + 7) // 8
            raw = int.from_bytes(buf[pos:pos + n_bytes], "little")
            pos += n_bytes
            mask = (1 << bit_width) - 1
            for k in range(n_vals):
                if len(out) < num_values:
                    out.append((raw >> (k * bit_width)) & mask)
        else:
            count = hdr >> 1
            val = int.from_bytes(buf[pos:pos + byte_width], "little")
            pos += byte_width
            out.extend([val] * min(count, num_values - len(out)))
    return out, end


def read_parquet_columns(path: str | Path) -> dict[str, np.ndarray]:
    """Read a Parquet file back into a dict of NumPy arrays (PyArrow if available, else pure Python)."""
    p = Path(path)
    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(str(p))
        out: dict[str, np.ndarray] = {}
        for col_name in tbl.column_names:
            py_list = tbl[col_name].to_pylist()
            out[col_name] = np.asarray(py_list)
        return out
    except ImportError:
        pass

    raw = p.read_bytes()
    if len(raw) < 12 or raw[:4] != b"PAR1" or raw[-4:] != b"PAR1":
        raise ValueError(f"Invalid Parquet magic bytes in {p}")
    footer_len = struct.unpack_from("<I", raw, len(raw) - 8)[0]
    footer_start = len(raw) - 8 - footer_len
    fmd, _ = _read_thrift_struct(raw, footer_start)

    n_rows = int(fmd[3][1])
    row_groups = fmd[4][1]
    out_cols: dict[str, np.ndarray] = {}

    for rg in row_groups:
        for cc in rg[1][1]:
            cmd = cc[3][1]
            ptype = int(cmd[1][1])
            path_elems = [b.decode("utf-8") for b in cmd[3][1]]
            codec = int(cmd[4][1])
            if codec != _CODEC_UNCOMPRESSED:
                raise ValueError(f"Pure-Python reader supports UNCOMPRESSED only, got codec={codec}")
            num_values = int(cmd[5][1])
            data_offset = int(cmd[9][1])

            _, pos = _read_thrift_struct(raw, data_offset)
            col_name = path_elems[0]

            if len(path_elems) == 1:
                dtype = "<i8" if ptype == _PT_INT64 else "<f4"
                nbytes = num_values * np.dtype(dtype).itemsize
                out_cols[col_name] = np.frombuffer(raw[pos:pos + nbytes], dtype=dtype).copy()
            else:
                rep_levels, pos = _decode_rle_levels(raw, pos, num_values, bit_width=1)
                _, pos = _decode_rle_levels(raw, pos, num_values, bit_width=2)
                vals = np.frombuffer(raw[pos:pos + num_values * 4], dtype="<f4").copy()
                dim = num_values // max(1, n_rows)
                if len(rep_levels) != num_values:
                    raise ValueError(f"Corrupt repetition levels in {col_name}")
                out_cols[col_name] = vals.reshape(n_rows, dim)

    return out_cols
