"""Synthetic model fixtures for goal_check.py. Standard library only, so the check does not
depend on the code it judges. Nothing here is real model data.

- Encoders and reference decoders for the ggml types F16, BF16, Q8_0 and Q4_0. The decoders are
  written from the ggml block layouts and are what the expected statistics are computed from.
- A "family" of small transformer-shaped models with known structure (a low-rank part, a few
  outlier channels at seed-specific positions, optional heavy tails), written as HF-style
  safetensors or as llama.cpp-style GGUF with the tensors quantized, so the same model can be
  served in different formats under different tensor names.
"""
from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

GGML_TYPES = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8, "BF16": 30}


# ---------------------------------------------------------------- ggml encoders and decoders
def enc_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def dec_f32(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def enc_f16(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def dec_f16(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 2}e", raw))


def _bf16_bits(v: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF  # round to nearest even


def enc_bf16(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *[_bf16_bits(v) for v in vals])


def dec_bf16(raw: bytes) -> list[float]:
    bits = struct.unpack(f"<{len(raw) // 2}H", raw)
    return [struct.unpack("<f", struct.pack("<I", b << 16))[0] for b in bits]


def enc_q8_0(vals: list[float]) -> bytes:
    """Blocks of 32: fp16 scale d, then 32 int8. x ~ d * q."""
    assert len(vals) % 32 == 0
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i:i + 32]
        d = max(abs(v) for v in blk) / 127.0
        inv = 1.0 / d if d else 0.0
        out += struct.pack("<e", d) + struct.pack("<32b", *[int(round(v * inv)) for v in blk])
    return bytes(out)


def dec_q8_0(raw: bytes) -> list[float]:
    out: list[float] = []
    for i in range(0, len(raw), 34):
        (d,) = struct.unpack("<e", raw[i:i + 2])
        out.extend(d * q for q in struct.unpack("<32b", raw[i + 2:i + 34]))
    return out


def enc_q4_0(vals: list[float]) -> bytes:
    """Blocks of 32: fp16 scale d, then 16 bytes; byte j holds element j (low nibble) and
    element j+16 (high nibble). x ~ d * (q - 8)."""
    assert len(vals) % 32 == 0
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i:i + 32]
        amax, maxv = 0.0, 0.0
        for v in blk:
            if abs(v) > amax:
                amax, maxv = abs(v), v
        d = maxv / -8.0
        inv = 1.0 / d if d else 0.0
        q = [min(15, int(v * inv + 8.5)) for v in blk]
        out += struct.pack("<e", d) + bytes(q[j] | (q[j + 16] << 4) for j in range(16))
    return bytes(out)


def dec_q4_0(raw: bytes) -> list[float]:
    out: list[float] = []
    for i in range(0, len(raw), 18):
        (d,) = struct.unpack("<e", raw[i:i + 2])
        qs = raw[i + 2:i + 18]
        out.extend(((b & 0xF) - 8) * d for b in qs)
        out.extend(((b >> 4) - 8) * d for b in qs)
    return out


CODECS = {  # ggml type name -> (encoder, decoder)
    "F32": (enc_f32, dec_f32), "F16": (enc_f16, dec_f16), "BF16": (enc_bf16, dec_bf16),
    "Q8_0": (enc_q8_0, dec_q8_0), "Q4_0": (enc_q4_0, dec_q4_0),
}


# ---------------------------------------------------------------- FP8 (safetensors)
# Hand-picked codes with exactly known values.
FP8 = {
    "F8_E4M3": ([0x00, 0x38, 0xB8, 0x40, 0x30, 0x44, 0x7E, 0xC4], [0.0, 1.0, -1.0, 2.0, 0.5, 3.0, 448.0, -3.0]),
    "F8_E5M2": ([0x00, 0x3C, 0xBC, 0x40, 0x38, 0x42, 0x7B, 0xC2], [0.0, 1.0, -1.0, 2.0, 0.5, 3.0, 57344.0, -3.0]),
}


# ---------------------------------------------------------------- NVFP4 and MXFP8 (safetensors)
# Reference decoders written from the formats (checked 2026-11-13 against compressed-tensors
# compressors/nvfp4 and its ModelOpt converter, and the OCP Microscaling spec v1.0):
# - FP4 E2M1: bit 3 is the sign, bits 0-2 index E2M1 below. Two values per byte, the LOW nibble
#   first: column 2k is byte k's low nibble, column 2k+1 its high nibble.
# - NVFP4 groups 16 consecutive values along the last (input) axis; each group has one FP8 E4M3
#   scale. compressed-tensors divides by `weight_global_scale`; ModelOpt multiplies by
#   `weight_scale_2`.
# - MXFP8 groups 32 values along the last axis; each group has one E8M0 scale byte s, worth
#   2 ** (s - 127) (255 is NaN).
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def dec_e4m3(code: int) -> float:
    sign = -1.0 if code & 0x80 else 1.0
    e, m = (code >> 3) & 0xF, code & 0x7
    if e == 0xF and m == 0x7:
        return math.nan
    if e == 0:
        return sign * m * 2.0 ** -9
    return sign * (1 + m / 8) * 2.0 ** (e - 7)


def dec_fp4_packed(packed: bytes, rows: int, cols: int) -> list[float]:
    """rows x cols FP4 values (unscaled), row-major, from rows x cols/2 bytes."""
    out = []
    for byte in packed[: rows * cols // 2]:
        for nib in (byte & 0x0F, byte >> 4):
            out.append((-1.0 if nib & 0x8 else 1.0) * E2M1[nib & 0x7])
    return out


def nvfp4_values(packed: bytes, scales: bytes, rows: int, cols: int, factor: float) -> list[float]:
    """Dequantized NVFP4: FP4 value * E4M3 group scale * factor (1/global or scale_2)."""
    q = dec_fp4_packed(packed, rows, cols)
    groups = cols // 16
    return [q[r * cols + c] * dec_e4m3(scales[r * groups + c // 16]) * factor
            for r in range(rows) for c in range(cols)]


def mxfp8_values(codes: bytes, scales: bytes, rows: int, cols: int) -> list[float]:
    groups = cols // 32
    return [dec_e4m3(codes[r * cols + c]) * 2.0 ** (scales[r * groups + c // 32] - 127)
            for r in range(rows) for c in range(cols)]


# ---------------------------------------------------------------- file writers
def write_safetensors_raw(path: Path, entries: list[tuple[str, str, tuple[int, ...], bytes]]) -> None:
    """entries: (name, safetensors dtype, shape, raw bytes), in file order."""
    header, blobs, offset = {}, [], 0
    for name, dtype, shape, raw in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def _gstr(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf_tensors(path: Path, arch: str, tensors: list[tuple[str, tuple[int, ...], str, bytes]]) -> None:
    """tensors: (name, torch-order shape, ggml type name, raw bytes), in file order. GGUF stores
    dimensions innermost-first, and tensor data at 32-byte-aligned offsets."""
    infos, data, offset = b"", b"", 0
    for name, shape, gtype, raw in tensors:
        infos += _gstr(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        infos += struct.pack("<IQ", GGML_TYPES[gtype], offset)
        pad = -len(raw) % 32
        data += raw + b"\0" * pad
        offset += len(raw) + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + _gstr("general.architecture") + struct.pack("<I", 8) + _gstr(arch)
    head += infos
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + data)


# ---------------------------------------------------------------- the model family
ROLES = ["norm", "attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up", "ffn_down"]
HF_SUFFIX = {"norm": "input_layernorm.weight", "attn_q": "self_attn.q_proj.weight", "attn_k": "self_attn.k_proj.weight",
             "attn_v": "self_attn.v_proj.weight", "attn_o": "self_attn.o_proj.weight", "ffn_gate": "mlp.gate_proj.weight",
             "ffn_up": "mlp.up_proj.weight", "ffn_down": "mlp.down_proj.weight"}
GGUF_SUFFIX = {"norm": "attn_norm.weight", "attn_q": "attn_q.weight", "attn_k": "attn_k.weight", "attn_v": "attn_v.weight",
               "attn_o": "attn_output.weight", "ffn_gate": "ffn_gate.weight", "ffn_up": "ffn_up.weight", "ffn_down": "ffn_down.weight"}

Layout = list[tuple["int | None", str, tuple[int, ...]]]
Weights = list[tuple["int | None", str, tuple[int, ...], list[float]]]


def layout(layers: int, h: int) -> Layout:
    out: Layout = [(None, "embed", (3 * h // 2, h))]
    for layer in range(layers):
        for role in ROLES:
            shape = ((h,) if role == "norm" else (2 * h, h) if role in ("ffn_gate", "ffn_up")
                     else (h, 2 * h) if role == "ffn_down" else (h, h))
            out.append((layer, role, shape))
    return out


def numel(shape: tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def param_count(layers: int, h: int) -> int:
    return sum(numel(s) for _, _, s in layout(layers, h))


def hf_name(layer: int | None, role: str) -> str:
    return "model.embed_tokens.weight" if role == "embed" else f"model.layers.{layer}.{HF_SUFFIX[role]}"


def gguf_name(layer: int | None, role: str) -> str:
    return "token_embd.weight" if role == "embed" else f"blk.{layer}.{GGUF_SUFFIX[role]}"


def family_weights(seed: int, layers: int = 2, h: int = 64, std: float = 0.03, p_heavy: float = 0.0,
                   outlier_cols: int = 3) -> Weights:
    """Every 2-D tensor is gaussian noise plus a rank-2 part, optionally with heavy tails
    (a fraction p_heavy of weights x6) and `outlier_cols` input channels x20 at seed-specific
    positions, then rescaled so its std is exactly `std`. The channel positions and the rank-2
    directions are what tell two same-statistics models apart."""
    rng = random.Random(seed)
    out: Weights = []
    for layer, role, shape in layout(layers, h):
        n = numel(shape)
        if role == "norm":
            vals = [1.0 + 0.02 * rng.gauss(0, 1) for _ in range(n)]
        else:
            rows, cols = shape
            vals = [rng.gauss(0, std) for _ in range(n)]
            if p_heavy:
                vals = [v * 6 if rng.random() < p_heavy else v for v in vals]
            for _ in range(2):
                u = [rng.gauss(0, 1) * 0.6 * std for _ in range(rows)]
                w = [rng.gauss(0, 1) for _ in range(cols)]
                for i in range(rows):
                    for j in range(cols):
                        vals[i * cols + j] += u[i] * w[j]
            if outlier_cols and role != "embed":
                for c in rng.sample(range(cols), outlier_cols):
                    for i in range(rows):
                        vals[i * cols + c] *= 20
            mean = sum(vals) / n
            cur = math.sqrt(sum((v - mean) ** 2 for v in vals) / n)
            vals = [v * (std / cur) for v in vals]
        out.append((layer, role, shape, vals))
    return out


def write_family_safetensors(path: Path, ws: Weights) -> None:
    write_safetensors_raw(path, [(hf_name(layer, role), "F32", shape, enc_f32(vals)) for layer, role, shape, vals in ws])


def write_family_gguf(path: Path, ws: Weights, quant: str) -> None:
    """llama.cpp-style names; 2-D tensors quantized to `quant`, norms kept F32 as llama.cpp does."""
    enc = CODECS[quant][0]
    tensors = []
    for layer, role, shape, vals in ws:
        gtype = "F32" if role == "norm" else quant
        tensors.append((gguf_name(layer, role), shape, gtype, CODECS[gtype][0](vals) if gtype != quant else enc(vals)))
    write_gguf_tensors(path, "llama", tensors)


def scaled(ws: Weights, factor: float) -> Weights:
    return [(layer, role, shape, [v * factor for v in vals]) for layer, role, shape, vals in ws]
