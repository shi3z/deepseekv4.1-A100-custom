#!/usr/bin/env python3
"""Dump the KV metadata and tensor directory of a GGUF file, from a prefix of it.

gguf-py's GGUFReader memory-maps the whole file and builds numpy views over the tensor data, so it
cannot read the 25 MB header of a 10 GB file fetched with an HTTP range request.  This parser reads
only the header: the KV pairs and the tensor directory (name, shape, ggml type, data offset).
"""
from __future__ import annotations

import struct
import sys

# gguf_value_type
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
FIXED = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f",
         BOOL: "?", U64: "Q", I64: "q", F64: "d"}

# the fork's extra types (ggml.h): TRL1..TRL6 are 44..49
GGML_TYPE_NAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
                  10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
                  24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 30: "BF16",
                  44: "TRL1", 45: "TRL2", 46: "TRL3", 47: "TRL4", 48: "TRL5", 49: "TRL6"}


class Reader:
    def __init__(self, buf: bytes):
        self.b, self.o = buf, 0

    def take(self, n: int) -> bytes:
        if self.o + n > len(self.b):
            raise EOFError(f"need {n} bytes at {self.o}, have {len(self.b) - self.o}")
        v, self.o = self.b[self.o:self.o + n], self.o + n
        return v

    def scalar(self, t: int):
        f = FIXED[t]
        return struct.unpack("<" + f, self.take(struct.calcsize(f)))[0]

    def string(self) -> str:
        return self.take(self.scalar(U64)).decode("utf-8", "replace")

    def value(self, t: int):
        if t == STRING:
            return self.string()
        if t == ARRAY:
            et, n = self.scalar(U32), self.scalar(U64)
            if et == STRING:
                return [self.string() for _ in range(n)]
            f = FIXED[et]
            return list(struct.unpack(f"<{n}{f}", self.take(n * struct.calcsize(f))))
        return self.scalar(t)


def parse(buf: bytes):
    r = Reader(buf)
    magic = r.take(4)
    if magic != b"GGUF":
        raise ValueError(f"not a GGUF file: {magic!r}")
    version, n_tensors, n_kv = r.scalar(U32), r.scalar(U64), r.scalar(U64)
    kv = {}
    for _ in range(n_kv):
        key = r.string()
        kv[key] = r.value(r.scalar(U32))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.scalar(U64) for _ in range(r.scalar(U32))]
        ttype = r.scalar(U32)
        tensors.append((name, dims, ttype, r.scalar(U64)))
    align = kv.get("general.alignment", 32)
    data_start = (r.o + align - 1) // align * align
    return version, kv, tensors, data_start


def main():
    path = sys.argv[1]
    with open(path, "rb") as f:
        buf = f.read()
    version, kv, tensors, data_start = parse(buf)
    print(f"# {path}: GGUF v{version}, {len(kv)} kv, {len(tensors)} tensors, data at {data_start}")
    for key, val in kv.items():
        s = repr(val)
        if len(s) > 160:
            s = f"{type(val).__name__}[{len(val)}] {s[:140]}..."
        print(f"KV  {key} = {s}")
    for name, dims, ttype, off in tensors:
        print(f"T   {name:<44} {GGML_TYPE_NAME.get(ttype, ttype):<6} {dims} @ {off}")


if __name__ == "__main__":
    main()
