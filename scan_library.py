"""Scan FS5D defect libraries (folders made by the FS5D Viewer Library tab) and report what is usable for training.

Usage: python scan_library.py <library folder> [<library folder> ...]
"""
import collections
import json
import os
import struct
import sys

HDR = 0x5F


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def bin_info(path):
    """Header of a .bin defect image: (w, h, bits, planes) or an error string."""
    try:
        with open(path, "rb") as f:
            d = f.read(HDR)
            size = os.fstat(f.fileno()).st_size
    except OSError as e:
        return str(e)
    if len(d) < HDR:
        return "too short"
    bits, pitch, w, h, n = u32(d, 0x4B), u32(d, 0x4F), u32(d, 0x53), u32(d, 0x57), u32(d, 0x5B)
    if not (0 < w <= 20000 and 0 < h <= 20000 and bits in (8, 16) and pitch >= w * bits // 8 and HDR + n <= size):
        return f"unknown format w={w} h={h} bits={bits} n={n}"
    return (w, h, bits, n // (pitch * h))


def scan(lib):
    with open(os.path.join(lib, "library.json"), encoding="utf-8") as f:
        meta = json.load(f)
    entries = meta.get("entries", [])
    print(f"\n=== {lib}: '{meta.get('description', '')}', {len(entries)} entries")
    per_target = collections.Counter()
    no_image = collections.Counter()
    bad = []
    cross = collections.Counter()
    periods = collections.defaultdict(set)
    sizes = collections.defaultdict(list)
    planes = collections.Counter()
    for e in entries:
        t = e.get("target", "?")
        per_target[t] += 1
        cross[(e.get("scanner", "?"), t)] += 1
        periods[t].add(e.get("period", "?"))
        p = os.path.join(lib, e["file"]) if e.get("file") else None
        if not p or not p.lower().endswith(".bin") or not os.path.isfile(p):
            no_image[t] += 1
            continue
        r = bin_info(p)
        if isinstance(r, str):
            bad.append((e["file"], r))
            continue
        w, h, bits, n = r
        sizes[t].append((w, h))
        planes[(n, bits)] += 1
    print(f"(planes, bits) of the images: {dict(planes)}")
    print(f"\n{'Target type':<14}{'entries':>8}{'images':>8}{'periods':>8}   image size W x H (min / median / max)")
    for t, c in per_target.most_common():
        s = sizes[t]
        if s:
            ws = sorted(x[0] for x in s)
            hs = sorted(x[1] for x in s)
            m = len(s) // 2
            sz = f"{ws[0]}x{hs[0]} / {ws[m]}x{hs[m]} / {ws[-1]}x{hs[-1]}"
        else:
            sz = "-"
        print(f"{t:<14}{c:>8}{len(s):>8}{len(periods[t]):>8}   {sz}")
    print(f"\nwithout image: {dict(no_image) or 0}; damaged .bin: {len(bad)}")
    for f, r in bad[:10]:
        print("  ", f, r)
    print("\nScanner type -> target type (how the scanner had classified the library defects):")
    for (s, t), c in sorted(cross.items(), key=lambda x: (x[0][1], -x[1])):
        mark = "" if s == t else "   <- scanner differs"
        print(f"  {s:<14} -> {t:<14}{c:>6}{mark}")
    all_p = sorted(set().union(*periods.values()))
    print(f"\nperiods: {len(all_p)} ({all_p[0]} .. {all_p[-1]})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for lib in sys.argv[1:]:
        scan(lib)
