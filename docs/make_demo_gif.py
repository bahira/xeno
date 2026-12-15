"""Builds docs/readme-demo.gif and docs/xpv4_showcase.png from real observed logs.

Run:
    python docs/make_demo_gif.py
"""
import os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))

BG = (13, 17, 23)
PANEL = (22, 27, 34)
BORDER = (48, 54, 61)
FG = (230, 237, 243)
DIM = (139, 148, 158)
CYAN = (34, 211, 238)
BLUE = (88, 166, 255)
AMBER = (210, 153, 34)
GREEN = (63, 185, 80)

LINES = [
    ("$ python benchmarks/bench_xpv4_int8_mmap_repro.py", DIM),
    ("[1] XPv4 Clustered 262K: 0.827 ms vs NumPy 236.03 ms (285.55x, 99.61% pruned)", CYAN),
    ("    XPv4 Diffuse  262K: 4.78 ms INT8 vs 7.74 ms 2-tier (1.62x, 0 misses)", FG),
    ("[2] XPv4Mmap 262K: 86.72 MiB disk vs 224.0 KiB RAM (396.4x cut, 0 misses)", AMBER),
    ("[3] attach_xnt_model (2 shards + MoE): 8.39 -> 6.02 MB (71.71%, err=0.0)", FG),
    ("$ ./test_topk_i8 && ./bench_xpv4_mmap", DIM),
    ("[C99] N=1M INT8: 11.0 ms vs 23.0 ms (2.09x x86) | 6.7 ms vs 29.0 ms (4.34x Mac)", BLUE),
    ("[MMAP] 1M/2M: 274.9/549.8 MiB disk vs 0.88/1.75 MiB RAM (314x cut, EXACT)", AMBER),
    ("[STATUS] ALL REPRO CHECKS PASSED - 0 misses, SHA-256 + memcmp == 0", GREEN),
]


def load_font(size, mono=True):
    candidates = (
        (r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\cour.ttf")
        if mono
        else (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf")
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def build_demo_gif():
    W, H = 940, 440
    f_title = load_font(18, mono=True)
    f_line = load_font(16, mono=True)
    f_foot = load_font(14, mono=True)

    frames = []
    for n in list(range(1, len(LINES) + 1)) + [len(LINES)] * 6:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([1, 1, W - 2, H - 2], radius=12, outline=BORDER, width=2)
        d.rectangle([2, 2, W - 3, 7], fill=CYAN)
        d.text((28, 22), "bahira/xeno  ·  XPv4 INT8 + Out-of-Core Mmap + XNT Streaming", font=f_title, fill=FG)
        y = 70
        for text, color in LINES[:n]:
            d.text((28, y), text, font=f_line, fill=color)
            y += 35
        if n == len(LINES):
            d.text((28, 398), "benchmarks/RESULTS_XPV4_INT8_MMAP.md  ·  CI #49557368781 (8/8) & #49557368710 (5/5)", font=f_foot, fill=DIM)
        frames.append(img)

    out = os.path.join(HERE, "readme-demo.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=520, loop=0, optimize=True)
    print(f"wrote {out} ({os.path.getsize(out)} bytes, {len(frames)} frames)")


def build_showcase_png():
    W, H = 960, 420
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f_h1 = load_font(22, mono=False)
    f_sub = load_font(13, mono=False)
    f_lbl = load_font(14, mono=False)
    f_val = load_font(14, mono=True)

    d.rounded_rectangle([1, 1, W - 2, H - 2], radius=14, outline=BORDER, width=2)
    d.rectangle([2, 2, W - 3, 6], fill=GREEN)
    d.text((36, 26), "XPv4 Exact Retrieval, INT8 Pre-Filter & Out-of-Core Mmap (0 Misses)", font=f_h1, fill=FG)
    d.text((36, 56), "Measured ratios from RESULTS_XPV4_INT8_MMAP.md & GitHub CI #49556611856 / #49556611438", font=f_sub, fill=DIM)

    panels = [
        ("Clustered 262K x 64D (k=8)", [
            ("NumPy brute-force", 236.03, "236.03 ms", BORDER),
            ("XPv4-auto (2-tier)", 0.827, "0.827 ms  (285.6x)", CYAN),
        ], 96),
        ("Diffuse 1M x 64D (INT8 Pre-Filter)", [
            ("AppleClang 2-tier", 29.0, "29.0 ms", BORDER),
            ("AppleClang INT8", 6.7, "6.7 ms  (4.34x)", GREEN),
            ("x86 AVX2 2-tier", 23.0, "23.0 ms", BORDER),
            ("x86 AVX2 INT8", 11.0, "11.0 ms  (2.09x)", BLUE),
        ], 208),
    ]

    for title, bars, y0 in panels:
        d.rounded_rectangle([36, y0, W - 36, y0 + 26 + len(bars) * 28 + 14], radius=10, fill=PANEL, outline=BORDER)
        d.text((52, y0 + 8), title, font=f_lbl, fill=FG)
        max_v = max(v for _, v, _, _ in bars)
        by = y0 + 34
        for name, val, label, col in bars:
            d.text((52, by + 2), name, font=f_lbl, fill=DIM)
            bar_w = max(8, int(440 * (val / max_v)))
            d.rounded_rectangle([240, by + 2, 240 + bar_w, by + 20], radius=4, fill=col)
            d.text((240 + bar_w + 12, by + 2), label, font=f_val, fill=FG)
            by += 28

    d.text((36, 386), "Mmap out-of-core (1M/2M x 64D): 274.9 / 549.8 MiB disk vs 0.88 / 1.75 MiB Super-Page RAM (314x smaller, 99.95% pages untouched)", font=f_sub, fill=DIM)
    out = os.path.join(HERE, "xpv4_showcase.png")
    img.save(out)
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    build_demo_gif()
    build_showcase_png()
