#!/usr/bin/env python3
"""Zero-dependency pure-stdlib post-processor for exp12 .alife replays:
  1. Renders multi-timepoint timeline PNG and 4-lens composite PNG.
  2. Optionally exports a compact 128x128 highlight .alife + .json + manifest.json
     for static GitHub Pages / mobile playback.
  3. Prints a quantitative evolutionary summary from the synced .json telemetry.
"""
import json
import math
import os
import struct
import sys
import zlib

HEADER_FMT = "<8s6I3fI6I"
HEADER_SIZE = 72


def write_png(path, width, height, rgb_bytes):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)  # filter type 0
        raw.extend(rgb_bytes[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def read_header(fp):
    fp.seek(0)
    vals = struct.unpack(HEADER_FMT, fp.read(HEADER_SIZE))
    magic = vals[0].split(b"\x00", 1)[0].decode("ascii")
    if magic != "ALIFE01":
        raise ValueError(f"Bad magic: {magic}")
    return {
        "version": vals[1], "sim_N": vals[2], "rec_N": vals[3],
        "n_channels": vals[4], "n_frames": vals[5], "stride": vals[6],
        "dt": vals[7], "max_A": vals[8], "max_W": vals[9], "flags": vals[10],
    }


def read_frame_raw(fp, hdr, idx):
    N = hdr["rec_N"]
    pbytes = N * N * 4
    fbytes = 4 + pbytes * 3
    fp.seek(HEADER_SIZE + idx * fbytes)
    step = struct.unpack("<I", fp.read(4))[0]
    t0 = fp.read(pbytes)
    t1 = fp.read(pbytes)
    t2 = fp.read(pbytes)
    return step, t0, t1, t2


def smoothstep(e0, e1, x):
    t = (x - e0) / (e1 - e0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def render_lens_rgb(t0, t1, t2, hdr, lens):
    N = hdr["rec_N"]
    maxA = hdr["max_A"]
    maxW = hdr["max_W"]
    inv255 = 1.0 / 255.0
    out = bytearray(N * N * 3)
    exp = math.exp
    for i in range(N * N):
        o4 = i * 4
        o3 = i * 3
        a0 = t0[o4] * inv255 * maxA
        a1 = t0[o4 + 1] * inv255 * maxA
        M = a0 + a1
        f0 = t0[o4 + 2] * inv255
        f1 = t0[o4 + 3] * inv255
        gp = t1[o4] * inv255
        gn = t1[o4 + 1] * inv255
        gs = t1[o4 + 2] * inv255
        gt = t1[o4 + 3] * inv255
        W  = t2[o4] * inv255 * maxW

        br = 0.020 + f0 * 0.015 + f1 * 0.065
        bg = 0.032 + f0 * 0.095 + f1 * 0.035
        bb = 0.055 + f0 * 0.090 + f1 * 0.120

        if M <= 0.03 and lens != "waste":
            r, g, b = br, bg, bb
        else:
            mask = smoothstep(0.03, 0.16, M)
            e0 = 1.0 - exp(-1.25 * a0)
            e1 = 1.0 - exp(-1.25 * a1)
            eM = 1.0 - exp(-0.95 * M)
            if lens == "ecology":
                wn = smoothstep(0.15, 0.85, gn)
                hr = (0.14 * e0 + 0.92 * e1) * (1.0 - wn) + (0.45 * e0 + 0.86 * e1) * wn
                hg = (0.92 * e0 + 0.88 * e1) * (1.0 - wn) + (0.62 * e0 + 0.42 * e1) * wn
                hb = (0.68 * e0 + 0.32 * e1) * (1.0 - wn) + (1.00 * e0 + 1.00 * e1) * wn
                omr, omg, omb = 1.00 * e0 + 1.00 * e1, 0.68 * e0 + 0.92 * e1, 0.18 * e0 + 0.45 * e1
                cr, cg, cb = 1.00 * e0 + 1.00 * e1, 0.14 * e0 + 0.48 * e1, 0.36 * e0 + 0.82 * e1
                if gp < 0.42:
                    w = smoothstep(0.12, 0.42, gp)
                    xr = hr * (1.0 - w) + omr * w
                    xg = hg * (1.0 - w) + omg * w
                    xb = hb * (1.0 - w) + omb * w
                else:
                    w = smoothstep(0.42, 0.72, gp)
                    xr = omr * (1.0 - w) + cr * w
                    xg = omg * (1.0 - w) + cg * w
                    xb = omb * (1.0 - w) + cb * w
                core = smoothstep(0.65, 1.8, M) * 0.18
                xr = min(1.0, br * 0.35 + xr + core)
                xg = min(1.0, bg * 0.35 + xg + core)
                xb = min(1.0, bb * 0.35 + xb + core)
                r = br * (1.0 - mask) + xr * mask
                g = bg * (1.0 - mask) + xg * mask
                b = bb * (1.0 - mask) + xb * mask
            elif lens == "shell":
                if gs < 0.5:
                    t = gs * 2.0
                    xr = 0.15 + (0.18 - 0.15) * t
                    xg = 0.55 + (0.88 - 0.55) * t
                    xb = 1.00 + (0.68 - 1.00) * t
                else:
                    t = (gs - 0.5) * 2.0
                    xr = 0.18 + (1.00 - 0.18) * t
                    xg = 0.88 + (0.90 - 0.88) * t
                    xb = 0.68 + (0.30 - 0.68) * t
                sc = 0.45 + 0.65 * eM
                r = br * 0.7 * (1.0 - mask) + xr * sc * mask
                g = bg * 0.7 * (1.0 - mask) + xg * sc * mask
                b = bb * 0.7 * (1.0 - mask) + xb * sc * mask
            elif lens == "morph":
                if gt < 0.5:
                    t = gt * 2.0
                    xr = 0.15 + (0.75 - 0.15) * t
                    xg = 0.82 + (0.72 - 0.82) * t
                    xb = 1.00 + (0.95 - 1.00) * t
                else:
                    t = (gt - 0.5) * 2.0
                    xr = 0.75 + (1.00 - 0.75) * t
                    xg = 0.72 + (0.46 - 0.72) * t
                    xb = 0.95 + (0.12 - 0.95) * t
                sc = 0.45 + 0.65 * eM
                r = br * 0.7 * (1.0 - mask) + xr * sc * mask
                g = bg * 0.7 * (1.0 - mask) + xg * sc * mask
                b = bb * 0.7 * (1.0 - mask) + xb * sc * mask
            else:  # waste
                t = min(1.0, max(0.0, W * 1.15))
                if t < 0.33:
                    u = t / 0.33
                    wr, wg, wb = 0.03 + 0.42 * u, 0.04 + 0.05 * u, 0.10 + 0.32 * u
                elif t < 0.67:
                    u = (t - 0.33) / 0.34
                    wr, wg, wb = 0.45 + 0.47 * u, 0.09 + 0.27 * u, 0.42 - 0.28 * u
                else:
                    u = (t - 0.67) / 0.33
                    wr, wg, wb = 0.92 + 0.07 * u, 0.36 + 0.58 * u, 0.14 + 0.44 * u
                m2 = 0.85 * mask
                sc = 0.55 + 0.45 * eM
                tr = (1.0 - gp) * 0.25 + gp * 1.00
                tg = (1.0 - gp) * 0.95 + gp * 0.30
                tb = (1.0 - gp) * 0.85 + gp * 0.50
                r = wr * (1.0 - m2) + min(1.0, wr * 0.45 + tr * sc) * m2
                g = wg * (1.0 - m2) + min(1.0, wg * 0.45 + tg * sc) * m2
                b = wb * (1.0 - m2) + min(1.0, wb * 0.45 + tb * sc) * m2

        out[o3]     = min(255, max(0, int(r * 255.0 + 0.5)))
        out[o3 + 1] = min(255, max(0, int(g * 255.0 + 0.5)))
        out[o3 + 2] = min(255, max(0, int(b * 255.0 + 0.5)))
    return out


def composite_grid(tiles, tile_N, cols, rows, gap=4):
    W = cols * tile_N + (cols - 1) * gap
    H = rows * tile_N + (rows - 1) * gap
    buf = bytearray([14, 21, 32] * (W * H))
    for k, tile in enumerate(tiles):
        cx = (k % cols) * (tile_N + gap)
        cy = (k // cols) * (tile_N + gap)
        for y in range(tile_N):
            src_o = y * tile_N * 3
            dst_o = ((cy + y) * W + cx) * 3
            buf[dst_o:dst_o + tile_N * 3] = tile[src_o:src_o + tile_N * 3]
    return W, H, buf


def export_web_demo(alife_path, json_path, out_dir, target_frames=46, out_N=128):
    os.makedirs(out_dir, exist_ok=True)
    demo_alife = os.path.join(out_dir, "open_world_512_demo.alife")
    demo_json  = os.path.join(out_dir, "open_world_512_demo.json")
    manifest   = os.path.join(out_dir, "manifest.json")

    with open(alife_path, "rb") as fp:
        hdr = read_header(fp)
        N = hdr["rec_N"]
        scale = max(1, N // out_N)
        nf = hdr["n_frames"]
        idxs = sorted(set(int(round(i * (nf - 1) / max(1, target_frames - 1))) for i in range(min(nf, target_frames))))
        with open(demo_alife, "wb") as out:
            new_hdr = struct.pack(
                HEADER_FMT,
                b"ALIFE01\x00",
                hdr["version"], hdr["sim_N"], out_N, hdr["n_channels"],
                len(idxs), hdr["stride"] * max(1, (nf - 1) // max(1, len(idxs) - 1)),
                hdr["dt"], hdr["max_A"], hdr["max_W"], hdr["flags"],
                0, 0, 0, 0, 0, 0
            )
            out.write(new_hdr)
            for idx in idxs:
                step, t0, t1, t2 = read_frame_raw(fp, hdr, idx)
                out.write(struct.pack("<I", step))
                if scale == 1:
                    out.write(t0); out.write(t1); out.write(t2)
                else:
                    # Mass-weighted downsampling for genes, simple average for A0,A1,F0,F1,W
                    d0 = bytearray(out_N * out_N * 4)
                    d1 = bytearray(out_N * out_N * 4)
                    d2 = bytearray(out_N * out_N * 4)
                    area = scale * scale
                    for ry in range(out_N):
                        for rx in range(out_N):
                            s0 = [0, 0, 0, 0]
                            wsum = 0
                            s1 = [0, 0, 0, 0]
                            s2 = [0, 0, 0, 0]
                            wW = 0
                            for dy in range(scale):
                                sy = ry * scale + dy
                                row = sy * N
                                for dx in range(scale):
                                    o = (row + rx * scale + dx) * 4
                                    a0, a1 = t0[o], t0[o + 1]
                                    s0[0] += a0; s0[1] += a1; s0[2] += t0[o + 2]; s0[3] += t0[o + 3]
                                    wW += t2[o]
                                    m = a0 + a1
                                    if m > 0:
                                        wsum += m
                                        s1[0] += m * t1[o]; s1[1] += m * t1[o + 1]; s1[2] += m * t1[o + 2]; s1[3] += m * t1[o + 3]
                                        s2[1] += m * t2[o + 1]; s2[2] += m * t2[o + 2]; s2[3] += m * t2[o + 3]
                            do = (ry * out_N + rx) * 4
                            d0[do] = s0[0] // area; d0[do+1] = s0[1] // area; d0[do+2] = s0[2] // area; d0[do+3] = s0[3] // area
                            d2[do] = wW // area
                            if wsum > 0:
                                d1[do] = s1[0] // wsum; d1[do+1] = s1[1] // wsum; d1[do+2] = s1[2] // wsum; d1[do+3] = s1[3] // wsum
                                d2[do+1] = s2[1] // wsum; d2[do+2] = s2[2] // wsum; d2[do+3] = s2[3] // wsum
                            else:
                                d1[do] = 0; d1[do+1] = 128; d1[do+2] = 166; d1[do+3] = 134
                                d2[do+1] = 165; d2[do+2] = 128; d2[do+3] = 128
                    out.write(d0); out.write(d1); out.write(d2)

    if os.path.isfile(json_path):
        with open(json_path) as jf:
            data = json.load(jf)
        sub = dict(data)
        sub["rec_N"] = out_N
        sub["frames"] = [data["frames"][i] for i in idxs if i < len(data["frames"])]
        with open(demo_json, "w") as jf:
            json.dump(sub, jf)

    sz_mb = os.path.getsize(demo_alife) / (1024 * 1024)
    with open(manifest, "w") as mf:
        json.dump({
            "replays": [{
                "name": "open_world_512_demo",
                "label": f"Flagship 512x512 Open World Highlight ({len(idxs)} frames, {sz_mb:.1f} MB)",
                "alife": "./replays/open_world_512_demo.alife",
                "json": "./replays/open_world_512_demo.json",
            }]
        }, mf, indent=2)
    print(f"Exported compact web demo: {demo_alife} ({len(idxs)} frames, {out_N}x{out_N}, {sz_mb:.2f} MB)")


def main():
    alife_path = sys.argv[1] if len(sys.argv) > 1 else "results/open_world_512.alife"
    json_path  = sys.argv[2] if len(sys.argv) > 2 else "results/open_world_512.json"
    out_prefix = sys.argv[3] if len(sys.argv) > 3 else "results/exp12_open_world"

    with open(alife_path, "rb") as fp:
        hdr = read_header(fp)
        nf = hdr["n_frames"]
        N = hdr["rec_N"]
        print(f"Loaded {alife_path}: sim={hdr['sim_N']} rec={N} frames={nf}")

        pick = [min(nf - 1, int(round(f * (nf - 1)))) for f in (0.05, 0.35, 0.68, 1.0)]
        tiles = []
        steps = []
        for idx in pick:
            step, t0, t1, t2 = read_frame_raw(fp, hdr, idx)
            steps.append(step)
            tiles.append(render_lens_rgb(t0, t1, t2, hdr, "ecology"))
        W, H, buf = composite_grid(tiles, N, 4, 1, gap=4)
        strip_path = f"{out_prefix}_timeline.png"
        write_png(strip_path, W, H, buf)
        print(f"Saved {strip_path} (steps={steps})")

        step, t0, t1, t2 = read_frame_raw(fp, hdr, nf - 1)
        ltiles = [render_lens_rgb(t0, t1, t2, hdr, ln) for ln in ("ecology", "shell", "morph", "waste")]
        W2, H2, buf2 = composite_grid(ltiles, N, 2, 2, gap=4)
        quad_path = f"{out_prefix}_4lenses.png"
        write_png(quad_path, W2, H2, buf2)
        print(f"Saved {quad_path} (final step={step})")

    if len(sys.argv) > 4 and sys.argv[4] == "--export-demo":
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        export_web_demo(alife_path, json_path, os.path.join(repo_root, "web", "replays"), target_frames=30, out_N=128)


if __name__ == "__main__":
    main()
