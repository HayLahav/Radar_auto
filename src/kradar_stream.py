"""Stream-process a K-Radar sequence zip without ever storing the full file.

For each radar_tesseract frame: fetch just that member (HTTP range request on a remote zip, or a
local zip), run CFAR point extraction (kradar_loader), save a tiny .npz of points, delete the
~250 MB tensor. Resumable: finished frames are skipped.

UNVERIFIED on the real sequence: (a) Google Drive must allow range requests on the URL and the
download quota must not be exhausted, (b) member names are discovered, not assumed.

Usage (Colab):
  from kradar_stream import *
  print(probe_range(DRIVE_URL.format(id='...')))
  process_sequence(DRIVE_URL.format(id='...'), out_dir, start=0, n=60)
"""
from __future__ import annotations

import argparse, glob, io, os, re, sys, time, zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kradar_loader import KRadarConfig, load_tesseract, tesseract_to_points
from dataset_loader import RadarFrame

DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def probe_range(url: str, timeout: float = 30.0) -> dict:
    """Does the server honour HTTP range requests (needed to read single zip members remotely)?"""
    import requests
    r = requests.get(url, headers={"Range": "bytes=0-1"}, stream=True, timeout=timeout)
    out = dict(status=r.status_code, content_range=r.headers.get("Content-Range"),
               content_type=r.headers.get("Content-Type"), content_length=r.headers.get("Content-Length"))
    out["range_ok"] = r.status_code == 206 and bool(out["content_range"])
    out["total_bytes"] = int(out["content_range"].split("/")[-1]) if out["range_ok"] else None
    r.close()
    return out


class QuotaExceeded(IOError):
    """Google Drive refused the download because the shared file hit its quota."""


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP using only explicit 'Range: bytes=a-b' requests.

    Needed because Google Drive answers explicit ranges (206 + Content-Range) but NOT the suffix
    ranges ('bytes=-N') and HEAD requests that the `remotezip` library relies on. Reads are cached
    in one `block`-sized chunk so zipfile's many small reads cost few requests.
    """

    def __init__(self, url: str, size: int | None = None, block: int = 16 << 20,
                 retries: int = 5, timeout: float = 120.0, headers: dict | None = None):
        import requests
        self.url, self.block, self.retries, self.timeout = url, block, retries, timeout
        self.s = requests.Session(); self.pos = 0; self._b = b""; self._b0 = 0
        if headers: self.s.headers.update(headers)      # e.g. {"Authorization": "Bearer <HF token>"}
        self.size = size if size is not None else self._probe_size()

    def _probe_size(self) -> int:
        r = self.s.get(self.url, headers={"Range": "bytes=0-0"}, stream=True, timeout=self.timeout)
        cr, code = r.headers.get("Content-Range"), r.status_code; r.close()
        if code != 206 or not cr:
            raise IOError(f"server did not honour an explicit range request (HTTP {code})")
        return int(cr.split("/")[-1])

    def _fetch(self, start: int, end: int) -> bytes:
        last = None
        for a in range(self.retries):
            try:
                # stream=True: if the server ignores the range and sends the whole file, never load it
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=self.timeout, stream=True)
                if r.status_code == 206:
                    data = r.content; r.close(); return data
                head = next(r.iter_content(2000), b"").decode("utf-8", "ignore"); r.close()
                if "Quota exceeded" in head:
                    raise QuotaExceeded("Google Drive 'Quota exceeded' for this shared file. Nothing is wrong "
                                        "with the code; try again later (Google says up to 24 h).")
                last = IOError(f"HTTP {r.status_code}: {head[:120]}")
            except QuotaExceeded:
                raise
            except Exception as e:
                last = e
            time.sleep(2 * 2 ** a)
        raise last

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        p = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        self.pos = max(0, min(p, self.size))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = []
        while n > 0:
            if not (self._b0 <= self.pos < self._b0 + len(self._b)):
                end = min(self.pos + max(self.block, n) - 1, self.size - 1)
                self._b, self._b0 = self._fetch(self.pos, end), self.pos
            off = self.pos - self._b0
            chunk = self._b[off: off + n]
            if not chunk: break
            out.append(chunk); self.pos += len(chunk); n -= len(chunk)
        return b"".join(out)

    def readinto(self, b) -> int:
        data = self.read(len(b)); b[:len(data)] = data
        return len(data)


def open_zip(src: str, headers: dict | None = None):
    """Zip over HTTP range requests if `src` is an http(s) URL, otherwise a local zip file."""
    if str(src).startswith("http"):
        return zipfile.ZipFile(HttpRangeFile(src, headers=headers))
    return zipfile.ZipFile(src)


def tesseract_members(z) -> list:
    return sorted((i.filename for i in z.infolist()
                   if not i.is_dir() and "radar_tesseract" in i.filename and i.filename.endswith(".mat")),
                  key=natural_key)


def process_sequence(src: str, out_dir: str, start: int = 0, n: int = 50, stride: int = 1,
                     cfg: KRadarConfig | None = None, tmp_dir: str = "/content/kradar_tmp",
                     retries: int = 5, verbose: bool = True, **cfar_kw) -> list:
    """Process frames [start, start + n*stride) with the given stride. Returns output .npz paths."""
    cfg = cfg or KRadarConfig()
    os.makedirs(out_dir, exist_ok=True); os.makedirs(tmp_dir, exist_ok=True)
    z = open_zip(src)
    names = tesseract_members(z)
    if not names: raise ValueError("no radar_tesseract/*.mat members found in the zip")
    chosen = names[start:start + n * stride:stride]
    outs = []
    for j, name in enumerate(chosen):
        idx = start + j * stride
        out = os.path.join(out_dir, f"{idx:05d}.npz")
        outs.append(out)
        if os.path.exists(out): continue
        t0 = time.time(); path = None
        for attempt in range(retries):
            try:
                path = z.extract(name, tmp_dir); break
            except Exception as e:
                if attempt == retries - 1: raise
                if verbose: print(f"  retry {attempt + 1} after error: {str(e)[:100]}", flush=True)
                time.sleep(5 * 2 ** attempt)
        try:
            T = load_tesseract(path, cfg)
            fr = tesseract_to_points(T, cfg, **cfar_kw)
            np.savez_compressed(out, xyz=fr.xyz, vr=fr.vr, rcs=fr.rcs, member=name,
                                tmax=float(T.max()), tmean=float(T.mean()), idx=idx)
        finally:
            if path and os.path.exists(path): os.remove(path)
        if verbose: print(f"frame {idx}: {len(fr.vr)} points, {time.time() - t0:.1f}s", flush=True)
    return outs


def extract_small(src: str, out_dir: str, n_frames: int = 150,
                  folders=("info_label", "sparse_cube", "sparse_cube_30")) -> list:
    """Fetch only the SMALL members: description.txt, info_calib/*, info_matching/*, time_info/*, and the
    first `n_frames` (natural order) files of each folder in `folders` (labels and the pre-made sparse
    cubes are ~KB-MB each). Returns the extracted paths. Whole-sequence total is < 1 GB."""
    os.makedirs(out_dir, exist_ok=True)
    z = open_zip(src)
    files = [i.filename for i in z.infolist() if not i.is_dir()]
    want = [f for f in files if f.endswith("description.txt")
            or any(f"/{d}/" in f for d in ("info_calib", "info_matching", "time_info"))]
    for d in folders:
        want += sorted((f for f in files if f"/{d}/" in f), key=natural_key)[:n_frames]
    return [z.extract(f, out_dir) for f in want]


def load_points(out_dir: str, hz: float = 10.0) -> list:
    """Read the saved .npz files back as RadarFrames (t = frame index / hz)."""
    frames = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.npz"))):
        d = np.load(p)
        frames.append(RadarFrame(d["xyz"], d["vr"], d["rcs"], t=float(d["idx"]) / hz))
    return frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=50); ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    process_sequence(a.src, a.out, a.start, a.n, a.stride)
