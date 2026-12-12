import sys, pathlib, zipfile, io, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from scipy.io import savemat

from kradar_loader import KRadarConfig
from kradar_stream import natural_key, tesseract_members, open_zip, process_sequence, load_points

SMALL = KRadarConfig(n_d=16, n_r=64, n_a=31, n_e=9)
rng = np.random.default_rng(0)


def make_zip(path, n_frames=12):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("seq/description.txt", "heavy snow")
        for i in range(1, n_frames + 1):
            T = rng.uniform(0.5, 1.5, SMALL.shape).astype(np.float32)
            T[5 + i % 3, 10 + i, 15, 4] = 300.0              # one clear peak per frame
            buf = io.BytesIO(); savemat(buf, {"arr": T})
            z.writestr(f"seq/radar_tesseract/tesseract_{i:05d}.mat", buf.getvalue())


def test_natural_key_orders_numbers():
    names = ["f10.mat", "f2.mat", "f1.mat"]
    assert sorted(names, key=natural_key) == ["f1.mat", "f2.mat", "f10.mat"]


def test_members_found_and_sorted(tmp_path):
    p = tmp_path / "s.zip"; make_zip(p, 12)
    with open_zip(str(p)) as z:
        m = tesseract_members(z)
    assert len(m) == 12 and m[0].endswith("00001.mat") and m[-1].endswith("00012.mat")


def test_process_sequence_extracts_points_deletes_tensors_and_resumes(tmp_path):
    p = tmp_path / "s.zip"; make_zip(p, 12)
    out, tmp = tmp_path / "out", tmp_path / "tmp"
    outs = process_sequence(str(p), str(out), start=2, n=4, cfg=SMALL, tmp_dir=str(tmp), verbose=False)
    assert len(outs) == 4 and all(os.path.exists(o) for o in outs)
    leftovers = [f for _, _, fs in os.walk(tmp) for f in fs]
    assert leftovers == []                                    # tensors are deleted after processing
    mtimes = [os.path.getmtime(o) for o in outs]
    process_sequence(str(p), str(out), start=2, n=4, cfg=SMALL, tmp_dir=str(tmp), verbose=False)
    assert mtimes == [os.path.getmtime(o) for o in outs]      # resumed: nothing recomputed
    frames = load_points(str(out))
    assert len(frames) == 4 and frames[0].t == pytest.approx(0.2) and len(frames[0].vr) >= 1


def test_stride_and_missing_members(tmp_path):
    p = tmp_path / "s.zip"; make_zip(p, 12)
    outs = process_sequence(str(p), str(tmp_path / "o"), start=0, n=3, stride=4, cfg=SMALL,
                            tmp_dir=str(tmp_path / "t"), verbose=False)
    assert [os.path.basename(o) for o in outs] == ["00000.npz", "00004.npz", "00008.npz"]
    empty = tmp_path / "e.zip"
    with zipfile.ZipFile(empty, "w") as z: z.writestr("a.txt", "x")
    with pytest.raises(ValueError): process_sequence(str(empty), str(tmp_path / "o2"), cfg=SMALL, tmp_dir=str(tmp_path / "t2"))


# ------------------------------------------------ remote (HTTP range) access
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from kradar_stream import HttpRangeFile, probe_range


class _RangeHandler(BaseHTTPRequestHandler):
    """Mimics Google Drive: explicit ranges -> 206 + Content-Range; suffix ranges ('bytes=-N') -> plain 200."""
    data = b""

    def do_GET(self):
        d = type(self).data; rng = self.headers.get("Range", "")
        if rng.startswith("bytes=") and not rng.startswith("bytes=-"):
            a, b = rng[6:].split("-"); a = int(a); b = min(int(b) if b else len(d) - 1, len(d) - 1)
            body = d[a:b + 1]
            self.send_response(206); self.send_header("Content-Range", f"bytes {a}-{b}/{len(d)}")
        else:
            body = d; self.send_response(200)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a): pass


@pytest.fixture
def range_server(tmp_path):
    p = tmp_path / "remote.zip"; make_zip(p, 12)
    _RangeHandler.data = p.read_bytes()
    srv = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/f.zip"
    srv.shutdown()


def test_probe_range_reports_size(range_server):
    info = probe_range(range_server)
    assert info["range_ok"] and info["total_bytes"] == len(_RangeHandler.data)


def test_http_range_file_matches_local_bytes(range_server):
    f = HttpRangeFile(range_server, block=1024)               # tiny block: many requests
    d = _RangeHandler.data
    assert f.size == len(d)
    f.seek(500); assert f.read(3000) == d[500:3500]
    f.seek(-100, 2); assert f.read() == d[-100:]


def test_process_sequence_over_http(range_server, tmp_path):
    outs = process_sequence(range_server, str(tmp_path / "o"), start=1, n=3, cfg=SMALL,
                            tmp_dir=str(tmp_path / "t"), verbose=False)
    assert len(outs) == 3 and all(os.path.exists(o) for o in outs)
    assert len(load_points(str(tmp_path / "o"))) == 3


# ------------------------------------------------ quota page and small-member extraction
from kradar_stream import QuotaExceeded, extract_small


class _QuotaHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"<!DOCTYPE html><html><head><title>Google Drive - Quota exceeded</title></head></html>"
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a): pass


def test_quota_page_raises_quota_exceeded_immediately():
    srv = HTTPServer(("127.0.0.1", 0), _QuotaHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        f = HttpRangeFile(f"http://127.0.0.1:{srv.server_address[1]}/x.zip", size=10_000_000, retries=5)
        t0 = __import__("time").time()
        with pytest.raises(QuotaExceeded):
            f.read(100)
        assert __import__("time").time() - t0 < 5                 # no retry/backoff storm
    finally:
        srv.shutdown()


def test_extract_small_only_pulls_metadata_and_first_frames(tmp_path):
    p = tmp_path / "s.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("58/description.txt", "heavy snow")
        z.writestr("58/info_calib/calib_radar_lidar.txt", "#\n0, -2.54, 0.3\n")
        z.writestr("58/time_info/os2-64.txt", "t")
        for i in range(1, 6):
            z.writestr(f"58/info_label/{i:05d}.txt", "label")
            z.writestr(f"58/sparse_cube/spcube_{i:05d}.npy", "x")
            z.writestr(f"58/radar_tesseract/tesseract_{i:05d}.mat", "HUGE")
    got = extract_small(str(p), str(tmp_path / "o"), n_frames=2)
    names = sorted(os.path.relpath(g, tmp_path / "o").replace("\\", "/") for g in got)
    assert "58/description.txt" in names and "58/info_calib/calib_radar_lidar.txt" in names
    assert sum("info_label" in n for n in names) == 2 and sum("sparse_cube/" in n for n in names) == 2
    assert not any("radar_tesseract" in n for n in names)
