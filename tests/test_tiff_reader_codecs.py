"""eubi-bridge's older TIFF reader without imagecodecs (Workplan DEP3).

eubi-bridge-lite no longer installs imagecodecs: micro-reader decodes every compression
it reads with its own decoders (micro-reader-codecs). The older TIFF reader
(core/tiff_reader.py, tifffile's aszarr; pixel_reader='standard') still goes through
tifffile, which needs imagecodecs for LZW, JPEG and others. Without it, the file is
refused at open, in one line that names the fix, instead of tifffile's ValueError from
inside every chunk read. A compression tifffile decodes alone (zlib) opens as before.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("dyna_zarr")

ROOT = Path(__file__).resolve().parents[1]

#: imagecodecs blocked, as in eubi-bridge-lite without the codecs extra
OPEN = textwrap.dedent("""
    import sys
    sys.modules["imagecodecs"] = None
    from eubi_bridge.core.tiff_reader import read_tiff_image
    from eubi_bridge.utils.errors import InputError, MissingCodecError
    try:
        reader = read_tiff_image(sys.argv[1])
    except MissingCodecError as exc:
        assert isinstance(exc, InputError)          # the command line's one-line errors
        print("REFUSED", exc)
    else:
        print("OPENED", reader.n_scenes)
""")


def _tiff(path: Path, compression: int) -> Path:
    """A small zlib TIFF whose Compression tag is then set to *compression*: the check
    reads tifffile's tables at open, so the pixels are never decoded."""
    tifffile.imwrite(path, np.arange(64 * 64, dtype=np.uint16).reshape(64, 64), compression="zlib")
    with tifffile.TiffFile(path) as tif:
        tag = tif.pages[0].tags["Compression"]
        offset, order = tag.valueoffset, ("little" if tif.byteorder == "<" else "big")
    with open(path, "r+b") as f:
        f.seek(offset)
        f.write(int(compression).to_bytes(2, order))
    with tifffile.TiffFile(path) as tif:
        assert int(tif.pages[0].compression) == compression
    return path


@pytest.mark.parametrize("compression,expect", [(5, "REFUSED"), (7, "REFUSED"), (8, "OPENED")],
                         ids=["lzw", "jpeg", "zlib"])
def test_older_tiff_reader_without_imagecodecs(tmp_path, compression, expect):
    path = _tiff(tmp_path / "img.tif", compression)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in [env.get("PYTHONPATH")] if p])
    out = subprocess.run([sys.executable, "-c", OPEN, str(path)], cwd=str(ROOT), env=env,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    line = out.stdout.strip().splitlines()[-1]
    assert line.startswith(expect), line
    if expect == "REFUSED":
        assert str(path) in line
        assert "requires the 'imagecodecs' package" in line          # tifffile's own words
        assert "pip install imagecodecs" in line and "[codecs]" in line
