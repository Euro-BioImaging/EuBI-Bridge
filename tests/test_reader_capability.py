"""A codec the install lacks stops a file at its first output (eubi-bridge 0.3.2).

micro-reader says "JPEG XR data needs micro-reader's native module or the [codecs] extra"
(0.4.1), "... needs a decoder that is not installed: pip install ..." (0.4.2 on), or, for a
TIFF compression it leaves to tifffile, "... is decoded by imagecodecs, which is not
installed". Before, every tile of such a file was tried, written and removed again (1500
warnings for one missing package). eubi-bridge-lite no longer installs imagecodecs
(Workplan DEP3), so the later wordings matter: they were not recognised until then.
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

micro_reader = pytest.importorskip("micro_reader")
pytest.importorskip("ome_zarr_pyramid")

from eubi_bridge.core.config_models import ConversionJob  # noqa: E402
from tests.test_series_index_rename import _czi  # noqa: E402


#: micro-reader's words for a codec the install lacks, by release, and the error it raises
SAID = [
    ("MicroReaderError",
     "JPEG XR data needs micro-reader's native module or the [codecs] extra (imagecodecs)"),
    ("MicroReaderError",
     'LZW data needs a decoder that is not installed: pip install "micro-reader[codecs]"'),
    ("UnsupportedFormatError",
     "'scan.tif': TIFF compression 32946 (DEFLATE, predictor 3, 32-bit, fill order 1) is "
     "decoded by imagecodecs, which is not installed: pip install imagecodecs"),
    ("UnsupportedFormatError",
     "'scan.tif': TIFF compression 4 (CCITT_T6) is decoded by tifffile and imagecodecs, "
     "which are not installed: pip install tifffile imagecodecs"),
]


@pytest.mark.parametrize("error,said", SAID, ids=["0.4.1-words", "0.4.2-words", "tifffile", "rust-route"])
def test_a_missing_codec_stops_the_file_at_its_first_output(tmp_path, monkeypatch, caplog, error, said):
    from eubi_bridge.conversion import pyramid_path
    from eubi_bridge.conversion.pyramid_path import ReaderCapabilityError

    tried = []

    def no_codec(entry, job, output_path):
        tried.append(output_path)
        raise getattr(micro_reader, error)(said)

    monkeypatch.setattr(pyramid_path, "_prepared", no_codec)
    job = ConversionJob.from_kwargs(str(_czi(tmp_path / "scan.czi", tiles=4)), str(tmp_path / "out"),
                                    {"mosaic_tile_index": "all"})
    with caplog.at_level(logging.WARNING), pytest.raises(ReaderCapabilityError, match=r"pip install|\[codecs\] extra"):
        asyncio.run(pyramid_path.convert(job))
    assert len(tried) == 1                                  # the other tiles were not tried
    assert "Skipped a scene" not in caplog.text
    assert not list((tmp_path / "out").glob("*.zarr"))
