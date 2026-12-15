"""Object-store listing and existence checks through obstore (Workplan DEP4).

The GUI's S3 browser (file_service.list_s3), the Inspect page's metadata reader
(inspect_page._read_store_json) and the output guard (output_store.store_exists)
used s3fs; all three now use obstore, the S3 client
ome_zarr_pyramid and dyna-zarr already use. A moto server stands in for an
S3-compatible endpoint, reached as http://127.0.0.1:<port>/<bucket>/<key>, the
https://host/bucket/key form eubi-bridge takes, with unsigned requests.
"""

import pytest

from eubi_bridge.utils.storage_utils import anonymous_store

BUCKET = "eubi-dep4"


@pytest.fixture(scope="module")
def endpoint():
    pytest.importorskip("moto.server", reason="moto[server] is in eubi-bridge's [test] extra")
    import boto3
    from moto.server import ThreadedMotoServer

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    host, port = server.get_host_and_port()
    url = f"http://{host}:{port}"
    s3 = boto3.client("s3", endpoint_url=url, region_name="us-east-1",
                      aws_access_key_id="x", aws_secret_access_key="x")
    s3.create_bucket(Bucket=BUCKET, ACL="public-read")        # a public bucket
    for key in ("plain/readme.txt",
                "plain/sub/data.bin",
                "images/a.ome.zarr/zarr.json",
                "images/a.ome.zarr/0/zarr.json",
                "images/b.zarr/.zattrs",
                "images/folder/note.txt",
                "images/z.tif"):
        s3.put_object(Bucket=BUCKET, Key=key, Body=b"{}", ACL="public-read")
    s3.put_object(Bucket=BUCKET, Key="plain/c.ome.zarr/zarr.json", ACL="public-read",
                  Body=b'{"zarr_format": 3, "attributes": {"ome": {"version": "0.5"}}}')
    yield url
    server.stop()


def test_url_forms():
    store, bucket, key = anonymous_store("https://s3.example.org/bucket/a/b.zarr/")
    assert (bucket, key) == ("bucket", "a/b.zarr")
    _, bucket, key = anonymous_store("s3://bucket")
    assert (bucket, key) == ("bucket", "")
    for bad in ("https://s3.example.org", "s3://", "/local/path", "gs://b/k"):
        with pytest.raises(ValueError):
            anonymous_store(bad)


def test_store_exists(endpoint, monkeypatch):
    from eubi_bridge.core import output_store
    from eubi_bridge.core.output_store import store_exists

    # outputs are https:// or s3:// URLs; moto serves plain http, so let it count too
    remote = output_store._is_remote_path
    monkeypatch.setattr(output_store, "_is_remote_path",
                        lambda p: remote(p) or str(p).startswith("http://"))

    assert store_exists(f"{endpoint}/{BUCKET}/images/a.ome.zarr")       # a prefix
    assert store_exists(f"{endpoint}/{BUCKET}/images/z.tif")            # an object
    assert store_exists(f"{endpoint}/{BUCKET}/images/a.ome.zarr/")
    assert not store_exists(f"{endpoint}/{BUCKET}/images/new.ome.zarr")
    assert not store_exists(f"{endpoint}/{BUCKET}/images/a.ome")         # no partial keys
    assert not store_exists(f"{endpoint}/no-such-bucket/x.zarr")         # an error: False


def test_list_s3(endpoint):
    from eubi_bridge.qt_gui.core.file_service import list_s3

    result = list_s3(f"{endpoint}/{BUCKET}/images")
    assert "error" not in result, result
    items = {item["name"]: item for item in result["items"]}
    # folders first, then files, each by name; children keep the endpoint's URL form
    assert list(items) == ["a.ome.zarr", "b.zarr", "folder", "z.tif"]
    assert items["a.ome.zarr"]["path"] == f"{endpoint}/{BUCKET}/images/a.ome.zarr"
    assert items["a.ome.zarr"]["isDirectory"] and items["a.ome.zarr"]["isOmeZarr"]
    assert items["b.zarr"]["isOmeZarr"]                                  # zarr v2 (.zattrs)
    assert items["folder"]["isDirectory"] and not items["folder"]["isOmeZarr"]
    assert not items["z.tif"]["isDirectory"]
    assert result["total"] == 4
    assert result["parentPath"] == f"{endpoint}/{BUCKET}"

    top = list_s3(f"{endpoint}/{BUCKET}")
    assert [i["name"] for i in top["items"]] == ["images", "plain"]
    assert top["parentPath"] is None

    paged = list_s3(f"{endpoint}/{BUCKET}/images", page=1, page_size=3)
    assert [i["name"] for i in paged["items"]] == ["z.tif"]


def test_inspect_reads_remote_metadata(endpoint):
    pytest.importorskip("PyQt6.QtWidgets", reason="the Inspect page is a Qt page")
    from eubi_bridge.qt_gui.pages.inspect_page import _read_store_json

    store = f"{endpoint}/{BUCKET}/plain/c.ome.zarr"
    assert _read_store_json(store, "zarr.json")["attributes"]["ome"]["version"] == "0.5"
    assert _read_store_json(store + "/", "zarr.json") is not None
    assert _read_store_json(store, ".zattrs") is None                    # not there
    assert _read_store_json(f"{endpoint}/no-such-bucket/c.zarr", "zarr.json") is None


def test_list_s3_errors_are_reported(endpoint):
    from eubi_bridge.qt_gui.core.file_service import list_s3

    result = list_s3(f"{endpoint}/no-such-bucket/x")
    assert result["items"] == [] and result["error"]
    result = list_s3(endpoint)                     # no bucket in the path
    assert result["items"] == [] and "bucket" in result["error"]
