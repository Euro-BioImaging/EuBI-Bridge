"""Storage and store management utilities."""

import pathlib
from typing import Any, Dict
from urllib.parse import urlparse


def make_kvstore(store_path: str) -> Dict[str, Any]:
    """Convert store path to TensorStore key-value store configuration.
    
    Handles local filesystems and S3-style HTTPS URLs.
    
    Args:
        store_path: Path or URL to store
                   - /local/path
                   - C:\\windows\\path
                   - https://bucket-name/path/to/object
    
    Returns:
        Dictionary with TensorStore driver configuration
    
    Raises:
        ValueError: If store_path format is invalid
    
    Examples:
        >>> make_kvstore("/data/output.zarr")
        {'driver': 'file', 'path': '/data/output.zarr'}
        
        >>> make_kvstore("https://bucket/data/output.zarr")
        {'driver': 's3', 'endpoint': 'https://bucket', 'bucket': 'bucket',
         'path': 'data/output.zarr', 'aws_region': 'us-east-1'}
    """
    if not isinstance(store_path, str):
        raise ValueError("store_path must be a string")

    parsed = urlparse(store_path)

    # Handle HTTPS URL (S3-style)
    if parsed.scheme == "https":
        # Example: https://bucket-name/path/to/object
        host = parsed.netloc  # bucket-name.example.com or bucket-name
        parts = parsed.path.strip("/").split("/")  # ["bucket", "subfolder", "file"]

        if len(parts) == 0:
            raise ValueError(f"Cannot parse HTTPS URL: {store_path}")

        bucket = parts[0]
        path = "/".join(parts[1:])
        path = path.replace(" ", "%20")

        return {
            "driver": "s3",
            "endpoint": f"https://{host}",
            "bucket": bucket,
            "path": path,
            "aws_region": "us-east-1"
        }

    # Handle local filesystem path
    # Supports:
    # - /absolute/posix/path
    # - C:\absolute\windows\path
    # - C:/absolute/windows/path
    # - \\server\share (UNC)
    # - relative paths
    p = pathlib.Path(store_path)

    # Use TensorStore "file" driver for local paths
    # (TensorStore supports both absolute and relative)
    if p.is_absolute() or not parsed.scheme:
        return {"driver": "file", "path": str(p)}

    # Unknown format
    raise ValueError(f"Unsupported store path: {store_path}")


# ---------------------------------------------------------------------------
# Anonymous object-store access (obstore): listing and existence checks
# ---------------------------------------------------------------------------

def anonymous_store(url: str):
    """``(store, bucket, key)`` for an object-store URL, read without credentials.

    Two forms, as eubi-bridge takes them elsewhere:

    - ``https://host/bucket/key`` (or ``http://``): an S3-compatible endpoint
      ``https://host`` with the bucket in the path (path-style requests);
    - ``s3://bucket/key``: Amazon S3 (region from the environment, as obstore reads it).

    The store is unsigned (obstore ``skip_signature``, s3fs' ``anon=True``): public
    buckets only, as before. ``key`` has no leading or trailing slash.
    """
    from obstore.store import S3Store

    text = str(url)
    scheme, sep, rest = text.partition("://")
    if not sep or scheme not in ("https", "http", "s3"):
        raise ValueError(f"{text!r}: not an object-store URL "
                         f"(https://host/bucket/key or s3://bucket/key)")
    if scheme == "s3":
        bucket, _, key = rest.partition("/")
        if not bucket:
            raise ValueError(f"{text!r}: no bucket (s3://bucket/key)")
        return S3Store(bucket, skip_signature=True), bucket, key.strip("/")
    host, _, path = rest.partition("/")
    bucket, _, key = path.partition("/")
    if not bucket:
        raise ValueError(f"{text!r}: no bucket in the path (https://host/bucket/key)")
    options = {"endpoint": f"{scheme}://{host}", "virtual_hosted_style_request": False,
               "skip_signature": True}
    if scheme == "http":
        options["client_options"] = {"allow_http": True}
    return S3Store(bucket, **options), bucket, key.strip("/")


def list_prefix(store, key: str):
    """The folders and objects directly under ``key`` (``""``: the bucket's top level):
    ``(folders, objects)``, each a list of keys without a trailing slash."""
    import obstore

    result = obstore.list_with_delimiter(store, prefix=key or None)
    folders = [p.rstrip("/") for p in result["common_prefixes"]]
    objects = [o["path"] for o in result["objects"]]
    return folders, objects


def object_exists(store, key: str) -> bool:
    """True when ``key`` is an object (one HEAD request)."""
    import obstore

    try:
        obstore.head(store, key)
        return True
    except FileNotFoundError:         # obstore's NotFoundError is one
        return False


def key_exists(store, key: str) -> bool:
    """True when ``key`` is an object, or a prefix with anything under it (a zarr store
    is a prefix, not an object)."""
    if key and object_exists(store, key):
        return True
    folders, objects = list_prefix(store, key)
    return bool(folders or objects)
