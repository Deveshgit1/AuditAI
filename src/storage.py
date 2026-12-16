"""Supabase Storage access for uploads that are too large to pass through a Vercel function.

Uses the service role key, which bypasses Supabase access rules. Callers must check that
the object path belongs to the current user before calling anything here.
"""

from __future__ import annotations

import os
from urllib.parse import quote

import httpx

BUCKET = "audit-uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _url() -> str:
    return os.getenv("SUPABASE_URL", "").strip().rstrip("/")


def _key() -> str:
    return os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()


def enabled() -> bool:
    return bool(_url() and _key())


def _request(method: str, route: str, **kwargs) -> httpx.Response:
    req_headers = {"apikey": _key(), "Authorization": f"Bearer {_key()}"}
    extra_headers = kwargs.pop("headers", None)
    if isinstance(extra_headers, dict):
        req_headers.update(extra_headers)
    with httpx.Client(timeout=60.0) as http:
        resp = http.request(
            method,
            f"{_url()}/storage/v1/object/{route}",
            headers=req_headers,
            **kwargs,
        )
    resp.raise_for_status()
    return resp


def signed_upload_url(path: str) -> str:
    """One-time URL the browser can PUT the file to."""
    data = _request("POST", f"upload/sign/{BUCKET}/{quote(path)}").json()
    return f"{_url()}/storage/v1{data['url']}"


def signed_download_url(path: str, filename: str) -> str:
    """Short-lived URL the browser can download the file from."""
    data = _request("POST", f"sign/{BUCKET}/{quote(path)}", json={"expiresIn": 120}).json()
    return f"{_url()}/storage/v1{data['signedURL']}&download={quote(filename)}"


def upload(path: str, data: bytes, content_type: str = "application/octet-stream") -> None:
    """Persist bytes directly into the private bucket (used when small files arrive via /api/upload)."""
    _request(
        "POST",
        f"{BUCKET}/{quote(path)}",
        headers={
            "apikey": _key(),
            "Authorization": f"Bearer {_key()}",
            "Content-Type": content_type,
            "x-upsert": "true",
        },
        content=data,
    )


def download(path: str) -> bytes:
    return _request("GET", f"{BUCKET}/{quote(path)}").content


def delete(path: str) -> None:
    _request("DELETE", f"{BUCKET}/{quote(path)}")
