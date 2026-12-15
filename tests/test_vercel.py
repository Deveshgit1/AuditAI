"""Tests for Vercel deployment behaviour: direct-to-storage upload and private anonymous vaults."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api.index as app_mod  # noqa: E402

SB_URL = "https://fake.supabase.test"
CSV = b"Date,Account,Description,Debit,Credit\n2026-01-01,Cash,Sale,100,0\n2026-01-02,Rent,Office,0,100\n"


class FakeStorage:
    """In-memory stand-in for the Supabase Storage REST API."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/storage/v1/object/")
        assert request.headers.get("apikey") == "service-key"
        if path.startswith("upload/sign/audit-uploads/"):
            return httpx.Response(200, json={"url": f"/object/{path}?token=t"})
        if path.startswith("sign/audit-uploads/"):
            return httpx.Response(200, json={"signedURL": f"/object/{path}?token=d"})
        key = path.removeprefix("audit-uploads/")
        if request.method == "DELETE":
            self.objects.pop(key, None)
            return httpx.Response(200, json={})
        if key in self.objects:
            return httpx.Response(200, content=self.objects[key])
        return httpx.Response(404, json={"error": "not found"})


class _Base(unittest.TestCase):
    env = {"SUPABASE_URL": SB_URL, "SUPABASE_SERVICE_ROLE_KEY": "service-key", "SUPABASE_KEY": "", "GROQ_API_KEY": ""}

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fake = FakeStorage()
        real_client = httpx.Client
        patches = [
            unittest.mock.patch.dict(os.environ, self.env),
            unittest.mock.patch.object(app_mod, "UPLOAD_DIR", self.tmpdir.name),
            unittest.mock.patch.object(app_mod, "METADATA_FILE", str(Path(self.tmpdir.name) / "meta.json")),
            unittest.mock.patch(
                "src.storage.httpx.Client",
                lambda **kw: real_client(transport=httpx.MockTransport(self.fake.handle)),
            ),
            unittest.mock.patch.dict(app_mod.app.config, {"TESTING": True, "ISOLATE_ANONYMOUS_VAULTS": True}),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmpdir.cleanup)
        self._reset()
        self.addCleanup(self._reset)
        self.client = app_mod.app.test_client()

    def _reset(self):
        app_mod._MEMORY_DOCUMENTS.clear()
        app_mod._USER_VAULT_DOCS.clear()
        app_mod._VAULT_SYNCED_USERS.clear()
        app_mod._DF_CACHE.clear()

    def sign(self, client=None, filename="ledger.csv", size=len(CSV)):
        return (client or self.client).post("/api/uploads/sign", json={"filename": filename, "size": size})

    def direct_upload(self, data=CSV, filename="ledger.csv", client=None):
        client = client or self.client
        path = self.sign(client, filename, len(data)).get_json()["path"]
        self.fake.objects[path] = data
        return path, client.post("/api/uploads/complete", json={"path": path, "doc_type": "General Ledger"})

    def wipe_local_copies(self):
        """Simulate the next request landing on an instance that never saw the file."""
        for file in Path(self.tmpdir.name).rglob("*.csv"):
            file.unlink()
        app_mod._DF_CACHE.clear()


class DirectUploadTests(_Base):
    def test_sign_returns_upload_url_for_allowed_file(self):
        body = self.sign(size=30 * 1024 * 1024).get_json()
        self.assertTrue(body["direct"])
        self.assertTrue(body["upload_url"].startswith(f"{SB_URL}/storage/v1/object/upload/sign/audit-uploads/"))
        self.assertTrue(body["path"].endswith("_ledger.csv"))

    def test_sign_rejects_file_over_50_mb(self):
        self.assertEqual(self.sign(size=50 * 1024 * 1024 + 1).status_code, 413)

    def test_sign_rejects_unsupported_type(self):
        self.assertEqual(self.sign(filename="run.exe").status_code, 400)

    def test_complete_ingests_the_stored_file(self):
        path, resp = self.direct_upload()
        self.assertEqual(resp.status_code, 201, resp.get_json())
        self.assertEqual(resp.get_json()["document"]["filename"], "ledger.csv")
        self.assertEqual(next(iter(app_mod._USER_VAULT_DOCS.values())).popitem()[1]["storage_path"], path)

    def test_complete_refuses_a_path_from_another_vault(self):
        path = self.sign().get_json()["path"]
        self.fake.objects[path] = CSV
        stranger = app_mod.app.test_client()
        resp = stranger.post("/api/uploads/complete", json={"path": path})
        self.assertEqual(resp.status_code, 403)

    def test_rejected_file_is_removed_from_storage(self):
        path, resp = self.direct_upload(data=b"not a real workbook", filename="bad.xlsx")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn(path, self.fake.objects)

    def test_rows_work_after_local_copy_is_gone(self):
        _, resp = self.direct_upload()
        doc_id = resp.get_json()["document"]["id"]
        self.wipe_local_copies()
        rows = self.client.get(f"/api/documents/{doc_id}/rows")
        self.assertEqual(rows.status_code, 200)
        self.assertIn("Office", rows.get_data(as_text=True))

    def test_large_original_downloads_from_storage_not_through_the_function(self):
        data = CSV + b"2026-01-03,Cash,Sale,1,0\n" * 200_000
        _, resp = self.direct_upload(data=data)
        doc_id = resp.get_json()["document"]["id"]
        download = self.client.get(f"/api/documents/{doc_id}/file")
        self.assertEqual(download.status_code, 302)
        self.assertIn("/storage/v1/object/sign/audit-uploads/", download.headers["Location"])

    def test_delete_removes_the_stored_object(self):
        path, resp = self.direct_upload()
        self.client.delete(f"/api/documents/{resp.get_json()['document']['id']}")
        self.assertNotIn(path, self.fake.objects)


class WithoutStorageTests(_Base):
    env = {"SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": "", "SUPABASE_KEY": "", "GROQ_API_KEY": ""}

    def test_sign_tells_the_browser_to_post_to_the_app(self):
        body = self.sign().get_json()
        self.assertFalse(body["direct"])
        self.assertEqual(body["max_bytes"], app_mod.app.config["MAX_CONTENT_LENGTH"])


class AnonymousVaultTests(_Base):
    def test_one_visitor_cannot_see_anothers_upload(self):
        resp = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(CSV), "private.csv"), "doc_type": "General Ledger"},
            content_type="multipart/form-data",
        )
        doc_id = resp.get_json()["document"]["id"]
        stranger = app_mod.app.test_client()
        self.assertEqual(stranger.get("/api/documents").get_json()["documents"], [])
        self.assertEqual(stranger.get(f"/api/documents/{doc_id}/file").status_code, 404)
        self.assertEqual(len(self.client.get("/api/documents").get_json()["documents"]), 1)


class CopilotTests(unittest.TestCase):
    def test_category_question_on_a_ledger_with_blank_cells(self):
        csv = b"Date,Vendor,Debit,Notes\n2026-01-01,Delta Air Lines,900,flight\n2026-01-02,Acme,50,\n"
        df = app_mod._extract_tabular_content(csv, "CSV")["df"]
        doc = {"filename": "l.csv", "file_format": "CSV", "id": "x", "stored_filename": "", "doc_type": "General Ledger"}
        with unittest.mock.patch.object(app_mod, "_get_document_dataframe", return_value=df):
            chunk = app_mod._query_dataframe_for_question(doc, "Any travel expenses over $500?")
        self.assertIn("Delta Air Lines", str(chunk))


if __name__ == "__main__":
    unittest.main()
