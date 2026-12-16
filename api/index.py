import base64
import csv
import io
import json
import os
import re
import sys
import tempfile
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone

import httpx
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, Response, has_request_context, jsonify, redirect, render_template, request, send_file, session, url_for
from groq import Groq
from pypdf import PdfReader
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

# Load environment variables from .env
load_dotenv()

# Point Flask to the root-level templates and static folders
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import storage  # noqa: E402
from src.compliance_rag import (  # noqa: E402
    is_policy_document,
    run_policy_compliance_cross_check,
    vector_rank_chunks,
)
from src.ml_inference import (  # noqa: E402
    analyze_benfords_law,
    available_models,
    categorize_tabular_transactions,
    extract_transaction_amounts,
    reconcile_tabular_datasets,
    score_and_annotate_tabular,
    score_tabular_with_ml,
)
template_dir = os.path.join(BASE_DIR, "templates")
static_dir = os.path.join(BASE_DIR, "static")

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")
# Vercel rejects request bodies above 4.5 MB; larger files go straight to Supabase Storage.
_MAX_POST_MB = 4 if os.getenv("VERCEL") else 50
app.config["MAX_CONTENT_LENGTH"] = _MAX_POST_MB * 1024 * 1024
MAX_PROXIED_DOWNLOAD_BYTES = 4 * 1024 * 1024
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

ALLOWED_EXTENSIONS = {".pdf", ".csv", ".xlsx"}
FORMAT_MIME_TYPES = {
    "PDF": "application/pdf",
    "CSV": "text/csv",
    "XLSX": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}

ALLOWED_DOC_TYPES = {
    "General Ledger",
    "Trial Balance",
    "Bank Statement",
    "Invoice",
    "Receipt",
    "Expense Policy",
    "Financial Report",
    "Other",
}

ALLOWED_REVIEW_STATUSES = {
    "Pending Review",
    "Verified/Approved",
    "Needs Investigation",
    "Confirmed Issue",
}

ALLOWED_ITEM_REVIEW_STATUSES = {
    "Verified/Approved",
    "Needs Investigation",
    "Confirmed Issue",
}

MAX_LINE_REVIEW_ITEMS = 30

MONEY_COLUMN_KEYWORDS = (
    "amount",
    "debit",
    "credit",
    "total",
    "balance",
    "price",
    "cost",
    "fee",
    "value",
    "payment",
    "revenue",
    "expense",
    "tax",
    "subtotal",
    "net",
    "gross",
    "weight",
)

MAX_PREVIEW_ROWS = 300
DEFAULT_PREVIEW_ROWS = 100
TABULAR_ANALYSIS_VERSION = 6
PDF_ANALYSIS_VERSION = 2
MAX_GROQ_CONTEXT_CHARS = 12000
COMPACT_GROQ_CONTEXT_CHARS = 5500
_DF_CACHE_LOCK = threading.Lock()
_DF_CACHE: dict[str, pd.DataFrame] = {}

_STORE_LOCK = threading.Lock()
_MEMORY_DOCUMENTS: dict[str, dict] = {}
_USER_VAULT_DOCS: dict[str, dict[str, dict]] = {}
_VAULT_SYNCED_USERS: set[str] = set()
MAX_SUPABASE_RAW_BYTES = 2 * 1024 * 1024


def _resolve_upload_dir() -> str:
    """Return a writable upload directory (project uploads/ locally, temp dir on read-only hosts)."""
    local_dir = os.path.join(BASE_DIR, "uploads")
    try:
        os.makedirs(local_dir, exist_ok=True)
        probe_file = os.path.join(local_dir, ".write_probe")
        with open(probe_file, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(probe_file)
        return local_dir
    except OSError:
        fallback_dir = os.path.join(tempfile.gettempdir(), "auditai_uploads")
        os.makedirs(fallback_dir, exist_ok=True)
        return fallback_dir


UPLOAD_DIR = _resolve_upload_dir()
METADATA_FILE = os.path.join(UPLOAD_DIR, "documents_metadata.json")


def _current_vault_ctx() -> tuple[str, str, str]:
    """Return `(vault_key, user_id, access_token)` for the active session, or `default` when unauthenticated."""
    if not has_request_context():
        return "default", "", ""
    user = session.get("user")
    if isinstance(user, dict) and user.get("id"):
        safe_uid = re.sub(r"[^a-zA-Z0-9_-]", "", str(user["id"]))
        if safe_uid:
            return f"user_{safe_uid}", str(user["id"]), str(session.get("sb_access_token") or "")
    # On a public deployment each logged-out browser gets its own vault.
    if os.getenv("VERCEL") or app.config.get("ISOLATE_ANONYMOUS_VAULTS"):
        if "anon_id" not in session:
            session.permanent = True
            session["anon_id"] = uuid.uuid4().hex
        return f"anon_{session['anon_id']}", "", ""
    return "default", "", ""


def _vault_dir(vault_key: str) -> str:
    """Resolve and create the storage directory for a specific user vault (or default UPLOAD_DIR)."""
    if vault_key == "default":
        return UPLOAD_DIR
    vdir = os.path.join(UPLOAD_DIR, "vaults", vault_key)
    os.makedirs(vdir, exist_ok=True)
    return vdir


def _vault_metadata_file(vault_key: str) -> str:
    if vault_key == "default":
        return METADATA_FILE
    return os.path.join(_vault_dir(vault_key), "documents_metadata.json")


def _restore_stored_file(doc: dict, stored_path: str | None) -> bool:
    """Restore missing file bytes from Supabase Storage or Postgres `raw_base64` fallback."""
    if not stored_path:
        return False
    if os.path.exists(stored_path):
        return True

    os.makedirs(os.path.dirname(stored_path), exist_ok=True)
    storage_path = doc.get("storage_path")
    if storage_path and storage.enabled():
        try:
            data = storage.download(storage_path)
            with open(stored_path, "wb") as handle:
                handle.write(data)
            return True
        except (httpx.HTTPError, OSError):
            app.logger.warning("Could not restore %s from storage", storage_path)

    vault_key, user_id, access_token = _current_vault_ctx()
    sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    sb_key = os.getenv("SUPABASE_KEY", "").strip()
    if vault_key != "default" and user_id and access_token and sb_url and sb_key and doc.get("id"):
        try:
            with httpx.Client(timeout=12.0) as http:
                resp = http.get(
                    f"{sb_url}/rest/v1/user_documents?select=raw_base64&user_id=eq.{user_id}&id=eq.{doc['id']}&limit=1",
                    headers={
                        "apikey": sb_key,
                        "Authorization": f"Bearer {access_token}",
                    },
                )
            if resp.status_code == 200:
                rows = resp.json()
                raw_b64 = rows[0].get("raw_base64") if isinstance(rows, list) and rows else None
                if raw_b64:
                    with open(stored_path, "wb") as handle:
                        handle.write(base64.b64decode(raw_b64))
                    return True
        except Exception:
            app.logger.warning("Could not restore document %s from Supabase user_documents", doc.get("id"))

    return os.path.exists(stored_path)


def _df_cache_key(doc_id: str, stored_filename: str, vault_key: str | None = None) -> str:
    vkey = vault_key or _current_vault_ctx()[0]
    return f"{vkey}:{doc_id}:{stored_filename}"


def _sync_user_document_to_supabase(doc: dict, raw_bytes: bytes | None = None) -> None:
    """Persist a user-owned document record (and optional file payload) to Supabase `user_documents`."""
    vault_key, user_id, access_token = _current_vault_ctx()
    sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    sb_key = os.getenv("SUPABASE_KEY", "").strip()
    if vault_key == "default" or not (user_id and access_token and sb_url and sb_key):
        return

    row_payload: dict = {
        "id": doc["id"],
        "user_id": user_id,
        "filename": doc.get("filename", ""),
        "file_format": doc.get("file_format", "PDF"),
        "doc_type": doc.get("doc_type", "Other"),
        "record_json": doc,
    }
    if raw_bytes is not None and len(raw_bytes) <= MAX_SUPABASE_RAW_BYTES:
        row_payload["raw_base64"] = base64.b64encode(raw_bytes).decode("ascii")

    try:
        with httpx.Client(timeout=12.0) as http:
            http.post(
                f"{sb_url}/rest/v1/user_documents?on_conflict=user_id,id",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                    "Prefer": "resolution=merge-duplicates",
                },
                json=row_payload,
            )
    except Exception:
        pass


def _delete_user_document_from_supabase(doc_id: str) -> None:
    vault_key, user_id, access_token = _current_vault_ctx()
    sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    sb_key = os.getenv("SUPABASE_KEY", "").strip()
    if vault_key == "default" or not (user_id and access_token and sb_url and sb_key):
        return
    try:
        with httpx.Client(timeout=10.0) as http:
            http.delete(
                f"{sb_url}/rest/v1/user_documents?user_id=eq.{user_id}&id=eq.{doc_id}",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {access_token}",
                },
            )
    except Exception:
        pass


def _hydrate_user_vault_from_supabase(vault_key: str, user_id: str, access_token: str, local_docs: dict[str, dict]) -> bool:
    """Fetch any persisted user_documents from Supabase into the user's local vault cache."""
    sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    sb_key = os.getenv("SUPABASE_KEY", "").strip()
    if not (user_id and access_token and sb_url and sb_key):
        return False

    try:
        with httpx.Client(timeout=12.0) as http:
            resp = http.get(
                f"{sb_url}/rest/v1/user_documents?select=id,record_json,raw_base64&user_id=eq.{user_id}&order=created_at.desc",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {access_token}",
                },
            )
        if resp.status_code != 200:
            return False
        rows = resp.json()
        if not isinstance(rows, list):
            return False

        changed = False
        for row in rows:
            rec = row.get("record_json")
            doc_id = row.get("id")
            if not isinstance(rec, dict) or not doc_id:
                continue
            if doc_id not in local_docs or (
                isinstance(local_docs[doc_id], dict)
                and not local_docs[doc_id].get("storage_path")
                and rec.get("storage_path")
            ):
                local_docs[doc_id] = rec
                changed = True
            stored_name = rec.get("stored_filename", "")
            raw_b64 = row.get("raw_base64")
            if stored_name and raw_b64:
                dest_path = _safe_stored_path(stored_name, vault_key=vault_key)
                if dest_path and not os.path.exists(dest_path):
                    try:
                        with open(dest_path, "wb") as handle:
                            handle.write(base64.b64decode(raw_b64))
                    except Exception:
                        pass
        return changed
    except Exception:
        return False


def _load_documents() -> dict[str, dict]:
    """Load persisted document metadata strictly scoped to the active user's Financial Vault."""
    vault_key, user_id, access_token = _current_vault_ctx()
    meta_file = _vault_metadata_file(vault_key)

    with _STORE_LOCK:
        target_mem = _MEMORY_DOCUMENTS if vault_key == "default" else _USER_VAULT_DOCS.setdefault(vault_key, {})
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if isinstance(data, dict):
                    target_mem.clear()
                    target_mem.update(data)
            except (OSError, json.JSONDecodeError):
                pass
        docs_copy = dict(target_mem)

    if vault_key != "default" and vault_key not in _VAULT_SYNCED_USERS:
        _VAULT_SYNCED_USERS.add(vault_key)
        if _hydrate_user_vault_from_supabase(vault_key, user_id, access_token, docs_copy):
            _save_documents(docs_copy)
        elif docs_copy:
            # Push any local user docs missing remotely if user_documents table exists
            for doc in docs_copy.values():
                _sync_user_document_to_supabase(doc)

    return docs_copy


def _save_documents(docs: dict[str, dict]) -> None:
    """Persist document metadata cleanly to the active user's isolated vault store."""
    vault_key, _, _ = _current_vault_ctx()
    meta_file = _vault_metadata_file(vault_key)
    with _STORE_LOCK:
        target_mem = _MEMORY_DOCUMENTS if vault_key == "default" else _USER_VAULT_DOCS.setdefault(vault_key, {})
        target_mem.clear()
        target_mem.update(docs)
        try:
            os.makedirs(os.path.dirname(meta_file), exist_ok=True)
            with open(meta_file, "w", encoding="utf-8") as handle:
                json.dump(docs, handle, indent=2)
        except OSError:
            pass


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_extracted_text(text: str) -> str:
    """Normalize extracted text by removing private-use glyphs and excessive blank lines."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\uf8ff]", " ", text)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _strip_repeated_pdf_boilerplate(page_texts: list[str]) -> list[str]:
    """Remove repetitive page headers/footers that waste Groq context tokens across multi-page PDFs."""
    if len(page_texts) < 3:
        return page_texts
    line_freq: Counter[str] = Counter()
    for ptxt in page_texts:
        lines = {ln.strip() for ln in ptxt.splitlines() if ln.strip()}
        for ln in lines:
            if len(ln) <= 120:
                line_freq[ln] += 1
    threshold = max(3, int(len(page_texts) * 0.4))
    boilerplate = {ln for ln, cnt in line_freq.items() if cnt >= threshold}
    if not boilerplate:
        return page_texts

    cleaned_pages = []
    for idx, ptxt in enumerate(page_texts):
        if idx == 0:
            cleaned_pages.append(ptxt)
            continue
        kept = [ln for ln in ptxt.splitlines() if ln.strip() not in boilerplate]
        cleaned_pages.append("\n".join(kept).strip())
    return cleaned_pages


def _chunk_text_windows(text: str, page_num: int, base_label: str, chunk_chars: int = 900, overlap: int = 120) -> list[dict]:
    """Split long text into overlapping line-aware semantic chunks for high-recall Q&A."""
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [{"page": page_num, "label": base_label, "text": text}]

    chunks: list[dict] = []
    start = 0
    part = 1
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        if end < len(text):
            nl = text.rfind("\n", start + int(chunk_chars * 0.6), end)
            if nl > start:
                end = nl
        snippet = text[start:end].strip()
        if snippet:
            chunks.append({"page": page_num, "label": f"{base_label} (Part {part})", "text": snippet})
            part += 1
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _optimize_pdf_from_pages(raw_pages: list[dict]) -> dict:
    """Optimize extracted PDF pages by removing boilerplate, building an all-page digest, and chunking."""
    cleaned_texts = _strip_repeated_pdf_boilerplate([p.get("text", "") for p in raw_pages])
    page_objs: list[dict] = []
    rag_chunks: list[dict] = []

    for idx, ptxt in enumerate(cleaned_texts, start=1):
        norm_txt = _clean_extracted_text(ptxt)
        page_objs.append(
            {
                "page": idx,
                "label": f"Page {idx}",
                "text": norm_txt,
                "char_count": len(norm_txt),
                "word_count": len(norm_txt.split()) if norm_txt else 0,
            }
        )
        rag_chunks.extend(_chunk_text_windows(norm_txt, idx, f"Page {idx}"))

    joined_text = "\n\n".join(p["text"] for p in page_objs if p["text"])
    signals = _extract_financial_signals(joined_text)
    benford = analyze_benfords_law(signals.get("amounts", []))

    digest_lines = [
        "[PDF Audit Index - All Pages]",
        f"Pages: {len(page_objs)} | Words: {sum(p['word_count'] for p in page_objs):,}",
        f"Monetary Entries: {signals['amount_count']:,} | Total Value: ${signals['total_amount']:,.2f} | Max Entry: ${signals['max_amount']:,.2f}",
    ]
    if signals["dates"]:
        digest_lines.append("Dates: " + ", ".join(signals["dates"][:12]))
    if signals["references"]:
        digest_lines.append("References: " + ", ".join(signals["references"][:12]))
    if benford.get("status") == "completed":
        digest_lines.append(f"Benford's Law: {benford['conformity']} (MAD={benford['mad']}, n={benford['sample_size']})")

    digest_lines.append("\nPer-Page Content Index:")
    for p in page_objs[:40]:
        preview_ln = " ".join(ln.strip() for ln in p["text"].splitlines()[:3] if ln.strip())[:140]
        digest_lines.append(f"- Page {p['page']}: {preview_ln or '[No extractable text]'}")

    index_text = "\n".join(digest_lines)[:3000]
    index_page = {
        "page": 0,
        "label": "PDF Optimized Summary (All Pages)",
        "text": index_text,
        "char_count": len(index_text),
        "word_count": len(index_text.split()),
    }
    pages_with_index = [index_page] + page_objs
    return {
        "pages": pages_with_index,
        "full_text": index_text + ("\n\n" + joined_text if joined_text else ""),
        "signals": signals,
        "benford_analysis": benford,
        "rag_chunks": rag_chunks[:150],
    }


def _extract_pdf_pages(file_bytes: bytes) -> list[dict]:
    """Extract cleaned text page by page from raw PDF bytes."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_extracted_text(raw_text)
        pages.append(
            {
                "page": idx,
                "label": f"Page {idx}",
                "text": cleaned,
                "char_count": len(cleaned),
                "word_count": len(cleaned.split()) if cleaned else 0,
            }
        )
    return pages


def _parse_numeric_cell(value) -> float | None:
    """Parse a single table cell into a positive absolute float if it represents money/number."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = abs(float(value))
        return round(num, 2) if num > 0 else None

    raw = str(value).strip()
    if not raw:
        return None
    # Handle accounting parentheses e.g. ($1,250.00)
    if raw.startswith("(") and raw.endswith(")"):
        raw = "-" + raw[1:-1]
    cleaned = re.sub(r"[$€£₹,\s]|\b(?:usd|eur|gbp|inr)\b", "", raw, flags=re.IGNORECASE)
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned):
        return None
    try:
        num = abs(float(cleaned))
        return round(num, 2) if num > 0 else None
    except ValueError:
        return None


def _read_csv_dataframe(file_bytes: bytes) -> pd.DataFrame:
    """Decode CSV bytes with common encoding fallbacks and load into a Pandas DataFrame."""
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text_stream = io.StringIO(file_bytes.decode(encoding))
            return pd.read_csv(text_stream)
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not decode CSV file: {last_error}")


def _series_to_positive_amounts(series: pd.Series) -> pd.Series:
    """Vectorized conversion of a numeric or currency-formatted Series to positive floats."""
    if pd.api.types.is_numeric_dtype(series):
        nums = pd.to_numeric(series, errors="coerce").abs()
    else:
        cleaned = (
            series.astype(str)
            .str.strip()
            .str.replace(r"^\((.+)\)$", r"-\1", regex=True)
            .str.replace(r"[$€£₹,\s]|\b(?:usd|eur|gbp|inr)\b", "", regex=True, case=False)
        )
        nums = pd.to_numeric(cleaned, errors="coerce").abs()
    return nums[nums.notna() & (nums > 0)].round(2)


def _build_full_dataset_profile(
    merged_df: pd.DataFrame,
    row_count: int,
    col_names: list[str],
    missing_cells: int,
    duplicate_rows: int,
    amount_count: int,
    total_amount: float,
    max_amount: float,
) -> str:
    """Build an exact, dataset-wide statistical profile covering all numeric & categorical columns."""
    lines = [
        "[Column Statistics - Full Dataset]",
        f"Total Rows: {row_count:,} | Total Columns: {len(col_names)} | Missing Cells: {missing_cells:,} | Exact Duplicate Rows: {duplicate_rows:,}",
        f"Columns: {', '.join(col_names[:30])}",
        f"Monetary Entries: {amount_count:,} | Total Monetary Value: ${total_amount:,.2f} | Max Entry: ${max_amount:,.2f}",
    ]
    if merged_df.empty:
        return "\n".join(lines)

    numeric_lines = []
    categorical_lines = []
    flag_cols = []

    for col in col_names[:30]:
        series = merged_df[col]
        if pd.api.types.is_numeric_dtype(series):
            num_s = pd.to_numeric(series, errors="coerce").dropna()
            if num_s.empty:
                continue
            col_sum = float(num_s.sum())
            col_mean = float(num_s.mean())
            col_median = float(num_s.median())
            col_std = float(num_s.std()) if len(num_s) > 1 else 0.0
            col_min = float(num_s.min())
            col_q25 = float(num_s.quantile(0.25))
            col_q75 = float(num_s.quantile(0.75))
            col_max = float(num_s.max())
            zeros = int((num_s == 0).sum())
            negatives = int((num_s < 0).sum())
            numeric_lines.append(
                f"- {col}: count={len(num_s):,}, sum={col_sum:,.4f}, mean={col_mean:,.4f}, "
                f"median={col_median:,.4f}, std={col_std:,.4f}, min={col_min:,.4f}, "
                f"p25={col_q25:,.4f}, p75={col_q75:,.4f}, max={col_max:,.4f}, "
                f"zeros={zeros:,}, negatives={negatives:,}"
            )
            if any(k in col.lower() for k in ("fraud", "anomaly", "flag", "risk")) and num_s.nunique() <= 10:
                flag_cols.append(col)
        else:
            non_null = series.dropna().astype(str).str.strip()
            non_null = non_null[non_null != ""]
            unique_cnt = int(non_null.nunique())
            top_vals = non_null.value_counts().head(8)
            top_str = ", ".join(
                f"{val} ({cnt:,} / {cnt / max(row_count, 1) * 100:.1f}%)"
                for val, cnt in top_vals.items()
            )
            categorical_lines.append(
                f"- {col}: non_null={len(non_null):,}, unique={unique_cnt:,}, top_values=[{top_str}]"
            )

    if numeric_lines:
        lines.append("\nNumeric Column Statistics (across ALL rows):")
        lines.extend(numeric_lines)
    if categorical_lines:
        lines.append("\nCategorical/Text Column Summaries (across ALL rows):")
        lines.extend(categorical_lines)

    for fcol in flag_cols[:2]:
        grp = merged_df.groupby(fcol, dropna=False)
        lines.append(f"\nGrouped Breakdown by '{fcol}':")
        num_cols = [c for c in col_names[:15] if c != fcol and pd.api.types.is_numeric_dtype(merged_df[c])]
        for gval, gdf in grp:
            stat_parts = [f"rows={len(gdf):,} ({len(gdf) / max(row_count, 1) * 100:.2f}%)"]
            for ncol in num_cols[:4]:
                ns = pd.to_numeric(gdf[ncol], errors="coerce").dropna()
                if not ns.empty:
                    stat_parts.append(f"{ncol}_mean={ns.mean():,.4f}, {ncol}_sum={ns.sum():,.2f}")
            lines.append(f"- {fcol}={gval}: " + "; ".join(stat_parts))

    return "\n".join(lines)


DATE_COLUMN_KEYWORDS = (
    "date",
    "posted",
    "posting",
    "due",
    "period",
    "timestamp",
    "created_at",
    "txn_date",
)
NULL_PLACEHOLDER_PATTERN = re.compile(r"^(?:|n/?a|null|none|nil|nan|-|--)$", re.IGNORECASE)
DATE_VALUE_SAMPLE_PATTERN = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{2,4}|"
    r"\d{1,2}[-\s](?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-\s]\d{2,4})",
    re.IGNORECASE,
)
CURRENCY_VALUE_SAMPLE_PATTERN = re.compile(
    r"^\(?[-+]?(?:USD|EUR|GBP|INR|\$|€|£|₹)\s*[0-9][0-9,]*(?:\.\d+)?\)?$",
    re.IGNORECASE,
)


def _dedupe_columns(raw_cols) -> list[str]:
    """Strip whitespace and deduplicate column headers cleanly."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, raw in enumerate(raw_cols):
        cleaned = re.sub(r"\s+", " ", str(raw or "")).strip()
        if not cleaned or cleaned.lower() == "nan":
            cleaned = f"Column_{idx + 1}"
        count = seen.get(cleaned, 0) + 1
        seen[cleaned] = count
        result.append(cleaned if count == 1 else f"{cleaned}_{count}")
    return result


def _is_date_column(col_name: str, series: pd.Series) -> bool:
    """Identify whether a column represents dates by header or sampled string values."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    lower = col_name.lower()
    if any(k in lower for k in DATE_COLUMN_KEYWORDS) and not any(
        skip in lower for skip in ("update_count", "duration", "days")
    ):
        return True
    sample = series.dropna().astype(str).head(25)
    if sample.empty:
        return False
    matches = sum(1 for val in sample if DATE_VALUE_SAMPLE_PATTERN.match(val.strip()))
    return (matches / len(sample)) >= 0.6


def _is_currency_column(col_name: str, series: pd.Series) -> bool:
    """Identify whether a column represents currency/monetary figures."""
    if pd.api.types.is_bool_dtype(series):
        return False
    lower = col_name.lower()
    if any(k in lower for k in MONEY_COLUMN_KEYWORDS) and not any(
        skip in lower for skip in ("method", "type", "status", "date", "terms", "id", "code", "zip")
    ):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    sample = series.dropna().astype(str).head(25)
    if sample.empty:
        return False
    matches = sum(1 for val in sample if CURRENCY_VALUE_SAMPLE_PATTERN.match(val.strip()))
    return (matches / len(sample)) >= 0.6


def _normalize_tabular_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean headers/quotes/nulls, standardize date & currency columns, and validate missing fields."""
    rows_before = int(len(df))
    work = df.copy()
    work.columns = _dedupe_columns(work.columns)

    # Drop completely empty unnamed columns (common trailing commas/empty Excel columns)
    drop_cols = [
        col for col in work.columns
        if col.startswith("Unnamed:") and work[col].isna().all()
    ]
    if drop_cols:
        work = work.drop(columns=drop_cols)

    work = work.dropna(how="all").reset_index(drop=True)
    rows_after = int(len(work))
    empty_rows_dropped = max(0, rows_before - rows_after)

    trimmed_quoted_cols: list[str] = []
    standardized_date_cols: list[str] = []
    standardized_currency_cols: list[str] = []
    invalid_date_cells = 0
    invalid_currency_cells = 0
    placeholders_cleared = 0

    for col in work.columns:
        series = work[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            if _is_currency_column(col, series):
                work[col] = pd.to_numeric(series, errors="coerce").astype("float64").round(2)
                standardized_currency_cols.append(col)
            continue

        # Normalize string/object columns: trim whitespace, strip matching outer quotes, clear null placeholders
        non_null_mask = series.notna()
        if non_null_mask.any():
            str_s = series.astype("string")
            stripped = str_s.str.strip()
            unquoted = stripped.str.replace(r"""^(['"])(.*)\1$""", r"\2", regex=True).str.strip()
            if not unquoted[non_null_mask].equals(str_s[non_null_mask]):
                trimmed_quoted_cols.append(col)

            null_like_mask = non_null_mask & unquoted.fillna("").str.match(NULL_PLACEHOLDER_PATTERN)
            if null_like_mask.any():
                placeholders_cleared += int(null_like_mask.sum())
                unquoted = unquoted.mask(null_like_mask, pd.NA)
            work[col] = unquoted

        # Standardize date columns to ISO YYYY-MM-DD
        if _is_date_column(col, work[col]):
            non_null_before = work[col].notna()
            if non_null_before.any():
                parsed_dates = pd.to_datetime(work[col], format="mixed", errors="coerce")
                valid_mask = parsed_dates.notna()
                if valid_mask.any():
                    bad_count = int((non_null_before & ~valid_mask).sum())
                    invalid_date_cells += bad_count
                    has_time = (
                        (parsed_dates[valid_mask].dt.hour != 0)
                        | (parsed_dates[valid_mask].dt.minute != 0)
                        | (parsed_dates[valid_mask].dt.second != 0)
                    ).any()
                    fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
                    formatted = pd.Series(pd.NA, index=work.index, dtype="object")
                    formatted.loc[valid_mask] = parsed_dates.loc[valid_mask].dt.strftime(fmt)
                    work[col] = formatted
                    standardized_date_cols.append(col)
                    continue

        # Standardize currency columns to clean numeric float64 (2 decimal places)
        if _is_currency_column(col, work[col]):
            non_null_before = work[col].notna()
            if non_null_before.any():
                cleaned_curr = (
                    work[col]
                    .astype("string")
                    .str.strip()
                    .str.replace(r"^\((.+)\)$", r"-\1", regex=True)
                    .str.replace(r"[$€£₹,\s]|\b(?:usd|eur|gbp|inr)\b", "", regex=True, case=False)
                )
                numeric_curr = pd.to_numeric(cleaned_curr, errors="coerce").astype("float64").round(2)
                bad_curr = int((non_null_before & numeric_curr.isna()).sum())
                if numeric_curr.notna().any():
                    invalid_currency_cells += bad_curr
                    work[col] = numeric_curr
                    standardized_currency_cols.append(col)

    # Validate missing fields across normalized DataFrame
    missing_counts = work.isna().sum()
    missing_by_column = {
        str(col): int(cnt) for col, cnt in missing_counts.items() if int(cnt) > 0
    }
    total_missing_cells = int(sum(missing_by_column.values()))

    validation_issues: list[str] = []
    if empty_rows_dropped:
        validation_issues.append(f"Dropped {empty_rows_dropped:,} completely empty row(s).")
    if placeholders_cleared:
        validation_issues.append(f"Converted {placeholders_cleared:,} placeholder value(s) (N/A, null, -) to missing.")
    if invalid_date_cells:
        validation_issues.append(f"{invalid_date_cells:,} unparseable date cell(s) were flagged and cleared.")
    if invalid_currency_cells:
        validation_issues.append(f"{invalid_currency_cells:,} malformed currency cell(s) could not be converted to numbers.")
    for col_name, miss_cnt in list(missing_by_column.items())[:8]:
        validation_issues.append(f"{miss_cnt:,} missing value(s) in '{col_name}'.")

    report = {
        "normalized": True,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "empty_rows_dropped": empty_rows_dropped,
        "placeholders_cleared": placeholders_cleared,
        "trimmed_quoted_columns": trimmed_quoted_cols[:20],
        "standardized_date_columns": standardized_date_cols,
        "standardized_currency_columns": standardized_currency_cols,
        "invalid_date_cells": invalid_date_cells,
        "invalid_currency_cells": invalid_currency_cells,
        "total_missing_cells": total_missing_cells,
        "missing_by_column": missing_by_column,
        "validation_issues": validation_issues,
    }
    return work, report


def _load_normalized_tabular_frames(file_bytes: bytes, file_format: str) -> tuple[pd.DataFrame, list[str], dict]:
    """Load CSV or XLSX bytes, normalize every sheet with Pandas, and merge into a single DataFrame."""
    if file_format == "CSV":
        raw_sheets = {"CSV": _read_csv_dataframe(file_bytes)}
    else:
        raw_excel = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, engine="openpyxl")
        raw_sheets = {str(name): df for name, df in raw_excel.items()}

    sheet_names = list(raw_sheets.keys())
    normalized_frames: list[pd.DataFrame] = []
    agg_report = {
        "normalized": True,
        "rows_before": 0,
        "rows_after": 0,
        "empty_rows_dropped": 0,
        "placeholders_cleared": 0,
        "trimmed_quoted_columns": [],
        "standardized_date_columns": [],
        "standardized_currency_columns": [],
        "invalid_date_cells": 0,
        "invalid_currency_cells": 0,
        "total_missing_cells": 0,
        "missing_by_column": {},
        "validation_issues": [],
    }

    for sheet_name, raw_df in raw_sheets.items():
        norm_df, sheet_rep = _normalize_tabular_dataframe(raw_df)
        if len(raw_sheets) > 1 and not norm_df.empty:
            norm_df.insert(0, "Sheet", sheet_name)
        normalized_frames.append(norm_df)

        agg_report["rows_before"] += sheet_rep["rows_before"]
        agg_report["rows_after"] += sheet_rep["rows_after"]
        agg_report["empty_rows_dropped"] += sheet_rep["empty_rows_dropped"]
        agg_report["placeholders_cleared"] += sheet_rep["placeholders_cleared"]
        agg_report["invalid_date_cells"] += sheet_rep["invalid_date_cells"]
        agg_report["invalid_currency_cells"] += sheet_rep["invalid_currency_cells"]
        for key in ("trimmed_quoted_columns", "standardized_date_columns", "standardized_currency_columns"):
            for col in sheet_rep[key]:
                if col not in agg_report[key]:
                    agg_report[key].append(col)
        for col, cnt in sheet_rep["missing_by_column"].items():
            agg_report["missing_by_column"][col] = agg_report["missing_by_column"].get(col, 0) + cnt
        for issue in sheet_rep["validation_issues"]:
            prefix = f"[{sheet_name}] " if len(raw_sheets) > 1 else ""
            if len(agg_report["validation_issues"]) < 15:
                agg_report["validation_issues"].append(f"{prefix}{issue}")

    merged_df = pd.concat(normalized_frames, ignore_index=True) if normalized_frames else pd.DataFrame()
    agg_report["total_missing_cells"] = int(sum(agg_report["missing_by_column"].values()))
    return merged_df, sheet_names, agg_report


def _extract_tabular_content(file_bytes: bytes, file_format: str) -> dict:
    """Normalize CSV/XLSX data via Pandas, categorize Chart of Accounts rows, score ML/forensics, and build stats."""
    merged_df, sheet_names, norm_report = _load_normalized_tabular_frames(file_bytes, file_format)
    orig_dup_rows = int(merged_df.duplicated().sum()) if not merged_df.empty else 0
    merged_df, categorization_summary = categorize_tabular_transactions(merged_df)
    merged_df, ml_analysis = score_and_annotate_tabular(merged_df)

    pages: list[dict] = []
    page_counter = 1
    chunk_size = 35
    max_text_rows_per_sheet = 175

    if merged_df.empty:
        pages.append(
            {
                "page": page_counter,
                "label": f"{sheet_names[0] if sheet_names else file_format} (Empty)",
                "text": "",
                "char_count": 0,
                "word_count": 0,
            }
        )
    else:
        sample_df = merged_df.head(max_text_rows_per_sheet)
        label_prefix = "Workbook" if len(sheet_names) > 1 else sheet_names[0]
        for start in range(0, len(sample_df), chunk_size):
            end = min(start + chunk_size, len(sample_df))
            chunk_df = sample_df.iloc[start:end]
            chunk_lines = [f"[{label_prefix} | Normalized Rows {start + 1}-{end} of {len(merged_df)}]"]
            chunk_lines.append(" | ".join(str(c) for c in chunk_df.columns))
            for idx, row in enumerate(chunk_df.itertuples(index=False, name=None), start=start + 1):
                cells = ["" if pd.isna(v) else str(v).strip() for v in row]
                chunk_lines.append(f"Row {idx}: " + " | ".join(cells))
            chunk_text = "\n".join(chunk_lines)
            pages.append(
                {
                    "page": page_counter,
                    "label": f"{label_prefix} (Rows {start + 1}-{end})",
                    "text": chunk_text,
                    "char_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                }
            )
            page_counter += 1

    row_count = int(len(merged_df))
    col_names = [str(c) for c in merged_df.columns]
    col_count = len(col_names)
    missing_cells = int(norm_report["total_missing_cells"])
    duplicate_rows = orig_dup_rows

    preview_cols = col_names[:25]
    preview_df = merged_df[preview_cols].head(DEFAULT_PREVIEW_ROWS) if not merged_df.empty else pd.DataFrame(columns=preview_cols)
    preview_rows = [
        [idx] + ["" if pd.isna(v) else str(v) for v in row]
        for idx, row in enumerate(preview_df.itertuples(index=False, name=None), start=1)
    ]

    # Vectorized monetary extraction across normalized currency columns
    money_cols = norm_report["standardized_currency_columns"] or [
        col for col in col_names
        if any(keyword in col.lower() for keyword in MONEY_COLUMN_KEYWORDS)
        and not any(skip in col.lower() for skip in ("method", "type", "status", "date", "terms", "id", "code", "zip"))
    ]
    amount_series_list = []
    if money_cols and not merged_df.empty:
        for col in money_cols:
            if col in merged_df.columns:
                parsed_series = _series_to_positive_amounts(merged_df[col])
                if not parsed_series.empty:
                    amount_series_list.append(parsed_series)

    full_text = "\n\n".join(p["text"] for p in pages if p["text"])
    text_signals = _extract_financial_signals(full_text[:150000])

    if amount_series_list:
        all_amounts = pd.concat(amount_series_list, ignore_index=True)
    else:
        extracted_fallback = extract_transaction_amounts(merged_df)
        all_amounts = extracted_fallback[extracted_fallback > 0]

    if not all_amounts.empty:
        amount_count = int(len(all_amounts))
        total_amount = round(float(all_amounts.sum()), 2)
        max_amount = round(float(all_amounts.max()), 2)
        high_value_count = int((all_amounts >= 10000).sum())
        near_threshold_count = int(
            (((all_amounts >= 4500) & (all_amounts < 5000)) | ((all_amounts >= 9000) & (all_amounts < 10000))).sum()
        )
        round_thousands_count = int(((all_amounts >= 1000) & ((all_amounts % 1000) == 0)).sum())
        dup_counts = all_amounts[all_amounts >= 100].value_counts()
        duplicate_amount_samples = [float(val) for val in dup_counts[dup_counts >= 2].index[:3]]
        sample_amounts = [round(float(v), 2) for v in all_amounts.head(100).tolist()]
    else:
        sample_amounts = text_signals["amounts"]
        amount_count = text_signals["amount_count"]
        total_amount = text_signals["total_amount"]
        max_amount = text_signals["max_amount"]
        high_value_count = sum(1 for a in sample_amounts if a >= 10000)
        near_threshold_count = sum(1 for a in sample_amounts if (4500 <= a < 5000) or (9000 <= a < 10000))
        round_thousands_count = sum(1 for a in sample_amounts if a >= 1000 and a % 1000 == 0)
        counts = Counter(sample_amounts)
        duplicate_amount_samples = sorted([a for a, c in counts.items() if c >= 2 and a >= 100], reverse=True)[:3]

    # Collect standardized dates from normalized date columns if regex missed them
    normalized_dates = list(text_signals["dates"])
    for dcol in norm_report["standardized_date_columns"]:
        if dcol in merged_df.columns and len(normalized_dates) < 25:
            col_dates = merged_df[dcol].dropna().astype(str).unique().tolist()
            for dt_val in col_dates:
                if dt_val not in normalized_dates:
                    normalized_dates.append(dt_val)
                if len(normalized_dates) >= 25:
                    break

    benford_source = all_amounts if not all_amounts.empty else sample_amounts
    benford_analysis = analyze_benfords_law(benford_source)

    summary_text = _build_full_dataset_profile(
        merged_df=merged_df,
        row_count=row_count,
        col_names=col_names,
        missing_cells=missing_cells,
        duplicate_rows=duplicate_rows,
        amount_count=amount_count,
        total_amount=total_amount,
        max_amount=max_amount,
    )
    extra_profile_lines = []
    if ml_analysis.get("status") == "completed":
        tiers = ml_analysis.get("risk_tier_counts") or {}
        fchecks = ml_analysis.get("forensic_checks") or {}
        extra_profile_lines.append(
            f"\n[ML Engine & Forensic Audit Scoring - {ml_analysis['model_used']}]\n"
            f"Scored Rows: {ml_analysis['total_scored_rows']:,} | Flagged Anomalies: {ml_analysis['flagged_rows_count']:,} "
            f"({ml_analysis['flagged_rate_pct']}%) | Risk Tiers (H/M/L): "
            f"{tiers.get('High', 0)}/{tiers.get('Medium', 0)}/{tiers.get('Low', 0)} | "
            f"Max ML Prob: {ml_analysis['max_risk_score']}% (Score 0-100 Max: {ml_analysis.get('max_risk_score_100', 0)}) | Threshold: {ml_analysis['threshold']}\n"
            f"Forensic Checks: Duplicates={fchecks.get('duplicate_invoices_or_payments', 0)}, "
            f"Split Payments={fchecks.get('split_payments', 0)}, "
            f"Statistical Outliers={fchecks.get('statistical_outliers', 0)}, "
            f"Timing Anomalies={fchecks.get('timing_anomalies', 0)}, "
            f"Round/Manual Entries={fchecks.get('round_manual_entries', 0)}"
        )
        for tr in ml_analysis.get("top_flagged_rows", [])[:5]:
            extra_profile_lines.append(
                f"- Row {tr['row_number']}: counterparty={tr['counterparty']} | category={tr['category']} | "
                f"amount=${tr['amount']:,.2f} | score={tr.get('risk_score_100', 0)}/100 ({tr.get('risk_tier', 'Low')}, ML {tr['risk_score_pct']}%) | reasons={'; '.join(tr['reasons'])}"
            )
    if benford_analysis.get("status") == "completed":
        extra_profile_lines.append(
            f"\n[Benford's Law First-Digit Test]\n"
            f"Sample Size: {benford_analysis['sample_size']:,} | MAD: {benford_analysis['mad']} | "
            f"Chi-Square: {benford_analysis['chi_square']} | Conformity: {benford_analysis['conformity']}"
        )
    if categorization_summary.get("status") == "completed":
        extra_profile_lines.append(
            f"\n[AI Chart of Accounts Categorization - {categorization_summary['model_used']}]\n"
            f"Auto-Categorized Rows: {categorization_summary['auto_categorized_rows']:,} | "
            f"Pre-Labeled Preserved: {categorization_summary['preserved_existing_rows']:,} | "
            f"Low-Confidence Review Needed: {categorization_summary['low_confidence_rows']:,}"
        )
        for item in categorization_summary.get("category_breakdown", [])[:10]:
            extra_profile_lines.append(
                f"- Category '{item['category']}': rows={item['count']:,}, total=${item['total_amount']:,.2f}"
            )
    if extra_profile_lines:
        summary_text = summary_text + "\n" + "\n".join(extra_profile_lines)

    pages.insert(
        0,
        {
            "page": 0,
            "label": "Dataset Summary (All Rows)",
            "text": summary_text,
            "char_count": len(summary_text),
            "word_count": len(summary_text.split()),
        },
    )
    for idx, page_obj in enumerate(pages, start=1):
        page_obj["page"] = idx
    full_text = summary_text + "\n\n" + full_text

    signals = {
        "amounts": sample_amounts,
        "amount_count": amount_count,
        "total_amount": total_amount,
        "max_amount": max_amount,
        "high_value_count": high_value_count,
        "near_threshold_count": near_threshold_count,
        "round_thousands_count": round_thousands_count,
        "duplicate_amount_samples": duplicate_amount_samples,
        "dates": normalized_dates,
        "references": text_signals["references"],
    }

    return {
        "df": merged_df,
        "pages": pages,
        "full_text": full_text,
        "signals": signals,
        "normalization_report": norm_report,
        "ml_analysis": ml_analysis,
        "benford_analysis": benford_analysis,
        "categorization_summary": categorization_summary,
        "table_preview": {
            "columns": ["Row #"] + preview_cols,
            "rows": preview_rows,
            "total_rows": row_count,
            "matched_rows": row_count,
            "start_row": 1 if preview_rows else 0,
            "end_row": len(preview_rows),
            "max_rows_per_view": MAX_PREVIEW_ROWS,
            "truncated": row_count > len(preview_rows),
        },
        "tabular_stats": {
            "row_count": row_count,
            "column_count": col_count,
            "columns": col_names[:30],
            "sheet_names": sheet_names,
            "missing_cells": missing_cells,
            "duplicate_rows": duplicate_rows,
        },
    }


def _extract_financial_signals(full_text: str) -> dict:
    """Parse monetary amounts, dates, and accounting references from document text."""
    amount_matches = re.findall(
        r"(?:USD|\$|EUR|€|GBP|£|INR|₹)\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)",
        full_text,
        flags=re.IGNORECASE,
    )
    amounts = []
    for raw_val in amount_matches:
        try:
            numeric = float(raw_val.replace(",", ""))
            if numeric > 0:
                amounts.append(round(numeric, 2))
        except ValueError:
            continue

    date_matches = re.findall(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
        full_text,
        flags=re.IGNORECASE,
    )
    ref_matches = re.findall(
        r"\b(?:INV|PO|REF|TXN|ACCT|BILL)[-#:\s]*[A-Z0-9]{3,16}\b",
        full_text,
        flags=re.IGNORECASE,
    )

    unique_dates = list(dict.fromkeys(d.strip() for d in date_matches))[:25]
    unique_refs = list(dict.fromkeys(r.strip().upper() for r in ref_matches))[:25]

    return {
        "amounts": amounts,
        "amount_count": len(amounts),
        "total_amount": round(sum(amounts), 2) if amounts else 0.0,
        "max_amount": max(amounts) if amounts else 0.0,
        "dates": unique_dates,
        "references": unique_refs,
    }


def _evaluate_audit_risk(
    pages: list[dict],
    signals: dict,
    doc_type: str,
    file_format: str = "PDF",
    tabular_stats: dict | None = None,
    norm_report: dict | None = None,
    ml_analysis: dict | None = None,
    benford_analysis: dict | None = None,
    categorization_summary: dict | None = None,
) -> tuple[int, str, list[dict]]:
    """Run deterministic forensic accounting heuristics, ML anomaly scoring, and Benford's Law checks."""
    flags: list[dict] = []
    score = 8  # Baseline nominal audit score

    total_chars = sum(p["char_count"] for p in pages)
    amounts = signals["amounts"]

    if file_format == "PDF" and total_chars == 0:
        flags.append(
            {
                "severity": "High",
                "title": "Unreadable or Scanned PDF",
                "detail": "No extractable text layer was detected. This PDF may be a scanned image requiring OCR verification.",
            }
        )
        score += 55

    if tabular_stats is not None:
        if tabular_stats["row_count"] == 0:
            flags.append(
                {
                    "severity": "High",
                    "title": "Empty Tabular Dataset",
                    "detail": f"Uploaded {file_format} file contains zero populated data rows.",
                }
            )
            score += 50
        if tabular_stats["duplicate_rows"] > 0:
            flags.append(
                {
                    "severity": "High",
                    "title": "Duplicate Spreadsheet Rows",
                    "detail": f"Detected {tabular_stats['duplicate_rows']} exact duplicate row(s) in the uploaded {file_format} file.",
                }
            )
            score += 24
        if tabular_stats["missing_cells"] > 0:
            flags.append(
                {
                    "severity": "Medium" if tabular_stats["missing_cells"] >= 5 else "Low",
                    "title": "Missing Field Values",
                    "detail": f"Found {tabular_stats['missing_cells']} blank/missing cell(s) across {tabular_stats['row_count']} row(s).",
                }
            )
            score += 14 if tabular_stats["missing_cells"] >= 5 else 7

    if norm_report:
        if norm_report.get("invalid_date_cells", 0) > 0:
            flags.append(
                {
                    "severity": "Medium",
                    "title": "Unparseable Date Formatting",
                    "detail": f"Pandas normalization flagged {norm_report['invalid_date_cells']} invalid date cell(s) that could not be standardized to YYYY-MM-DD.",
                }
            )
            score += 14
        if norm_report.get("invalid_currency_cells", 0) > 0:
            flags.append(
                {
                    "severity": "Medium",
                    "title": "Malformed Currency Entries",
                    "detail": f"Pandas normalization flagged {norm_report['invalid_currency_cells']} non-numeric cell(s) inside currency column(s).",
                }
            )
            score += 14

    high_value_count = signals.get("high_value_count")
    if high_value_count is None:
        high_value_amounts = [amt for amt in amounts if amt >= 10000]
        high_value_count = len(high_value_amounts)
    if high_value_count > 0:
        max_amt = signals.get("max_amount", 0.0)
        flags.append(
            {
                "severity": "Medium",
                "title": "High-Value Monetary Entry",
                "detail": f"Detected {high_value_count} amount(s) >= $10,000 (largest: ${max_amt:,.2f}).",
            }
        )
        score += 20

    near_threshold_count = signals.get("near_threshold_count")
    if near_threshold_count is None:
        near_threshold_count = sum(
            1 for amt in amounts if (4500 <= amt < 5000) or (9000 <= amt < 10000)
        )
    if near_threshold_count >= 2:
        flags.append(
            {
                "severity": "High",
                "title": "Potential Threshold Splitting",
                "detail": f"Found {near_threshold_count} amounts clustered just below standard $5,000 / $10,000 approval thresholds.",
            }
        )
        score += 28

    duplicate_amounts = signals.get("duplicate_amount_samples")
    if duplicate_amounts is None:
        amount_counts = Counter(amounts)
        duplicate_amounts = sorted(
            [amt for amt, count in amount_counts.items() if count >= 2 and amt >= 100],
            reverse=True,
        )[:3]
    if duplicate_amounts:
        sample = ", ".join(f"${amt:,.2f}" for amt in duplicate_amounts[:3])
        flags.append(
            {
                "severity": "Medium",
                "title": "Repeated Exact Monetary Amounts",
                "detail": f"Identical amounts >= $100 appear multiple times ({sample}); verify against duplicate billing.",
            }
        )
        score += 18

    round_thousands_count = signals.get("round_thousands_count")
    if round_thousands_count is None:
        round_thousands_count = sum(1 for amt in amounts if amt >= 1000 and amt % 1000 == 0)
    if round_thousands_count >= 2:
        flags.append(
            {
                "severity": "Low",
                "title": "Round-Number Journal / Invoice Amounts",
                "detail": f"Detected {round_thousands_count} exact thousand-dollar figures, which warrant supporting receipt checks.",
            }
        )
        score += 10

    if doc_type == "Invoice" and total_chars > 0 and not signals["references"]:
        flags.append(
            {
                "severity": "Medium",
                "title": "Missing Standard Invoice / PO Reference",
                "detail": "Document classified as Invoice but no standard INV/PO/REF identifier pattern was detected.",
            }
        )
        score += 15

    if ml_analysis and ml_analysis.get("status") == "completed":
        flagged_cnt = int(ml_analysis.get("flagged_rows_count", 0))
        flagged_pct = float(ml_analysis.get("flagged_rate_pct", 0.0))
        max_ml = float(ml_analysis.get("max_risk_score", 0.0))
        model_label = ml_analysis.get("model_used", "ML Model")
        if flagged_cnt > 0:
            sev = "High" if (flagged_pct >= 5.0 or max_ml >= 85.0) else "Medium"
            top_hit = (ml_analysis.get("top_flagged_rows") or [{}])[0]
            hit_desc = (
                f" Top hit: Row {top_hit.get('row_number')} (${top_hit.get('amount', 0):,.2f}, "
                f"{top_hit.get('risk_score_pct', 0)}% — {', '.join(top_hit.get('reasons', [])[:2])})."
                if top_hit
                else ""
            )
            flags.insert(
                0,
                {
                    "severity": sev,
                    "title": f"ML Model Flagged Anomalies ({model_label})",
                    "detail": (
                        f"Scored {ml_analysis['total_scored_rows']:,} row(s): {flagged_cnt:,} row(s) "
                        f"({flagged_pct}%) exceeded calibrated threshold {ml_analysis['threshold']}.{hit_desc}"
                    ),
                },
            )
            score += 24 if sev == "High" else 14

        fchecks = ml_analysis.get("forensic_checks") or {}
        if fchecks.get("split_payments", 0) > 0:
            flags.append(
                {
                    "severity": "High",
                    "title": "Split-Payment Structuring Detected",
                    "detail": (
                        f"{fchecks['split_payments']} ledger entry(s) were split to the same counterparty within short windows "
                        f"just below $5,000 / $10,000 / $25,000 approval thresholds."
                    ),
                }
            )
            score += 18
        if fchecks.get("statistical_outliers", 0) > 0:
            flags.append(
                {
                    "severity": "Medium",
                    "title": "Vendor Spend Spikes & Statistical Outliers",
                    "detail": (
                        f"{fchecks['statistical_outliers']} entry(s) exceeded 3x historical vendor baseline or Z >= 2.8 statistical outlier bounds."
                    ),
                }
            )
            score += 10
        if fchecks.get("timing_anomalies", 0) > 0:
            t_cnt = int(fchecks["timing_anomalies"])
            flags.append(
                {
                    "severity": "Medium" if t_cnt >= 3 else "Low",
                    "title": "Off-Hours / Weekend Posting Anomalies",
                    "detail": f"Detected {t_cnt} transaction(s) posted on weekends or outside normal business hours (late night).",
                }
            )
            score += 8 if t_cnt >= 3 else 4

    if benford_analysis and benford_analysis.get("status") == "completed":
        conformity = benford_analysis.get("conformity", "")
        if "Nonconforming" in conformity:
            flags.append(
                {
                    "severity": "Medium",
                    "title": "Benford's Law First-Digit Deviation",
                    "detail": (
                        f"Empirical leading digits deviate from Benford's Law "
                        f"(MAD={benford_analysis['mad']}, Chi-Square={benford_analysis['chi_square']}, "
                        f"n={benford_analysis['sample_size']:,})."
                    ),
                }
            )
            score += 12

    if categorization_summary and categorization_summary.get("low_confidence_rows", 0) > 0:
        low_cnt = int(categorization_summary["low_confidence_rows"])
        flags.append(
            {
                "severity": "Low",
                "title": "Low-Confidence AI Categorization Entries",
                "detail": (
                    f"{low_cnt:,} transaction(s) fell below calibrated Chart of Accounts confidence threshold "
                    f"({categorization_summary.get('confidence_threshold_pct', 57.1)}%) and warrant accountant verification."
                ),
            }
        )
        score += 4

    if not flags:
        flags.append(
            {
                "severity": "Low",
                "title": "No Immediate Heuristic Anomalies",
                "detail": "Document parsed cleanly with no duplicate high-value or threshold-splitting indicators.",
            }
        )

    bounded_score = max(0, min(100, score))
    if bounded_score >= 60:
        level = "High"
    elif bounded_score >= 30:
        level = "Medium"
    else:
        level = "Low"

    return bounded_score, level, flags


def _serialize_document_summary(doc: dict) -> dict:
    """Return document metadata without the full page/table payload for list views."""
    ml_info = doc.get("ml_analysis")
    return {
        "id": doc["id"],
        "filename": doc["filename"],
        "file_format": doc.get("file_format", "PDF"),
        "doc_type": doc["doc_type"],
        "size_bytes": doc["size_bytes"],
        "page_count": doc["page_count"],
        "word_count": doc["word_count"],
        "tabular_stats": doc.get("tabular_stats"),
        "normalization_report": doc.get("normalization_report"),
        "ml_summary": (
            {
                "model_used": ml_info.get("model_used"),
                "flagged_rows_count": ml_info.get("flagged_rows_count"),
                "flagged_rate_pct": ml_info.get("flagged_rate_pct"),
                "max_risk_score": ml_info.get("max_risk_score"),
            }
            if ml_info
            else None
        ),
        "uploaded_at": doc["uploaded_at"],
        "risk_score": doc["risk_score"],
        "risk_level": doc["risk_level"],
        "flags": doc["flags"],
        "signals": {
            "amount_count": doc["signals"]["amount_count"],
            "total_amount": doc["signals"]["total_amount"],
            "max_amount": doc["signals"]["max_amount"],
            "dates": doc["signals"]["dates"],
            "references": doc["signals"]["references"],
            "sample_amounts": doc["signals"]["amounts"][:15],
        },
        "review_status": doc["review_status"],
        "reviewer_notes": doc["reviewer_notes"],
        "item_reviews": doc.get("item_reviews") or {},
        "audit_trail": doc["audit_trail"],
        "ai_analysis": doc.get("ai_analysis"),
        "preview_text": doc["preview_text"],
    }


def _compute_dashboard_summary(docs: dict[str, dict]) -> dict:
    """Compute aggregate KPIs and breakdowns across all uploaded financial files."""
    doc_list = list(docs.values())
    total_docs = len(doc_list)
    total_pages = sum(d["page_count"] for d in doc_list)
    total_rows = sum((d.get("tabular_stats") or {}).get("row_count", 0) for d in doc_list)
    total_detected_value = round(sum(d["signals"]["total_amount"] for d in doc_list), 2)

    risk_counts = {"High": 0, "Medium": 0, "Low": 0}
    doc_type_counts: dict[str, int] = {}
    format_counts: dict[str, int] = {}
    review_counts = {status: 0 for status in ALLOWED_REVIEW_STATUSES}

    for d in doc_list:
        risk_counts[d["risk_level"]] = risk_counts.get(d["risk_level"], 0) + 1
        doc_type_counts[d["doc_type"]] = doc_type_counts.get(d["doc_type"], 0) + 1
        fmt = d.get("file_format", "PDF")
        format_counts[fmt] = format_counts.get(fmt, 0) + 1
        review_counts[d["review_status"]] = review_counts.get(d["review_status"], 0) + 1

    flagged_docs = risk_counts["High"] + risk_counts["Medium"]
    avg_risk = round(sum(d["risk_score"] for d in doc_list) / total_docs, 1) if total_docs else 0.0

    def _effective_doc_risk(d: dict) -> float:
        status = d.get("review_status")
        if status == "Verified/Approved":
            return 0.0
        if status == "Confirmed Issue":
            return 100.0
        return float(d.get("risk_score") or 0.0)

    if total_docs == 0:
        audit_risk_score = 0
    else:
        audit_risk_score = max(
            0, min(100, round(sum(_effective_doc_risk(d) for d in doc_list) / total_docs))
        )
    readiness_score = 100 - audit_risk_score

    # Chart.js datasets for PRD 4.4 visual charts: Cash Flow, Expense Distribution, Unresolved Risk Items
    cash_flow_labels: list[str] = []
    cash_inflows: list[float] = []
    cash_outflows: list[float] = []
    expense_dist: dict[str, float] = {}
    unresolved_risk_counts = {"High": 0, "Medium": 0, "Low": 0}
    unresolved_flagged_rows = 0

    for d in sorted(doc_list, key=lambda item: item.get("uploaded_at", "")):
        is_resolved = d.get("review_status") == "Verified/Approved"
        if not is_resolved:
            rlvl = d.get("risk_level", "Low")
            if rlvl in unresolved_risk_counts:
                unresolved_risk_counts[rlvl] += 1
            ml_info = d.get("ml_analysis") or {}
            unresolved_flagged_rows += int(ml_info.get("flagged_rows_count") or 0)

        doc_inflow = 0.0
        doc_outflow = 0.0
        coa = d.get("categorization_summary") or {}
        cat_rows = coa.get("category_breakdown") or []
        if cat_rows:
            for item in cat_rows:
                cname = str(item.get("category") or "Other")
                amt = float(item.get("total_amount") or 0.0)
                if amt <= 0:
                    continue
                if any(k in cname.lower() for k in ("revenue", "sales", "income", "deposit", "refund", "credit")):
                    doc_inflow += amt
                else:
                    doc_outflow += amt
                    expense_dist[cname] = round(expense_dist.get(cname, 0.0) + amt, 2)
        else:
            amt = float((d.get("signals") or {}).get("total_amount") or 0.0)
            dtype = d.get("doc_type") or "Other"
            if dtype in {"Bank Statement", "Financial Report"}:
                doc_inflow += amt
            else:
                doc_outflow += amt
                if amt > 0:
                    expense_dist[dtype] = round(expense_dist.get(dtype, 0.0) + amt, 2)

        if doc_inflow > 0 or doc_outflow > 0:
            short_name = d.get("filename", "Doc")
            if len(short_name) > 22:
                short_name = short_name[:19] + "..."
            cash_flow_labels.append(short_name)
            cash_inflows.append(round(doc_inflow, 2))
            cash_outflows.append(round(doc_outflow, 2))

    sorted_expenses = sorted(expense_dist.items(), key=lambda x: x[1], reverse=True)[:8]

    return {
        "total_documents": total_docs,
        "total_pages": total_pages,
        "total_rows": total_rows,
        "flagged_documents": flagged_docs,
        "avg_risk_score": avg_risk,
        "audit_risk_score": audit_risk_score,
        "audit_readiness_score": readiness_score,
        "total_detected_value": total_detected_value,
        "risk_breakdown": risk_counts,
        "doc_type_breakdown": doc_type_counts,
        "format_breakdown": format_counts,
        "review_status_breakdown": review_counts,
        "available_models": available_models(),
        "chart_data": {
            "cash_flow": {
                "labels": cash_flow_labels[-10:],
                "inflows": cash_inflows[-10:],
                "outflows": cash_outflows[-10:],
            },
            "expense_distribution": {
                "labels": [k for k, _ in sorted_expenses],
                "values": [v for _, v in sorted_expenses],
            },
            "unresolved_risk_items": {
                "labels": ["High Risk", "Medium Risk", "Low Risk"],
                "values": [
                    unresolved_risk_counts["High"],
                    unresolved_risk_counts["Medium"],
                    unresolved_risk_counts["Low"],
                ],
                "unresolved_flagged_rows": unresolved_flagged_rows,
            },
        },
    }


def _get_document_dataframe(doc: dict) -> pd.DataFrame | None:
    """Load and cache the full Pandas DataFrame for a stored CSV/XLSX document."""
    file_format = (doc.get("file_format") or "PDF").upper()
    if file_format not in {"CSV", "XLSX"}:
        return None

    stored_filename = doc.get("stored_filename") or (
        f"{doc['id']}_{secure_filename(doc.get('filename') or 'document')}" if doc.get("filename") else ""
    )
    cache_key = _df_cache_key(doc["id"], stored_filename)
    with _DF_CACHE_LOCK:
        cached = _DF_CACHE.get(cache_key)
        if cached is not None:
            return cached

    stored_path = _safe_stored_path(stored_filename)
    if not _restore_stored_file(doc, stored_path):
        return None

    with open(stored_path, "rb") as handle:
        file_bytes = handle.read()

    merged_df, _, _ = _load_normalized_tabular_frames(file_bytes, file_format)
    merged_df, _ = categorize_tabular_transactions(merged_df)
    if not merged_df.empty and "AI_Risk_Score" not in merged_df.columns:
        merged_df, _ = score_and_annotate_tabular(merged_df)

    with _DF_CACHE_LOCK:
        if len(_DF_CACHE) >= 4:
            oldest_key = next(iter(_DF_CACHE))
            _DF_CACHE.pop(oldest_key, None)
        _DF_CACHE[cache_key] = merged_df
    return merged_df


def _pick_first_df_col(df: pd.DataFrame, hints: tuple[str, ...]) -> str | None:
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    for h in hints:
        if h in lower_map:
            return lower_map[h]
    for h in hints:
        for low, orig in lower_map.items():
            if h in low:
                return orig
    return None


def _get_document_risky_items(doc: dict, limit: int = MAX_LINE_REVIEW_ITEMS) -> tuple[list[dict], int]:
    """Return all AI-marked risky lines (tabular High/Medium rows or PDF High/Medium flags) for human review."""
    fmt = (doc.get("file_format") or "PDF").upper()
    item_reviews = doc.get("item_reviews") or {}
    ml_info = doc.get("ml_analysis") or {}

    if fmt in {"CSV", "XLSX"}:
        top_by_row = {
            int(r.get("row_number", 0)): r
            for r in (ml_info.get("top_flagged_rows") or [])
            if r.get("row_number")
        }
        items: list[dict] = []
        total_risky = 0
        df = _get_document_dataframe(doc)
        if df is not None and not df.empty and "AI_Risk_Tier" in df.columns:
            tiers = df["AI_Risk_Tier"].astype("string").fillna("Low")
            scores = pd.to_numeric(df.get("AI_Risk_Score"), errors="coerce").fillna(0)
            risk_mask = tiers.isin(["High", "Medium"]) | (scores >= 30)
            total_risky = int(risk_mask.sum())
            if total_risky > 0:
                risky_indices = list(df.index[risk_mask])
                risky_indices.sort(key=lambda idx: (-float(scores.loc[idx]), int(idx)))
                entity_col = _pick_first_df_col(df, ("entity", "company", "account_name", "customer", "department", "sheet"))
                party_col = _pick_first_df_col(df, ("vendor", "counterparty", "merchant", "payee", "nameorig", "namedest"))
                cat_col = _pick_first_df_col(df, ("ai_category", "category", "type", "account_type"))
                amt_col = _pick_first_df_col(df, ("amount", "debit", "credit", "total", "value"))

                for idx in risky_indices[:limit]:
                    row_num = int(idx) + 1
                    top_match = top_by_row.get(row_num)
                    reasons_raw = str(df.at[idx, "AI_Flag_Reasons"]) if "AI_Flag_Reasons" in df.columns else ""
                    reasons = (
                        top_match.get("reasons")
                        if top_match and top_match.get("reasons")
                        else [s.strip() for s in reasons_raw.split(";") if s.strip()] or ["Elevated AI risk score"]
                    )
                    amt_val = 0.0
                    if top_match is not None:
                        amt_val = float(top_match.get("amount", 0.0) or 0.0)
                    elif amt_col:
                        parsed_amt = pd.to_numeric(df.at[idx, amt_col], errors="coerce")
                        amt_val = float(parsed_amt) if pd.notna(parsed_amt) else 0.0
                    item_key = f"row:{row_num}"
                    items.append(
                        {
                            "item_key": item_key,
                            "kind": "row",
                            "row_number": row_num,
                            "entity": (top_match.get("entity") if top_match else (str(df.at[idx, entity_col])[:48] if entity_col else "—")),
                            "counterparty": (top_match.get("counterparty") if top_match else (str(df.at[idx, party_col])[:48] if party_col else "—")),
                            "category": (top_match.get("category") if top_match else (str(df.at[idx, cat_col])[:32] if cat_col else "—")),
                            "amount": round(amt_val, 2),
                            "risk_score_100": int(round(float(scores.loc[idx]))),
                            "risk_tier": str(tiers.loc[idx]),
                            "reasons": reasons,
                            "review": item_reviews.get(item_key),
                        }
                    )
                return items, total_risky

        # Fallback if DataFrame could not be loaded from disk
        for r in (ml_info.get("top_flagged_rows") or []):
            tier = str(r.get("risk_tier") or ("High" if r.get("flagged") else "Low"))
            score100 = int(r.get("risk_score_100") or 0)
            if tier in {"High", "Medium"} or r.get("flagged") or score100 >= 30:
                row_num = int(r.get("row_number", 0))
                item_key = f"row:{row_num}"
                items.append(
                    {
                        "item_key": item_key,
                        "kind": "row",
                        "row_number": row_num,
                        "entity": r.get("entity", "—"),
                        "counterparty": r.get("counterparty", "—"),
                        "category": r.get("category", "—"),
                        "amount": round(float(r.get("amount", 0.0) or 0.0), 2),
                        "risk_score_100": score100,
                        "risk_tier": tier,
                        "reasons": r.get("reasons") or ["Flagged by ML model"],
                        "review": item_reviews.get(item_key),
                    }
                )
        if items:
            return items[:limit], len(items)

    # PDF documents (or tabular files with only document-level flags)
    flag_items: list[dict] = []
    for idx, flag in enumerate(doc.get("flags") or []):
        sev = str(flag.get("severity") or "Low")
        title = str(flag.get("title") or "")
        if sev not in {"High", "Medium"} or title == "No Immediate Heuristic Anomalies":
            continue
        item_key = f"flag:{idx}"
        flag_items.append(
            {
                "item_key": item_key,
                "kind": "flag",
                "flag_index": idx,
                "title": title,
                "detail": str(flag.get("detail") or ""),
                "risk_score_100": 85 if sev == "High" else 55,
                "risk_tier": sev,
                "reasons": [str(flag.get("detail") or "")],
                "review": item_reviews.get(item_key),
            }
        )
    return flag_items[:limit], len(flag_items)


def _attach_review_payload(doc: dict) -> dict:
    """Return a copy of `doc` enriched with live `risky_items` and `review_progress`."""
    enriched = dict(doc)
    enriched["item_reviews"] = dict(doc.get("item_reviews") or {})
    items, total_risky = _get_document_risky_items(doc)
    item_reviews = enriched["item_reviews"]
    reviewed_count = sum(1 for it in items if it["item_key"] in item_reviews)
    enriched["risky_items"] = items
    enriched["total_risky_items_count"] = total_risky
    enriched["review_progress"] = {
        "reviewed": reviewed_count,
        "total": len(items),
        "all_reviewed": reviewed_count >= len(items),
    }
    return enriched


def _filter_dataframe(df: pd.DataFrame, query_text: str) -> pd.DataFrame:
    """Filter a DataFrame using compound `AND` expressions or plain substring search."""
    if df.empty or not query_text:
        return df

    q = query_text.strip()
    if not q:
        return df

    # Support compound queries such as "category=es_food AND amount>500"
    and_parts = [part.strip() for part in re.split(r"\s+AND\s+", q, flags=re.IGNORECASE) if part.strip()]
    if len(and_parts) > 1:
        subset = df
        for part in and_parts:
            subset = _filter_dataframe(subset, part)
            if subset.empty:
                break
        return subset

    col_lookup = {col.lower(): col for col in df.columns}
    op_match = re.fullmatch(r"([A-Za-z0-9_ .-]+?)\s*(>=|<=|!=|=|:|>|<)\s*(.+)", q)
    if op_match:
        col_token, op, raw_val = op_match.groups()
        col_name = col_lookup.get(col_token.strip().lower())
        if col_name:
            val_clean = raw_val.strip().strip("'\"")
            series = df[col_name]
            if op in (">", ">=", "<", "<="):
                try:
                    num_target = float(val_clean.replace(",", ""))
                    num_series = pd.to_numeric(series, errors="coerce")
                    if op == ">":
                        return df[num_series > num_target]
                    if op == ">=":
                        return df[num_series >= num_target]
                    if op == "<":
                        return df[num_series < num_target]
                    return df[num_series <= num_target]
                except ValueError:
                    pass
            str_series = series.astype("string").fillna("").str.strip().str.strip("'\"")
            if op == "!=":
                return df[str_series.str.lower() != val_clean.lower()]
            if op == "=":
                return df[str_series.str.lower() == val_clean.lower()]
            return df[str_series.str.lower().str.contains(val_clean.lower(), regex=False, na=False)]

    # Plain substring match across all columns (vectorized column-wise OR)
    needle = q.lower()
    mask = pd.Series(False, index=df.index)
    for col in df.columns:
        col_match = df[col].astype("string").fillna("").str.lower().str.contains(needle, regex=False, na=False)
        mask = mask | col_match
    return df[mask]


def _ensure_full_tabular_profile(doc: dict, docs: dict[str, dict]) -> bool:
    """Upgrade an already-uploaded CSV/XLSX or PDF doc with latest normalization, ML/Benford, & RAG optimization."""
    file_format = (doc.get("file_format") or "PDF").upper()
    if file_format == "PDF":
        if doc.get("pdf_version", 0) >= PDF_ANALYSIS_VERSION and bool(doc.get("rag_chunks")):
            return False

        stored_path = _safe_stored_path(doc.get("stored_filename", ""))
        _restore_stored_file(doc, stored_path)
        if stored_path and os.path.exists(stored_path):
            with open(stored_path, "rb") as handle:
                raw_pages = _extract_pdf_pages(handle.read())
        else:
            raw_pages = [p for p in (doc.get("pages") or []) if p.get("page", 1) != 0]

        if not raw_pages:
            return False

        pdf_opt = _optimize_pdf_from_pages(raw_pages)
        physical_pages = [p for p in pdf_opt["pages"] if p.get("page", 0) > 0]
        doc["pages"] = pdf_opt["pages"]
        doc["page_count"] = len(physical_pages) or len(pdf_opt["pages"])
        doc["word_count"] = sum(p["word_count"] for p in physical_pages)
        doc["signals"] = pdf_opt["signals"]
        doc["benford_analysis"] = pdf_opt["benford_analysis"]
        doc["rag_chunks"] = pdf_opt["rag_chunks"]
        doc["pdf_version"] = PDF_ANALYSIS_VERSION
        doc["preview_text"] = (
            (pdf_opt["full_text"][:450] + "...") if len(pdf_opt["full_text"]) > 450 else pdf_opt["full_text"]
        )
        risk_score, risk_level, flags = _evaluate_audit_risk(
            pages=doc["pages"],
            signals=doc["signals"],
            doc_type=doc["doc_type"],
            file_format="PDF",
            benford_analysis=doc["benford_analysis"],
        )
        doc["risk_score"] = risk_score
        doc["risk_level"] = risk_level
        doc["flags"] = flags
        docs[doc["id"]] = doc
        return True

    if file_format not in {"CSV", "XLSX"}:
        return False
    pages = doc.get("pages") or []
    has_profile = bool(pages and "[Column Statistics - Full Dataset]" in (pages[0].get("text") or ""))
    has_norm = bool(doc.get("normalization_report"))
    has_v2 = (
        doc.get("analysis_version", 0) >= TABULAR_ANALYSIS_VERSION
        and bool(doc.get("ml_analysis"))
        and bool(doc.get("benford_analysis"))
        and bool(doc.get("categorization_summary"))
    )
    if has_profile and has_norm and has_v2:
        return False

    stored_path = _safe_stored_path(doc.get("stored_filename", ""))
    _restore_stored_file(doc, stored_path)
    if not stored_path or not os.path.exists(stored_path):
        return False

    with open(stored_path, "rb") as handle:
        file_bytes = handle.read()

    parsed = _extract_tabular_content(file_bytes, file_format)
    cache_key = _df_cache_key(doc["id"], doc.get("stored_filename", ""))
    with _DF_CACHE_LOCK:
        if len(_DF_CACHE) >= 4:
            _DF_CACHE.pop(next(iter(_DF_CACHE)), None)
        _DF_CACHE[cache_key] = parsed["df"]

    doc["pages"] = parsed["pages"]
    doc["page_count"] = len(parsed["pages"])
    doc["word_count"] = sum(p["word_count"] for p in parsed["pages"])
    doc["tabular_stats"] = parsed["tabular_stats"]
    doc["table_preview"] = parsed["table_preview"]
    doc["signals"] = parsed["signals"]
    doc["normalization_report"] = parsed["normalization_report"]
    doc["ml_analysis"] = parsed["ml_analysis"]
    doc["benford_analysis"] = parsed["benford_analysis"]
    doc["categorization_summary"] = parsed["categorization_summary"]
    doc["analysis_version"] = TABULAR_ANALYSIS_VERSION
    risk_score, risk_level, flags = _evaluate_audit_risk(
        pages=doc["pages"],
        signals=doc["signals"],
        doc_type=doc["doc_type"],
        file_format=file_format,
        tabular_stats=doc["tabular_stats"],
        norm_report=doc["normalization_report"],
        ml_analysis=doc["ml_analysis"],
        benford_analysis=doc["benford_analysis"],
        categorization_summary=doc["categorization_summary"],
    )
    doc["risk_score"] = risk_score
    doc["risk_level"] = risk_level
    doc["flags"] = flags
    docs[doc["id"]] = doc
    return True


def _extract_row_numbers_from_question(question: str) -> list[int]:
    """Extract explicit 1-based row numbers or small ranges mentioned in an audit question."""
    q_lower = question.lower()
    found: list[int] = []

    for start_s, end_s in re.findall(r"\brows?\s*#?\s*(\d{1,6})\s*(?:-|to)\s*(\d{1,6})\b", q_lower):
        start_n, end_n = int(start_s), int(end_s)
        if 1 <= start_n <= end_n and end_n - start_n <= 8:
            found.extend(range(start_n, end_n + 1))

    for num_s in re.findall(r"(?:\brows?|\blines?|#)\s*#?\s*(\d{1,6})\b", q_lower):
        found.append(int(num_s))

    for num_s in re.findall(r"\brows?\s+\d{1,6}(?:\s*(?:,|and)\s*#?(\d{1,6}))+", q_lower):
        if num_s:
            found.append(int(num_s))

    return list(dict.fromkeys(n for n in found if n >= 1))


def _query_dataframe_for_question(doc: dict, question: str) -> dict | None:
    """Compute exact full-dataset aggregations, row comparisons, top rows, or filtered slices."""
    df = _get_document_dataframe(doc)
    if df is None or df.empty:
        return None

    lines = [f"[Live Full-Dataset Computation across all {len(df):,} rows of {doc['filename']}]"]
    q_lower = question.lower()
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    ml_info = doc.get("ml_analysis") or {}

    # 0. Explicit Row Lookups & Behavioral Comparison (e.g. "Why was row 23 flagged and row 4 not flagged?")
    requested_rows = [r for r in _extract_row_numbers_from_question(question) if r <= len(df)][:6]
    if requested_rows:
        flagged_lookup = {
            int(tr["row_number"]): tr
            for tr in (ml_info.get("top_flagged_rows") or [])
            if isinstance(tr, dict) and tr.get("row_number") is not None
        }
        threshold_val = ml_info.get("threshold")
        threshold_pct = round(float(threshold_val) * 100.0, 2) if isinstance(threshold_val, (int, float)) else None
        entity_col = next(
            (c for c in df.columns if any(h in c.lower() for h in ("vendor", "counterparty", "merchant", "party", "entity", "name", "description"))),
            None,
        )
        date_col = next((c for c in df.columns if any(h in c.lower() for h in ("date", "time", "timestamp"))), None)
        acct_col = next((c for c in df.columns if any(h in c.lower() for h in ("category", "account", "type", "ai_category"))), None)
        amt_cols = [
            c for c in num_cols if any(h in c.lower() for h in ("amount", "debit", "credit", "total", "value"))
        ] or num_cols[:2]

        parsed_dates = pd.to_datetime(df[date_col], errors="coerce") if date_col else None
        lines.append(f"\nRequested Row Details (matched in {doc['filename']}, total {len(df):,} rows):")
        for r_num in requested_rows:
            r_idx = r_num - 1
            row_obj = df.iloc[r_idx]
            pairs = []
            for col in df.columns[:10]:
                val = row_obj[col]
                if pd.isna(val) or str(val).strip() == "":
                    continue
                sval = str(val).strip()
                pairs.append(f"{col}={sval[:45]}")
            lines.append(f"- Row {r_num}: " + " | ".join(pairs))

            ml_rec = flagged_lookup.get(r_num)
            if ml_rec:
                lines.append(
                    f"  ML Status: FLAGGED | risk={ml_rec['risk_score_pct']}% "
                    f"(threshold={threshold_pct}%) | reasons={'; '.join(ml_rec['reasons'])}"
                )
            elif ml_info.get("status") == "completed":
                status_note = (
                    f"NOT FLAGGED (below threshold {threshold_pct}%)"
                    if ml_info.get("flagged_rows_count", 0) <= len(flagged_lookup)
                    else f"Not in top {len(flagged_lookup)} flagged rows (threshold={threshold_pct}%)"
                )
                lines.append(f"  ML Status: {status_note}")

            # Causal past-only context before this row (explains why earlier vs later identical rows score differently)
            context_bits = []
            if entity_col and not pd.isna(row_obj[entity_col]):
                ent_val = str(row_obj[entity_col]).strip()
                prior_ent_mask = (df[entity_col].astype(str).str.strip() == ent_val)
                if parsed_dates is not None and pd.notna(parsed_dates.iloc[r_idx]):
                    r_dt = parsed_dates.iloc[r_idx]
                    prior_ent_mask = prior_ent_mask & ((parsed_dates < r_dt) | ((parsed_dates == r_dt) & (df.index < r_idx)))
                else:
                    prior_ent_mask = prior_ent_mask & (df.index < r_idx)
                prior_ent_cnt = int(prior_ent_mask.sum())
                total_ent_cnt = int((df[entity_col].astype(str).str.strip() == ent_val).sum())
                context_bits.append(f"prior '{ent_val}' tx={prior_ent_cnt} (all={total_ent_cnt})")

            if acct_col and not pd.isna(row_obj[acct_col]):
                acct_val = str(row_obj[acct_col]).strip()
                prior_acct_mask = (df[acct_col].astype(str).str.strip() == acct_val)
                if parsed_dates is not None and pd.notna(parsed_dates.iloc[r_idx]):
                    r_dt = parsed_dates.iloc[r_idx]
                    prior_acct_mask = prior_acct_mask & ((parsed_dates < r_dt) | ((parsed_dates == r_dt) & (df.index < r_idx)))
                else:
                    prior_acct_mask = prior_acct_mask & (df.index < r_idx)
                context_bits.append(f"prior '{acct_val}' tx={int(prior_acct_mask.sum())}")

            if amt_cols:
                a_col = next((c for c in amt_cols if float(pd.to_numeric(row_obj[c], errors="coerce") or 0) > 0), amt_cols[0])
                r_amt = float(pd.to_numeric(row_obj[a_col], errors="coerce") or 0)
                if r_amt > 0:
                    dup_amt_cnt = int((pd.to_numeric(df[a_col], errors="coerce").fillna(0) == r_amt).sum())
                    context_bits.append(f"exact ${r_amt:,.2f} count={dup_amt_cnt}")
            if context_bits:
                lines.append("  Causal History Note (past-only features change over time): " + ", ".join(context_bits))

    # 0b. Quarterly / Period Spend Jump Analysis (e.g. "Which vendors saw the largest expense jump in Q3?")
    found_period_jumps = False
    if any(k in q_lower for k in ("jump", "spike", "quarter", "q1", "q2", "q3", "q4", "month", "trend", "increase")):
        date_col = next((c for c in df.columns if any(h in c.lower() for h in ("date", "posted", "time", "timestamp"))), None)
        vendor_col = next(
            (c for c in df.columns if any(h in c.lower() for h in ("vendor", "counterparty", "merchant", "payee", "party", "entity"))),
            None,
        )
        if date_col and vendor_col:
            dt_series = pd.to_datetime(df[date_col], errors="coerce")
            amts = extract_transaction_amounts(df)
            valid_mask = dt_series.notna() & (amts > 0)
            if valid_mask.any():
                tmp = pd.DataFrame({
                    "vendor": df.loc[valid_mask, vendor_col].astype(str).str.strip(),
                    "quarter": dt_series.loc[valid_mask].dt.to_period("Q").astype(str),
                    "amount": amts.loc[valid_mask],
                })
                piv = tmp.pivot_table(index="vendor", columns="quarter", values="amount", aggfunc="sum", fill_value=0.0)
                q_cols = sorted(piv.columns.tolist())
                target_q_match = re.search(r"\bq([1-4])\b", q_lower)
                if len(q_cols) >= 2:
                    t_idx = len(q_cols) - 1
                    if target_q_match:
                        q_suffix = f"Q{target_q_match.group(1)}"
                        matching_q = [i for i, qc in enumerate(q_cols) if qc.endswith(q_suffix) and i >= 1]
                        if matching_q:
                            t_idx = matching_q[-1]
                    curr_q = q_cols[t_idx]
                    prev_q = q_cols[t_idx - 1]
                    deltas = []
                    for v_name, row_vals in piv.iterrows():
                        prev_v = float(row_vals[prev_q])
                        curr_v = float(row_vals[curr_q])
                        diff = curr_v - prev_v
                        if diff > 0:
                            pct = ((diff / prev_v) * 100.0) if prev_v > 0 else 100.0
                            deltas.append((diff, pct, v_name, prev_v, curr_v))
                    deltas.sort(key=lambda x: x[0], reverse=True)
                    if deltas:
                        found_period_jumps = True
                        lines.append(f"\nPeriod Expense Jumps ({prev_q} -> {curr_q} by Vendor):")
                        for diff, pct, v_name, prev_v, curr_v in deltas[:8]:
                            lines.append(
                                f"- {v_name}: {prev_q}=${prev_v:,.2f} -> {curr_q}=${curr_v:,.2f} (jump=+${diff:,.2f} / +{pct:.1f}%)"
                            )

    # 0c. Threshold / Category Slice Filtering (e.g. "travel expenses exceeding policy", "over $1,000")
    found_slice_matches = False
    slice_kws = ("travel", "meal", "meals", "lodging", "hotel", "flight", "withdrawal", "exceed", "over ", "above ", "policy")
    if any(k in q_lower for k in slice_kws):
        amts = extract_transaction_amounts(df)
        dollar_match = re.search(r"\$\s*([\d,]+(?:\.\d{1,2})?)", question)
        min_amt = float(dollar_match.group(1).replace(",", "")) if dollar_match else 0.0
        cat_hints = []
        if "travel" in q_lower or "flight" in q_lower or "hotel" in q_lower or "lodging" in q_lower:
            cat_hints.extend(["travel", "flight", "airfare", "hotel", "lodging", "uber", "taxi"])
        if "meal" in q_lower or "dining" in q_lower:
            cat_hints.extend(["meal", "dining", "restaurant", "catering"])
        if "withdrawal" in q_lower:
            cat_hints.extend(["withdrawal", "debit", "wire", "ach", "transfer"])

        mask = amts > min_amt if min_amt > 0 else pd.Series(True, index=df.index)
        if cat_hints:
            text_blob = df.fillna("").astype(str).agg(" ".join, axis=1).str.lower()
            hint_pat = "|".join(re.escape(h) for h in cat_hints)
            cat_mask = text_blob.str.contains(hint_pat, regex=True, na=False)
            if cat_mask.any():
                mask = mask & cat_mask

        matched_df = df[mask]
        if 0 < len(matched_df) <= len(df) and (min_amt > 0 or cat_hints):
            found_slice_matches = True
            show_cols = [str(c) for c in df.columns[:7]]
            lines.append(f"\nFiltered Audit Transactions ({len(matched_df):,} rows matching threshold/category criteria):")
            for r_idx in matched_df.index[:10]:
                row_vals = " | ".join(f"{c}={df.at[r_idx, c]}" for c in show_cols if not pd.isna(df.at[r_idx, c]))
                lines.append(f"- Row {int(r_idx) + 1} (${amts.loc[r_idx]:,.2f}): {row_vals}")

    # 1. Exact numeric aggregate stats when any numeric column or summary keyword is mentioned
    agg_keywords = ("average", "mean", "median", "sum", "total", "min", "max", "highest", "largest", "smallest", "std", "count", "how many")
    mentioned_num_cols = [c for c in num_cols if c.lower() in q_lower]
    if mentioned_num_cols or any(k in q_lower for k in agg_keywords):
        target_num_cols = (mentioned_num_cols or num_cols)[:4]
        lines.append("\nExact Numeric Aggregations (all rows):")
        for ncol in target_num_cols:
            ns = pd.to_numeric(df[ncol], errors="coerce").dropna()
            if not ns.empty:
                lines.append(
                    f"- {ncol}: count={len(ns):,}, sum={ns.sum():,.2f}, mean={ns.mean():,.2f}, "
                    f"median={ns.median():,.2f}, min={ns.min():,.2f}, max={ns.max():,.2f}"
                )

    # 2. Top-5 highest rows when user asks about largest / top / highest / outlier / anomaly entries
    if num_cols and any(k in q_lower for k in ("top", "highest", "largest", "biggest", "max", "outlier", "anomaly", "risk", "suspicious")):
        amt_col = next(
            (c for c in num_cols if any(h in c.lower() for h in ("amount", "debit", "credit", "total", "weight", "value"))),
            num_cols[0],
        )
        top_df = df.nlargest(5, amt_col)
        show_cols = [str(c) for c in df.columns[:7]]
        lines.append(f"\nTop 5 Rows by '{amt_col}':")
        for r_idx, row in zip(top_df.index, top_df[show_cols].itertuples(index=False, name=None)):
            lines.append(f"- Row {int(r_idx) + 1}: " + " | ".join(f"{c}={v}" for c, v in zip(show_cols, row)))

    # 3. Include concise ML Risk Summary (top 5 rows when flags/rows asked, top 3 otherwise)
    ml_relevant = bool(requested_rows) or any(
        k in q_lower for k in ("flag", "risk", "anomal", "fraud", "suspicious", "why", "explain", "score", "ml", "audit")
    )
    if ml_info.get("status") == "completed":
        lines.append(
            f"\nML Risk Summary ({ml_info['model_used']}, past-only causal rolling features): "
            f"{ml_info['flagged_rows_count']:,}/{ml_info['total_scored_rows']:,} flagged ({ml_info['flagged_rate_pct']}%, threshold={ml_info.get('threshold')})"
        )
        top_n = 5 if ml_relevant else 3
        for tr in (ml_info.get("top_flagged_rows") or [])[:top_n]:
            lines.append(
                f"- Row {tr['row_number']}: party={tr['counterparty']} | amount=${tr['amount']:,.2f} | "
                f"risk={tr['risk_score_pct']}% | {'; '.join(tr['reasons'])}"
            )

    # 3b. AI Categorization Breakdown when asked about categories / expenses / CoA / spending
    cat_info = doc.get("categorization_summary") or {}
    if cat_info.get("status") == "completed" and any(
        k in q_lower for k in ("categor", "coa", "expense", "revenue", "spend", "payroll", "breakdown", "account")
    ):
        top_cats = ", ".join(
            f"{c['category']} (${c['total_amount']:,.2f}, {c['count']}x)"
            for c in (cat_info.get("category_breakdown") or [])[:6]
        )
        if top_cats:
            lines.append(f"\nAI Transaction Categorization Summary: {top_cats}")

    # 4. Detect grouping requests like "by typeTrans", "per category", "each fraud"
    for col in df.columns:
        col_l = col.lower()
        if re.search(rf"\b(?:by|per|each|across)\s+{re.escape(col_l)}\b", q_lower) or (
            col_l in q_lower and any(k in q_lower for k in ("group", "breakdown", "each", "distribution", "top", "highest", "average"))
        ):
            if df[col].nunique(dropna=True) <= 50:
                lines.append(f"\nExact Breakdown Grouped by '{col}' (all {len(df):,} rows):")
                grouped = df.groupby(col, dropna=False)
                group_rows = []
                for gval, gdf in grouped:
                    parts = [f"{col}={gval}: count={len(gdf):,}"]
                    for ncol in num_cols[:3]:
                        if ncol == col:
                            continue
                        ns = pd.to_numeric(gdf[ncol], errors="coerce").dropna()
                        if not ns.empty:
                            parts.append(f"{ncol}(mean={ns.mean():,.2f}, sum={ns.sum():,.2f}, max={ns.max():,.2f})")
                    group_rows.append((len(gdf), " | ".join(parts)))
                group_rows.sort(key=lambda x: x[0], reverse=True)
                lines.extend(f"- {text}" for _, text in group_rows[:15])

    # 5. Detect explicit comparison expressions in the question (e.g. "fraud = 1", "Weight > 500")
    expr_matches = re.findall(r"\b([A-Za-z0-9_]+)\s*(>=|<=|!=|==|=|>|<)\s*([A-Za-z0-9_.'\"-]+)", question)
    col_lookup = {c.lower(): c for c in df.columns}
    for raw_col, op, raw_val in expr_matches[:2]:
        col_name = col_lookup.get(raw_col.lower())
        if col_name:
            norm_op = "=" if op == "==" else op
            sub = _filter_dataframe(df, f"{col_name}{norm_op}{raw_val}")
            lines.append(f"\nFilter Match '{col_name} {norm_op} {raw_val}': {len(sub):,} matching rows")
            if not sub.empty:
                for ncol in num_cols[:3]:
                    ns = pd.to_numeric(sub[ncol], errors="coerce").dropna()
                    if not ns.empty:
                        lines.append(
                            f"  - {ncol}: mean={ns.mean():,.2f}, sum={ns.sum():,.2f}, min={ns.min():,.2f}, max={ns.max():,.2f}"
                        )

    # 6. Detect specific entity/category token mentions (e.g. Gusto, es_health, C1093826151)
    candidate_tokens = [
        tok for tok in re.findall(r"[A-Za-z0-9_.-]{3,32}", question)
        if tok.lower() not in {
            "what", "which", "where", "when", "average", "mean", "median", "total", "sum", "count",
            "many", "dataset", "rows", "row", "column", "columns", "file", "files", "this", "that", "from",
            "with", "about", "there", "have", "show", "give", "find", "list", "highest", "lowest",
            "why", "was", "not", "flagged", "flag", "they", "are", "same", "thing", "basically",
        } and tok.lower() not in col_lookup and not tok.isdigit()
    ]
    obj_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for tok in candidate_tokens[:3]:
        if not obj_cols:
            break
        sub = _filter_dataframe(df[obj_cols + num_cols[:3]], tok)
        if 0 < len(sub) < len(df):
            lines.append(f"\nRows matching '{tok}': {len(sub):,} rows ({len(sub) / len(df) * 100:.2f}% of dataset)")
            for ncol in num_cols[:3]:
                ns = pd.to_numeric(sub[ncol], errors="coerce").dropna()
                if not ns.empty:
                    lines.append(
                        f"  - {ncol}: mean={ns.mean():,.2f}, sum={ns.sum():,.2f}, min={ns.min():,.2f}, max={ns.max():,.2f}"
                    )

    if len(lines) == 1:
        return None

    computed_text = "\n".join(lines)[:2600]
    relevance_score = 1220 if (requested_rows or found_period_jumps or found_slice_matches) else 950
    return {
        "score": relevance_score,
        "has_requested_rows": bool(requested_rows),
        "doc_id": doc["id"],
        "filename": doc["filename"],
        "file_format": doc.get("file_format", "CSV"),
        "doc_type": doc["doc_type"],
        "page": 1,
        "label": "Full-Dataset Live Analysis",
        "text": computed_text,
    }


def _retrieve_relevant_pages(docs: list[dict], question: str, top_k: int = 6) -> list[dict]:
    """Score and greedily pack relevant tabular & PDF RAG chunks under Groq's strict TPM budget."""
    q_lower = question.lower()
    stopwords = {
        "the", "and", "for", "with", "this", "that", "what", "are", "how", "any", "from", "all",
        "was", "were", "why", "not", "they", "same", "thing", "basically", "about", "can", "you",
    }
    tokens = [
        tok for tok in re.findall(r"[a-z0-9_.-]{2,}", q_lower)
        if tok not in stopwords
    ]
    requested_rows = _extract_row_numbers_from_question(question)
    candidates: list[dict] = []

    for doc in docs:
        doc_format = (doc.get("file_format") or "PDF").upper()
        is_tabular = doc_format in {"CSV", "XLSX"}
        fname_lower = doc.get("filename", "").lower()
        fname_stem = os.path.splitext(fname_lower)[0]

        doc_boost = 0
        if fname_lower in q_lower or (len(fname_stem) >= 4 and fname_stem in q_lower):
            doc_boost += 120
        elif any(part in q_lower for part in re.findall(r"[a-z0-9]{4,}", fname_stem)):
            doc_boost += 40

        if not is_tabular and "pdf" in q_lower:
            doc_boost += 45

        policy_query = any(
            k in q_lower
            for k in ("policy", "complian", "violat", "exceed", "guideline", "gaap", "irs", "sox", "approval", "travel", "meal", "limit", "cap", "receipt")
        )
        if is_policy_document(doc) and policy_query:
            doc_boost += 240

        if requested_rows:
            if is_tabular:
                rc = (doc.get("tabular_stats") or {}).get("row_count") or 0
                if rc >= max(requested_rows):
                    doc_boost += 180
                elif rc < min(requested_rows):
                    doc_boost -= 600
            else:
                doc_boost -= 150

        if is_tabular:
            live_chunk = _query_dataframe_for_question(doc, question)
            if live_chunk:
                live_chunk["score"] = int(live_chunk.get("score", 900)) + doc_boost
                candidates.append(live_chunk)

        for idx, page in enumerate(doc.get("pages", [])):
            text = page.get("text", "")
            if not text:
                continue
            label = page.get("label") or f"Page {page['page']}"
            lower_text = text.lower()
            token_hits = sum(lower_text.count(tok) for tok in tokens)

            if is_tabular and idx == 0 and "Summary" in label:
                candidates.append(
                    {
                        "score": 420 + doc_boost + (token_hits * 8),
                        "doc_id": doc["id"],
                        "filename": doc["filename"],
                        "file_format": doc_format,
                        "doc_type": doc["doc_type"],
                        "page": page["page"],
                        "label": label,
                        "text": text[:1400],
                    }
                )
                continue

            if not is_tabular and page.get("page") == 0:
                candidates.append(
                    {
                        "score": 480 + doc_boost + (token_hits * 15),
                        "doc_id": doc["id"],
                        "filename": doc["filename"],
                        "file_format": "PDF",
                        "doc_type": doc["doc_type"],
                        "page": 0,
                        "label": label,
                        "text": text[:2000],
                    }
                )
                continue

            if is_tabular:
                if token_hits > 0 or not tokens:
                    candidates.append(
                        {
                            "score": (token_hits * 12) + doc_boost,
                            "doc_id": doc["id"],
                            "filename": doc["filename"],
                            "file_format": doc_format,
                            "doc_type": doc["doc_type"],
                            "page": page["page"],
                            "label": label,
                            "text": text[:1500],
                        }
                    )

        # For PDFs, score fine-grained ~900-char RAG chunks when present (else page texts)
        if not is_tabular:
            rag_source = doc.get("rag_chunks") or [p for p in doc.get("pages", []) if p.get("page", 1) != 0]
            for chunk in rag_source:
                ctext = chunk.get("text", "")
                if not ctext:
                    continue
                lower_c = ctext.lower()
                hits = sum(lower_c.count(tok) for tok in tokens)
                # Slightly prioritize chunks that match distinct tokens rather than repeating one common word
                distinct_hits = sum(1 for tok in set(tokens) if tok in lower_c)
                if hits > 0 or not tokens:
                    candidates.append(
                        {
                            "score": 50 + (distinct_hits * 35) + (hits * 10) + doc_boost,
                            "doc_id": doc["id"],
                            "filename": doc["filename"],
                            "file_format": "PDF",
                            "doc_type": doc["doc_type"],
                            "page": chunk.get("page", 1),
                            "label": chunk.get("label") or f"Page {chunk.get('page', 1)}",
                            "text": ctext[:1200],
                        }
                    )

    policy_query = any(
        k in q_lower
        for k in ("policy", "complian", "violat", "exceed", "guideline", "gaap", "irs", "sox", "approval", "travel", "meal", "limit", "cap", "receipt")
    )
    if policy_query:
        comp_res = run_policy_compliance_cross_check(docs, target_doc=None, get_df_fn=_get_document_dataframe)
        if comp_res.get("status") == "completed":
            anchor_doc = next((d for d in docs if is_policy_document(d)), docs[0])
            candidates.append(
                {
                    "score": 1100,
                    "doc_id": anchor_doc["id"],
                    "filename": "Policy & Regulatory Cross-Check",
                    "file_format": "AUDIT",
                    "doc_type": "Policy & Regulatory Compliance",
                    "page": 1,
                    "label": "US GAAP / IRS / SOX + Policy Audit",
                    "text": comp_res["summary_text"][:2200],
                }
            )

    recon_query = any(
        k in q_lower
        for k in ("unmatched", "reconcil", "withdrawal", "discrepanc", "variance", "bank statement", "unrecorded")
    )
    if recon_query:
        tabular_docs = [d for d in docs if (d.get("file_format") or "PDF").upper() in {"CSV", "XLSX"}]
        bank_doc = next((d for d in tabular_docs if "bank" in (d.get("doc_type", "") + " " + d.get("filename", "")).lower()), None)
        ledger_doc = next(
            (d for d in tabular_docs if d is not bank_doc and any(h in (d.get("doc_type", "") + " " + d.get("filename", "")).lower() for h in ("ledger", "trial", "expense", "audit"))),
            None,
        )
        if bank_doc and not ledger_doc and (bank_doc.get("file_format") or "").upper() == "XLSX":
            bdf = _get_document_dataframe(bank_doc)
            if bdf is not None and "Sheet" in bdf.columns and bdf["Sheet"].nunique() >= 2:
                sheets = list(bdf["Sheet"].dropna().unique())
                sub_b = bdf[bdf["Sheet"] == sheets[0]].reset_index(drop=True)
                sub_l = bdf[bdf["Sheet"] == sheets[1]].reset_index(drop=True)
                recon = reconcile_tabular_datasets(sub_b, f"{bank_doc['filename']} [{sheets[0]}]", sub_l, f"{bank_doc['filename']} [{sheets[1]}]")
            else:
                recon = None
        elif bank_doc and ledger_doc:
            bdf = _get_document_dataframe(bank_doc)
            ldf = _get_document_dataframe(ledger_doc)
            recon = (
                reconcile_tabular_datasets(bdf, bank_doc["filename"], ldf, ledger_doc["filename"])
                if bdf is not None and ldf is not None
                else None
            )
        else:
            recon = None

        if recon:
            dollar_m = re.search(r"\$\s*([\d,]+(?:\.\d{1,2})?)", question)
            min_unmatched = float(dollar_m.group(1).replace(",", "")) if dollar_m else 0.0
            unmatched_b = [
                r for r in (recon.get("unmatched_bank") or [])
                if float(r.get("amount", 0) or 0) >= min_unmatched
            ]
            rlines = [
                f"[Live Reconciliation: {recon['bank_source']} vs {recon['ledger_source']}]",
                f"Unmatched Bank >= ${min_unmatched:,.2f} ({len(unmatched_b)} shown):",
            ]
            for ub in unmatched_b[:15]:
                rlines.append(
                    f"- Bank Row {ub.get('row_number')}: party={ub.get('party')} | amount=${float(ub.get('amount', 0)):,.2f} | date={ub.get('date')} | ref={ub.get('reference')}"
                )
            for ul in (recon.get("unmatched_ledger") or [])[:6]:
                if float(ul.get("amount", 0) or 0) >= min_unmatched:
                    rlines.append(
                        f"- Ledger Row {ul.get('row_number')}: party={ul.get('party')} | amount=${float(ul.get('amount', 0)):,.2f} | date={ul.get('date')} | ref={ul.get('reference')}"
                    )
            rlines.append(
                f"Match Rate: {recon['match_rate_pct']}% | Matched: {recon['matched_count']} | "
                f"Unmatched Bank: {recon['unmatched_bank_count']} | Unmatched Ledger: {recon['unmatched_ledger_count']} | "
                f"Net Variance: ${recon['net_variance']:,.2f}"
            )
            candidates.append(
                {
                    "score": 1280,
                    "doc_id": bank_doc["id"],
                    "filename": f"{recon['bank_source']} vs {recon['ledger_source']}",
                    "file_format": "RECON",
                    "doc_type": "Live Bank-to-Ledger Reconciliation",
                    "page": 1,
                    "label": "Unmatched Entries & Variances",
                    "text": "\n".join(rlines)[:2200],
                }
            )

    if not candidates:
        for doc in docs:
            for page in doc.get("pages", []):
                if page.get("text"):
                    candidates.append(
                        {
                            "score": 0,
                            "doc_id": doc["id"],
                            "filename": doc["filename"],
                            "file_format": doc.get("file_format", "PDF"),
                            "doc_type": doc["doc_type"],
                            "page": page["page"],
                            "label": page.get("label") or f"Page {page['page']}",
                            "text": page["text"][:1500],
                        }
                    )
                    break

    candidates = vector_rank_chunks(question, candidates)
    candidates.sort(key=lambda item: item["score"], reverse=True)

    # Strictly pack chunks into MAX_GROQ_CONTEXT_CHARS to stay well under Groq's 8,000 TPM limit
    selected: list[dict] = []
    seen_keys: set[tuple] = set()
    seen_content: set[tuple] = set()
    used_chars = 0
    max_items = max(top_k, 6)

    for cand in candidates:
        dedup_key = (cand["doc_id"], cand["label"], cand["page"])
        content_sig = (cand["filename"], cand["label"], cand["text"][:160])
        if dedup_key in seen_keys or content_sig in seen_content:
            continue
        if selected and cand["score"] < 0 and any(c["score"] > 0 for c in candidates):
            continue

        chunk_cost = len(cand["text"]) + 120
        if used_chars + chunk_cost > MAX_GROQ_CONTEXT_CHARS:
            if not selected:
                trimmed = dict(cand)
                trimmed["text"] = cand["text"][: MAX_GROQ_CONTEXT_CHARS - 200]
                selected.append(trimmed)
                seen_keys.add(dedup_key)
                seen_content.add(content_sig)
            continue

        selected.append(cand)
        seen_keys.add(dedup_key)
        seen_content.add(content_sig)
        used_chars += chunk_cost
        if len(selected) >= max_items:
            break

    return selected


def _safe_stored_path(stored_filename: str, vault_key: str | None = None) -> str | None:
    """Resolve a stored file path strictly inside the active user's Financial Vault directory."""
    if not stored_filename:
        return None
    upload_root = os.path.abspath(_vault_dir(vault_key or _current_vault_ctx()[0]))
    candidate = os.path.abspath(os.path.join(upload_root, stored_filename))
    if os.path.commonpath([upload_root, candidate]) != upload_root:
        return None
    return candidate


def _get_groq_client() -> Groq | None:
    """Create a Groq client compatible with modern httpx when GROQ_API_KEY is configured."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    return Groq(api_key=api_key, http_client=httpx.Client(timeout=45.0))


def _call_groq_with_budget(
    client,
    system_prompt: str,
    header_text: str,
    context_text: str,
    max_tokens: int = 950,
    temperature: float = 0.2,
) -> str:
    """Invoke Groq within the 8,000 TPM budget, automatically compacting and retrying once on HTTP 413."""
    avail_chars = max(1500, MAX_GROQ_CONTEXT_CHARS - len(header_text))
    bounded_context = context_text[:avail_chars]
    user_prompt = f"{header_text}\n\n{bounded_context}" if header_text else bounded_context

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (completion.choices[0].message.content or "").strip()
    except Exception as exc:
        err_msg = str(exc).lower()
        is_too_large = (
            getattr(exc, "status_code", None) == 413
            or "413" in err_msg
            or "request too large" in err_msg
            or "rate_limit_exceeded" in err_msg
        )
        if not is_too_large:
            raise

        compact_budget = max(1200, min(COMPACT_GROQ_CONTEXT_CHARS, avail_chars) - len(header_text))
        compact_context = context_text[:compact_budget] + "\n...[truncated to fit Groq 8,000 TPM budget]"
        compact_prompt = f"{header_text}\n\n{compact_context}" if header_text else compact_context
        completion = client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": compact_prompt},
            ],
            temperature=temperature,
            max_tokens=min(max_tokens, 650),
        )
        return (completion.choices[0].message.content or "").strip()


def _generate_groq_audit_insight(
    filename: str,
    file_format: str,
    doc_type: str,
    risk_score: int,
    risk_level: str,
    flags: list[dict],
    signals: dict,
    pages: list[dict],
    tabular_stats: dict | None = None,
    ml_analysis: dict | None = None,
    benford_analysis: dict | None = None,
    categorization_summary: dict | None = None,
) -> dict:
    """Use Groq (openai/gpt-oss-120b) to produce a grounded executive audit summary for an uploaded file."""
    client = _get_groq_client()
    generated_at = _utc_now_iso()
    if not client:
        return {
            "status": "unavailable",
            "model": GROQ_MODEL_NAME,
            "generated_at": generated_at,
            "summary": "GROQ_API_KEY is not configured in .env.",
        }

    non_empty_pages = [p for p in pages if p.get("text")]
    if not non_empty_pages:
        return {
            "status": "unavailable",
            "model": GROQ_MODEL_NAME,
            "generated_at": generated_at,
            "summary": f"No extractable text or tabular rows were found in this {file_format} file for AI analysis.",
        }

    excerpt_blocks = "\n\n".join(
        f"[{p.get('label') or f'Page {p['page']}'}]:\n{p['text'][:2400 if idx == 0 else 1300]}"
        for idx, p in enumerate(non_empty_pages[:5])
    )
    flag_lines = "\n".join(f"- [{f['severity']}] {f['title']}: {f['detail']}" for f in flags[:8])
    tabular_note = ""
    if tabular_stats:
        tabular_note = (
            f"Rows: {tabular_stats['row_count']}, Columns: {tabular_stats['column_count']} "
            f"({', '.join(tabular_stats['columns'][:12])}), "
            f"Missing Cells: {tabular_stats['missing_cells']}, Duplicate Rows: {tabular_stats['duplicate_rows']}\n"
        )

    system_prompt = (
        "You are AuditAI, a senior financial auditor using Groq GPT-OSS-120B. "
        "Analyze the uploaded financial file (PDF, CSV, or XLSX) strictly from the provided excerpts and heuristic signals. "
        "Format your briefing cleanly for an executive dashboard using `###` section headings and concise bullet points (no horizontal `---` rules): "
        "### 1. Document Overview (key entities, format, period, references), "
        "### 2. Key Financial Findings & Anomaly Assessment (highlight risk drivers and cite [Page N] or [Row N]), and "
        "### 3. Recommended Auditor Next Steps (clear actionable checks). "
        "Do not invent numbers or facts not present in the uploaded data."
    )
    ml_note = ""
    if ml_analysis and ml_analysis.get("status") == "completed":
        ml_note = (
            f"ML Model: {ml_analysis['model_used']} | Flagged Rows: {ml_analysis['flagged_rows_count']:,}/"
            f"{ml_analysis['total_scored_rows']:,} ({ml_analysis['flagged_rate_pct']}%) | Max Row Risk: {ml_analysis['max_risk_score']}%\n"
        )
    if benford_analysis and benford_analysis.get("status") == "completed":
        ml_note += f"Benford's Law: {benford_analysis['conformity']} (MAD={benford_analysis['mad']}, Chi2={benford_analysis['chi_square']})\n"
    if categorization_summary and categorization_summary.get("status") == "completed":
        cats_top = ", ".join(
            f"{c['category']} (${c['total_amount']:,.2f})"
            for c in categorization_summary.get("category_breakdown", [])[:5]
        )
        ml_note += (
            f"AI Transaction Categorization: {categorization_summary['auto_categorized_rows']:,} auto-categorized "
            f"| Top Categories: {cats_top}\n"
        )

    header_prompt = (
        f"Filename: {filename}\n"
        f"File Format: {file_format}\n"
        f"Classification: {doc_type}\n"
        f"{tabular_note}"
        f"{ml_note}"
        f"Overall Audit Risk Score: {risk_score}/100 ({risk_level})\n"
        f"Detected Amounts Count: {signals.get('amount_count', 0)}, "
        f"Max Amount: ${signals.get('max_amount', 0):,.2f}\n"
        f"Audit & ML Flags:\n{flag_lines}"
    )

    try:
        content = _call_groq_with_budget(
            client,
            system_prompt=system_prompt,
            header_text=header_prompt,
            context_text=f"Document Excerpts:\n{excerpt_blocks}",
            max_tokens=1300,
            temperature=0.2,
        )
        return {
            "status": "completed",
            "model": GROQ_MODEL_NAME,
            "generated_at": generated_at,
            "summary": content or "No response returned by model.",
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": GROQ_MODEL_NAME,
            "generated_at": generated_at,
            "summary": f"Groq AI analysis unavailable: {exc}",
        }
    finally:
        client.close()


def _ingest_uploaded_file(uploaded_file, doc_type: str, pdf_only: bool = False, storage_path: str = ""):
    """Validate, parse, score, and persist an uploaded PDF, CSV, or XLSX file."""
    if not uploaded_file or not uploaded_file.filename:
        return jsonify({"error": "Please select a file to upload."}), 400

    safe_name = secure_filename(uploaded_file.filename)
    _, ext = os.path.splitext(safe_name.lower())

    if pdf_only and ext != ".pdf":
        return jsonify({"error": "Only .pdf files are supported on this endpoint."}), 400

    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type. Upload a .pdf, .csv, or .xlsx file."}), 400

    file_bytes = uploaded_file.read()
    if not file_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    file_format = ext.lstrip(".").upper()
    if file_format == "PDF" and not file_bytes.lstrip().startswith(b"%PDF-"):
        return jsonify({"error": "Invalid PDF file signature. Please upload a valid PDF document."}), 400

    if file_format == "XLSX" and not file_bytes.startswith(b"PK"):
        return jsonify({"error": "Invalid XLSX file signature. Please upload a valid Excel (.xlsx) workbook."}), 400

    if doc_type not in ALLOWED_DOC_TYPES:
        doc_type = "Other"

    table_preview = None
    tabular_stats = None
    norm_report = None
    ml_analysis = None
    benford_analysis = None
    categorization_summary = None
    rag_chunks = None
    parsed_df = None

    try:
        if file_format == "PDF":
            pdf_opt = _optimize_pdf_from_pages(_extract_pdf_pages(file_bytes))
            pages = pdf_opt["pages"]
            full_text = pdf_opt["full_text"]
            signals = pdf_opt["signals"]
            benford_analysis = pdf_opt["benford_analysis"]
            rag_chunks = pdf_opt["rag_chunks"]
        else:
            parsed = _extract_tabular_content(file_bytes, file_format)
            parsed_df = parsed.get("df")
            pages = parsed["pages"]
            full_text = parsed["full_text"]
            signals = parsed["signals"]
            table_preview = parsed["table_preview"]
            tabular_stats = parsed["tabular_stats"]
            norm_report = parsed["normalization_report"]
            ml_analysis = parsed.get("ml_analysis")
            benford_analysis = parsed.get("benford_analysis")
            categorization_summary = parsed.get("categorization_summary")
    except Exception as exc:
        return jsonify({"error": f"Failed to parse {file_format} content: {exc}"}), 400

    doc_id = uuid.uuid4().hex[:12]
    stored_filename = f"{doc_id}_{safe_name}"
    stored_path = _safe_stored_path(stored_filename)
    if stored_path:
        try:
            with open(stored_path, "wb") as handle:
                handle.write(file_bytes)
        except OSError:
            stored_filename = ""

    if not storage_path and storage.enabled() and stored_filename:
        candidate_storage = f"{_current_vault_ctx()[0]}/{stored_filename}"
        try:
            storage.upload(
                candidate_storage,
                file_bytes,
                content_type=FORMAT_MIME_TYPES.get(file_format, "application/octet-stream"),
            )
            storage_path = candidate_storage
        except httpx.HTTPError:
            app.logger.warning("Could not mirror %s to Supabase Storage", candidate_storage)

    if parsed_df is not None:
        with _DF_CACHE_LOCK:
            if len(_DF_CACHE) >= 4:
                _DF_CACHE.pop(next(iter(_DF_CACHE)), None)
            _DF_CACHE[_df_cache_key(doc_id, stored_filename)] = parsed_df

    risk_score, risk_level, flags = _evaluate_audit_risk(
        pages=pages,
        signals=signals,
        doc_type=doc_type,
        file_format=file_format,
        tabular_stats=tabular_stats,
        norm_report=norm_report,
        ml_analysis=ml_analysis,
        benford_analysis=benford_analysis,
        categorization_summary=categorization_summary,
    )
    ai_analysis = _generate_groq_audit_insight(
        filename=safe_name,
        file_format=file_format,
        doc_type=doc_type,
        risk_score=risk_score,
        risk_level=risk_level,
        flags=flags,
        signals=signals,
        pages=pages,
        tabular_stats=tabular_stats,
        ml_analysis=ml_analysis,
        benford_analysis=benford_analysis,
        categorization_summary=categorization_summary,
    )
    uploaded_at = _utc_now_iso()

    physical_page_count = (
        sum(1 for p in pages if p.get("page", 0) > 0) or len(pages)
        if file_format == "PDF"
        else len(pages)
    )
    physical_word_count = (
        sum(p["word_count"] for p in pages if p.get("page", 0) > 0)
        if file_format == "PDF"
        else sum(p["word_count"] for p in pages)
    )
    ingestion_detail = (
        f"Ingested and optimized {physical_page_count} PDF page(s) ({len(rag_chunks or [])} RAG chunk(s)) as {doc_type}."
        if file_format == "PDF"
        else f"Ingested {tabular_stats['row_count']} row(s) across {len(tabular_stats['sheet_names'])} {file_format} sheet(s) as {doc_type}."
    )
    audit_trail = [
        {
            "timestamp": uploaded_at,
            "action": f"{file_format} Uploaded & Parsed",
            "detail": (
                f"{ingestion_detail} Risk Score: {risk_score}/100 ({risk_level})."
                + (f" Uploaded by {session['user'].get('email')}." if session.get("user") else "")
            ),
        }
    ]
    if categorization_summary and categorization_summary.get("status") == "completed":
        audit_trail.insert(
            0,
            {
                "timestamp": uploaded_at,
                "action": "AI Transaction Categorization",
                "detail": categorization_summary["notes"],
            },
        )
    if ml_analysis and ml_analysis.get("status") == "completed":
        audit_trail.insert(
            0,
            {
                "timestamp": uploaded_at,
                "action": f"ML Risk Engine ({ml_analysis['model_used']})",
                "detail": (
                    f"Scored {ml_analysis['total_scored_rows']:,} rows; flagged {ml_analysis['flagged_rows_count']:,} "
                    f"({ml_analysis['flagged_rate_pct']}%) above threshold {ml_analysis['threshold']}."
                ),
            },
        )
    if ai_analysis.get("status") == "completed":
        audit_trail.insert(
            0,
            {
                "timestamp": ai_analysis["generated_at"],
                "action": f"Groq AI Audit ({ai_analysis['model']})",
                "detail": f"Generated automated executive audit briefing from uploaded {file_format}.",
            },
        )

    _, owner_uid, _ = _current_vault_ctx()
    record = {
        "id": doc_id,
        "owner_user_id": owner_uid,
        "filename": safe_name,
        "file_format": file_format,
        "stored_filename": stored_filename,
        "storage_path": storage_path,
        "doc_type": doc_type,
        "size_bytes": len(file_bytes),
        "page_count": physical_page_count,
        "word_count": physical_word_count,
        "tabular_stats": tabular_stats,
        "normalization_report": norm_report,
        "ml_analysis": ml_analysis,
        "benford_analysis": benford_analysis,
        "categorization_summary": categorization_summary,
        "analysis_version": TABULAR_ANALYSIS_VERSION,
        "pdf_version": PDF_ANALYSIS_VERSION if file_format == "PDF" else None,
        "rag_chunks": rag_chunks,
        "table_preview": table_preview,
        "uploaded_at": uploaded_at,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "flags": flags,
        "signals": signals,
        "pages": pages,
        "ai_analysis": ai_analysis,
        "preview_text": (full_text[:450] + "...") if len(full_text) > 450 else full_text,
        "review_status": "Pending Review",
        "reviewer_notes": "",
        "item_reviews": {},
        "audit_trail": audit_trail,
    }

    docs = _load_documents()
    docs[doc_id] = record
    _save_documents(docs)
    _sync_user_document_to_supabase(record, raw_bytes=file_bytes)

    return jsonify(
        {
            "message": f"Successfully uploaded and analyzed '{safe_name}' ({file_format}).",
            "document": _attach_review_payload(record),
            "summary": _compute_dashboard_summary(docs),
        }
    ), 201


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return jsonify({"error": f"Uploaded file exceeds the {_MAX_POST_MB} MB limit."}), 413


@app.route("/")
def home():
    return render_template(
        "index.html",
        current_user=session.get("user"),
        auth_enabled=_auth_is_enabled(),
    )


@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        current_user=session.get("user"),
        auth_enabled=_auth_is_enabled(),
    )


@app.route("/api/documents", methods=["GET"])
def list_documents():
    docs = _load_documents()
    doc_type_filter = (request.args.get("doc_type") or "").strip()
    format_filter = (request.args.get("file_format") or "").strip().upper()
    risk_filter = (request.args.get("risk_level") or "").strip()
    query = (request.args.get("q") or "").strip().lower()

    ordered_docs = sorted(docs.values(), key=lambda d: d["uploaded_at"], reverse=True)
    filtered = []
    for doc in ordered_docs:
        doc_format = (doc.get("file_format") or "PDF").upper()
        if doc_type_filter and doc["doc_type"] != doc_type_filter:
            continue
        if format_filter and doc_format != format_filter:
            continue
        if risk_filter and doc["risk_level"] != risk_filter:
            continue
        if query:
            haystack = f"{doc['filename']} {doc_format} {doc['doc_type']} {doc['preview_text']}".lower()
            if query not in haystack:
                continue
        filtered.append(_serialize_document_summary(doc))

    return jsonify(
        {
            "documents": filtered,
            "summary": _compute_dashboard_summary(docs),
        }
    )


@app.route("/api/upload", methods=["POST"])
def upload_unified():
    if "file" not in request.files:
        return jsonify({"error": "No file field found in request."}), 400
    uploaded_file = request.files["file"]
    doc_type = (request.form.get("doc_type") or "General Ledger").strip()
    return _ingest_uploaded_file(uploaded_file, doc_type=doc_type, pdf_only=False)


def _delete_from_storage(path: str) -> None:
    if not storage.enabled():
        return
    try:
        storage.delete(path)
    except httpx.HTTPError:
        app.logger.warning("Could not delete %s from storage", path)


@app.route("/api/uploads/sign", methods=["POST"])
def sign_upload():
    """Hand the browser a one-time URL so the file skips the function's request size limit."""
    payload = request.get_json(silent=True) or {}
    safe_name = secure_filename(str(payload.get("filename") or ""))
    if os.path.splitext(safe_name.lower())[1] not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type. Upload a .pdf, .csv, or .xlsx file."}), 400
    if not storage.enabled():
        return jsonify({"direct": False, "max_bytes": app.config["MAX_CONTENT_LENGTH"]})
    size = payload.get("size")
    if not isinstance(size, int) or size <= 0:
        return jsonify({"error": "Uploaded file is empty."}), 400
    if size > storage.MAX_UPLOAD_BYTES:
        return jsonify({"error": "Uploaded file exceeds the 50 MB limit."}), 413
    path = f"{_current_vault_ctx()[0]}/{uuid.uuid4().hex[:12]}_{safe_name}"
    try:
        upload_url = storage.signed_upload_url(path)
    except httpx.HTTPError:
        app.logger.exception("Could not create a signed upload URL")
        return jsonify({"error": "File storage is unavailable. Check the Supabase bucket and key."}), 502
    return jsonify({"direct": True, "path": path, "upload_url": upload_url})


@app.route("/api/uploads/complete", methods=["POST"])
def complete_upload():
    """Read a directly uploaded file back from storage and audit it."""
    payload = request.get_json(silent=True) or {}
    path = str(payload.get("path") or "")
    vault_key = _current_vault_ctx()[0]
    match = re.fullmatch(rf"{re.escape(vault_key)}/[0-9a-f]{{12}}_([A-Za-z0-9_.-]+)", path)
    if not match or not storage.enabled():
        return jsonify({"error": "Upload not found for this account."}), 403
    try:
        data = storage.download(path)
    except httpx.HTTPError:
        return jsonify({"error": "The uploaded file did not reach storage. Please try again."}), 404
    if len(data) > storage.MAX_UPLOAD_BYTES:
        _delete_from_storage(path)
        return jsonify({"error": "Uploaded file exceeds the 50 MB limit."}), 413

    response, status = _ingest_uploaded_file(
        FileStorage(stream=io.BytesIO(data), filename=match.group(1)),
        doc_type=str(payload.get("doc_type") or "General Ledger").strip(),
        storage_path=path,
    )
    if status != 201:
        _delete_from_storage(path)
    return response, status


@app.route("/api/upload-pdf", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"error": "No PDF file field found in request."}), 400
    uploaded_file = request.files["file"]
    doc_type = (request.form.get("doc_type") or "Invoice").strip()
    return _ingest_uploaded_file(uploaded_file, doc_type=doc_type, pdf_only=True)


@app.route("/api/documents/<doc_id>", methods=["GET"])
def get_document(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404
    if _ensure_full_tabular_profile(doc, docs):
        _save_documents(docs)
    return jsonify({"document": _attach_review_payload(doc)})


@app.route("/api/documents/<doc_id>/risky-items", methods=["GET"])
def get_document_risky_items(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404
    if _ensure_full_tabular_profile(doc, docs):
        _save_documents(docs)
    enriched = _attach_review_payload(doc)
    return jsonify(
        {
            "doc_id": doc_id,
            "risky_items": enriched["risky_items"],
            "total_risky_items_count": enriched["total_risky_items_count"],
            "review_progress": enriched["review_progress"],
        }
    )


@app.route("/api/documents/<doc_id>/rows", methods=["GET"])
def get_document_rows(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    if (doc.get("file_format") or "PDF").upper() not in {"CSV", "XLSX"}:
        return jsonify({"error": "Row search and range inspection is only available for CSV and XLSX files."}), 400

    df = _get_document_dataframe(doc)
    if df is None:
        return jsonify({"error": "Stored dataset file could not be loaded from disk."}), 404

    query_text = (request.args.get("q") or "").strip()
    try:
        start_row = max(1, int(request.args.get("start", 1)))
    except ValueError:
        return jsonify({"error": "Invalid start row number."}), 400

    end_param = request.args.get("end")
    limit_param = request.args.get("limit")

    if end_param is not None and str(end_param).strip() != "":
        try:
            end_row = int(end_param)
        except ValueError:
            return jsonify({"error": "Invalid end row number."}), 400
        if end_row < start_row:
            return jsonify({"error": "End row must be greater than or equal to start row."}), 400
        requested_count = end_row - start_row + 1
    elif limit_param is not None and str(limit_param).strip() != "":
        try:
            requested_count = max(1, int(limit_param))
        except ValueError:
            return jsonify({"error": "Invalid row limit."}), 400
    else:
        requested_count = DEFAULT_PREVIEW_ROWS

    clamped = requested_count > MAX_PREVIEW_ROWS
    effective_count = min(requested_count, MAX_PREVIEW_ROWS)

    total_rows = int(len(df))
    filtered_df = _filter_dataframe(df, query_text) if query_text else df
    matched_rows = int(len(filtered_df))

    preview_cols = [str(c) for c in df.columns[:25]]
    if matched_rows == 0 or start_row > matched_rows:
        return jsonify(
            {
                "columns": ["Row #"] + preview_cols,
                "rows": [],
                "total_rows": total_rows,
                "matched_rows": matched_rows,
                "start_row": 0,
                "end_row": 0,
                "returned_rows": 0,
                "max_rows_per_view": MAX_PREVIEW_ROWS,
                "clamped": clamped,
                "query": query_text,
            }
        )

    slice_start = start_row - 1
    slice_end = min(slice_start + effective_count, matched_rows)
    window_df = filtered_df.iloc[slice_start:slice_end][preview_cols]

    # Preserve exact 1-based row number from original dataset
    rows_payload = [
        [int(orig_idx) + 1] + ["" if pd.isna(v) else str(v) for v in row]
        for orig_idx, row in zip(window_df.index, window_df.itertuples(index=False, name=None))
    ]

    return jsonify(
        {
            "columns": ["Row #"] + preview_cols,
            "rows": rows_payload,
            "total_rows": total_rows,
            "matched_rows": matched_rows,
            "start_row": start_row,
            "end_row": slice_end,
            "returned_rows": len(rows_payload),
            "max_rows_per_view": MAX_PREVIEW_ROWS,
            "clamped": clamped,
            "query": query_text,
        }
    )


@app.route("/api/documents/<doc_id>/normalized", methods=["GET"])
def download_normalized_csv(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    if (doc.get("file_format") or "PDF").upper() not in {"CSV", "XLSX"}:
        return jsonify({"error": "Normalized CSV export is only available for tabular CSV and XLSX files."}), 400

    df = _get_document_dataframe(doc)
    if df is None:
        return jsonify({"error": "Original dataset file could not be loaded from disk."}), 404

    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    base_name = os.path.splitext(doc["filename"])[0]
    return Response(
        csv_buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="normalized_{base_name}.csv"'},
    )


@app.route("/api/documents/<doc_id>/file", methods=["GET"])
def view_document_file(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    if doc.get("storage_path") and storage.enabled() and doc.get("size_bytes", 0) > MAX_PROXIED_DOWNLOAD_BYTES:
        return redirect(storage.signed_download_url(doc["storage_path"], doc["filename"]))

    stored_path = _safe_stored_path(doc.get("stored_filename", ""))
    _restore_stored_file(doc, stored_path)
    if not stored_path or not os.path.exists(stored_path):
        return jsonify({"error": "Original file is no longer available on disk."}), 404

    file_format = (doc.get("file_format") or "PDF").upper()
    mimetype = FORMAT_MIME_TYPES.get(file_format, "application/octet-stream")
    return send_file(
        stored_path,
        mimetype=mimetype,
        download_name=doc["filename"],
        as_attachment=(file_format != "PDF"),
    )


@app.route("/api/documents/<doc_id>/ai-audit", methods=["POST"])
def run_ai_audit(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    _ensure_full_tabular_profile(doc, docs)
    file_format = (doc.get("file_format") or "PDF").upper()
    ai_analysis = _generate_groq_audit_insight(
        filename=doc["filename"],
        file_format=file_format,
        doc_type=doc["doc_type"],
        risk_score=doc["risk_score"],
        risk_level=doc["risk_level"],
        flags=doc["flags"],
        signals=doc["signals"],
        pages=doc.get("pages", []),
        tabular_stats=doc.get("tabular_stats"),
        ml_analysis=doc.get("ml_analysis"),
        benford_analysis=doc.get("benford_analysis"),
        categorization_summary=doc.get("categorization_summary"),
    )
    doc["ai_analysis"] = ai_analysis
    if ai_analysis.get("status") == "completed":
        doc["audit_trail"].insert(
            0,
            {
                "timestamp": ai_analysis["generated_at"],
                "action": f"Groq AI Audit ({ai_analysis['model']})",
                "detail": f"Re-ran Groq GPT-OSS-120B executive audit analysis on {file_format}.",
            },
        )
    docs[doc_id] = doc
    _save_documents(docs)
    _sync_user_document_to_supabase(doc)

    return jsonify(
        {
            "message": "Groq AI audit completed." if ai_analysis.get("status") == "completed" else ai_analysis.get("summary"),
            "document": doc,
        }
    )


@app.route("/api/documents/<doc_id>/item-review", methods=["PATCH"])
def update_document_item_review(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    payload = request.get_json(silent=True) or {}
    item_key = (payload.get("item_key") or "").strip()
    new_status = (payload.get("review_status") or "").strip()
    if new_status not in ALLOWED_ITEM_REVIEW_STATUSES:
        return jsonify({"error": "Invalid line review decision provided."}), 400

    items, _ = _get_document_risky_items(doc)
    target_item = next((it for it in items if it["item_key"] == item_key), None)
    if not target_item:
        return jsonify({"error": "Selected risky line was not found for this document."}), 404

    notes = (payload.get("reviewer_notes") or "").strip()[:1000]
    timestamp = _utc_now_iso()
    actor = (session.get("user") or {}).get("email") or "Auditor"

    if target_item["kind"] == "row":
        item_label = f"Row {target_item['row_number']} ({target_item.get('counterparty') or target_item.get('entity') or 'Entry'})"
    else:
        item_label = target_item.get("title") or item_key

    item_reviews = dict(doc.get("item_reviews") or {})
    item_reviews[item_key] = {
        "status": new_status,
        "notes": notes,
        "reviewed_at": timestamp,
        "reviewer": actor,
        "label": item_label,
    }
    doc["item_reviews"] = item_reviews
    doc["audit_trail"].insert(
        0,
        {
            "timestamp": timestamp,
            "action": f"Line Review ({item_label}): {new_status}",
            "detail": notes if notes else f"Reviewer marked {item_label} as {new_status}.",
        },
    )

    docs[doc_id] = doc
    _save_documents(docs)
    _sync_user_document_to_supabase(doc)

    enriched = _attach_review_payload(doc)
    return jsonify(
        {
            "message": f"Saved line review for {item_label}.",
            "document": enriched,
            "review_progress": enriched["review_progress"],
            "summary": _compute_dashboard_summary(docs),
        }
    )


@app.route("/api/documents/<doc_id>/review", methods=["PATCH"])
def update_document_review(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    payload = request.get_json(silent=True) or {}
    new_status = (payload.get("review_status") or doc["review_status"]).strip()
    if new_status not in ALLOWED_REVIEW_STATUSES:
        return jsonify({"error": "Invalid review status provided."}), 400

    if payload.get("require_line_reviews"):
        enriched_check = _attach_review_payload(doc)
        prog = enriched_check["review_progress"]
        if not prog["all_reviewed"]:
            remaining = prog["total"] - prog["reviewed"]
            return jsonify(
                {
                    "error": f"Review all {prog['total']} AI-flagged risky line(s) before final sign-off ({remaining} remaining)."
                }
            ), 400

    notes = (payload.get("reviewer_notes") or "").strip()[:2000]
    timestamp = _utc_now_iso()

    doc["review_status"] = new_status
    doc["reviewer_notes"] = notes
    actor = (session.get("user") or {}).get("email")
    doc["audit_trail"].insert(
        0,
        {
            "timestamp": timestamp,
            "action": f"Status set to {new_status}" + (f" ({actor})" if actor else ""),
            "detail": notes if notes else "Reviewer updated status without additional notes.",
        },
    )

    docs[doc_id] = doc
    _save_documents(docs)
    _sync_user_document_to_supabase(doc)

    return jsonify(
        {
            "message": "Audit review updated.",
            "document": _attach_review_payload(doc),
            "summary": _compute_dashboard_summary(docs),
        }
    )


@app.route("/api/documents/<doc_id>/review/reset", methods=["POST"])
def reset_document_review(doc_id: str):
    """Reset the overall document human review back to Pending Review while preserving the audit trail."""
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    timestamp = _utc_now_iso()
    prev_status = doc.get("review_status", "Pending Review")
    doc["review_status"] = "Pending Review"
    doc["reviewer_notes"] = ""
    actor = (session.get("user") or {}).get("email")
    doc["audit_trail"].insert(
        0,
        {
            "timestamp": timestamp,
            "action": "Overall Review reset to Pending Review" + (f" ({actor})" if actor else ""),
            "detail": f"Reset overall human review from '{prev_status}' back to Pending Review.",
        },
    )

    docs[doc_id] = doc
    _save_documents(docs)
    _sync_user_document_to_supabase(doc)

    return jsonify(
        {
            "message": "Overall human review reset to Pending Review.",
            "document": _attach_review_payload(doc),
            "summary": _compute_dashboard_summary(docs),
        }
    )


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id: str):
    docs = _load_documents()
    doc = docs.pop(doc_id, None)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    stored_path = _safe_stored_path(doc.get("stored_filename", ""))
    if stored_path and os.path.exists(stored_path):
        try:
            os.remove(stored_path)
        except OSError:
            pass
    if doc.get("storage_path"):
        _delete_from_storage(doc["storage_path"])

    cache_key = _df_cache_key(doc_id, doc.get("stored_filename", ""))
    with _DF_CACHE_LOCK:
        _DF_CACHE.pop(cache_key, None)

    _save_documents(docs)
    _delete_user_document_from_supabase(doc_id)
    return jsonify(
        {
            "message": f"Deleted '{doc['filename']}'.",
            "summary": _compute_dashboard_summary(docs),
        }
    )


def _enrich_missing_receipts_with_vault(recon: dict, docs: dict[str, dict]) -> dict:
    """Cross-reference missing receipt flags against uploaded Receipt/Invoice PDFs in the vault."""
    receipt_tokens: set[str] = set()
    for d in docs.values():
        if d.get("doc_type") in {"Receipt", "Invoice"}:
            for ref in (d.get("signals") or {}).get("references") or []:
                receipt_tokens.add(str(ref).strip().lower())
            for tok in re.findall(r"[a-z0-9_-]{4,}", (d.get("filename") or "").lower()):
                receipt_tokens.add(tok)

    filtered: list[dict] = []
    for item in recon.get("missing_receipts") or []:
        ref_low = str(item.get("reference") or "").strip().lower()
        if ref_low and ref_low != "missing" and any(ref_low in rt or rt in ref_low for rt in receipt_tokens):
            continue
        filtered.append(item)

    recon["missing_receipts"] = filtered[:50]
    recon["missing_receipts_count"] = len(filtered)
    return recon


def _compute_doc_reconciliation_snapshot(doc: dict, docs: dict[str, dict]) -> dict | None:
    """Compute reconciliation gaps & missing receipts for Executive Audit Pack reports."""
    fmt = (doc.get("file_format") or "PDF").upper()
    if fmt not in {"CSV", "XLSX"}:
        return None
    df = _get_document_dataframe(doc)
    if df is None or df.empty:
        return None

    if "Sheet" in df.columns and df["Sheet"].nunique() >= 2:
        sheets = list(df["Sheet"].dropna().unique())
        sub_b = df[df["Sheet"] == sheets[0]].reset_index(drop=True)
        sub_l = df[df["Sheet"] == sheets[1]].reset_index(drop=True)
        res = reconcile_tabular_datasets(sub_b, f"{doc['filename']} [{sheets[0]}]", sub_l, f"{doc['filename']} [{sheets[1]}]")
        return _enrich_missing_receipts_with_vault(res, docs)

    is_bank = "bank" in (doc.get("doc_type", "") + " " + doc.get("filename", "")).lower()
    partner = None
    for other in docs.values():
        if other.get("id") == doc.get("id"):
            continue
        if (other.get("file_format") or "PDF").upper() not in {"CSV", "XLSX"}:
            continue
        other_blob = (other.get("doc_type", "") + " " + other.get("filename", "")).lower()
        if is_bank and any(k in other_blob for k in ("ledger", "trial", "expense", "audit")):
            partner = other
            break
        if not is_bank and "bank" in other_blob:
            partner = other
            break

    if not partner:
        return None
    p_df = _get_document_dataframe(partner)
    if p_df is None or p_df.empty:
        return None

    if is_bank:
        res = reconcile_tabular_datasets(df, doc["filename"], p_df, partner["filename"])
    else:
        res = reconcile_tabular_datasets(p_df, partner["filename"], df, doc["filename"])
    return _enrich_missing_receipts_with_vault(res, docs)


def _doc_readiness_score(doc: dict) -> int:
    status = doc.get("review_status")
    if status == "Verified/Approved":
        return 100
    if status == "Confirmed Issue":
        return 0
    return max(0, min(100, 100 - int(doc.get("risk_score") or 0)))


@app.route("/api/documents/<doc_id>/export", methods=["GET"])
def export_document_csv(doc_id: str):
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Field", "Value"])
    writer.writerow(["Document ID", doc["id"]])
    writer.writerow(["Filename", doc["filename"]])
    writer.writerow(["File Format", doc.get("file_format", "PDF")])
    writer.writerow(["Document Type", doc["doc_type"]])
    writer.writerow(["Uploaded At (UTC)", doc["uploaded_at"]])
    writer.writerow(["Page / Chunk Count", doc["page_count"]])
    if doc.get("tabular_stats"):
        ts = doc["tabular_stats"]
        writer.writerow(["Row Count", ts["row_count"]])
        writer.writerow(["Column Count", ts["column_count"]])
        writer.writerow(["Missing Cells", ts["missing_cells"]])
        writer.writerow(["Duplicate Rows", ts["duplicate_rows"]])
    writer.writerow(["Word Count", doc["word_count"]])
    writer.writerow(["Audit Readiness Score (0-100)", _doc_readiness_score(doc)])
    writer.writerow(["Risk Score (0-100)", doc["risk_score"]])
    writer.writerow(["Risk Level", doc["risk_level"]])
    writer.writerow(["Detected Amounts Count", doc["signals"]["amount_count"]])
    writer.writerow(["Total Detected Value", f"${doc['signals']['total_amount']:,.2f}"])
    writer.writerow(["Largest Single Amount", f"${doc['signals']['max_amount']:,.2f}"])
    writer.writerow(["Detected References", ", ".join(doc["signals"]["references"]) or "None"])
    writer.writerow(["Review Status", doc["review_status"]])
    writer.writerow(["Reviewer Notes", doc["reviewer_notes"] or "None"])
    writer.writerow([])
    writer.writerow(["Flag Severity", "Flag Title", "Flag Detail"])
    for flag in doc["flags"]:
        writer.writerow([flag["severity"], flag["title"], flag["detail"]])

    ml_info = doc.get("ml_analysis") or {}
    if ml_info.get("status") == "completed":
        tiers = ml_info.get("risk_tier_counts") or {}
        fchecks = ml_info.get("forensic_checks") or {}
        writer.writerow([])
        writer.writerow(["ML Engine", ml_info.get("model_used", "")])
        writer.writerow(["ML Scored Rows", ml_info.get("total_scored_rows", 0)])
        writer.writerow(["ML Flagged Rows", f"{ml_info.get('flagged_rows_count', 0)} ({ml_info.get('flagged_rate_pct', 0)}%)"])
        writer.writerow(["Risk Tier Breakdown (High/Medium/Low)", f"{tiers.get('High', 0)} / {tiers.get('Medium', 0)} / {tiers.get('Low', 0)}"])
        writer.writerow([
            "Forensic Layer Hits",
            f"Duplicates={fchecks.get('duplicate_invoices_or_payments', 0)}, Split Payments={fchecks.get('split_payments', 0)}, "
            f"Statistical Outliers={fchecks.get('statistical_outliers', 0)}, Timing={fchecks.get('timing_anomalies', 0)}, "
            f"Round/Manual={fchecks.get('round_manual_entries', 0)}",
        ])
        writer.writerow(["Row #", "Entity", "Counterparty", "Category", "Amount", "Score (0-100)", "Tier", "ML Risk %", "Reasons"])
        for tr in ml_info.get("top_flagged_rows", []):
            writer.writerow([
                tr.get("row_number", ""),
                tr.get("entity", ""),
                tr.get("counterparty", ""),
                tr.get("category", ""),
                f"${tr.get('amount', 0):,.2f}",
                tr.get("risk_score_100", 0),
                tr.get("risk_tier", "Low"),
                f"{tr.get('risk_score_pct', 0)}%",
                "; ".join(tr.get("reasons", [])),
            ])

    ben = doc.get("benford_analysis") or {}
    if ben.get("status") == "completed":
        writer.writerow([])
        writer.writerow(["Benford's Law Conformity", f"{ben.get('conformity')} (MAD={ben.get('mad')}, Chi2={ben.get('chi_square')})"])

    coa = doc.get("categorization_summary") or {}
    if coa.get("status") == "completed" and coa.get("category_breakdown"):
        writer.writerow([])
        writer.writerow(["AI Chart of Accounts Categorization", coa.get("notes", "")])
        writer.writerow(["Category", "Row Count", "Total Amount"])
        for item in coa["category_breakdown"]:
            writer.writerow([item["category"], item["count"], f"${item['total_amount']:,.2f}"])

    item_reviews = doc.get("item_reviews") or {}
    if item_reviews:
        writer.writerow([])
        writer.writerow(["Line-by-Line Human Review Item", "Decision", "Reviewer", "Reviewed At (UTC)", "Notes"])
        for key, rev in item_reviews.items():
            writer.writerow([
                rev.get("label") or key,
                rev.get("status", ""),
                rev.get("reviewer", ""),
                rev.get("reviewed_at", ""),
                rev.get("notes", ""),
            ])

    recon_snap = _compute_doc_reconciliation_snapshot(doc, docs)
    if recon_snap:
        writer.writerow([])
        writer.writerow(["Reconciliation Snapshot", f"{recon_snap['bank_source']} vs {recon_snap['ledger_source']}"])
        writer.writerow(["Match Rate", f"{recon_snap['match_rate_pct']}%"])
        writer.writerow(["Unmatched Bank / Unmatched Ledger / Missing Receipts", f"{recon_snap['unmatched_bank_count']} / {recon_snap['unmatched_ledger_count']} / {recon_snap['missing_receipts_count']}"])
        writer.writerow(["Net Variance", f"${recon_snap['net_variance']:,.2f}"])

    csv_filename = f"audit_report_{os.path.splitext(doc['filename'])[0]}.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{csv_filename}"'},
    )


@app.route("/api/documents/<doc_id>/report", methods=["GET"])
def view_printable_audit_report(doc_id: str):
    """Render a standalone printable Executive Audit Pack (HTML / Print to PDF)."""
    docs = _load_documents()
    doc = docs.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404
    if _ensure_full_tabular_profile(doc, docs):
        _save_documents(docs)

    ml_info = doc.get("ml_analysis") or {}
    ben_info = doc.get("benford_analysis") or {}
    norm_info = doc.get("normalization_report") or {}
    coa_info = doc.get("categorization_summary") or {}
    recon_snap = _compute_doc_reconciliation_snapshot(doc, docs)
    return render_template(
        "report.html",
        doc=doc,
        ml=ml_info,
        benford=ben_info,
        norm=norm_info,
        coa=coa_info,
        recon=recon_snap,
        readiness_score=_doc_readiness_score(doc),
        generated_at=_utc_now_iso(),
    )


@app.route("/api/reconcile", methods=["POST"])
def reconcile_documents():
    """Reconcile bank statement rows against general ledger rows across two docs or two XLSX sheets."""
    payload = request.get_json(silent=True) or {}
    bank_doc_id = (payload.get("bank_doc_id") or "").strip()
    ledger_doc_id = (payload.get("ledger_doc_id") or "").strip()
    try:
        tolerance = max(0.0, float(payload.get("amount_tolerance", 0.01)))
        window_days = max(0, int(payload.get("date_window_days", 7)))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid tolerance or date window parameter."}), 400

    docs = _load_documents()
    if not bank_doc_id or not ledger_doc_id:
        return jsonify({"error": "Select both a Bank Statement source and a General Ledger source."}), 400

    bank_doc = docs.get(bank_doc_id)
    ledger_doc = docs.get(ledger_doc_id)
    if not bank_doc or not ledger_doc:
        vault_key, user_id, access_token = _current_vault_ctx()
        if vault_key != "default" and user_id and access_token:
            with _STORE_LOCK:
                _VAULT_SYNCED_USERS.discard(vault_key)
            docs = _load_documents()
            bank_doc = docs.get(bank_doc_id)
            ledger_doc = docs.get(ledger_doc_id)
    if not bank_doc or not ledger_doc:
        return jsonify({"error": "One or both selected documents were not found."}), 404

    bank_df = _get_document_dataframe(bank_doc)
    ledger_df = _get_document_dataframe(ledger_doc)
    if bank_df is None or ledger_df is None:
        missing = [
            d["filename"]
            for d, df_obj in ((bank_doc, bank_df), (ledger_doc, ledger_df))
            if df_obj is None
        ]
        return jsonify(
            {
                "error": (
                    f"Could not load {', '.join(missing)} from storage or local disk. "
                    "Re-upload any older file missing from cloud storage and retry."
                )
            }
        ), 400

    bank_label = bank_doc["filename"]
    ledger_label = ledger_doc["filename"]

    # If the user reconciles a multi-sheet workbook against itself (e.g. Bank_Statement vs Trial_Balance)
    if bank_doc_id == ledger_doc_id and "Sheet" in bank_df.columns:
        sheets = list(bank_df["Sheet"].dropna().unique())
        if len(sheets) < 2:
            return jsonify({"error": "Selected single-sheet workbook needs another document to reconcile against."}), 400
        sheet_b = (payload.get("bank_sheet") or sheets[0]).strip()
        sheet_l = (payload.get("ledger_sheet") or sheets[1]).strip()
        sub_b = bank_df[bank_df["Sheet"] == sheet_b].reset_index(drop=True)
        sub_l = ledger_df[ledger_df["Sheet"] == sheet_l].reset_index(drop=True)
        bank_label = f"{bank_doc['filename']} [{sheet_b}]"
        ledger_label = f"{ledger_doc['filename']} [{sheet_l}]"
        result = reconcile_tabular_datasets(sub_b, bank_label, sub_l, ledger_label, tolerance, window_days)
    else:
        result = reconcile_tabular_datasets(bank_df, bank_label, ledger_df, ledger_label, tolerance, window_days)

    result = _enrich_missing_receipts_with_vault(result, docs)
    return jsonify({"reconciliation": result})


def _resolve_scope_documents(docs: dict, payload: dict) -> tuple[list[dict] | None, tuple | None]:
    """Resolve optional `doc_ids` list or single `doc_id` from a JSON payload."""
    raw_doc_ids = payload.get("doc_ids")
    if isinstance(raw_doc_ids, list) and len(raw_doc_ids) > 0:
        clean_ids: list[str] = []
        seen_ids: set[str] = set()
        for item in raw_doc_ids:
            sid = str(item or "").strip()
            if sid and sid not in seen_ids:
                seen_ids.add(sid)
                clean_ids.append(sid)
        if clean_ids:
            selected: list[dict] = []
            for sid in clean_ids:
                doc = docs.get(sid)
                if not doc:
                    return None, (jsonify({"error": "One or more selected documents were not found."}), 404)
                selected.append(doc)
            return selected, None

    doc_id = (payload.get("doc_id") or "").strip()
    if doc_id:
        target_doc = docs.get(doc_id)
        if not target_doc:
            return None, (jsonify({"error": "Selected document was not found."}), 404)
        return [target_doc], None

    return None, None


@app.route("/api/audit-query", methods=["POST"])
def audit_query():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Please enter an audit question."}), 400

    docs = _load_documents()
    if not docs:
        return jsonify({"error": "Upload at least one financial file before running an audit query."}), 400

    selected_docs, err_resp = _resolve_scope_documents(docs, payload)
    if err_resp:
        return err_resp
    scope_docs = selected_docs if selected_docs is not None else list(docs.values())

    upgraded = False
    for d in scope_docs:
        if _ensure_full_tabular_profile(d, docs):
            upgraded = True
    if upgraded:
        _save_documents(docs)

    chunks = _retrieve_relevant_pages(scope_docs, question, top_k=5)
    if not chunks:
        return jsonify(
            {
                "answer": "No extractable text or rows were found in the selected file(s). Scanned PDFs require OCR before text-based Q&A.",
                "citations": [],
                "powered_by": "Extractive Fallback",
            }
        )

    citations = [
        {
            "doc_id": c["doc_id"],
            "filename": c["filename"],
            "file_format": c["file_format"],
            "doc_type": c["doc_type"],
            "page": c["page"],
            "label": c["label"],
            "vector_score": round(float(c.get("vector_score", 0.0)), 1),
            "snippet": (c["text"][:280].rsplit(" ", 1)[0] + "...") if len(c["text"]) > 280 else c["text"],
        }
        for c in chunks
    ]

    client = _get_groq_client()
    if not client:
        summary_lines = [
            f"- [{c['filename']} — {c['label']}]: {c['text'][:220].replace(chr(10), ' ')}..."
            for c in chunks[:3]
        ]
        return jsonify(
            {
                "answer": "GROQ_API_KEY is not configured. Showing top matching excerpts from your uploaded documents:\n\n"
                + "\n".join(summary_lines),
                "citations": citations,
                "powered_by": "Extractive Fallback",
            }
        )

    context_blocks = "\n\n".join(
        f"SOURCE [{c['filename']} — {c['label']} | Format: {c['file_format']} | Type: {c['doc_type']}]:\n{c['text']}"
        for c in chunks
    )
    system_prompt = (
        "You are AuditAI, an expert financial auditing and compliance assistant. "
        "Answer the user's question strictly using the provided document excerpts (PDF pages/chunks, policy rules, CSV ledgers, XLSX sheets, or live cross-checks). "
        "Always cite sources inline using [Filename — Rule/Page] or [Filename — Row N]. "
        "When comparing rows scored by ML models, explain the causal past-only behavioral features (prior vendor/account history, duplicate amounts, threshold differences) shown in the excerpts. "
        "When answering compliance, quarterly spend jump, or unmatched withdrawal queries, list exact vendor names, dollar amounts, row numbers, and violated policy or regulatory controls (US GAAP / IRS Pub 463 / SOX 404). "
        "If the excerpts do not contain enough information, state clearly what is missing without inventing numbers."
    )
    header_text = f"Question: {question}"

    try:
        model_name = GROQ_MODEL_NAME
        answer_text = _call_groq_with_budget(
            client,
            system_prompt=system_prompt,
            header_text=header_text,
            context_text=f"Retrieved Document Excerpts:\n{context_blocks}",
            max_tokens=1250,
            temperature=0.2,
        )
        return jsonify(
            {
                "answer": answer_text,
                "citations": citations,
                "powered_by": f"Groq ({model_name})",
            }
        )
    except Exception as exc:
        summary_lines = [
            f"- [{c['filename']} — {c['label']}]: {c['text'][:220].replace(chr(10), ' ')}..."
            for c in chunks[:3]
        ]
        return jsonify(
            {
                "answer": f"Groq API call unavailable ({exc}). Showing top retrieved excerpts instead:\n\n"
                + "\n".join(summary_lines),
                "citations": citations,
                "powered_by": "Extractive Fallback",
            }
        )
    finally:
        client.close()


@app.route("/api/compliance-check", methods=["POST"])
def compliance_check():
    """Cross-check ledger/tabular files against uploaded Expense Policies + US GAAP / IRS / SOX baseline."""
    payload = request.get_json(silent=True) or {}

    docs = _load_documents()
    if not docs:
        return jsonify({"error": "Upload at least one financial file before running a compliance check."}), 400

    target_docs, err_resp = _resolve_scope_documents(docs, payload)
    if err_resp:
        return err_resp

    docs_to_upgrade = target_docs if target_docs is not None else list(docs.values())
    upgraded = False
    for d in docs_to_upgrade:
        if _ensure_full_tabular_profile(d, docs):
            upgraded = True
    if upgraded:
        _save_documents(docs)

    result = run_policy_compliance_cross_check(
        list(docs.values()),
        target_doc=None,
        get_df_fn=_get_document_dataframe,
        target_docs=target_docs,
    )
    result["powered_by"] = "Policy & Regulatory Rule Engine (US GAAP / IRS Pub 463 / SOX 404)"

    client = _get_groq_client()
    if client and result.get("findings"):
        try:
            verdict = _call_groq_with_budget(
                client,
                system_prompt=(
                    "You are a senior CPA and SOX compliance reviewer. Summarize these automated policy & regulatory "
                    "audit findings in 3 concise actionable bullet points citing rule IDs and row numbers."
                ),
                header_text="Compliance Cross-Check Executive Verdict:",
                context_text=result.get("summary_text", ""),
                max_tokens=450,
                temperature=0.2,
            )
            result["groq_verdict"] = verdict
            result["powered_by"] = f"Rule Engine + Groq ({GROQ_MODEL_NAME})"
        except Exception:
            pass
        finally:
            client.close()

    return jsonify({"compliance": result})


def _supabase_url() -> str:
    return os.getenv("SUPABASE_URL", "").strip().rstrip("/")


def _supabase_key() -> str:
    return os.getenv("SUPABASE_KEY", "").strip()


def _auth_is_enabled() -> bool:
    return bool(_supabase_url() and _supabase_key())


def _should_enforce_auth() -> bool:
    if app.config.get("ENFORCE_AUTH_IN_TESTS"):
        return _auth_is_enabled()
    return _auth_is_enabled() and not app.config.get("TESTING", False)


def _safe_next_url(raw_next: str | None) -> str:
    candidate = (raw_next or "").strip()
    if candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    return "/dashboard"


def _extract_supabase_error(resp: httpx.Response, fallback: str) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            return (
                data.get("msg")
                or data.get("error_description")
                or data.get("message")
                or data.get("error")
                or fallback
            )
    except Exception:
        pass
    return fallback


def _sync_supabase_user_profile(access_token: str, user_obj: dict, extra: dict | None = None) -> dict:
    """Upsert and fetch the authenticated user's row in Supabase `public.user_profiles`."""
    uid = user_obj.get("id", "")
    email = (user_obj.get("email") or "").strip().lower()
    meta = user_obj.get("user_metadata") or {}
    app_meta = user_obj.get("app_metadata") or {}
    extra = extra or {}

    full_name = (
        extra.get("full_name")
        or meta.get("full_name")
        or meta.get("name")
        or (email.split("@")[0] if email else "Auditor")
    ).strip()
    company_name = (extra.get("company_name") or meta.get("company_name") or "").strip()
    role = (extra.get("role") or meta.get("role") or "auditor").strip()
    provider = (app_meta.get("provider") or extra.get("auth_provider") or "email").strip()
    avatar_url = (meta.get("avatar_url") or meta.get("picture") or "").strip()

    profile = {
        "id": uid,
        "email": email,
        "full_name": full_name,
        "company_name": company_name,
        "role": role,
        "auth_provider": provider,
        "avatar_url": avatar_url,
        "profile_synced": False,
    }

    sb_url, sb_key = _supabase_url(), _supabase_key()
    if not (sb_url and sb_key and access_token and uid):
        return profile

    upsert_payload = {
        "id": uid,
        "email": email,
        "full_name": full_name,
        "company_name": company_name,
        "role": role,
        "auth_provider": provider,
        "avatar_url": avatar_url,
        "last_login_at": _utc_now_iso(),
    }
    try:
        with httpx.Client(timeout=12.0) as http:
            resp = http.post(
                f"{sb_url}/rest/v1/user_profiles?on_conflict=id",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                    "Prefer": "resolution=merge-duplicates,return=representation",
                },
                json=upsert_payload,
            )
            if resp.status_code in (200, 201):
                rows = resp.json()
                row = rows[0] if isinstance(rows, list) and rows else (rows if isinstance(rows, dict) else {})
                profile["full_name"] = row.get("full_name") or full_name
                profile["company_name"] = row.get("company_name") or company_name
                profile["role"] = row.get("role") or role
                profile["auth_provider"] = row.get("auth_provider") or provider
                profile["avatar_url"] = row.get("avatar_url") or avatar_url
                profile["profile_synced"] = True
            else:
                profile["profile_notice"] = (
                    "Authenticated via Supabase Auth. Run supabase/schema.sql in Supabase SQL Editor to enable user_profiles sync."
                )
    except Exception:
        profile["profile_notice"] = "Profile sync skipped (network unavailable)."
    return profile


@app.before_request
def enforce_supabase_authentication():
    public_exact = {"/", "/login", "/signup", "/auth/callback", "/logout"}
    public_prefixes = ("/static/", "/api/auth/")
    if request.path in public_exact or request.path.startswith(public_prefixes):
        return None
    if not _should_enforce_auth():
        return None
    if session.get("user"):
        return None
    if request.path.startswith("/api/"):
        return jsonify({"error": "Authentication required. Please log in."}), 401
    return redirect(url_for("login_page", next=request.path))


@app.route("/login", methods=["GET"])
def login_page():
    next_url = _safe_next_url(request.args.get("next"))
    if session.get("user") and not app.config.get("TESTING"):
        return redirect(next_url)
    return render_template(
        "auth.html",
        mode="login",
        next_url=next_url,
        supabase_url=_supabase_url(),
        supabase_key=_supabase_key(),
        auth_enabled=_auth_is_enabled(),
    )


@app.route("/signup", methods=["GET"])
def signup_page():
    next_url = _safe_next_url(request.args.get("next"))
    if session.get("user") and not app.config.get("TESTING"):
        return redirect(next_url)
    return render_template(
        "auth.html",
        mode="signup",
        next_url=next_url,
        supabase_url=_supabase_url(),
        supabase_key=_supabase_key(),
        auth_enabled=_auth_is_enabled(),
    )


@app.route("/auth/callback", methods=["GET"])
def auth_callback_page():
    return render_template(
        "auth_callback.html",
        next_url=_safe_next_url(request.args.get("next")),
        supabase_url=_supabase_url(),
        supabase_key=_supabase_key(),
    )


def _establish_user_session(profile: dict, access_token: str) -> None:
    session.permanent = True
    session["user"] = {
        k: profile[k]
        for k in ("id", "email", "full_name", "company_name", "role", "auth_provider", "avatar_url", "profile_synced")
        if k in profile
    }
    if profile.get("profile_notice"):
        session["user"]["profile_notice"] = profile["profile_notice"]
    session["sb_access_token"] = access_token
    safe_uid = re.sub(r"[^a-zA-Z0-9_-]", "", str(profile.get("id") or ""))
    if safe_uid:
        _VAULT_SYNCED_USERS.discard(f"user_{safe_uid}")


def _clear_user_session() -> None:
    vault_key, _, _ = _current_vault_ctx()
    if vault_key != "default":
        _VAULT_SYNCED_USERS.discard(vault_key)
    session.clear()


@app.route("/logout", methods=["GET"])
def logout_page():
    _clear_user_session()
    return redirect(url_for("login_page"))


@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    user = session.get("user")
    return jsonify(
        {
            "authenticated": bool(user),
            "user": user,
            "auth_enabled": _auth_is_enabled(),
        }
    )


@app.route("/api/auth/signup", methods=["POST"])
def auth_signup():
    if not _auth_is_enabled():
        return jsonify({"error": "Supabase Auth is not configured in .env."}), 503

    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""
    full_name = (payload.get("full_name") or "").strip()[:120]
    company_name = (payload.get("company_name") or "").strip()[:120]
    next_url = _safe_next_url(payload.get("next"))

    if not email or "@" not in email:
        return jsonify({"error": "Please enter a valid email address."}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters long."}), 400

    try:
        with httpx.Client(timeout=15.0) as http:
            resp = http.post(
                f"{_supabase_url()}/auth/v1/signup",
                headers={"apikey": _supabase_key(), "Content-Type": "application/json"},
                json={
                    "email": email,
                    "password": password,
                    "data": {
                        "full_name": full_name or email.split("@")[0],
                        "company_name": company_name,
                        "role": "auditor",
                    },
                },
            )
    except Exception as exc:
        return jsonify({"error": f"Unable to reach Supabase Auth: {exc}"}), 502

    if resp.status_code >= 400:
        return jsonify({"error": _extract_supabase_error(resp, "Sign up failed.")}), 400

    data = resp.json()
    sb_session = data.get("session") if isinstance(data.get("session"), dict) else data
    access_token = sb_session.get("access_token") if isinstance(sb_session, dict) else None
    sb_user = data.get("user") or (sb_session.get("user") if isinstance(sb_session, dict) else None)

    if access_token and sb_user:
        profile = _sync_supabase_user_profile(
            access_token,
            sb_user,
            extra={"full_name": full_name, "company_name": company_name, "auth_provider": "email"},
        )
        _establish_user_session(profile, access_token)
        return jsonify({"authenticated": True, "user": profile, "redirect": next_url}), 201

    return jsonify(
        {
            "authenticated": False,
            "confirmation_required": True,
            "message": "Account created! Please check your email inbox to confirm your account before signing in.",
        }
    ), 201


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    if not _auth_is_enabled():
        return jsonify({"error": "Supabase Auth is not configured in .env."}), 503

    payload = request.get_json(silent=True) or {}
    email = (payload.get("email") or "").strip().lower()
    password = payload.get("password") or ""
    next_url = _safe_next_url(payload.get("next"))

    if not email or not password:
        return jsonify({"error": "Email and password are required."}), 400

    try:
        with httpx.Client(timeout=15.0) as http:
            resp = http.post(
                f"{_supabase_url()}/auth/v1/token?grant_type=password",
                headers={"apikey": _supabase_key(), "Content-Type": "application/json"},
                json={"email": email, "password": password},
            )
    except Exception as exc:
        return jsonify({"error": f"Unable to reach Supabase Auth: {exc}"}), 502

    if resp.status_code >= 400:
        return jsonify({"error": _extract_supabase_error(resp, "Invalid email or password.")}), 401

    data = resp.json()
    access_token = data.get("access_token")
    sb_user = data.get("user")
    if not access_token or not sb_user:
        return jsonify({"error": "Supabase did not return an active user session."}), 401

    profile = _sync_supabase_user_profile(access_token, sb_user)
    _establish_user_session(profile, access_token)
    return jsonify({"authenticated": True, "user": profile, "redirect": next_url}), 200


@app.route("/api/auth/session", methods=["POST"])
def auth_exchange_oauth_session():
    """Verify a Supabase OAuth (Google) access_token server-side, sync user_profiles, and establish session."""
    if not _auth_is_enabled():
        return jsonify({"error": "Supabase Auth is not configured in .env."}), 503

    payload = request.get_json(silent=True) or {}
    access_token = (payload.get("access_token") or "").strip()
    next_url = _safe_next_url(payload.get("next"))
    if not access_token:
        return jsonify({"error": "Missing Supabase access_token."}), 400

    try:
        with httpx.Client(timeout=15.0) as http:
            resp = http.get(
                f"{_supabase_url()}/auth/v1/user",
                headers={
                    "apikey": _supabase_key(),
                    "Authorization": f"Bearer {access_token}",
                },
            )
    except Exception as exc:
        return jsonify({"error": f"Unable to verify Supabase user token: {exc}"}), 502

    if resp.status_code != 200:
        return jsonify({"error": _extract_supabase_error(resp, "Invalid or expired authentication token.")}), 401

    sb_user = resp.json()
    profile = _sync_supabase_user_profile(access_token, sb_user)
    _establish_user_session(profile, access_token)
    return jsonify({"authenticated": True, "user": profile, "redirect": next_url}), 200


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    _clear_user_session()
    return jsonify({"ok": True, "redirect": "/login"}), 200


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)
