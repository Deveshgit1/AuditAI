"""Vector RAG ranking (TF-IDF Cosine Similarity) and Policy & Regulatory Compliance Cross-Checker (PRD 4.3)."""

from __future__ import annotations

import os
import re
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ml_inference import extract_transaction_amounts

REGULATORY_BASELINE_RULES = [
    {
        "rule_id": "SOX-404-APPROVAL",
        "title": "Dual-Approval Control (>= $10,000)",
        "source": "SOX Section 404 / Internal Control Baseline",
        "severity": "Medium",
        "kind": "amount_cap",
        "threshold": 10000.0,
        "keywords": (),
        "detail": "Single disbursements >= $10,000 require documented executive sign-off and PO matching under SOX Section 404.",
    },
    {
        "rule_id": "IRS-TRAVEL-SUBST",
        "title": "Travel, Meals & Lodging Substantiation",
        "source": "IRS Publication 463 / Standard T&E Policy",
        "severity": "Medium",
        "kind": "category_cap",
        "threshold": 1500.0,
        "keywords": ("travel", "flight", "airfare", "hotel", "lodging", "meal", "meals", "dining", "entertainment", "taxi", "uber"),
        "detail": "Travel & entertainment charges above $1,500 require itemized receipts, attendees, and business purpose documentation.",
    },
    {
        "rule_id": "GAAP-CUTOFF-MANUAL",
        "title": "Weekend & Manual Adjusting Journal Controls",
        "source": "US GAAP Period Cutoff / Audit Standard",
        "severity": "Medium",
        "kind": "timing_manual",
        "threshold": 0.0,
        "keywords": (),
        "detail": "Entries posted on weekends, off-hours, or marked as manual/adjusting require independent controller review.",
    },
    {
        "rule_id": "SOX-SPLIT-STRUCTURING",
        "title": "Split-Payment Threshold Circumvention",
        "source": "SOX Anti-Structuring / AP Policy",
        "severity": "High",
        "kind": "forensic_flag",
        "forensic_key": "split_payments",
        "detail": "Multiple disbursements to the same vendor within a short window intentionally kept below $5k/$10k/$25k approval limits.",
    },
    {
        "rule_id": "AP-DUPLICATE-INV",
        "title": "Duplicate Invoice / Payment Prevention",
        "source": "AP Three-Way Match / Duplicate Control",
        "severity": "High",
        "kind": "forensic_flag",
        "forensic_key": "duplicate_invoices_or_payments",
        "detail": "Duplicate invoice/reference IDs or repeated identical payments to the same counterparty risk double-disbursement.",
    },
]

CATEGORY_KEYWORDS_MAP = {
    "travel": ("travel", "flight", "airfare", "airline", "hotel", "lodging", "mileage", "transport"),
    "meals": ("meal", "meals", "dining", "restaurant", "food", "per diem", "catering"),
    "software": ("software", "saas", "cloud", "subscription", "hosting"),
    "consulting": ("consulting", "advisory", "legal", "professional services", "contractor"),
    "supplies": ("supplies", "office", "equipment", "hardware", "stationery"),
}


def vector_rank_chunks(query: str, chunks: list[dict]) -> list[dict]:
    """Rank candidate RAG chunks with TF-IDF bigram cosine similarity and attach `vector_score`."""
    if not chunks or not query or not query.strip():
        return chunks

    corpus = [
        f"{c.get('filename', '')} {c.get('label', '')} {c.get('doc_type', '')} {c.get('text', '')}"
        for c in chunks
    ]
    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            max_features=8000,
        )
        tfidf_matrix = vectorizer.fit_transform([query] + corpus)
        sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    except ValueError:
        sims = np.zeros(len(chunks), dtype=float)

    enriched = []
    for chunk, sim in zip(chunks, sims):
        c_copy = dict(chunk)
        vec_pct = round(float(max(0.0, min(1.0, sim))) * 100.0, 1)
        c_copy["vector_score"] = vec_pct
        c_copy["score"] = float(c_copy.get("score", 0)) + (float(sim) * 240.0)
        enriched.append(c_copy)
    return enriched


def is_policy_document(doc: dict) -> bool:
    """Return True if an uploaded document is an internal policy, compliance guide, or tax rulebook."""
    doc_type = (doc.get("doc_type") or "").strip().lower()
    fname = (doc.get("filename") or "").strip().lower()
    if doc_type == "expense policy":
        return True
    if doc_type == "financial report" and any(k in fname for k in ("policy", "guideline", "compliance", "gaap", "sox", "irs", "handbook", "rule")):
        return True
    return any(k in fname for k in ("policy", "compliance", "guideline", "handbook", "gaap", "sox", "irs"))


def extract_rules_from_policy_doc(doc: dict) -> list[dict]:
    """Parse monetary caps & approval rules from an uploaded Expense Policy / compliance PDF or CSV."""
    pages = doc.get("pages") or []
    full_text = "\n".join(p.get("text", "") for p in pages if p.get("text"))
    if not full_text:
        return []

    rules: list[dict] = []
    seen_sigs: set[tuple] = set()
    lines = re.split(r"(?<=[.!?])\s+|\r?\n+", full_text)

    for ln in lines:
        clean_ln = " ".join(ln.split()).strip()
        if len(clean_ln) < 12 or len(clean_ln) > 260:
            continue
        low = clean_ln.lower()
        if not any(
            k in low
            for k in (
                "limit", "cap", "max", "exceed", "require", "approval", "per diem",
                "prohibit", "policy", "receipt", "threshold", "must not", "travel", "meal",
            )
        ):
            continue

        dollar_matches = re.findall(r"\$\s*([\d,]+(?:\.\d{1,2})?)", clean_ln)
        if not dollar_matches:
            continue

        for raw_amt in dollar_matches[:2]:
            try:
                cap = float(raw_amt.replace(",", ""))
            except ValueError:
                continue
            if cap <= 0:
                continue

            matched_cats: list[str] = []
            for cat_name, kws in CATEGORY_KEYWORDS_MAP.items():
                if any(kw in low for kw in kws):
                    matched_cats.extend(kws)

            is_receipt_rule = "receipt" in low and ("require" in low or "missing" in low or "attach" in low)
            kind = "receipt_cap" if is_receipt_rule else ("category_cap" if matched_cats else "amount_cap")
            sig = (kind, round(cap, 2), tuple(matched_cats[:3]))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)

            cat_label = ", ".join(
                k for k, kws in CATEGORY_KEYWORDS_MAP.items() if any(w in matched_cats for w in kws)
            )
            title = (
                f"Policy {cat_label.title()} Cap (${cap:,.2f})"
                if cat_label
                else (f"Receipt / Reference Cap (${cap:,.2f})" if is_receipt_rule else f"Policy Approval Threshold (${cap:,.2f})")
            )
            rules.append(
                {
                    "rule_id": f"POL-{len(rules) + 1}",
                    "title": title,
                    "source": f"{doc.get('filename', 'Expense Policy')} (Uploaded Policy)",
                    "severity": "High" if cap >= 5000 else "Medium",
                    "kind": kind,
                    "threshold": cap,
                    "keywords": tuple(matched_cats),
                    "detail": clean_ln,
                }
            )
            if len(rules) >= 12:
                return rules
    return rules


def _first_col(df: pd.DataFrame, hints: tuple[str, ...]) -> str | None:
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    for h in hints:
        if h in lower_map:
            return lower_map[h]
    for h in hints:
        for low, orig in lower_map.items():
            if h in low:
                return orig
    return None


def run_policy_compliance_cross_check(
    docs: list[dict],
    target_doc: dict | None,
    get_df_fn: Callable[[dict], pd.DataFrame | None],
    target_docs: list[dict] | None = None,
) -> dict:
    """Cross-check ledger/tabular transactions against uploaded Expense Policies + US GAAP/IRS/SOX baseline."""
    policy_docs = [d for d in docs if is_policy_document(d)]
    extracted_rules: list[dict] = []
    for pdoc in policy_docs:
        extracted_rules.extend(extract_rules_from_policy_doc(pdoc))

    active_rules = extracted_rules + list(REGULATORY_BASELINE_RULES)
    if target_docs is not None:
        seen_ledger_ids: set[str] = set()
        ledger_docs = []
        for d in target_docs:
            if (d.get("file_format") or "PDF").upper() in {"CSV", "XLSX"}:
                did = d.get("id")
                if did and did in seen_ledger_ids:
                    continue
                if did:
                    seen_ledger_ids.add(did)
                ledger_docs.append(d)
    elif target_doc is not None:
        ledger_docs = [target_doc] if (target_doc.get("file_format") or "PDF").upper() in {"CSV", "XLSX"} else []
    else:
        ledger_docs = [d for d in docs if (d.get("file_format") or "PDF").upper() in {"CSV", "XLSX"}]

    policy_sources = [d["filename"] for d in policy_docs] + ["US GAAP / IRS Pub 463 / SOX 404 Baseline"]

    if not ledger_docs:
        return {
            "status": "no_ledgers",
            "policy_sources": policy_sources,
            "uploaded_policy_count": len(policy_docs),
            "checked_ledgers": [],
            "checked_ledger_count": 0,
            "rules_evaluated": len(active_rules),
            "violations_count": 0,
            "findings": [],
            "summary_text": "Upload a CSV or XLSX ledger to cross-check transactions against compliance policies.",
        }

    findings: list[dict] = []

    for ldoc in ledger_docs:
        df = get_df_fn(ldoc)
        if df is None or df.empty:
            continue

        amounts = extract_transaction_amounts(df)
        cat_col = _first_col(df, ("ai_category", "category", "account_name", "account_type", "type"))
        desc_col = _first_col(df, ("description", "notes", "memo", "narration"))
        vendor_col = _first_col(df, ("vendor", "counterparty", "merchant", "payee", "entity", "name"))
        date_col = _first_col(df, ("entry_date", "date", "posted", "timestamp"))
        ref_col = _first_col(df, ("invoice_id", "invoice", "reference", "ref", "transaction_id"))

        search_series = pd.Series([""] * len(df), index=df.index, dtype="string")
        if cat_col:
            search_series = search_series + " " + df[cat_col].astype("string").fillna("")
        if desc_col:
            search_series = search_series + " " + df[desc_col].astype("string").fillna("")
        if vendor_col:
            search_series = search_series + " " + df[vendor_col].astype("string").fillna("")
        search_lower = search_series.str.lower()

        ml_info = ldoc.get("ml_analysis") or {}
        fchecks = ml_info.get("forensic_checks") or {}

        for rule in active_rules:
            kind = rule["kind"]
            viol_mask = None

            if kind == "category_cap" and rule.get("keywords"):
                kw_pat = "|".join(re.escape(k) for k in rule["keywords"])
                viol_mask = search_lower.str.contains(kw_pat, regex=True, na=False) & (amounts > float(rule["threshold"]))
            elif kind == "amount_cap":
                viol_mask = amounts >= float(rule["threshold"])
            elif kind == "receipt_cap":
                if ref_col:
                    ref_clean = df[ref_col].astype("string").fillna("").str.strip().str.lower()
                    missing_ref = ref_clean.isin({"", "nan", "none", "null", "n/a", "-"})
                else:
                    missing_ref = pd.Series(True, index=df.index)
                viol_mask = (amounts >= float(rule["threshold"])) & missing_ref
            elif kind == "timing_manual":
                if "AI_Flag_Reasons" in df.columns:
                    reasons_l = df["AI_Flag_Reasons"].astype("string").fillna("").str.lower()
                    viol_mask = reasons_l.str.contains("weekend|late-night|manual|adjusting", regex=True, na=False)
                else:
                    viol_mask = pd.Series(False, index=df.index)
            elif kind == "forensic_flag":
                fkey = rule.get("forensic_key", "")
                hit_cnt = int(fchecks.get(fkey, 0) or 0)
                if hit_cnt > 0:
                    pat = "split payment" if fkey == "split_payments" else "duplicate"
                    if "AI_Flag_Reasons" in df.columns:
                        viol_mask = df["AI_Flag_Reasons"].astype("string").fillna("").str.lower().str.contains(pat, regex=True, na=False)
                    else:
                        viol_mask = pd.Series(False, index=df.index)
                    if not viol_mask.any():
                        findings.append(
                            {
                                "rule_id": rule["rule_id"],
                                "rule_title": rule["title"],
                                "rule_source": rule["source"],
                                "severity": rule["severity"],
                                "detail": f"{rule['detail']} ({hit_cnt} row(s) flagged in {ldoc['filename']}).",
                                "violation_count": hit_cnt,
                                "doc_id": ldoc["id"],
                                "filename": ldoc["filename"],
                                "matching_rows": [],
                            }
                        )
                        continue
                else:
                    continue

            if viol_mask is not None and viol_mask.any():
                hit_indices = list(df.index[viol_mask])[:15]
                rows_preview = []
                for r_idx in hit_indices:
                    rows_preview.append(
                        {
                            "row_number": int(r_idx) + 1,
                            "vendor": str(df.at[r_idx, vendor_col])[:40] if vendor_col else "—",
                            "category": str(df.at[r_idx, cat_col])[:32] if cat_col else "—",
                            "amount": round(float(amounts.loc[r_idx]), 2),
                            "date": str(df.at[r_idx, date_col])[:20] if date_col else "—",
                        }
                    )
                total_hits = int(viol_mask.sum())
                findings.append(
                    {
                        "rule_id": rule["rule_id"],
                        "rule_title": rule["title"],
                        "rule_source": rule["source"],
                        "severity": rule["severity"],
                        "detail": f"{rule['detail']} Found {total_hits:,} matching row(s) in {ldoc['filename']}.",
                        "violation_count": total_hits,
                        "doc_id": ldoc["id"],
                        "filename": ldoc["filename"],
                        "matching_rows": rows_preview,
                    }
                )

    sev_rank = {"High": 0, "Medium": 1, "Low": 2}
    findings.sort(key=lambda item: (sev_rank.get(item["severity"], 3), -item["violation_count"]))

    summary_lines = [
        f"[Policy & Regulatory Compliance Cross-Check across {len(ledger_docs)} ledger(s)]",
        f"Ledgers Checked: {', '.join(d.get('filename', '') for d in ledger_docs)}",
        f"Active Sources: {', '.join(policy_sources)}",
        f"Rules Evaluated: {len(active_rules)} | Findings Triggered: {len(findings)}",
    ]
    for f in findings[:6]:
        row_refs = ", ".join(f"Row {r['row_number']} (${r['amount']:,.2f})" for r in f["matching_rows"][:4])
        summary_lines.append(
            f"- [{f['severity']}] {f['rule_title']} ({f['rule_source']}): {f['violation_count']}x in {f['filename']}"
            + (f" [{row_refs}]" if row_refs else "")
        )

    return {
        "status": "completed",
        "policy_sources": policy_sources,
        "uploaded_policy_count": len(policy_docs),
        "checked_ledgers": [{"id": d.get("id"), "filename": d.get("filename")} for d in ledger_docs],
        "checked_ledger_count": len(ledger_docs),
        "rules_evaluated": len(active_rules),
        "violations_count": sum(f["violation_count"] for f in findings),
        "findings": findings,
        "summary_text": "\n".join(summary_lines),
    }
