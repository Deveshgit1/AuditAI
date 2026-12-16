"""Automated integration and regression tests for AuditAI platform & ML inference."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import api.index as app_mod  # noqa: E402
from src.compliance_rag import (  # noqa: E402
    extract_rules_from_policy_doc,
    run_policy_compliance_cross_check,
    vector_rank_chunks,
)
from src.ml_inference import (  # noqa: E402
    analyze_benfords_law,
    available_models,
    categorize_tabular_transactions,
    get_model_bundle,
    reconcile_tabular_datasets,
    score_tabular_with_ml,
)


class MLInferenceAndForensicsTests(unittest.TestCase):
    def test_all_nine_models_registered(self):
        models = available_models()
        for expected in (
            "banksim",
            "coa_categorizer",
            "company_ledger_uk",
            "company_ledger_us",
            "delaware_coa",
            "ieee_cis",
            "iforest",
            "paysim",
            "uci_audit",
        ):
            self.assertIn(expected, models)

    def test_delaware_checkbook_disbursement_categorization(self):
        df = pd.DataFrame(
            [
                {"check_date": "2024-07-15", "vendor": "DELMARVA POWER", "department": "DEPT OF HEALTH", "division": "ADMIN", "fund_type": "GENERAL", "amount": 1850.0, "category": ""},
                {"check_date": "2024-07-16", "vendor": "STAPLES BUSINESS ADVANTAGE", "department": "DEPT OF EDUCATION", "division": "SCHOOLS", "fund_type": "GENERAL", "amount": 240.0, "category": ""},
                {"check_date": "2024-07-17", "vendor": "XEROX CORP", "department": "DEPT OF JUSTICE", "division": "LEGAL", "fund_type": "GENERAL", "amount": 920.0, "category": ""},
            ]
        )
        enriched, summary = categorize_tabular_transactions(df)
        self.assertEqual(summary["status"], "completed")
        self.assertIn("delaware_coa", summary["model_used"])
        self.assertEqual(summary["auto_categorized_rows"], 3)
        self.assertIn("AI_Category", enriched.columns)

    def test_coa_categorizer_bundle_and_predictions(self):
        from sklearn.isotonic import IsotonicRegression

        bundle = get_model_bundle("coa_categorizer")
        self.assertIsNotNone(bundle)
        self.assertEqual(set(bundle.keys()), {"model", "calibrator", "threshold", "features"})
        self.assertIsInstance(bundle["calibrator"], IsotonicRegression)

        df = pd.DataFrame(
            [
                {"Vendor": "Gusto Payroll Services", "Description": "biweekly staff payroll", "Debit": 18500.0, "Credit": 0.0, "Category": ""},
                {"Vendor": "ConEdison Electric", "Description": "monthly office electric utility", "Debit": 410.0, "Credit": 0.0, "Category": "N/A"},
                {"Vendor": "Delta Air Lines", "Description": "flight booking onsite client visit", "Debit": 680.0, "Credit": 0.0, "Category": "Uncategorized"},
                {"Vendor": "Internal Revenue Service", "Description": "quarterly estimated tax deposit", "Debit": 9500.0, "Credit": 0.0, "Category": ""},
                {"Vendor": "Uline Packaging", "Description": "shipping boxes and printer toner", "Debit": 245.0, "Credit": 0.0, "Category": ""},
                {"Vendor": "Client Settlement Wire", "Description": "customer invoice payment received", "Debit": 0.0, "Credit": 12000.0, "Category": ""},
                {"Vendor": "Custom Vendor", "Description": "custom item", "Debit": 100.0, "Credit": 0.0, "Category": "Custom Pre-Labeled"},
            ]
        )
        enriched, summary = categorize_tabular_transactions(df)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["auto_categorized_rows"], 6)
        self.assertEqual(summary["preserved_existing_rows"], 1)
        self.assertEqual(enriched.loc[0, "AI_Category"], "Payroll")
        self.assertEqual(enriched.loc[1, "AI_Category"], "Utilities")
        self.assertEqual(enriched.loc[2, "AI_Category"], "Travel")
        self.assertEqual(enriched.loc[3, "AI_Category"], "Tax")
        self.assertEqual(enriched.loc[4, "AI_Category"], "Vendor Supplies")
        self.assertEqual(enriched.loc[5, "AI_Category"], "Revenue / Sales")
        self.assertEqual(enriched.loc[6, "AI_Category"], "Custom Pre-Labeled")

    def test_banksim_inference_preserves_orig_row(self):
        df = pd.DataFrame(
            [
                {"step": 0, "customer": "C1", "age": "3", "gender": "F", "merchant": "M1", "category": "es_food", "amount": 25.0},
                {"step": 1, "customer": "C1", "age": "3", "gender": "F", "merchant": "M1", "category": "es_food", "amount": 30.0},
                {"step": 2, "customer": "C1", "age": "3", "gender": "F", "merchant": "M999", "category": "es_leisure", "amount": 950.0},
            ]
        )
        res = score_tabular_with_ml(df)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["schema_matched"], "banksim")
        self.assertEqual(res["total_scored_rows"], 3)
        self.assertEqual(res["top_flagged_rows"][0]["row_number"], 3)

    def test_paysim_strips_forbidden_leakage_columns(self):
        df = pd.DataFrame(
            [
                {
                    "step": 1,
                    "type": "PAYMENT",
                    "amount": 50.0,
                    "nameOrig": "C1",
                    "nameDest": "M1",
                    "isFlaggedFraud": 0,
                    "oldbalanceOrg": 1000.0,
                    "newbalanceOrig": 950.0,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 0.0,
                },
                {
                    "step": 2,
                    "type": "TRANSFER",
                    "amount": 50000.0,
                    "nameOrig": "C1",
                    "nameDest": "C2",
                    "isFlaggedFraud": 1,
                    "oldbalanceOrg": 50000.0,
                    "newbalanceOrig": 0.0,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 0.0,
                },
            ]
        )
        res = score_tabular_with_ml(df)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["schema_matched"], "paysim")
        self.assertEqual(res["total_scored_rows"], 2)

    def test_uci_audit_inference(self):
        df = pd.DataFrame(
            [
                {"Sector_score": 3.89, "LOCATION_ID": "23", "PARA_A": 4.18, "PARA_B": 2.50, "numbers": 5.0, "Money_Value": 3.38, "District_Loss": 2, "PROB": 0.2, "History": 0, "Audit_Risk": 999.0},
                {"Sector_score": 3.89, "LOCATION_ID": "6", "PARA_A": 0.0, "PARA_B": 4.83, "numbers": 5.0, "Money_Value": 0.94, "District_Loss": 2, "PROB": 0.2, "History": 0, "Audit_Risk": 0.1},
            ]
        )
        res = score_tabular_with_ml(df)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["schema_matched"], "uci_audit")
        self.assertEqual(res["total_scored_rows"], 2)

    def test_company_ledger_and_generic_fallback(self):
        df = pd.read_csv(ROOT / "uploads" / "sample_general_ledger.csv")
        res = score_tabular_with_ml(df)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["schema_matched"], "company_ledger_us")
        self.assertEqual(res["total_scored_rows"], len(df))
        self.assertTrue(any("duplicate" in "; ".join(r["reasons"]).lower() or "threshold" in "; ".join(r["reasons"]).lower() for r in res["top_flagged_rows"]))

        graph_df = pd.DataFrame(
            [
                {"Source": "A1", "Target": "M1", "Weight": 25.0, "typeTrans": "es_food"},
                {"Source": "A1", "Target": "M2", "Weight": 1850.0, "typeTrans": "es_leisure"},
            ]
        )
        res_generic = score_tabular_with_ml(graph_df)
        self.assertEqual(res_generic["status"], "completed")
        self.assertEqual(res_generic["schema_matched"], "generic_ledger")

    def test_benford_conforming_and_insufficient(self):
        rng = np.random.default_rng(42)
        benford_vals = 10.0 ** rng.uniform(1.0, 4.0, size=5000)
        ok = analyze_benfords_law(benford_vals)
        self.assertEqual(ok["status"], "completed")
        self.assertLess(ok["mad"], 0.008)

        small = analyze_benfords_law([10.0, 20.0, 30.0])
        self.assertEqual(small["status"], "insufficient_sample")

    def test_reconciliation_matches_and_flags_unmatched(self):
        bank = pd.DataFrame(
            [
                {"Date": "2026-11-05", "Counterparty": "CloudHost Inc", "Amount": 4880.0},
                {"Date": "2026-11-12", "Counterparty": "Apex Advisory LLC", "Amount": 14500.0},
                {"Date": "2026-11-25", "Counterparty": "Unknown Wire", "Amount": 777.0},
            ]
        )
        ledger = pd.DataFrame(
            [
                {"Date": "2026-11-05", "Vendor": "CloudHost Inc", "Amount": 4880.0},
                {"Date": "2026-11-12", "Vendor": "Apex Advisory LLC", "Amount": 14500.0},
                {"Date": "2026-11-29", "Vendor": "Office Depot", "Amount": 120.0},
            ]
        )
        recon = reconcile_tabular_datasets(bank, "bank.csv", ledger, "ledger.csv")
        self.assertEqual(recon["matched_count"], 2)
        self.assertEqual(recon["unmatched_bank_count"], 1)
        self.assertEqual(recon["unmatched_ledger_count"], 1)
        self.assertAlmostEqual(recon["net_variance"], 657.0, places=2)

    def test_ieee_cis_inference(self):
        df = pd.DataFrame(
            [
                {"TransactionDT": 86400, "TransactionAmt": 68.5, "ProductCD": "W", "card1": 13926, "addr1": 315, "P_emaildomain": "gmail.com"},
                {"TransactionDT": 90000, "TransactionAmt": 420.0, "ProductCD": "C", "card1": 13926, "addr1": 315, "P_emaildomain": "gmail.com"},
            ]
        )
        res = score_tabular_with_ml(df)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["schema_matched"], "ieee_cis")
        self.assertEqual(res["total_scored_rows"], 2)


class FlaskPlatformEndpointTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_upload_dir = app_mod.UPLOAD_DIR
        self.orig_metadata_file = app_mod.METADATA_FILE
        app_mod.UPLOAD_DIR = self.tmpdir.name
        app_mod.METADATA_FILE = str(Path(self.tmpdir.name) / "documents_metadata.json")
        with app_mod._STORE_LOCK:
            app_mod._MEMORY_DOCUMENTS.clear()
            app_mod._USER_VAULT_DOCS.clear()
            app_mod._VAULT_SYNCED_USERS.clear()
        with app_mod._DF_CACHE_LOCK:
            app_mod._DF_CACHE.clear()
        app_mod.app.config["TESTING"] = True
        storage_patch = unittest.mock.patch.object(app_mod.storage, "enabled", return_value=False)
        storage_patch.start()
        self.addCleanup(storage_patch.stop)
        self.client = app_mod.app.test_client()

    def tearDown(self):
        app_mod.UPLOAD_DIR = self.orig_upload_dir
        app_mod.METADATA_FILE = self.orig_metadata_file
        with app_mod._STORE_LOCK:
            app_mod._MEMORY_DOCUMENTS.clear()
            app_mod._USER_VAULT_DOCS.clear()
            app_mod._VAULT_SYNCED_USERS.clear()
        with app_mod._DF_CACHE_LOCK:
            app_mod._DF_CACHE.clear()
        self.tmpdir.cleanup()

    def test_pages_and_end_to_end_upload_rows_report_reconcile_qa(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/dashboard").status_code, 200)

        csv_bytes = (
            "Date,Vendor,Category,Amount\n"
            "11/05/2026,CloudHost Inc,Cloud,$4880.00\n"
            "2026-11-06,Apex Advisory,Consulting,$14500.00\n"
            "2026-11-06,Apex Advisory,Consulting,$14500.00\n"
            "2026-11-10,Metro Utilities,--,N/A\n"
        ).encode("utf-8")

        resp = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(csv_bytes), "test_ledger.csv"), "doc_type": "General Ledger"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 201)
        payload = resp.get_json()
        doc = payload["document"]
        doc_id = doc["id"]

        self.assertEqual(doc["ml_analysis"]["status"], "completed")
        self.assertEqual(doc["ml_analysis"]["schema_matched"], "company_ledger_us")
        self.assertEqual(doc["categorization_summary"]["status"], "completed")
        self.assertIn("AI_Category", doc["table_preview"]["columns"])
        self.assertEqual(doc["normalization_report"]["placeholders_cleared"], 1)
        self.assertEqual(doc["normalization_report"]["total_missing_cells"], 2)
        self.assertIn("company_ledger_us", payload["summary"]["available_models"])
        self.assertIn("delaware_coa", payload["summary"]["available_models"])

        # Range & compound AND search filter on /rows
        rows_resp = self.client.get(f"/api/documents/{doc_id}/rows?q=Vendor%3DApex%20Advisory%20AND%20Amount%3E10000&start=1&end=10")
        self.assertEqual(rows_resp.status_code, 200)
        rows_data = rows_resp.get_json()
        self.assertEqual(rows_data["matched_rows"], 2)
        self.assertIn("AI_Category", rows_data["columns"])

        # Max 300 clamp check
        clamp_resp = self.client.get(f"/api/documents/{doc_id}/rows?start=1&end=500")
        self.assertEqual(clamp_resp.status_code, 200)
        self.assertTrue(clamp_resp.get_json()["clamped"])

        # Normalized CSV, Audit CSV, & Executive Printable Report
        norm_csv = self.client.get(f"/api/documents/{doc_id}/normalized")
        self.assertEqual(norm_csv.status_code, 200)
        self.assertIn("AI_Category", norm_csv.get_data(as_text=True))
        csv_export = self.client.get(f"/api/documents/{doc_id}/export")
        self.assertEqual(csv_export.status_code, 200)
        self.assertIn("AI Chart of Accounts Categorization", csv_export.get_data(as_text=True))

        report_resp = self.client.get(f"/api/documents/{doc_id}/report")
        self.assertEqual(report_resp.status_code, 200)
        report_html = report_resp.get_data(as_text=True)
        self.assertIn("Executive Audit Pack", report_html)
        self.assertIn("AI Chart of Accounts Categorization", report_html)

        # Upload a matching bank statement & reconcile
        bank_bytes = (
            "Date,Counterparty,Debit\n"
            "2026-11-05,CloudHost Inc,4880.00\n"
            "2026-11-06,Apex Advisory,14500.00\n"
            "2026-11-12,Unmatched Fee,99.00\n"
        ).encode("utf-8")
        bank_resp = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(bank_bytes), "bank_stmt.csv"), "doc_type": "Bank Statement"},
            content_type="multipart/form-data",
        )
        bank_id = bank_resp.get_json()["document"]["id"]

        recon_resp = self.client.post(
            "/api/reconcile",
            json={"bank_doc_id": bank_id, "ledger_doc_id": doc_id, "amount_tolerance": 0.01},
        )
        self.assertEqual(recon_resp.status_code, 200)
        recon = recon_resp.get_json()["reconciliation"]
        self.assertEqual(recon["matched_count"], 2)
        self.assertEqual(recon["unmatched_bank_count"], 1)

        # Verify Full-Dataset Live Analysis triggers on numeric column query
        qa_chunk = app_mod._query_dataframe_for_question(doc, "what is the average Amount and top rows?")
        self.assertIsNotNone(qa_chunk)
        self.assertIn("Exact Numeric Aggregations", qa_chunk["text"])
        self.assertIn("ML Risk Summary", qa_chunk["text"])

    def test_legacy_metadata_with_null_file_format_does_not_crash(self):
        docs = {
            "legacy1": {
                "id": "legacy1",
                "filename": "old.pdf",
                "file_format": None,
                "stored_filename": "",
                "doc_type": "Invoice",
                "size_bytes": 100,
                "page_count": 1,
                "word_count": 5,
                "uploaded_at": "2026-01-01T00:00:00Z",
                "risk_score": 10,
                "risk_level": "Low",
                "flags": [],
                "signals": {"amount_count": 0, "total_amount": 0.0, "max_amount": 0.0, "dates": [], "references": [], "amounts": []},
                "pages": [],
                "preview_text": "",
                "review_status": "Pending Review",
                "reviewer_notes": "",
                "audit_trail": [],
            }
        }
        Path(app_mod.METADATA_FILE).write_text(json.dumps(docs), encoding="utf-8")
        resp = self.client.get("/api/documents")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["documents"][0]["file_format"], None)

    def test_pdf_optimization_on_upload_and_legacy_upgrade(self):
        # Verify repeated header/footer boilerplate stripping, Page 0 Audit Index, and semantic RAG chunks
        raw_pages = [
            {
                "page": 1,
                "label": "Page 1",
                "text": "ACME CORP CONFIDENTIAL REPORT\nVendor invoice #INV-9001 from Gusto Payroll for $22,840.00 on 2026-11-03.\n"
                + ("Details of quarterly SaaS & payroll settlement controls. " * 25)
                + "\nPage 1 of 3",
            },
            {
                "page": 2,
                "label": "Page 2",
                "text": "ACME CORP CONFIDENTIAL REPORT\nWire transfer #REF-7721 approval memo totaling $148,500.00.\n"
                + ("Executive approval workflow and vendor onboarding verification notes. " * 22)
                + "\nPage 2 of 3",
            },
            {
                "page": 3,
                "label": "Page 3",
                "text": "ACME CORP CONFIDENTIAL REPORT\nClosing summary: tax reserve of $19,400.00 reconciled.\n"
                + ("Final sign-off checklist completed by controller. " * 10)
                + "\nPage 3 of 3",
            },
        ]

        opt = app_mod._optimize_pdf_from_pages(raw_pages)
        self.assertEqual(opt["pages"][0]["page"], 0)
        self.assertEqual(opt["pages"][0]["label"], "PDF Optimized Summary (All Pages)")
        self.assertIn("[PDF Audit Index - All Pages]", opt["pages"][0]["text"])
        # Header is preserved once on Page 1 and stripped from subsequent pages
        self.assertNotIn("ACME CORP CONFIDENTIAL REPORT", opt["pages"][2]["text"])
        self.assertNotIn("ACME CORP CONFIDENTIAL REPORT", opt["pages"][3]["text"])
        self.assertGreater(len(opt["rag_chunks"]), 3)
        self.assertTrue(all(len(c["text"]) <= 950 for c in opt["rag_chunks"]))

        with unittest.mock.patch.object(app_mod, "_extract_pdf_pages", return_value=raw_pages), \
             unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            resp = self.client.post(
                "/api/upload-pdf",
                data={"file": (io.BytesIO(b"%PDF-1.4\n%fake-pdf-body"), "board_audit_packet.pdf"), "doc_type": "Audit Report"},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 201)
        doc = resp.get_json()["document"]
        self.assertEqual(doc["page_count"], 3)
        self.assertEqual(doc["pdf_version"], app_mod.PDF_ANALYSIS_VERSION)
        self.assertGreater(len(doc["rag_chunks"]), 3)

        # Simulate a legacy pre-optimization PDF record and verify auto-upgrade upon GET /api/documents/<id>
        docs = app_mod._load_documents()
        doc_id = doc["id"]
        docs[doc_id]["pdf_version"] = 0
        docs[doc_id]["rag_chunks"] = None
        docs[doc_id]["pages"] = raw_pages
        app_mod._save_documents(docs)

        with unittest.mock.patch.object(app_mod, "_extract_pdf_pages", return_value=raw_pages):
            get_resp = self.client.get(f"/api/documents/{doc_id}")
        self.assertEqual(get_resp.status_code, 200)
        upgraded = get_resp.get_json()["document"]
        self.assertEqual(upgraded["pdf_version"], app_mod.PDF_ANALYSIS_VERSION)
        self.assertEqual(upgraded["pages"][0]["label"], "PDF Optimized Summary (All Pages)")

    def test_row_comparison_and_groq_tpm_budget_packing(self):
        # Upload a 25-row test ledger where row 4 and row 23 have identical amounts but different prior history
        ledger_path = Path(__file__).resolve().parent.parent / "test_audit_ledger.csv"
        ledger_bytes = ledger_path.read_bytes()
        with unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            resp_big = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_bytes), "test_audit_ledger.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp_big.status_code, 201)
            big_doc = resp_big.get_json()["document"]

            # Upload extra small CSVs and verify budget packing prioritizes the 25-row ledger & stays within cap
            for idx in range(3):
                small_csv = (
                    "Date,Counterparty,Debit,Credit\n"
                    + "\n".join(f"2026-10-0{r},Vendor_{r},100.00,0.00" for r in range(1, 6))
                ).encode("utf-8")
                self.client.post(
                    "/api/upload",
                    data={"file": (io.BytesIO(small_csv), f"small_ledger_{idx}.csv"), "doc_type": "General Ledger"},
                    content_type="multipart/form-data",
                )

        question = "Why was row 23 flagged and row 4 not flagged if they are the same thing basically?"
        row_chunk = app_mod._query_dataframe_for_question(big_doc, question)
        self.assertIsNotNone(row_chunk)
        self.assertIn("Row 23:", row_chunk["text"])
        self.assertIn("Row 4:", row_chunk["text"])
        self.assertIn("ML Status:", row_chunk["text"])
        self.assertIn("Causal History Note", row_chunk["text"])

        all_docs = list(app_mod._load_documents().values())
        retrieved = app_mod._retrieve_relevant_pages(all_docs, question, top_k=6)
        self.assertTrue(retrieved)
        self.assertEqual(retrieved[0]["filename"], "test_audit_ledger.csv")
        total_chars = sum(len(c["text"]) + 120 for c in retrieved)
        self.assertLessEqual(total_chars, app_mod.MAX_GROQ_CONTEXT_CHARS)

    def test_groq_budget_retries_and_compacts_on_413_error(self):
        fake_client = unittest.mock.MagicMock()
        ok_resp = unittest.mock.MagicMock()
        ok_resp.choices = [unittest.mock.MagicMock(message=unittest.mock.MagicMock(content="Compacted grounded answer"))]
        fake_client.chat.completions.create.side_effect = [
            Exception("Error code: 413 - Request too large for model rate_limit_exceeded Limit 8000, Requested 11907"),
            ok_resp,
        ]
        result = app_mod._call_groq_with_budget(
            fake_client,
            system_prompt="System",
            header_text="Question: Compare row 23 and row 4",
            context_text="A" * 11000,
            max_tokens=950,
        )
        self.assertEqual(result, "Compacted grounded answer")
        self.assertEqual(fake_client.chat.completions.create.call_count, 2)
        second_call_kwargs = fake_client.chat.completions.create.call_args_list[1].kwargs
        self.assertLessEqual(second_call_kwargs["max_tokens"], 650)
        second_user_msg = second_call_kwargs["messages"][1]["content"]
        self.assertIn("truncated to fit Groq 8,000 TPM budget", second_user_msg)

    def test_prd_42_forensic_layers_split_payment_duplicate_timing_and_tiers(self):
        from src.ml_inference import score_and_annotate_tabular

        df = pd.DataFrame(
            [
                {"Date": "2026-11-02 09:30:00", "Vendor": "Acme Supply", "Invoice_ID": "INV-101", "Description": "office stationery", "Debit": 200.0, "Credit": 0.0},
                {"Date": "2026-11-03 10:15:00", "Vendor": "Acme Supply", "Invoice_ID": "INV-102", "Description": "printer supplies", "Debit": 210.0, "Credit": 0.0},
                {"Date": "2026-11-04 11:00:00", "Vendor": "Acme Supply", "Invoice_ID": "INV-103", "Description": "folders", "Debit": 195.0, "Credit": 0.0},
                # Vendor spend spike (>3x baseline)
                {"Date": "2026-11-05 14:20:00", "Vendor": "Acme Supply", "Invoice_ID": "INV-104", "Description": "bulk executive equipment", "Debit": 4200.0, "Credit": 0.0},
                # Split payments below $5,000 limit within 1 day + Duplicate Invoice ID INV-409
                {"Date": "2026-11-10 10:00:00", "Vendor": "CloudHost", "Invoice_ID": "INV-409", "Description": "cloud cluster tranche A", "Debit": 4850.0, "Credit": 0.0},
                {"Date": "2026-11-11 10:30:00", "Vendor": "CloudHost", "Invoice_ID": "INV-409", "Description": "cloud cluster tranche B", "Debit": 4900.0, "Credit": 0.0},
                # Weekend (Saturday) + late-night + round manual adjusting entry
                {"Date": "2026-11-14 23:45:00", "Vendor": "Manual Ops", "Invoice_ID": "INV-999", "Description": "manual adjusting journal accrual", "Debit": 5000.0, "Credit": 0.0},
            ]
        )
        annotated, ml_res = score_and_annotate_tabular(df)
        self.assertEqual(ml_res["status"], "completed")
        self.assertIn("AI_Risk_Score", annotated.columns)
        self.assertIn("AI_Risk_Tier", annotated.columns)
        self.assertIn("AI_Flag_Reasons", annotated.columns)
        self.assertEqual(sum(ml_res["risk_tier_counts"].values()), len(df))

        fc = ml_res["forensic_checks"]
        self.assertGreaterEqual(fc["duplicate_invoices_or_payments"], 2)
        self.assertGreaterEqual(fc["split_payments"], 2)
        self.assertGreaterEqual(fc["statistical_outliers"], 1)
        self.assertGreaterEqual(fc["timing_anomalies"], 1)
        self.assertGreaterEqual(fc["round_manual_entries"], 1)

        reasons_joined = " | ".join(annotated["AI_Flag_Reasons"].astype(str).tolist())
        self.assertIn("INV-409", reasons_joined)
        self.assertIn("split payment", reasons_joined)

    def test_redesigned_ui_routes_and_42_elements(self):
        home_resp = self.client.get("/")
        self.assertEqual(home_resp.status_code, 200)
        home_html = home_resp.get_data(as_text=True)
        self.assertIn("/dashboard", home_html)
        self.assertIn("AuditAI", home_html)

        dash_resp = self.client.get("/dashboard")
        self.assertEqual(dash_resp.status_code, 200)
        dash_html = dash_resp.get_data(as_text=True)
        for dom_id in (
            "workspaceNav",
            "readinessRingCircle",
            "mlRiskTiersBar",
            "mlForensicMatrix",
            "pdfUploadForm",
            "qaForm",
            "reconcileForm",
        ):
            self.assertIn(dom_id, dash_html)

    def test_supabase_schema_and_auth_pages_render(self):
        schema_path = Path(__file__).resolve().parent.parent / "supabase" / "schema.sql"
        self.assertTrue(schema_path.exists())
        schema_sql = schema_path.read_text(encoding="utf-8")
        self.assertIn("create table if not exists public.user_profiles", schema_sql)
        self.assertIn("handle_new_auth_user", schema_sql)
        self.assertIn("enable row level security", schema_sql)

        for route, text in (
            ("/login", "Continue with Google"),
            ("/signup", "Create AuditAI Account"),
            ("/auth/callback", "Completing Google Sign-In"),
        ):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200)
            self.assertIn(text, resp.get_data(as_text=True))

    def test_email_signup_login_google_oauth_and_enforcement(self):
        orig_enforce = app_mod.app.config.get("ENFORCE_AUTH_IN_TESTS")
        app_mod.app.config["ENFORCE_AUTH_IN_TESTS"] = True
        try:
            with unittest.mock.patch.dict(
                app_mod.os.environ,
                {"SUPABASE_URL": "https://demo.supabase.co", "SUPABASE_KEY": "sb_publishable_demo_key"},
            ):
                # 1. Unauthenticated access is blocked on /dashboard and /api/documents
                unauth_dash = self.client.get("/dashboard")
                self.assertEqual(unauth_dash.status_code, 302)
                self.assertIn("/login", unauth_dash.headers.get("Location", ""))

                unauth_api = self.client.get("/api/documents")
                self.assertEqual(unauth_api.status_code, 401)

                # 2. Invalid short password rejected before calling Supabase
                bad_signup = self.client.post(
                    "/api/auth/signup",
                    json={"email": "auditor@acme.com", "password": "123", "full_name": "Jane"},
                )
                self.assertEqual(bad_signup.status_code, 400)

                # 3. Email/Password Signup + user_profiles upsert (mocked httpx)
                mock_http = unittest.mock.MagicMock()
                mock_http.__enter__.return_value = mock_http
                signup_resp = unittest.mock.MagicMock(status_code=200)
                signup_resp.json.return_value = {
                    "access_token": "jwt-email-token",
                    "user": {
                        "id": "11111111-1111-1111-1111-111111111111",
                        "email": "auditor@acme.com",
                        "app_metadata": {"provider": "email"},
                        "user_metadata": {"full_name": "Jane Doe", "company_name": "Acme LLP"},
                    },
                }
                profile_resp = unittest.mock.MagicMock(status_code=201)
                profile_resp.json.return_value = [
                    {
                        "id": "11111111-1111-1111-1111-111111111111",
                        "email": "auditor@acme.com",
                        "full_name": "Jane Doe",
                        "company_name": "Acme LLP",
                        "role": "auditor",
                        "auth_provider": "email",
                        "avatar_url": "",
                    }
                ]
                mock_http.post.side_effect = [signup_resp, profile_resp]

                with unittest.mock.patch.object(app_mod.httpx, "Client", return_value=mock_http):
                    s_res = self.client.post(
                        "/api/auth/signup",
                        json={
                            "email": "auditor@acme.com",
                            "password": "StrongPassword1!",
                            "full_name": "Jane Doe",
                            "company_name": "Acme LLP",
                        },
                    )
                self.assertEqual(s_res.status_code, 201)
                s_data = s_res.get_json()
                self.assertTrue(s_data["authenticated"])
                self.assertEqual(s_data["user"]["email"], "auditor@acme.com")
                self.assertTrue(s_data["user"]["profile_synced"])

                # Authenticated dashboard renders user card & Sign Out
                dash_ok = self.client.get("/dashboard")
                self.assertEqual(dash_ok.status_code, 200)
                dash_html = dash_ok.get_data(as_text=True)
                self.assertIn("Jane Doe", dash_html)
                self.assertIn("auditor@acme.com", dash_html)

                # Logout clears session
                self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)
                self.assertFalse(self.client.get("/api/auth/me").get_json()["authenticated"])

                # 4. Google OAuth session token verification (/api/auth/session)
                mock_oauth_http = unittest.mock.MagicMock()
                mock_oauth_http.__enter__.return_value = mock_oauth_http
                get_user_resp = unittest.mock.MagicMock(status_code=200)
                get_user_resp.json.return_value = {
                    "id": "22222222-2222-2222-2222-222222222222",
                    "email": "cpa@gmail.com",
                    "app_metadata": {"provider": "google"},
                    "user_metadata": {"name": "Google CPA", "picture": "https://example.com/a.png"},
                }
                oauth_profile_resp = unittest.mock.MagicMock(status_code=201)
                oauth_profile_resp.json.return_value = [
                    {
                        "id": "22222222-2222-2222-2222-222222222222",
                        "email": "cpa@gmail.com",
                        "full_name": "Google CPA",
                        "auth_provider": "google",
                        "avatar_url": "https://example.com/a.png",
                    }
                ]
                mock_oauth_http.get.return_value = get_user_resp
                mock_oauth_http.post.return_value = oauth_profile_resp

                with unittest.mock.patch.object(app_mod.httpx, "Client", return_value=mock_oauth_http):
                    o_res = self.client.post("/api/auth/session", json={"access_token": "google-jwt-123"})
                self.assertEqual(o_res.status_code, 200)
                o_data = o_res.get_json()
                self.assertTrue(o_data["authenticated"])
                self.assertEqual(o_data["user"]["auth_provider"], "google")
                self.assertEqual(o_data["user"]["full_name"], "Google CPA")
        finally:
            app_mod.app.config["ENFORCE_AUTH_IN_TESTS"] = orig_enforce

    def test_per_user_vault_isolation_and_logout_login_persistence(self):
        schema_sql = (Path(__file__).resolve().parent.parent / "supabase" / "user_documents_vault.sql").read_text(encoding="utf-8")
        self.assertIn("create table if not exists public.user_documents", schema_sql)
        self.assertIn("auth.uid() = user_id", schema_sql)

        def _login_mock_user(uid: str, email: str, name: str):
            mock_http = unittest.mock.MagicMock()
            mock_http.__enter__.return_value = mock_http
            user_resp = unittest.mock.MagicMock(status_code=200)
            user_resp.json.return_value = {
                "id": uid,
                "email": email,
                "app_metadata": {"provider": "email"},
                "user_metadata": {"full_name": name},
            }
            prof_resp = unittest.mock.MagicMock(status_code=201)
            prof_resp.json.return_value = [{"id": uid, "email": email, "full_name": name, "auth_provider": "email"}]
            empty_docs_resp = unittest.mock.MagicMock(status_code=200)
            empty_docs_resp.json.return_value = []
            mock_http.get.side_effect = [user_resp, empty_docs_resp]
            mock_http.post.return_value = prof_resp
            with unittest.mock.patch.object(app_mod.httpx, "Client", return_value=mock_http):
                res = self.client.post("/api/auth/session", json={"access_token": f"token-{uid}"})
                self.assertEqual(res.status_code, 200)

        with unittest.mock.patch.dict(
            app_mod.os.environ,
            {"SUPABASE_URL": "https://demo.supabase.co", "SUPABASE_KEY": "sb_publishable_demo_key"},
        ), unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            # User A logs in & uploads alice_ledger.csv
            _login_mock_user("11111111-1111-1111-1111-111111111111", "alice@acme.com", "Alice")
            alice_csv = b"Date,Vendor,Debit,Credit\n2026-11-01,AliceVendor,500.00,0.00\n"
            with unittest.mock.patch.object(app_mod.httpx, "Client") as mock_cli:
                mock_cli.return_value.__enter__.return_value.get.return_value = unittest.mock.MagicMock(status_code=200, json=lambda: [])
                up_a = self.client.post(
                    "/api/upload",
                    data={"file": (io.BytesIO(alice_csv), "alice_ledger.csv"), "doc_type": "General Ledger"},
                    content_type="multipart/form-data",
                )
            self.assertEqual(up_a.status_code, 201)
            alice_doc_id = up_a.get_json()["document"]["id"]
            self.assertEqual([d["filename"] for d in self.client.get("/api/documents").get_json()["documents"]], ["alice_ledger.csv"])

            # Alice logs out
            self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)

            # User B logs in: vault is empty (does NOT see Alice's file), uploads bob_ledger.csv
            _login_mock_user("22222222-2222-2222-2222-222222222222", "bob@acme.com", "Bob")
            with unittest.mock.patch.object(app_mod.httpx, "Client") as mock_cli:
                mock_cli.return_value.__enter__.return_value.get.return_value = unittest.mock.MagicMock(status_code=200, json=lambda: [])
                self.assertEqual(self.client.get("/api/documents").get_json()["documents"], [])
                bob_csv = b"Date,Vendor,Debit,Credit\n2026-11-02,BobVendor,900.00,0.00\n"
                up_b = self.client.post(
                    "/api/upload",
                    data={"file": (io.BytesIO(bob_csv), "bob_ledger.csv"), "doc_type": "General Ledger"},
                    content_type="multipart/form-data",
                )
            self.assertEqual(up_b.status_code, 201)
            self.assertEqual([d["filename"] for d in self.client.get("/api/documents").get_json()["documents"]], ["bob_ledger.csv"])
            # Cross-user document ID access fails cleanly
            self.assertEqual(self.client.get(f"/api/documents/{alice_doc_id}").status_code, 404)
            self.client.post("/api/auth/logout")

            # Simulate fresh memory state and log User A back in -> Alice's vault & CSV rows persist cleanly
            with app_mod._STORE_LOCK:
                app_mod._USER_VAULT_DOCS.clear()
                app_mod._VAULT_SYNCED_USERS.clear()
            with app_mod._DF_CACHE_LOCK:
                app_mod._DF_CACHE.clear()

            _login_mock_user("11111111-1111-1111-1111-111111111111", "alice@acme.com", "Alice")
            with unittest.mock.patch.object(app_mod.httpx, "Client") as mock_cli:
                mock_cli.return_value.__enter__.return_value.get.return_value = unittest.mock.MagicMock(status_code=200, json=lambda: [])
                alice_docs = self.client.get("/api/documents").get_json()["documents"]
            self.assertEqual([d["filename"] for d in alice_docs], ["alice_ledger.csv"])
            rows_res = self.client.get(f"/api/documents/{alice_doc_id}/rows")
            self.assertEqual(rows_res.status_code, 200)
            self.assertEqual(rows_res.get_json()["total_rows"], 1)

    @staticmethod
    def _build_single_page_pdf(line_text: str) -> bytes:
        safe = line_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
            f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        ]
        buf = bytearray(b"%PDF-1.4\n")
        offsets = []
        for obj in objs:
            offsets.append(len(buf))
            buf.extend(obj)
        xref_pos = len(buf)
        buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets:
            buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        buf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
        return bytes(buf)

    def test_vector_rag_ranking_and_policy_rule_extraction(self):
        chunks = [
            {
                "doc_id": "1",
                "filename": "utilities.pdf",
                "label": "Page 1",
                "doc_type": "Financial Report",
                "score": 100.0,
                "text": "Monthly electricity and water utility meters billed at standard municipal rates.",
            },
            {
                "doc_id": "2",
                "filename": "company_expense_policy.pdf",
                "label": "Page 1",
                "doc_type": "Expense Policy",
                "score": 100.0,
                "text": "Corporate travel policy cap limits domestic flight and hotel expenses to $500 per trip without VP sign-off.",
            },
        ]
        ranked = vector_rank_chunks("travel flight hotel expenses exceeding company policy", chunks)
        ranked.sort(key=lambda c: c["score"], reverse=True)
        self.assertEqual(ranked[0]["filename"], "company_expense_policy.pdf")
        self.assertGreater(ranked[0]["vector_score"], ranked[1]["vector_score"])

        rules = extract_rules_from_policy_doc({
            "filename": "company_expense_policy.pdf",
            "doc_type": "Expense Policy",
            "pages": [{"page": 1, "text": "Travel and hotel expenses must not exceed $500.00 per trip.\nSingle invoices over $2,500.00 require CFO approval."}],
        })
        self.assertGreaterEqual(len(rules), 2)
        self.assertTrue(any(r["kind"] == "category_cap" and r["threshold"] == 500.0 for r in rules))
        self.assertTrue(any(r["threshold"] == 2500.0 for r in rules))

    def test_compliance_cross_check_endpoint_and_prd43_queries(self):
        policy_pdf = self._build_single_page_pdf(
            "Company Travel Policy: travel, flight, and hotel expenses must not exceed $500.00 without VP approval."
        )
        ledger_csv = (
            "Date,Vendor,Category,Description,Debit,Credit,Invoice_ID\n"
            "2026-05-10,ApexAdvisory,Consulting,Q2 retainer,1000.00,0.00,INV-101\n"
            "2026-06-12,CloudHost,Software,Q2 hosting,400.00,0.00,INV-102\n"
            "2026-08-05,ApexAdvisory,Consulting,Q3 expansion project,6500.00,0.00,INV-201\n"
            "2026-08-18,DeltaAir,Travel,Flight to Chicago conference,1450.00,0.00,INV-202\n"
            "2026-08-22,BigEquipment,Equipment,Server rack purchase,12500.00,0.00,INV-203\n"
        ).encode("utf-8")
        bank_csv = (
            "Date,Counterparty,Description,Debit,Credit,Reference\n"
            "2026-08-05,ApexAdvisory,ACH Wire Q3 expansion,6500.00,0.00,INV-201\n"
            "2026-08-25,UnknownOffshoreLLC,Unmatched external withdrawal,2350.00,0.00,WIRE-999\n"
        ).encode("utf-8")

        with unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            r_pol = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(policy_pdf), "travel_policy.pdf"), "doc_type": "Expense Policy"},
                content_type="multipart/form-data",
            )
            r_led = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_csv), "q3_general_ledger.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            r_bnk = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(bank_csv), "august_bank_statement.csv"), "doc_type": "Bank Statement"},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_pol.status_code, 201)
            self.assertEqual(r_led.status_code, 201)
            self.assertEqual(r_bnk.status_code, 201)

            comp_res = self.client.post("/api/compliance-check", json={})
            self.assertEqual(comp_res.status_code, 200)
            comp = comp_res.get_json()["compliance"]
            self.assertEqual(comp["status"], "completed")
            self.assertEqual(comp["uploaded_policy_count"], 1)
            rule_titles = " | ".join(f["rule_title"] for f in comp["findings"])
            self.assertIn("Travel", rule_titles)
            self.assertIn("Dual-Approval", rule_titles)

            # Query 1: Vendor Q3 spend jump
            q1 = self.client.post("/api/audit-query", json={"question": "Which vendors saw the largest expense jump in Q3?"})
            self.assertEqual(q1.status_code, 200)
            d1 = q1.get_json()
            self.assertIn("ApexAdvisory", d1["answer"])
            self.assertTrue(all("vector_score" in c for c in d1["citations"]))

            # Query 2: Policy & Travel violations
            q2 = self.client.post("/api/audit-query", json={"question": "Are there any travel expenses exceeding our company policy?"})
            self.assertEqual(q2.status_code, 200)
            d2 = q2.get_json()
            combined_q2 = d2["answer"] + " ".join(c["filename"] + c["snippet"] for c in d2["citations"])
            self.assertIn("DeltaAir", combined_q2)

            # Query 3: Unmatched bank withdrawals > $1,000
            q3 = self.client.post("/api/audit-query", json={"question": "Summarize all unmatched bank withdrawals over $1,000."})
            self.assertEqual(q3.status_code, 200)
            d3 = q3.get_json()
            combined_q3 = d3["answer"] + " ".join(c["snippet"] for c in d3["citations"])
            self.assertIn("UnknownOffshoreLLC", combined_q3)
            self.assertIn("2,350.00", combined_q3)

    def test_compliance_multi_ledger_selection_and_ui_controls(self):
        policy_pdf = self._build_single_page_pdf(
            "Company Travel Policy: travel and flight expenses must not exceed $500.00."
        )
        ledger_a = (
            "Date,Vendor,Category,Description,Debit,Credit,Invoice_ID\n"
            "2026-08-18,DeltaAir,Travel,Flight to Chicago,1200.00,0.00,INV-A1\n"
        ).encode("utf-8")
        ledger_b = (
            "Date,Vendor,Category,Description,Debit,Credit,Invoice_ID\n"
            "2026-08-22,BigEquipment,Equipment,Server rack,15000.00,0.00,INV-B1\n"
        ).encode("utf-8")
        ledger_c = (
            "Date,Vendor,Category,Description,Debit,Credit,Invoice_ID\n"
            "2026-08-24,MegaVendor,Equipment,Mainframe lease,25000.00,0.00,INV-C1\n"
        ).encode("utf-8")

        with unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(policy_pdf), "travel_policy.pdf"), "doc_type": "Expense Policy"},
                content_type="multipart/form-data",
            )
            r_a = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_a), "ledger_a.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            r_b = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_b), "ledger_b.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            r_c = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_c), "ledger_c.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            id_a = r_a.get_json()["document"]["id"]
            id_b = r_b.get_json()["document"]["id"]
            id_c = r_c.get_json()["document"]["id"]

            # Cross-check only two selected ledgers (ledger_a + ledger_b), excluding ledger_c
            multi_res = self.client.post("/api/compliance-check", json={"doc_ids": [id_a, id_b]})
            self.assertEqual(multi_res.status_code, 200)
            comp_multi = multi_res.get_json()["compliance"]
            self.assertEqual(comp_multi["checked_ledger_count"], 2)
            checked_names = {d["filename"] for d in comp_multi["checked_ledgers"]}
            self.assertEqual(checked_names, {"ledger_a.csv", "ledger_b.csv"})
            finding_files = {f["filename"] for f in comp_multi["findings"]}
            self.assertEqual(finding_files, {"ledger_a.csv", "ledger_b.csv"})
            self.assertNotIn("ledger_c.csv", finding_files)

            # Cross-check all ledgers (empty doc_ids / omitted) includes all 3 ledgers
            all_res = self.client.post("/api/compliance-check", json={"scope": "all"})
            self.assertEqual(all_res.status_code, 200)
            comp_all = all_res.get_json()["compliance"]
            self.assertEqual(comp_all["checked_ledger_count"], 3)
            self.assertEqual(
                {d["filename"] for d in comp_all["checked_ledgers"]},
                {"ledger_a.csv", "ledger_b.csv", "ledger_c.csv"},
            )
            self.assertIn("ledger_c.csv", {f["filename"] for f in comp_all["findings"]})

            # Unknown ID in doc_ids returns 404
            bad_res = self.client.post("/api/compliance-check", json={"doc_ids": [id_a, "missing-id"]})
            self.assertEqual(bad_res.status_code, 404)

            # AuditAI Assistant multi-file doc_ids filtering (only ledger_a + ledger_b, excluding ledger_c)
            qa_multi = self.client.post(
                "/api/audit-query",
                json={"question": "Summarize the travel and equipment expenses.", "doc_ids": [id_a, id_b]},
            )
            self.assertEqual(qa_multi.status_code, 200)
            qa_multi_data = qa_multi.get_json()
            qa_citation_files = {c["filename"] for c in qa_multi_data["citations"]}
            qa_citation_doc_ids = {c["doc_id"] for c in qa_multi_data["citations"]}
            self.assertTrue(qa_citation_doc_ids.issubset({id_a, id_b}))
            self.assertIn("ledger_a.csv", qa_citation_files)
            self.assertIn("ledger_b.csv", qa_citation_files)
            self.assertNotIn("ledger_c.csv", qa_citation_files)
            self.assertNotIn("MegaVendor", qa_multi_data["answer"])

            # AuditAI Assistant unknown ID in doc_ids returns 404
            qa_bad = self.client.post(
                "/api/audit-query",
                json={"question": "Summarize expenses", "doc_ids": [id_a, "missing-id"]},
            )
            self.assertEqual(qa_bad.status_code, 404)

        # Dashboard HTML exposes both multi-file dropdowns, Done buttons, selected chips, and all-files buttons
        dash = self.client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        html = dash.get_data(as_text=True)
        for expected_id in (
            'id="qaDropdownBtn"',
            'id="qaDropdownList"',
            'id="qaDropdownDoneBtn"',
            'id="qaSelectedChips"',
            'id="qaSubmitBtn"',
            'id="qaAskAllBtn"',
            'id="complianceDropdownBtn"',
            'id="complianceDropdownList"',
            'id="complianceDropdownDoneBtn"',
            'id="complianceSelectAllBtn"',
            'id="complianceSelectedChips"',
            'id="runComplianceBtn"',
            'id="runAllComplianceBtn"',
            'id="reviewReadinessCard"',
            'id="reviewDocReadinessValue"',
            'id="reviewImpactPreview"',
            'id="reviewQuickDecisions"',
            'id="auditTrailCount"',
            'id="auditTrailToggleBtn"',
        ):
            self.assertIn(expected_id, html)
        self.assertIn("Ask All Files", html)
        self.assertIn("Cross-Check All Ledgers", html)
        self.assertIn("Risk Index", html)
        self.assertIn("Audit Risk Score", html)
        self.assertIn("DOCUMENT AI RISK SCORE", html)
        self.assertIn("HUMAN RESPONSE TO AI RISK SCORE", html)

    def test_review_approval_clears_risk_to_zero_and_confirmed_issue_sets_100(self):
        ledger_csv = (
            "Date,Vendor,Category,Description,Debit,Credit,Invoice_ID\n"
            "2026-08-22,BigEquipment,Equipment,Server rack,15000.00,0.00,INV-B1\n"
        ).encode("utf-8")
        with unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            up = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_csv), "risk_check.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            self.assertEqual(up.status_code, 201)
            doc_id = up.get_json()["document"]["id"]

            # Verified/Approved sets unresolved audit_risk_score to 0 (and readiness to 100)
            rev_ok = self.client.patch(
                f"/api/documents/{doc_id}/review",
                json={"review_status": "Verified/Approved", "reviewer_notes": "PO verified"},
            )
            self.assertEqual(rev_ok.status_code, 200)
            sum_ok = rev_ok.get_json()["summary"]
            self.assertEqual(sum_ok["audit_risk_score"], 0)
            self.assertEqual(sum_ok["audit_readiness_score"], 100)

            # Confirmed Issue sets unresolved audit_risk_score to 100 (and readiness to 0)
            rev_bad = self.client.patch(
                f"/api/documents/{doc_id}/review",
                json={"review_status": "Confirmed Issue", "reviewer_notes": "Confirmed fraud"},
            )
            self.assertEqual(rev_bad.status_code, 200)
            sum_bad = rev_bad.get_json()["summary"]
            self.assertEqual(sum_bad["audit_risk_score"], 100)
            self.assertEqual(sum_bad["audit_readiness_score"], 0)

    def test_line_by_line_review_unlocks_overall_human_review(self):
        ledger_csv = (
            "Date,Vendor,Category,Description,Debit,Credit,Invoice_ID\n"
            "2026-08-05,OfficeSupply,Supplies,Paper and ink,45.00,0.00,INV-1\n"
            "2026-08-10,SplitVendor,Consulting,Split payment part 1,4900.00,0.00,INV-2\n"
            "2026-08-10,SplitVendor,Consulting,Split payment part 2,4850.00,0.00,INV-3\n"
            "2026-08-15,RoundVendor,Equipment,Manual adjusting round entry,10000.00,0.00,INV-4\n"
        ).encode("utf-8")
        with unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            up = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_csv), "line_review_ledger.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            self.assertEqual(up.status_code, 201)
            doc_id = up.get_json()["document"]["id"]

            risky_res = self.client.get(f"/api/documents/{doc_id}/risky-items")
            self.assertEqual(risky_res.status_code, 200)
            risky_data = risky_res.get_json()
            items = risky_data["risky_items"]
            self.assertGreaterEqual(len(items), 2)
            self.assertFalse(risky_data["review_progress"]["all_reviewed"])

            # Final overall sign-off with require_line_reviews=True is blocked until all risky lines are reviewed
            blocked = self.client.patch(
                f"/api/documents/{doc_id}/review",
                json={
                    "review_status": "Verified/Approved",
                    "reviewer_notes": "Attempt premature sign-off",
                    "require_line_reviews": True,
                },
            )
            self.assertEqual(blocked.status_code, 400)
            self.assertIn("remaining", blocked.get_json()["error"])

            # Review each risky line one by one
            for idx, it in enumerate(items):
                ir_res = self.client.patch(
                    f"/api/documents/{doc_id}/item-review",
                    json={
                        "item_key": it["item_key"],
                        "review_status": "Verified/Approved",
                        "reviewer_notes": f"Verified line {idx + 1}",
                    },
                )
                self.assertEqual(ir_res.status_code, 200)
                prog = ir_res.get_json()["review_progress"]
                self.assertEqual(prog["reviewed"], idx + 1)

            # Now overall human review succeeds
            final_res = self.client.patch(
                f"/api/documents/{doc_id}/review",
                json={
                    "review_status": "Verified/Approved",
                    "reviewer_notes": "All risky lines verified and signed off.",
                    "require_line_reviews": True,
                },
            )
            self.assertEqual(final_res.status_code, 200)
            final_doc = final_res.get_json()["document"]
            self.assertTrue(final_doc["review_progress"]["all_reviewed"])
            self.assertEqual(final_res.get_json()["summary"]["audit_risk_score"], 0)

            # Line reviews appear in CSV export and printable Executive Report
            csv_text = self.client.get(f"/api/documents/{doc_id}/export").get_data(as_text=True)
            self.assertIn("Line-by-Line Human Review Item", csv_text)
            self.assertIn("Verified line 1", csv_text)

            rep_html = self.client.get(f"/api/documents/{doc_id}/report").get_data(as_text=True)
            self.assertIn("Verified line 1", rep_html)

            # Reset overall human review back to Pending Review
            reset_res = self.client.post(f"/api/documents/{doc_id}/review/reset")
            self.assertEqual(reset_res.status_code, 200)
            reset_payload = reset_res.get_json()
            reset_doc = reset_payload["document"]
            self.assertEqual(reset_doc["review_status"], "Pending Review")
            self.assertEqual(reset_doc["reviewer_notes"], "")
            self.assertGreater(reset_payload["summary"]["audit_risk_score"], 0)
            self.assertIn("Overall Review reset to Pending Review", reset_doc["audit_trail"][0]["action"])
            self.assertTrue(reset_doc["review_progress"]["all_reviewed"])

        dash_html = self.client.get("/dashboard").get_data(as_text=True)
        for dom_id in (
            'id="lineReviewSection"',
            'id="lineReviewList"',
            'id="lineReviewProgressBadge"',
            'id="reviewFinalLockBanner"',
            'id="reviewSubmitBtn"',
            'id="reviewResetBtn"',
        ):
            self.assertIn(dom_id, dash_html)
        with self.client.get("/static/js/dashboard.js") as js_resp:
            js_text = js_resp.get_data(as_text=True)
        self.assertIn("data-delete-doc-id", js_text)

    def test_prd_charts_missing_receipts_and_executive_report_completeness(self):
        ledger_csv = (
            "Date,Vendor,Category,Description,Debit,Credit,Invoice_ID\n"
            "2026-10-01,Stripe,Revenue,Customer subscription payout,0.00,4800.00,DEP-100\n"
            "2026-10-03,DeltaAir,Travel,Flight to Boston,920.00,0.00,\n"
            "2026-10-05,OfficeDepot,Supplies,Printer paper,180.00,0.00,INV-305\n"
        ).encode("utf-8")
        bank_csv = (
            "Date,Counterparty,Description,Debit,Credit,Reference\n"
            "2026-10-01,Stripe,Deposit DEP-100,0.00,4800.00,DEP-100\n"
            "2026-10-08,UnknownVendorLLC,Unmatched ACH debit,1450.00,0.00,\n"
        ).encode("utf-8")
        receipt_pdf = self._build_single_page_pdf("Receipt INV-305 OfficeDepot Total $180.00 paid in full.")

        with unittest.mock.patch.object(app_mod, "_get_groq_client", return_value=None):
            r_led = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(ledger_csv), "oct_ledger.csv"), "doc_type": "General Ledger"},
                content_type="multipart/form-data",
            )
            r_bnk = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(bank_csv), "oct_bank.csv"), "doc_type": "Bank Statement"},
                content_type="multipart/form-data",
            )
            r_rec = self.client.post(
                "/api/upload",
                data={"file": (io.BytesIO(receipt_pdf), "receipt_inv305.pdf"), "doc_type": "Receipt"},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_led.status_code, 201)
            self.assertEqual(r_bnk.status_code, 201)
            self.assertEqual(r_rec.status_code, 201)

            led_id = r_led.get_json()["document"]["id"]
            bnk_id = r_bnk.get_json()["document"]["id"]

            # 1. Verify summary chart_data + audit_readiness_score
            list_res = self.client.get("/api/documents").get_json()
            summary = list_res["summary"]
            self.assertIn("audit_readiness_score", summary)
            self.assertIn("chart_data", summary)
            self.assertIn("cash_flow", summary["chart_data"])
            self.assertIn("expense_distribution", summary["chart_data"])
            self.assertIn("unresolved_risk_items", summary["chart_data"])

            # 2. Verify dashboard includes Chart.js canvases & library
            dash_html = self.client.get("/dashboard").get_data(as_text=True)
            for marker in ('id="cashFlowChart"', 'id="expenseDistChart"', 'id="unresolvedRiskChart"', "chart.umd.min.js"):
                self.assertIn(marker, dash_html)

            # 3. Verify reconciliation highlights missing receipts alongside unmatched entries
            rec_res = self.client.post("/api/reconcile", json={"bank_doc_id": bnk_id, "ledger_doc_id": led_id})
            self.assertEqual(rec_res.status_code, 200)
            recon = rec_res.get_json()["reconciliation"]
            self.assertGreaterEqual(recon["missing_receipts_count"], 2)
            mr_parties = " | ".join(m["party"] for m in recon["missing_receipts"])
            self.assertIn("DeltaAir", mr_parties)

            # 4. Verify Executive Audit Pack report & CSV export contain Readiness Score + Reconciliation Gaps
            rep_html = self.client.get(f"/api/documents/{led_id}/report").get_data(as_text=True)
            self.assertIn("Audit Readiness Score", rep_html)
            self.assertIn("Reconciliation Gaps &amp; Missing Receipts", rep_html)
            self.assertIn("Expense Summary Chart", rep_html)

            csv_text = self.client.get(f"/api/documents/{led_id}/export").get_data(as_text=True)
            self.assertIn("Audit Readiness Score (0-100)", csv_text)
            self.assertIn("Reconciliation Snapshot", csv_text)


if __name__ == "__main__":
    unittest.main()
