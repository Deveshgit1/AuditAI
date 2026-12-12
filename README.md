# AuditAI — AI-Powered Financial Auditing & Accounting Platform

Dual-AI financial auditing web application combining custom-trained ML fraud/anomaly & Chart-of-Accounts models (`scikit-learn`, `XGBoost`, `LightGBM`, `CatBoost`, `IsolationForest` + `IsotonicRegression` calibration) with a Groq-powered TF-IDF Vector RAG Compliance Assistant, automated bank-to-ledger reconciliation, Chart.js analytics, Supabase authentication/per-user vaults, and Executive Audit Pack exports.

## Project Structure

- `api/index.py` — Consolidated Flask backend & Vercel serverless entry point
- `src/` — ML inference & forensic engine (`ml_inference.py`), Vector RAG & policy compliance engine (`compliance_rag.py`), and training scripts
- `models/` — Pre-trained calibrated `.joblib` model bundles (9 datasets + Chart of Accounts classifiers)
- `results/` — Experiment logs (`experiments.csv`), data audit, and per-model cards (`model_card_*.md`)
- `templates/` & `static/` — Multi-page frontend (`index.html`, `dashboard.html`, `auth.html`, `auth_callback.html`, `report.html`)
- `supabase/` — Database schemas (`schema.sql` and `user_documents_vault.sql`)
- `tests/test_platform.py` — End-to-end platform and ML integration tests

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in your credentials (`FLASK_SECRET_KEY`, `GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`).

3. Apply `supabase/schema.sql` and `supabase/user_documents_vault.sql` in your Supabase SQL Editor if using authentication and persistent cloud vaults.

4. Run locally:

   ```bash
   python api/index.py
   ```

5. Run tests:

   ```bash
   python -m unittest -v tests/test_platform.py
   ```
