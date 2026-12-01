# ClauseWise

Paste or upload an agreement (tenancy, freelance contract, loan terms) and get a plain-English overview plus the clauses worth checking. **Every finding is tied to a quote that is verified against your actual text**, so the AI can't cite something the document doesn't say.

> **Not legal advice.** ClauseWise helps you understand wording and ask better questions. It can miss things or be wrong. Check findings against the original and see a lawyer for important decisions.

## How it works

```
upload / paste ─► extract text ─► split into numbered clauses (C1, C2, …, exact offsets)
                                         │
                       batches of clauses ▼
                    Groq LLM (JSON mode, temperature 0) proposes:
                    key facts + flagged clauses, each with clause_id + verbatim quote
                                         │
                                         ▼
              VERIFY: is the quote really in the document?   ← the core idea
                 found in cited clause ........ verified
                 found in exactly one other .... corrected
                 not found ..................... dropped (never shown)
                                         │
                                         ▼
              overview written from verified findings only ─► UI highlights each quote in the original
```

- **Clause segmentation** (`app/segment.py`): detects `1.`, `2.1`, `Article 4`, `Section 5` headings; falls back to paragraphs. Invariant: `clause.text == document[start:end]`, so quotes map back to exact positions.
- **Citation verification** (`app/verify.py`): whitespace, case, curly quotes and dash styles are ignored; wording is not. Reworded or invented quotes are dropped.
- **Analyzers** (`app/analyzers.py`): `GroqAnalyzer` (real) and `MockAnalyzer` (offline keyword rules for demos and tests; not an AI model).
- **Metric you can report:** every response includes `verification.citation_rate` (share of model findings whose quote was found in the cited clause).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # includes runtime deps + pytest
cp .env.example .env        # add your GROQ_API_KEY (and check GROQ_MODEL in Groq's docs)
uvicorn app.main:app --reload
# open http://localhost:8000
```

With no key set, the app runs in clearly-labelled **demo mode** (keyword rules). Click **Try a sample** to see it work.

```bash
pytest -q          # 29 tests, no network or API key needed
```

Docker (not yet tested by the author): `docker build -t clausewise . && docker run -p 8000:8000 --env-file .env clausewise`

## Troubleshooting

- **Nothing flagged on a long contract:** the page shows a warning. Run locally with `CLAUSEWISE_DEBUG=1 uvicorn app.main:app` and look for `[debug] model output:` lines in the terminal to see exactly what the model returned. Debug mode prints model output to the console, so never enable it on a public deployment.
- **Findings dropped:** the "Checked against your text" line shows how many quotes were not found in your document.

## Deploy to Vercel

Vercel runs the FastAPI app as a single function (`app/main.py` is a supported entrypoint) and serves `public/index.html` from its CDN.

1. Push this repo to GitHub.
2. In Vercel: **Add New → Project**, import the repo (framework should be detected as FastAPI).
3. Add environment variables: `GROQ_API_KEY`, `GROQ_MODEL`, and (recommended on a public site) `MAX_DOC_CHARS=30000`.
4. Deploy, then open `/api/health` on your URL. It should say `"mode": "groq"`.

A public deployment lets anyone use your Groq key. Keep `MAX_DOC_CHARS` low, watch your Groq usage, and consider adding an access code before sharing widely.

## API

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/api/analyze` | form field `text` **or** `file` (PDF, DOCX, TXT; max 5 MB / 120k chars) |
| GET | `/api/health` | `{mode: "groq" \| "mock"}` |
| GET | `/api/sample` | fictional sample tenancy |

## Privacy and limits

- Documents are processed in memory; this app doesn't store or log them. The text **is sent to Groq** when a key is set.
- Scanned/photo PDFs aren't supported (no OCR yet).
- Not tested across jurisdictions or contract types; it explains wording, it doesn't judge enforceability.

## Roadmap (what would make this a strong portfolio project)

1. **Evaluation set**: 15-30 real or public-template contracts with hand-labelled risky clauses; report citation rate, flag recall/precision, and compare 2-3 Groq models on accuracy, latency and cost.
2. Deploy (Render/Railway) with a live demo link and a short demo GIF.
3. OCR for scanned PDFs; export findings as a one-page PDF checklist.
4. Rate limiting and basic auth before any public deployment (the Groq key is billable).
