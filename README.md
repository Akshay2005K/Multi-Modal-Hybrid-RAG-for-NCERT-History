# History with Context

Search 19 rationalised NCERT History chapters across Classes 11 and 12 and trace answers back to textbook pages and figures. The multimodal RAG app combines BGE embeddings in Qdrant, BM25, reciprocal rank fusion (RRF), and cross-encoder reranking behind a FastAPI API and a Next.js interface.

## Key engineering features

- **Source-aware chunking.** Page-scoped chunks retain section context, and detected primary-source boxes stay intact.
- **Multimodal grounding.** Figures have searchable captions and optional vision descriptions. Retrieved crops can be sent to the answer model and displayed in their source cards. A map request can recover a matching map from a page already retrieved.
- **Cross-grade query planning.** Controlled synonym expansion and chapter routing help find evidence across Class 11 and 12. The planner can split known comparative questions, retrieve evidence for each side, and interleave the results.
- **Comparable search modes.** The UI can display Dense Only and Hybrid + Reranker side by side. Source cards show the retrieval or reranker scores available for each result.
- **Versioned indexing.** Qdrant, BM25, and figure crops are associated with a generation ID. The active pointer is published once both indexes are ready.
- **Two levels of evaluation.** The suite calculates deterministic retrieval metrics against gold evidence groups and optionally uses a model judge for answer quality and abstention.

## System architecture

### Offline ingestion and indexing

~~~mermaid
flowchart TD
    PDF["NCERT chapter PDFs"] --> Parse["Docling or PyMuPDF layout parsing"]
    Parse --> Text["Narrative and primary-source boxes"]
    Parse --> Figures["Figure crops and textbook captions"]
    Figures --> Vision["Optional vision-model descriptions"]
    Text --> Chunk["Page-aware chunks"]
    Vision --> Chunk
    Manifest["Class, chapter, era, and years from manifest"] --> Chunk
    Chunk --> Dense["BGE embeddings in Qdrant"]
    Chunk --> BM25["BM25 keyword index"]
    Dense --> Snapshot["Versioned local snapshot"]
    BM25 --> Snapshot
~~~

The build records class, curriculum, chapter, era, region, date range, and page metadata on the chunks. It crops maps and figures, indexes their printed captions, and can enrich them with a vision model. Text extraction and recognition depend on the PDF and parser. The build publishes the active snapshot after both indexes succeed.

### Online retrieval and answer generation

~~~mermaid
flowchart TD
    Web["Question and filters in Next.js"] --> API["FastAPI search endpoint"]
    API --> Filter["Metadata filters and query routing"]
    Filter --> Dense["Qdrant dense search"]
    Filter --> Sparse["BM25 keyword search"]
    Dense --> Fusion["Reciprocal rank fusion"]
    Sparse --> Fusion
    Fusion --> Rank["BGE cross-encoder reranking"]
    Dense --> Evidence["Select evidence"]
    Rank --> Evidence
    Evidence --> Model["Gemini or another configured model"]
    Model --> Check["Validate citations against retrieved sources"]
    Check --> Answer["Cited answer with supporting figures"]
    Check --> Abstain["Abstention when evidence is insufficient"]
    Evidence --> Sources["Retrieved sources in the UI"]
~~~

Dense Only uses the direct Qdrant path. Hybrid + Reranker fuses up to 20 candidates from each retrieval method and reranks up to 15 fused results by default. The top five sources are used for synthesis, including the original figure bytes when an eligible linked image is available. The generation prompt requests abstention for insufficient evidence. The API can also return retrieved sources on their own, including when generation is disabled or unavailable.

## Evaluation and ablation

### Retrieval

The benchmark has **38 questions** across both grades, including comparative and visual questions. Retrieval scores use the **32 answerable questions**. Context Recall@5 measures the fraction of required gold evidence groups present in the top five results. MRR@5 uses the reciprocal rank of the first matching result.

| Retrieval mode | Context Recall@5 | MRR@5 |
|---|---:|---:|
| Dense Only | 0.906 | 0.772 |
| Dense + BM25 + RRF | 0.906 | 0.857 |
| Hybrid + Cross-Encoder | 0.938 | 0.821 |

Adding BM25 and RRF improved first-hit ranking on this run. The full hybrid mode achieved the highest context recall, while the RRF baseline retained the highest MRR@5. The full mode can also apply query planning, so its scores reflect the combined effects of planning and reranking.

Detailed results are in the [38-question benchmark report](reports/ncert-38-question-benchmark.json).

### Answer quality

Gemini generated answers and a local Ollama model judged the results. **75 of 76** expected answers were scored across the two evaluated modes. The reranked mode had one answer-format failure. Faithfulness is averaged over substantive answers. Relevancy uses answerable questions that were scored. Correct abstention is measured on the six unanswerable questions.

| Retrieval mode | Faithfulness | Answer relevancy | Correct abstention | Judged answers |
|---|---:|---:|---:|---:|
| Dense Only | 96.6% | 87.5% | 6/6 (100.0%) | 38/38 |
| Dense + BM25 + RRF | — | — | — | — |
| Hybrid + Cross-Encoder | 100.0% | 90.3% | 5/6 (83.3%) | 37/38 |

The middle row was run for retrieval metrics only. Correct abstention is accuracy on unanswerable questions, and the six-question sample is too small to establish a robust difference between the modes. Treat the model-judged scores as estimates. Use the cited pages for manual checks.

Detailed results are in the [Gemini and Ollama answer-quality report](reports/ncert-gemini-ollama-benchmark.json).

## Project directory structure

- `data/`
  - `manifest.json` — filenames and metadata for all 19 chapters
  - `raw_pdfs/` — local textbook inputs
  - `index/` and `extracted_images/` — generated search snapshot and figure crops
- `src/`
  - `config.py` and `schema.py` — settings, chapter metadata, chunks, and filters
  - `ingestion/` — corpus validation, layout parsing, captioning, and chunking
  - `indexing/` — index builder, Qdrant dense index, and BM25 keyword index
  - `retrieval/` — query planning, metadata filtering, rank fusion, and the cross-encoder
  - `generation/` — provider integrations, grounded synthesis, and citation validation
  - `evaluation/` — question dataset, retrieval evaluator, and model judge
  - `web_api/` — FastAPI search, catalog, health, and figure endpoints
- `web/` — Next.js frontend
- `app/streamlit_app.py` — optional Streamlit interface
- `tests/` — pipeline and API tests
- `reports/` — saved benchmark results
- `pyproject.toml`, `.env.example`, and `docker-compose.yml` — dependencies and local setup

## Run a fresh clone

You need Python 3.10 or later, Node.js 22 or later, and the 19 chapter PDFs listed below. The first build also needs internet access to download the BGE embedding model. Hybrid search downloads the BGE reranker on first use. Local Qdrant runs inside the Python process, so Docker is optional.

The examples below use PowerShell. On macOS or Linux, use `python3 -m venv .venv`, `./.venv/bin/python` in place of `.\.venv\Scripts\python.exe`, `cp` in place of `Copy-Item`, and `npm` in place of `npm.cmd`.

### 1. Clone and install

~~~powershell
git clone "https://github.com/Akshay2005K/Multi-Modal-Hybrid-RAG-for-NCERT-History.git" NCERT-History-MultiModal-Rag
cd NCERT-History-MultiModal-Rag
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web,providers,dev]"
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
~~~

Replace `https://github.com/Akshay2005K/Multi-Modal-Hybrid-RAG-for-NCERT-History.git` with the repository's HTTPS clone URL. Run the install and build commands from the repository root, where `pyproject.toml` and `data/manifest.json` live.

### 2. Prepare the textbook PDFs

Supply your own copies of the chapter PDFs for *Themes in World History* (Class 11) and *Themes in Indian History, Parts I–III* (Class 12). The repository excludes textbook PDFs, generated images, and index snapshots. Add the PDFs to `data/raw_pdfs/`. You can place them directly in this folder or in class and part subfolders.

Each filename must match one key in [data/manifest.json](data/manifest.json). Use lowercase, underscores, a zero-padded chapter number, and a single `.pdf` extension.

~~~text
class{grade}_p{part}_ch{two_digit_chapter_number}_{chapter_slug}.pdf
~~~

Class 11 uses `p1` for all seven chapters. Class 12 uses `p1` for chapters 01–04, `p2` for chapters 05–08, and `p3` for chapters 09–12. Chapter numbering continues across parts. Provide one chapter per file for a standard chapter download and keep exactly one copy of each expected basename anywhere under `data/raw_pdfs/`. If your download is a combined volume, obtain the individual chapters or split it by chapter before renaming.



| Class and part | Chapter | Required filename |
|---|---|---|
| Class 11, Part 1 | Writing and City Life | `class11_p1_ch01_writing_and_city_life.pdf` |
| Class 11, Part 1 | An Empire Across Three Continents | `class11_p1_ch02_an_empire_across_three_continents.pdf` |
| Class 11, Part 1 | Nomadic Empires | `class11_p1_ch03_nomadic_empires.pdf` |
| Class 11, Part 1 | The Three Orders | `class11_p1_ch04_the_three_orders.pdf` |
| Class 11, Part 1 | Changing Cultural Traditions | `class11_p1_ch05_changing_cultural_traditions.pdf` |
| Class 11, Part 1 | Displacing Indigenous Peoples | `class11_p1_ch06_displacing_indigenous_peoples.pdf` |
| Class 11, Part 1 | Paths to Modernisation | `class11_p1_ch07_paths_to_modernisation.pdf` |
| Class 12, Part 1 | Bricks, Beads and Bones | `class12_p1_ch01_bricks_beads_and_bones.pdf` |
| Class 12, Part 1 | Kings, Farmers and Towns | `class12_p1_ch02_kings_farmers_and_towns.pdf` |
| Class 12, Part 1 | Kinship, Caste and Class | `class12_p1_ch03_kinship_caste_and_class.pdf` |
| Class 12, Part 1 | Thinkers, Beliefs and Buildings | `class12_p1_ch04_thinkers_beliefs_and_buildings.pdf` |
| Class 12, Part 2 | Through the Eyes of Travellers | `class12_p2_ch05_through_the_eyes_of_travellers.pdf` |
| Class 12, Part 2 | Bhakti-Sufi Traditions | `class12_p2_ch06_bhakti_sufi_traditions.pdf` |
| Class 12, Part 2 | An Imperial Capital: Vijayanagara | `class12_p2_ch07_an_imperial_capital_vijayanagara.pdf` |
| Class 12, Part 2 | Peasants, Zamindars and the State | `class12_p2_ch08_peasants_zamindars_and_the_state.pdf` |
| Class 12, Part 3 | Colonialism and the Countryside | `class12_p3_ch09_colonialism_and_the_countryside.pdf` |
| Class 12, Part 3 | Rebels and the Raj | `class12_p3_ch10_rebels_and_the_raj.pdf` |
| Class 12, Part 3 | Mahatma Gandhi and the Nationalist Movement | `class12_p3_ch11_mahatma_gandhi_and_the_nationalist_movement.pdf` |
| Class 12, Part 3 | Framing the Constitution | `class12_p3_ch12_framing_the_constitution.pdf` |


**Edition note.** Prefer the rationalised reprint whose chapter titles and printed page ranges match the project. The parser also recognises the original Class 11 input layout used for the benchmark. In that layout, the Chapter 2 PDF contains printed pages 38–57 for the Roman Empire and pages 58–76 for Nomadic Empires. Its companion Chapter 3 PDF begins the next section. The corpus loader detects that exact combination and assigns the Nomadic Empires pages to Chapter 3 automatically. If you have separate chapter downloads, name them by their actual chapter title as listed above. Page citations and benchmark scores can vary across editions.

Run this preflight before downloading models or starting the full build. It uses the same loader as ingestion to check filenames, duplicates, and readable PDFs.

~~~powershell
.\.venv\Scripts\python.exe -c "from src.config import Settings; from src.schema import load_manifest; from src.ingestion.corpus import chapter_inputs; s=Settings(); print(len(chapter_inputs(s.pdf_dir, load_manifest(s.manifest_path))), 'chapter inputs ready')"
~~~

Expected output is `19 chapter inputs ready`. Enable file extensions in Windows Explorer if a listed file appears to be missing. Windows may have hidden a duplicate extension such as `.pdf.pdf`.

### 3. Configure and build the index once

For the basic CPU setup, edit these entries in the project-root `.env`:

~~~dotenv
NCERT_PARSER=pymupdf
NCERT_CAPTION_PROVIDER=none
NCERT_ANSWER_PROVIDER=none
NCERT_DEVICE=cpu
~~~

This supports searching text and viewing retrieved figures without an API key. For generated answers, change `NCERT_ANSWER_PROVIDER` to `gemini` and set `GEMINI_API_KEY` in `.env`. Keep the key private. You can change the answer provider later and restart FastAPI using the same index. To generate richer searchable figure descriptions during a build, set `NCERT_CAPTION_PROVIDER=gemini` with the same key. Captioning adds model requests while indexing.

~~~powershell
.\.venv\Scripts\python.exe -m src.indexing.build_index
~~~

Wait for `Published … chunks in snapshot …`. The build creates Qdrant and BM25 files under `data/index/`, publishes `data/index/active.json`, and puts figure crops under `data/extracted_images/`. Searches reuse the active snapshot. Rebuild after changing the PDFs, indexing or caption settings, embedding model, or Qdrant storage target. To restore an existing snapshot, copy both generated directories together into their expected paths.

### 4. Start FastAPI and Next.js

In the **backend PowerShell** window, stay in the repository root:

~~~powershell
.\.venv\Scripts\python.exe -m uvicorn src.web_api.main:app --host 127.0.0.1 --port 8000
~~~

Wait for `Application startup complete`. You can check [the backend health endpoint](http://127.0.0.1:8000/api/health) for `{"status":"ready"}`.

In a **second PowerShell** window, start from the repository root:

~~~powershell
cd web
npm.cmd ci
npm.cmd run dev
~~~

Open [the app](http://127.0.0.1:3000) after Next.js prints **Ready**. Keep both windows open. For a visual smoke test, select **Class 11 → Writing and City Life** and **Hybrid + Reranker**, then ask **“Show me the map of Mari. Which river is Mari on?”** For the benchmark corpus, the expected figure is **The Location of Mari** on printed page 21. It appears under **Retrieved sources** when retrieved. With a working answer provider, the answer should identify the **Euphrates**.

### Troubleshooting

| What you see | What to check |
|---|---|
| Missing or duplicate chapter PDFs | Run the PDF preflight. Match the listed basenames exactly and keep one copy of each chapter. |
| No active index | Run the full index build from the project root. The optional `--ingest-only` check does not publish a searchable snapshot. |
| Qdrant storage already in use | Stop other FastAPI, Streamlit, evaluation, or indexing processes using the same local storage before starting this one. |
| PowerShell blocks `npm.ps1` | Run `npm.cmd ci` and `npm.cmd run dev`. The Python commands above use the virtual environment executable directly. |
| Browser cannot connect | Check that Next.js is ready on port 3000 and FastAPI responds on port 8000. If you changed the backend address, set `NCERT_API_ORIGIN` in the frontend terminal before starting Next.js. |
| First query is slow | The first search can load or download the BGE models. Try Dense Only to skip cross-encoder reranking. |
| Retrieved sources appear without an answer | Verify `NCERT_ANSWER_PROVIDER` and the provider credentials, then restart FastAPI. Check the backend terminal if the provider returns an error. |
| Figure missing or page references differ | Check that the selected result includes a textbook figure, that the matching extracted images directory is present, and that your edition matches the cited folios. |

## Optional setup

- **Docling**. Install `.[layout]` and set `NCERT_PARSER=auto` for Docling with the PyMuPDF fallback. Set `NCERT_PARSER=docling` to select it explicitly.
- **GPU**. Install a CUDA-enabled PyTorch build in the Python environment using the installer for your platform and GPU, then verify with `python -c "import torch; print(torch.cuda.is_available())"`. Set `NCERT_DEVICE=cuda` for BGE embedding and reranking. The CPU setup above works without a CUDA installation.
- **Streamlit**. From the repository root, run `.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py` in place of the FastAPI and Next.js workflow. Stop FastAPI before opening the same local Qdrant snapshot in Streamlit.
- **Remote Qdrant**. Set `NCERT_QDRANT_URL` and, when required, `NCERT_QDRANT_API_KEY` before building the index. For a local Qdrant server, use `docker compose up -d qdrant` and `NCERT_QDRANT_URL=http://127.0.0.1:6333`.
- **Tests**. From the project root, run `.\.venv\Scripts\python.exe -m pytest -q`. For frontend checks, run `npm.cmd run typecheck` and `npm.cmd run build` from `web` after `npm.cmd ci`.

## Model providers

| Provider | Caption and answer configuration |
|---|---|
| OpenAI | Set `OPENAI_API_KEY` and set `NCERT_CAPTION_PROVIDER` and/or `NCERT_ANSWER_PROVIDER` to `openai`. Default model is `gpt-4.1-mini`. |
| Gemini | Set `GEMINI_API_KEY` and select `gemini`. Default model is `gemini-3.5-flash-lite`. |
| Ollama | Run Ollama, pull `qwen2.5vl:7b` or another vision model, and select `ollama`. Set `NCERT_OLLAMA_URL` or `NCERT_OLLAMA_MODEL` if needed. |
| Retrieval only | Leave both provider settings at `none`. Printed captions and extractable figure labels remain searchable. |

Use `NCERT_CAPTION_MODEL` or `NCERT_ANSWER_MODEL` to override the selected model by stage. OpenAI and Gemini receive the selected question and evidence, including image bytes when applicable. Use Ollama for local inference.

## Corpus and citations

Figures use `data/extracted_images/<generation>/class{grade}_p{part}_ch{chapter:02d}_p{page}_fig{index}.png`. Layout, caption association and callout boundaries depend on PDF structure. Docling provides the primary reading order and pictures, while PyMuPDF supplies vector and raster crop geometry, folios and callout boundaries. The fallback applies layout heuristics, which can miss unlabeled figures, callouts or small visual details. Chapters are chunked within individual printed pages. Each detected source box is retained as a single chunk. In the answer stage the model must attach an allowed citation to every claim. The application validates citation syntax and membership. Whether a cited page supports a claim still depends on model interpretation.

## Query routing and comparison

Dense Only remains the baseline. Hybrid + Reranker uses a local query planner for recognisable
NCERT entities and coordinated topics or question clauses. The planner expands controlled terms
such as numismatics into coin-related vocabulary, narrows confident chapter matches within
the selected filters, and reranks each subquery separately. It interleaves results so a second
topic can reach the final evidence window. The tested Harappan–Mesopotamian trade comparison
also uses focused trade terms for each chapter. Unrecognised questions retain broad retrieval.
Class defaults to All. Auto-routing does not override explicit class, era, year or chapter filters.

## Run the evaluation suite

Run these commands from the repository root. Stop FastAPI or Streamlit first if it has the same local Qdrant snapshot open. The default benchmark measures retrieval using the existing index.
Use answer evaluation when an answer provider is configured. Start with a small selection if
your provider has a free-tier quota.

~~~powershell
.\.venv\Scripts\python.exe -m src.evaluation.run_eval --output retrieval-report.json
.\.venv\Scripts\python.exe -m src.evaluation.run_eval --answers --ids ncert-21 ncert-22 ncert-38 --output answer-report.json
.\.venv\Scripts\python.exe -m src.evaluation.run_eval --answers --output full-answer-report.json
~~~

Retrieval win rates compare the two modes on the same answerable questions, ordering first by
context recall and then by reciprocal rank. For answer evaluation, a model judges each generated
answer on support from the cited text and image evidence, direct relevance and coverage, and
whether it abstains on unanswerable questions. Faithfulness averages substantive answers, and relevance assigns zero to an abstention on an answerable question. Answer wins compare mean faithfulness and relevance
on answerable questions and correct abstention on negative ones. Failed or rate-limited judge runs
are excluded from paired wins and counted in the report. A full answer evaluation can make up to
four model requests per question. Set --judge-provider and --judge-model to use an independent
judge. The scores are model-based estimates and should be spot-checked against the cited pages.

The terminal logs retrieval latency, provider-call latency, and provider-reported token counts
when available. It excludes credentials, questions, and evidence from these timing logs. On a
provider HTTP 429, the app shows a quota message and keeps the sources available. After the first
quota error, the evaluator finishes retrieval and stops making model requests for that run.

## Limitations and roadmap

### Current limitations

- **PDF editions and figure extraction.** Pagination and crop quality depend on the edition, page layout, and parser. Scanned or unlabeled figures can have incomplete searchable text. The reported metrics apply to the benchmark corpus.
- **Query routing and latency.** The planner recognises a bounded set of entities and comparison patterns. An unfamiliar multi-part question can miss one side, and the cross-encoder adds latency, especially on CPU.
- **Citation and provider reliability.** Citation validation checks that cited pages belong to the retrieved evidence. Claim-level correctness still depends on the model and the retrieved sources. Provider errors and quota limits can interrupt generation.

### Planned improvements

- Expand evaluation for cross-chapter questions and visual retrieval. Add manually reviewed cases for weak answers and missed abstentions.
- Cache repeated retrieval requests by index version, question, filters, and mode. Measure cold and warm latency alongside relevance.
- Evaluate stronger evidence coverage checks for multi-part questions and more robust figure-caption pairing across textbook editions.
- Package a repeatable Next.js and FastAPI deployment with shared Qdrant storage. The existing Docker workflow below runs the Streamlit interface.

## Run the whole app in Docker

Copy .env.example to .env if you have not configured it yet. Place your manifest and textbooks
under data/ as for local development. Then run:

~~~powershell
docker compose --profile app build app
docker compose up -d qdrant
docker compose --profile app run --rm app python -m src.indexing.build_index
docker compose --profile app up -d app
~~~

Open http://localhost:8501. This uses a CPU image, PyMuPDF, the Compose Qdrant service, and a
persistent model-cache volume. The container stores its snapshot and crops under data/docker_index
and data/docker_images, separate from the native Windows index. Build once inside Docker before
starting the app. Native mode can use the existing Windows index. Port 8501 binds to localhost;
stop a native Streamlit server on that port before starting the container. Runtime provider
credentials are read from .env. They are excluded from the build context.
