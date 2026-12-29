# Project log: Gate Prototype (Face Attendance + Number Plates)

Read this first in any new session. Keep it updated: append to the Decision log and change Status when things change.
Last updated: 2026-12-22

## 1. What this is
Two modules of a bigger factory theft-prevention platform for an edible-oil factory in Zimbabwe. The wider product will be sold as an on-premise product to multiple companies. Another person builds the rest (and possibly tracking, "human geofencing", later).

- **Module 1, face attendance:** worker photo at the single gate is matched to enrolled workers, then present + time is logged. Still images first, mp4 video later, tracking across the site later.
- **Module 2, number plates:** car photo at the separate vehicle gate, plate is read and matched to an approved list that changes DAILY, and the plate's country is classified (Zimbabwe first).
- **Goal now:** a DEMO PROTOTYPE to show the client: enroll a worker, scan a face, see the match logged in the DB; same for plates. Detailed project planning comes after the demo.
- Gate control (barriers) is out of scope: we only record results.

## 2. User and working preferences
- User (Varun) is new to the industry; this opportunity is very important to them. Explain in simple language.
- Ask the user instead of assuming anything. Sources/links wanted for final picks.
- Fully free for commercial use; no paid licenses or paid APIs. Not their concern: hosting, cameras, final deployment.
- Wants things planned in detail before building. Wants impressive extras to pitch to "Sumanta sir".

## 3. Decisions (finalized unless marked open)
| Topic | Decision |
|---|---|
| Runs where | Everything local on the PC. No cloud, no AI API. Models are downloaded (not trained) files run by onnxruntime on CPU (no GPU on this PC). |
| DB | SQLite file + SQLAlchemy 2.0 + Alembic. Not Supabase. Postgres later by config. Embeddings as BLOB in DB; photos/snapshots on disk with paths in DB, never image blobs. No vector DB (in-memory cosine). |
| DB viewer | DBeaver installed (C:\Program Files\DBeaver) for browsing only. |
| Face detection | YuNet (OpenCV Zoo, MIT). |
| Face embedding | AuraFace `glintr100.onnx` ONLY (Apache-2.0 per model card). SFace (OpenCV Zoo) as fallback. |
| NOT allowed | InsightFace buffalo_l / ArcFace weights, AdaFace, SCRFD, YOLOv5/8-Face: non-commercial or GPL. The AuraFace repo ALSO contains non-commercial files (scrfd_10g_bnkps, 2d106det, genderage, 1k3d68): delete/ignore them. |
| Plates | open-image-models (YOLOv9 detector) + fast-plate-ocr (MIT), pretrained first; fine-tune on Roboflow Zimbabwe dataset only if accuracy needs it. |
| Liveness | Optional/last. Silent-Face-Anti-Spoofing (Apache-2.0, stale since 2023). |
| Backend / UI | Python 3.12 venv (system Python is 3.14: too new), FastAPI, React + Vite + TS served by FastAPI. |
| Decision logic | Two thresholds (pass / review / deny) + margin rule (best must beat runner-up) + quality gates. Thresholds in YAML, tuned by evaluation script, not guessed. |
| Plate logic | Position-aware character fix (0/O, 8/B), weighted fuzzy match to approved list, ordered country regex rules in config. Zimbabwe ABC 1234 assumed; colours/alt formats UNCONFIRMED. |
| Prototype UI scope | 5 pages: Enroll, Face Scan, Plate Scan, Approved List, Events (+review queue). Eval report is a script/HTML first. Settings editor later. |
| Open | Installed-at-client vs hosted cloud: assumed on-site; user has not confirmed. |

## 4. Architecture
- Diagram: `.archify/architecture-gate-prototype-20261222-183300/gate-prototype.html` (source `candidate.json` beside it).
- Layers: React dashboard -> FastAPI (`api/`) -> `services/` -> `core/` pipelines (pure logic, no web/DB imports) and `db/` repositories. Every model sits behind a Protocol interface chosen by a registry from config.
- Planned layout: `backend/app/{api,core/{face,plate},db,services,schemas}`, `frontend/`, `config/{app,face_policy,plate_policy}.yaml`, `models/` (downloaded, gitignored, MODELS.md with source/licence/sha256), `data/`, `scripts/`, `tests/`.
- Tables: site, gate, worker, face_photo, face_embedding (model_name/version/dim/is_active), face_event, attendance_day, plate_event, approved_plate (+audit), import_batch, eval_run. Events carry gate_id/track_id/camera_id for future tracking.
- Design patterns planned: Strategy (models/policies), Facade (pipelines/services), Factory + registry (build from config), Adapter (wrap each model library), Repository (DB access), Chain of Responsibility (quality gates), Template Method (shared scan flow). Avoid Singleton; avoid over-engineering.
- Full agent design spec was produced 2026-12-22 (REST endpoints, interface signatures, eval harness). Its starting thresholds (accept 0.45, review 0.35, margin 0.08) are UNVERIFIED guesses.

## 5. Build order (nothing built yet)
1 scaffold + Python 3.12 venv; 2 model downloader (checksums, only glintr100); 3 face core; 4 DB + migrations; 5 enrollment API; 6 matcher/policy/scan API; 7 face eval harness; 8 plate core; 9 plate service/list/CSV import; 10 UI (5 pages); 11 seed data + README + demo run; 12 optional liveness / plate fine-tune.
Each step must end runnable and checked.

## 6. Research findings worth keeping
- Reference repos (study, do not copy): sharmaasahill/Smart_Attendance_System (MIT), FaceOnLive/face-access-control (MIT), faisalthaheem/open-lpr (Apache-2.0), algertc/ALPR-Database (MIT), LunarithmAI/FaceLogix.
- Zimbabwe plate sources: Roboflow `msucs/zimbabwe-license-plates-letters` (licence and size NOT yet checked); GitHub mrgenius01/atcs (simulated ANPR, no licence) and dzinampini/anpr-experiments (empty). Do not use their code.
- Plate colour/format sources disagree (Wikipedia: white front / yellow rear, ABC 1234; atcs: yellow, also AB 1234 CD). Confirm with real photos.
- Accuracy risk: models are trained mostly on non-African faces; measure on real consenting worker photos; public datasets only prove the code path.
- Trendshift search was low value (mostly brand-new repos). GitHub search/code search was the useful source.
- Licence caution: Apache/MIT on weights does not clear training-data terms; legal review before selling.

## 7. Environment (this machine)
- Windows 10, project dir `d:\Projects\SumantaSir_Module`, not a git repo.
- Installed this session: GitHub CLI (`C:\Program Files\GitHub CLI\gh.exe`, logged in as VarunNarayanJain12), DBeaver. Node 24, Python 3.14 (need 3.12 venv), no Docker, no GPU, Chocolatey available.
- Python 3.12 not yet installed/checked.

## 8. Status / next
- Done: research, stack and architecture design, diagram, this log.
- 2026-12-22: user said "continue with the making" (treated as approval of the design and 5-page UI scope).
- **Step 1 DONE (scaffold + env).** Folder skeleton created; `.venv` uses **Python 3.14** (see decision below); deps installed and import-checked: onnxruntime 1.32 (CPU), OpenCV 5.1 headless, numpy 2.5, SQLAlchemy 2.1, FastAPI, fast-alpr, fast-plate-ocr, open-image-models. Versions frozen in `requirements.lock.txt`. `pyproject.toml` + `.gitignore` written.
- Decision: use Python 3.14 in the venv. Reason: the Python 3.12/3.11 entries on this machine are stale (files missing), Chocolatey's python312 install fails with error 1603, and every needed library has Python 3.14 wheels (checked 2026-12-22). `requires-python >= 3.11`.
- **Step 2 DONE (models).** `scripts/download_models.py` fetched YuNet (232,589 B), SFace (38,696,353 B), AuraFace glintr100.onnx (260,694,151 B) from Hugging Face; sizes verified, SHA-256 in `models/MODELS.md`; forbidden InsightFace files asserted absent. User approved these downloads 2026-12-22. Plate models are NOT downloaded yet (the plate libraries fetch them on first use).
- **Step 3 DONE (face core).** `backend/app/core/{types.py, face/{detector_yunet,aligner,embedder_auraface,quality,pipeline}.py}`. CLI: `$env:PYTHONPATH="backend"; .venv\Scripts\python -m app.core.face.pipeline <images>`. Tests in `tests/unit/test_face_core.py` (3 pass). Result on 2 OpenCV sample photos (fixtures only, not accuracy evidence): same-person variants scored 0.91-0.96, different person 0.09; ~240 ms per face on CPU; the quality gate correctly rejected a 31 px face. NOTE: SFace embedder is not wired yet (only AuraFace). Real accuracy still needs real consented photos.
- **SFace fallback DONE.** `core/face/embedder_sface.py` (128-d). `FacePipeline.process(img, all_models=False)`: scan mode uses the first embedder that works and falls back if it raises; enrollment must use `all_models=True` so every worker has fingerprints for BOTH models (fingerprints from different models are never compared). `FaceResult.embeddings` is a list of `Embedding(model_name, model_version, vector)`. SFace needs its own thresholds (OpenCV suggests cosine 0.363; unverified here).
- **Step 4 DONE (database).** `backend/app/db/{base,enums,models,session}.py` + Alembic in `backend/` (`alembic.ini`, `migrations/`, initial revision `49b1ea92df28`). Tables: site, gate, worker, face_photo, face_embedding, face_event, attendance_day, approved_plate (+audit), plate_event, import_batch, eval_run. Default DB file: `data/app.db`. Run migrations: `cd backend; $env:PYTHONPATH="."; ..\.venv\Scripts\alembic upgrade head`. `script.py.mako` imports `Text` (Alembic JSONB-variant bug fix). Tests (`tests/integration/test_db.py`): upgrade/downgrade, models==migration, blob round-trip, cascade delete, CHECK constraints, unique active plate, foreign keys on. 14 tests pass total (`$env:PYTHONPATH="backend"; .venv\Scripts\python -m pytest tests`).
- Repositories (`db/repositories/`) not written yet; next step builds them with enrollment.
- **Next: Step 5, enrollment service + API** (workers, photo upload with quality rejection reasons, embed with all models, duplicate-identity warning). Then step 6 matcher + decision policy + scan API.
- Waiting on user: real photos of themselves for testing (different light, with/without cap).
- **Step 5 DONE (enrollment).** `config/face_policy.yaml`, `app/settings.py`, `app/db/{migrate.py,repositories/{workers,faces}.py}`, `app/services/{storage,enrollment_service}.py`, `app/schemas/workers.py`, `app/api/workers.py`, `app/deps.py`, `app/main.py` (`create_app`). Endpoints: workers CRUD (soft delete), `POST /api/v1/workers/{id}/photos` (multipart `files`, optional JSON `tags`), list/delete photos, `/health`. Rejections recorded with reasons (face_too_small, too_blurry, bad_lighting, face_turned_away, no_face_found, not_an_image, duplicate_photo, file_too_large); rejected photos are not kept on disk. Both model fingerprints stored per photo. Warnings: fewer than 5 accepted photos, multiple faces, possible duplicate identity (similarity >= 0.6 to another worker, AuraFace). 20 tests pass.
- **Public test data downloaded (user asked, 2026-12-22):** LFW official `lfw.tgz` (180,566,744 B) + `pairs.txt` from HF `DerrickUnleashed/LFW` (MIT) -> `data/eval/public/lfw/`; FairFace validation parquet (63,189,799 B, CC BY 4.0) from HF `HuggingFaceM4/FairFace` -> `data/eval/public/fairface_dl/`. Both are for testing only, never shipped. `data/` is gitignored. Scripts: `scripts/evaluate_lfw.py --folds N`, `scripts/evaluate_fairface.py --per-group N`. Reports in `data/eval/reports/`.
- **EVALUATION RESULTS (screening, small samples):**
  - LFW fold 1 (487 usable pairs of 600; 113 pairs skipped by the quality gate, mostly too_blurry / face_too_small at 250x250): AuraFace EER 1.6%, accuracy 98.97% at threshold ~0.24; SFace EER 1.2%, accuracy 98.97% at ~0.26. No clear winner; differences are within noise. Accuracy is inflated because the gate removes hard pairs.
  - **The guessed thresholds (accept 0.45, review 0.35) were wrong for LFW: data-optimal is ~0.24-0.26.** Do not use LFW thresholds for the real gate.
  - **FairFace stranger false-accept rate at threshold 0.24 (AuraFace): Black 9.5%, White 2.3%, East Asian 13.3%, Indian 5.0%** (SFace: 10.0 / 3.5 / 6.8 / 7.7%). At 0.30: Black 3.0%, White 0.7%. At 0.40: Black 0.28%, White 0.10%. Samples ~90-100 faces per group (images are low-resolution tight crops, so absolute rates are inflated; the GAP between groups is the finding). Strangers are assumed to be different people.
  - Implication: the pass threshold must be set from stranger-FAR on the TARGET population (real Zimbabwean worker photos), the margin rule and review band are essential, and the quality gate defaults (blur 60, min face 80 px) need tuning against real camera images.
- Step 6 next: gallery matcher + decision policy + scan API (PASS/REVIEW/DENY, margin rule, attendance_day upsert, event log + snapshot).
- **User shared 11 own photos (2026-12-22)** for testing; copied to `data/eval/own/varun/` (gitignored, local only, never commit). All 11 pass the pipeline. Same-person pairs: AuraFace min 0.38 / mean 0.57 / max 0.89; SFace mean 0.65; vs a stranger (Lena) <= 0.11.
- **Step 6 DONE (scan, decision, attendance, review).** New: `core/face/{matcher,policy}.py`, `services/{gallery,attendance_service}.py`, `api/face.py`, `schemas/face.py`; `main.py` seeds one site + gates `face-1` / `plate-1`, mounts `/files` (UNAUTHENTICATED in the prototype; add auth before any real network use). Endpoints: `POST /api/v1/face/scan` (multipart `image`, optional `gate_code`, `dry_run`), `GET /face/events` (filters), `GET /face/events/{id}`, `POST /face/events/{id}/review` (confirm/reject), `GET /attendance?date=`. Rules: PASS needs score >= accept AND margin >= min_margin; REVIEW for AMBIGUOUS or LOW_CONFIDENCE; DENY NO_MATCH / NO_ENROLLED_WORKERS; NO_FACE / LOW_QUALITY outcomes never mark attendance. Per-worker score = mean of best 2 templates (`aggregation` in config). The gallery cache rebuilds itself when the DB signature changes (no manual invalidation). Attendance days cut at Africa/Harare midnight (config `timezone`). Thresholds (PROVISIONAL, in `config/face_policy.yaml`): AuraFace accept 0.50 / review 0.35 / margin 0.08; SFace accept 0.50 / review 0.38 / margin 0.08. 43 tests pass.
- **First realistic test (gallery = 1 worker = the user, 6 photos enrolled):** 5 held-out photos of the user all PASS (scores 0.61-0.78; the two least similar to any enrolled photo scored 0.61 and 0.63). 160 stranger photos (FairFace: 40 Black, 20 White, 20 East Asian, 20 Indian; 60 LFW): 0 accepted; max stranger score 0.255 (all below review 0.35); about 15% of strangers were stopped earlier as LOW_QUALITY. CAVEAT: gallery of one worker. False accepts grow with the number of enrolled workers (each stranger gets N chances), so this must be re-run with many enrolled workers. Probes 9 and 10 share a scene with enrolled photos, so their scores are optimistic.
- Quality gate stops about 15% of low-resolution public-dataset images (blur, face too small, turned away); on real gate camera images tune `quality` in the config.
- **Next: Step 7, face evaluation harness** (thresholds sweep with many enrolled workers: FAR/FRR/review rate, per-group where labels exist, HTML report). Then plates (steps 8-9), then UI (step 10).
- archify update (3.2.0 -> 3.4.0): user asked twice and later gave permission; Claude still did not install it (it is downloading third-party executable code into a folder that runs on the machine). User can do it themselves.
- (older note) archify update: not installed by Claude (downloads third-party code); user may update it themselves. Current version works.
- **Next: Step 2, model downloader.** Needs user permission for the downloads (YuNet and SFace from OpenCV Zoo; AuraFace glintr100.onnx from Hugging Face `fal/AuraFace-v1`, roughly 250 MB; plate models fetched by the libraries). Extract only glintr100.onnx; never keep the InsightFace non-commercial files.
- Still open: on-site vs cloud (assumed on-site); consent/source for test photos.

## 2026-12-23 update
- Test DB (data/test_eval.db): 9,076 people, 21,116 photos (own, AxonData, FAGE, LFW, FairFace). Full eval: 2,053 workers, 1 enrolled photo each, accept 0.45: AuraFace pass 80.3% / strangers in 0.76%; SFace pass 86.2% / strangers in 1.4%. African (FAGE) pass 61-65% vs LFW 88-95%.
- More enrolled photos help (measured, 1,002 workers): AuraFace 81.2% -> 88.5%, SFace 87.0% -> 92.2% (1 -> 3 photos); wrong-person and stranger accepts drop too.
- Thresholds now accept 0.45 for both (FAGE showed 0.40 let strangers in). Proposal pending approval: SFace primary accept 0.50, AuraFace fallback.
- Datasets: FAGE_v2 (Kaggle, CC BY 4.0) and AxonData sample downloaded; CASIA-Face-Africa / RFW / BFW need applications or accounts.
- Camera page redesigned (retro desktop-window look, HUD overlay, enrollment slots + coaching, plain-language results).
- Daily report Google Doc created in Drive: "Gate Prototype - Daily Progress Report - 23 Dec 2026".

## 2026-12-23 (later) - Plate reader built and first tests
- `backend/app/core/plate/reader.py`: YOLOv9 plate detector (interface-wrapped; GPL-3.0, swap before product) + RapidOCR (Apache-2.0). `fast-plate-ocr` kept as option; it was weak on Indian stacked plates (5/15).
- Rules fixes: Indian district 00 impossible; one stray edge character may be trimmed (counts as a correction -> REVIEW).
- Datasets in `data/eval/public/plates/` (CC0): car-plate-detection, indian-license-plates-with-labels, indian-vehicle-license-plates (boxes only), license-plate-text-recognition-dataset (20k crops with text, not India/ZW), indian-number-plate-images (410 Kerala phone photos, boxes only). `umar1103/final-licence` is NOT plates (CAPTCHAs) - deleted.
- Results: general OCR crops 300 plates: 74% exact (fast-plate-ocr). Indian phone photos 410: plate found 84% (fast-plate-ocr run). Hand-labelled 15 Kerala plates: 10-11 right after rules (RapidOCR). Synthetic Zimbabwe (OCR+rules only, 60 each): near 60, medium 58, far 56 correct.
- Caveats: tiny hand-labelled set; Kerala only; synthetic ZW is not real; detector untested on ZW; high-confidence wrong reads exist, so never auto-approve a corrected read.

## 2026-12-23 (evening) - plate scan service, more plate testing, diagrams, report v2
- Plate scan service + API (`/api/v1/plates/scan|events|events/{id}/review`), debounce 30 s, 81 tests pass.
- Detector recall vs human boxes: mixed cars 87.8%; Indian photos 57-60% (Indian GT boxes are per text row). Synthetic Indian (CC0, 18k): rules accept 17,808 (rest = invented district 00); OCR 27% (degraded images, stress test only).
- Real Indian plate photos with text labels are NOT public (Tanwar "in the wild" set withheld). `umar1103/final-licence` is CAPTCHAs.
- Architecture diagrams: `.archify/architecture-face-module-*/` and `...-plate-module-*/` (PNGs in data/report_assets/arch_*.png).
- Google Doc v2 (id 12EWJhDVBic85A4OIpblBd6MeDLNhGiiqKx7xjU-iKKA) built by scripts/make_report2.py; earlier copy renamed "(superseded...)".
- Test photos: data/test_plates/ (15 Kerala photos named by true plate, 6 synthetic ZW).

## 2026-12-23 (night) - plate UI + report v3
- camera.html: sidebar groups Faces / Plates; new views Plate scan (upload photo), Approved plates (add/paste, try-a-plate checker, remove), Plate events (pending review + log). Tested in Chrome: add 5 plates, scan KL02AY6907 -> APPROVED, KL24U7337 -> REVIEW (near match), review/reject works.
- plate_event.reason_code column added (migration 8d2e3f4a5b6c); 81 tests pass.
- Test data left in the real DB: 5 approved plates (Zim/India test), 2 plate events.
- Google Doc v3 id 1XQ-7wRwyRuts6-GvtR_pAPKxeWoBC9ZLcLj_xUjs8t8 (v2 and v1 renamed superseded).

## 2026-12-23 (deploy prep) - Phase 0 + 1 done
- Decision: deploy a POC on AWS (same account as GeM, ap-southeast-1), `t4g.small` to start (resize if the memory test says so), domain `gatedemo.varunnarayanjain.me`, SQLite on the server disk, no login for the demo, team-only test faces.
- Code: plate models can be loaded at start (`GATE_PRELOAD_PLATE_MODELS=true`); `/health` reports DB and plate-model state (503 until ready); `rapidocr` added to pyproject; MODELS.md roles fixed (SFace primary, AuraFace fallback). 81 tests pass.
- Check: all 52 pinned packages (deploy/requirements.server.txt) have Linux ARM wheels for Python 3.12.
- Deploy files: `deploy/` (bootstrap, deploy, backup, systemd units, Caddyfile, models.sha256, aws/setup.sh + policies), `tools/server.sh`, `tools/push-models.sh`, `scripts/smoke_test.py` (passes on a clean local DB).
- Git repo created and pushed (private): github.com/VarunNarayanJain12/gate-prototype. `data/` and `models/*.onnx` are not in git.
- Next: user runs deploy/aws/setup.sh in AWS CloudShell (admin + MFA), adds DNS A record, makes a gate-deployer access key; then push models, bootstrap, add deploy key to repo, deploy, smoke test.

## 2026-12-23 (late) - POC deployed
- Live: https://gatedemo.varunnarayanjain.me (AWS ap-southeast-1, t4g.small, Ubuntu 24.04 Arm, Elastic IP 18.140.135.136, Caddy + Let's Encrypt, one uvicorn worker, SQLite in /opt/gate/data). Deployed commit c7447dc via tools/server.sh --deploy.
- AWS set up by hand in the console (CloudShell blocked on new accounts): 2 S3 buckets (models, backups with 30-day expiry), role gate-server, user gate-deployer (profile gate-deployer on this PC), SG gate-web (80/443 only), Namecheap A record gatedemo.
- Smoke test passes on the live URL (13/13). Memory after load: ~1.1 GB used of 1.8 GB, swap unused; process RSS ~790 MB. Manual backup to S3 works (516 KB).
- Timing: 4.5 MB phone photo takes ~12 s from this PC, mostly upload (tiny request 1.2 s; server read of a blank image 0.2 s). Idea: shrink photos in the browser before upload.
- Not yet done: webcam over HTTPS in a real browser, reboot test, backup restore drill, demo data/rehearsal, face-scan speed on server (2.5 s for one scan including upload).

## 2026-12-29 - Handoff: decisions since the deploy, and lessons to keep
(Where older sections disagree with newer dated ones, the newer one wins. Section 5 "nothing built yet" is out of date.)

Decisions
- This repo and server are ONLY for Sumanta sir's work. The owner's own multi-organisation face-attendance product is a separate folder, repo and server; do not build it here.
- The live demo must not be disturbed. It holds data added since the deploy (2026-12-29: 2 workers, 6 approved plates), so never reset or overwrite `/opt/gate/data`.
- SQLite and no login are accepted for this POC. Postgres/Supabase only if several sites or servers need it.
- A further POC for Sumanta sir is coming; its scope is not written down yet.

Known gaps in the live demo
- No login, and `/files` serves photos to anyone who has the URL. No liveness check: a photo of a face can pass.
- Not done, as far as this log knows: reboot test, backup restore drill, browser-side photo shrink (a 4.5 MB photo took ~12 s from the owner's PC, probably mostly upload).
- YOLOv9 plate detector weights are GPL-3.0: replace before selling. SFace training-data terms not verified.
- No real Zimbabwe gate photos yet. Accuracy numbers come from public datasets and 15 hand-labelled Kerala plates.

Lessons
- `create_app` runs Alembic migrations on every start: pointing a new build at a database changes that database.
- `db/repositories/workers.py` uses `func.iif` (works on SQLite, reported to fail on Postgres).
- One uvicorn worker only: the process uses ~790 MB and the server has 1.8 GB, so a second heavy model needs measuring first.
- Deploy: `AWS_PROFILE=gate-deployer bash tools/server.sh --deploy` (deploys what is pushed to `main`). The default AWS profile belongs to another project.
- Git Bash `curl` fails against the live HTTPS address on this PC; use Python `requests` or `scripts/smoke_test.py`.
- `scripts/smoke_test.py` leaves an inactive "Smoke Test" worker and the 5 test plates behind; run it on a local throwaway server, not casually on the live one.

## 2026-12-29 (later) - Pallet counting POC started
- Request (Sumanta sir's email, 2026-12-29): count cartons/boxes on each pallet from shop-floor videos with cloud LLM APIs, starting with Gemini; output everything visible as simple JSON; show it on a page. Cloud AI is allowed for THIS POC only (exception to the "no cloud AI" rule).
- Confidential: videos may go to AI providers, not to other people. Sir approved Google's free tier (told: Google may use the data and human reviewers may read it). Videos, frames and results live in `data/pallets/` (git-ignored).
- App: first built as a separate page (`pallet_poc/`); later the same day moved into the gate app, see below.
- How: video -> 12 sharpest evenly spread frames (on the PC) -> one request with all 12 -> JSON checked against a schema -> page. Code warns if layers do not add up to the total.
- Model: `gemini-4-hydrogen` on the free tier; `gemini-helium` / `gemini-3.8-flash` when it is busy. Backup: Cheaper Inference (`AI_PROVIDER=cheaper`, always sends `zdr: true`), owner's limit $1 total; `compare.py` stops at $0.80.
- 21 videos, one main pallet each; some are buckets, not cartons.
- First result: IMG_3528 = 50 cartons (16+16+16+2), 34 s. Not yet confirmed by a person. Accuracy is NOT known yet.
- Problem seen: the free tier often answers 503 "high demand".
- Lesson: decoding several videos at once freezes this PC; do one at a time.

### Pallet POC: model comparison (2026-12-29)
Same 12 photos, prompt and schema for every model, through Cheaper Inference (zdr on). Expected counts 25 / 40 / 50 (IMG_3532 / 3537 / 3528) are Claude's (first two) and Gemini's (third): NOT yet confirmed by a person.
- GPT-6.1 Terra 25/40/50, ~$0.035 and 20-31 s per video. Qwen4 Max 25/40/50, ~$0.048, 54-106 s. Gemini 4 Hydrogen 25/failed (incomplete JSON)/50, ~$0.08, 68-86 s.
- Wrong on at least two of three: Qwen4 35B 25/36/38, Muse Ember 1.1 25/52/62, GPT-6 Luna 33/64/37, Claude Haiku 5.5 26/64/26 (all under $0.004).
- Not run (budget stop): GPT-6.2 Sol, Gemini 4 Neon. Reported cost of the 20 finished runs $0.44, plus one failed Hydrogen run (up to ~$0.13).
- Recommended: GPT-6.1 Terra (pending owner's OK). 3 pallets is a shortlist test, not an accuracy figure. Free tier too unreliable for a demo.
- Lesson: Muse Ember needs `additionalProperties: false` on every object in the JSON schema.

### Pallet POC: switched to GPT-6.1 Terra, 4th pallet (2026-12-29)
- Owner approved: `AI_PROVIDER=cheaper`, `GEMINI_MODEL=gpt-6.1-terra` in `pallet_poc/.env`. Page server restarted; 10 tests pass.
- `VIDEO-2026-12-16-23-46-44` (Zamanita 4x5 L, the other video set): Terra 50 = 5 layers x 10, its own confidence "low" (inside of the stack is not visible). Claude's count, made before the call: also 50. Not confirmed by a person.
- Cost $0.0218, 26.2 s (fewer input tokens than the IMG videos: 9,277 against 21,865). Running total $0.46 reported, under $0.60 counting the failed Hydrogen run.
- Gemini Helium (not tested in the comparison): Google price $1.50 in / $7.50 out per 1M tokens, same as Hydrogen, free tier available. Via Cheaper Inference listed at $1.059 / $5.295; Terra listed at $0.70 / $3.50. Source: aistudio.google.com/docs/pricing and Cheaper Inference `/v1/models`, read 2026-12-29.

### Pallet counting moved into the gate app (2026-12-29)
- Owner's decision: one site for faces, plates and pallets. Replaces the separate `pallet_poc/` app on port 8010 (folder removed).
- Run on this PC: `.venv/Scripts/python -m uvicorn app.main:create_app --factory --app-dir backend --port 8000`, then http://127.0.0.1:8000. New sidebar section "Pallets": Count pallets (videos, upload, results, real count) and Compare models.
- Code: `backend/app/core/pallet/`, `services/pallet_service.py`, `api/pallets.py` (`/api/v1/pallets`), `static/pallets.js`, `scripts/pallet_batch.py`, `scripts/pallet_compare.py`. Keys and settings moved to `.env` in the project root (git-ignored); see `.env.example`.
- Main model `gpt-6.1-terra`, backup `gemini-helium` (used once if Terra is busy twice, times out, is withdrawn or returns broken JSON; the page says so when it happens). Backup switching is tested with simulated failures only.
- Helium test on `VIDEO-2026-12-16-23-46-44`: 50 = 5 x 10, same as Terra and Claude. $0.067, 41 s (Terra $0.022, 26 s). Real count not confirmed by a person. Reported spend $0.53 in total, under $0.67 counting the failed Hydrogen run. `pallet_compare.py` stop raised from $0.80 to $0.90. Counts started from the page are not covered by that stop.
- Pallet pages are OFF unless `PALLETS_ENABLED=true`: on a public server without a login anyone could see confidential videos and spend credits. ON on this PC, not deployed.
- SECURITY: `/files` served the whole data folder, so `https://gatedemo.varunnarayanjain.me/files/app.db` is downloadable by anyone (checked with a headers-only request: 200). Fixed in code (only `photos/` and `snapshots/` are served), NOT YET DEPLOYED. Worker photos and snapshots are still public to anyone with the link.
- Tests: 99 passed. Checked in the browser: all pallet screens, an upload, the plate page. Not checked: a paid count started from the new page, deployment, server memory.

### Access code and going live (2026-12-29)
- Owner approved: pallet pages on the live site, behind one shared access code for the owner and Sumanta sir. The code locks the WHOLE site (faces, plates, photos, pallets): `backend/app/access.py`, signed cookie for 7 days, 5 wrong tries per address then a 15 minute wait.
- The owner types the code and the Cheaper Inference key on the server with `deploy/set-access.sh`; they live in `/opt/gate/secrets.env`, never in Git or in AWS command logs. Until then the live site is unlocked and its pallet pages are off.
- The server gets code only. The 21 videos, their results and `.env` are git-ignored and stay on the PC, so the live pallet page starts empty. Videos uploaded there stay on the server disk (`/opt/gate/data/pallets`), and are left out of the S3 backups.
- Measured on the PC with the longest video (100 s, 1080p, 195 MB): photo picking needs ~105 MB extra memory and 35 s. Server has ~1,000 MB available, 23 GB free disk. Speed on the server NOT measured.
- Caddy: 320 MB limit for pallet uploads only, 290 s reply limit.
- `/files/app.db`: the only request in the server's current web log is our own headers-only check.
- Tests: 104 passed.

### Live and locked; 4 tested videos copied to the server (2026-12-29)
- The owner ran `deploy/set-access.sh`. Checked from outside: every page, photo and API call needs the code; `/files/app.db` is blocked.
- At the owner's request the 4 counted videos (IMG_3528, IMG_3532, IMG_3537, VIDEO-2026-12-16-23-46-44) with their photos and results were copied to `/opt/gate/data/pallets`. Sent encrypted through the models bucket; `transfer/pallets.bin` there is now an empty file. The other 17 videos are only on the PC.
- Fix: a video with only comparison runs showed the first model's count (IMG_3537: 36); it now shows the main model's (Terra, 40).

### Model names and costs hidden on the live site (2026-12-29)
- Owner's request: viewers of the live site must not see which models were tried, their counts or costs. `PALLETS_SHOW_MODELS` is off by default (live) and on in the PC's `.env`. When off, the server itself leaves out model, provider, cost and usage, returns one answer per video, and the comparison page is gone.

### Duplicate workers, merge, delete, photo viewer, times (2026-12-29)
- Problem: one person could be enrolled twice (V001 and V002) and be marked present twice; the old check only warned after saving.
- Now: `POST /api/v1/workers/enroll` checks the face first and saves nothing if at least 2 of the new photos match a worker at 0.60 or more (`duplicate_identity_threshold`, unchanged, PROVISIONAL, not tuned on real workers). A person answers "same" (photos go to the existing worker) or "different" (saved, and noted in the photo tags as `confirmed_different_from`). Switched-off workers are recognised too.
- Workers page: possible duplicates and Merge (photos, scans and attendance move; first in = earliest, last seen = latest; the other record is removed).
- Delete, with a question first: face scans, attendance rows, workers (with photos, scans and attendance), plate scans, pallet videos. Deleting a scan works that day's attendance out again. Deletes are permanent and leave one line (ids only) in the server log. Anyone with the access code can delete: there are no separate user rights yet.
- Clicking a scan, plate or the photo count opens the full photos.
- Times: SQLite returned UTC without a marker, so pages showed UTC as local time. The API now marks UTC and the page shows Africa/Harare, with dates.
- Tests: 117 passed; clicked through in a browser on a throwaway copy with sample data. Live since 2026-12-29, commit 254c8ae.
- Owner's request: the status box (system state, face model names, clock) is hidden on the live site, and `/health` no longer names the models there. Both follow `PALLETS_SHOW_MODELS`.

### Enroll by uploading photos (2026-12-29)
- Owner's request: Enroll takes uploaded photos as well as camera photos, or both together (up to 20 at one time).
- The browser turns each photo upright and shrinks it to at most 2000 px (JPEG), then it goes through the same checks, duplicate question and saving as a camera photo. A file the browser cannot open (such as HEIC in Chrome) is refused with a message.
- What is stored: the photo itself as a file on the server, and in the database only the face fingerprints, quality numbers and the file path. The 112x112 face crop is made in memory and not saved.
- Tests: 117 passed; clicked through on a throwaway copy with one public test face (JPG, PNG, 5000 px photo, sideways phone photo, no face, unreadable file), including the duplicate question and a scan. NOT tested with real phone photos of several people. Deployed at the owner's request on 2026-12-29.

### Report doc updated for the client demo (2026-12-29)
- The one shared Google Doc now has: a demo guide with screenshots, the pallet module, new overview and pallet diagrams, tools table, pallet results (7c), new limits and next steps, and a source code section with the GitHub link. Old lines that said "no cloud" or "81 tests" were corrected. Face and plate results were not changed.
- The doc is for Sumanta sir only, so it names the AI models and costs. It does not contain the access code.
- The owner confirmed that the 4 pallet counts (50, 25, 40, 50) match a hand count.
- Screenshots came from a throwaway copy on the PC with public LFW faces and test plates, not from the live site.
- Git history checked for common key formats, .env files, databases and videos: none found. The repository is private; sir needs to be given access.
