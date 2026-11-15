<div align="center">

# 🧬 BIOTrace

**Biological Intelligence & Multimodal Media Authenticity**

_Detect synthetic and manipulated facial media with physiology, not just pixels._

[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-3.4-06B6D4?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-0F766E.svg)](CONTRIBUTING.md)
[![Status](https://img.shields.io/badge/status-research%20grade-0F766E.svg)](#-scientific-integrity)

**[Quick Start](#-quick-start)** · **[Run It](#-run-it-your-way)** · **[How It Works](#-how-it-works)** · **[Results](#-empirical-benchmarks)** · **[Docs](#-documentation)**

</div>

---

> **BIOTrace** is an open-source biological intelligence and multimodal media authenticity platform for detecting deepfakes, face swaps, and generative diffusion. It fuses a convolutional visual model with **remote photoplethysmography (rPPG)** and **facial kinematic dynamics** under strict, zero-leakage bipartite actor isolation — because generative models fake pixels well, but they struggle to fake a pulse.

---

## 📖 Table of Contents

| | Section |
| :-: | :--- |
| ✨ | [Highlights](#-highlights) |
| 🚀 | [Quick Start](#-quick-start) |
| 💻 | [Run It Your Way](#-run-it-your-way) |
| 🧠 | [How It Works](#-how-it-works) |
| 📊 | [Empirical Benchmarks](#-empirical-benchmarks) |
| 🖼 | [Screenshots](#-screenshots) |
| 🧰 | [Tech Stack](#-tech-stack) |
| 🧪 | [Testing](#-testing) |
| 📁 | [Project Layout](#-project-layout) |
| 🩺 | [Troubleshooting](#-troubleshooting) |
| 📚 | [Documentation](#-documentation) |
| 👤 | [Author & License](#-author--license) |
| 📝 | [Citation](#-citation) |

---

## ✨ Highlights

| | Capability |
| :-: | :--- |
| 🔬 | **Three-model pipeline** — EfficientNet-B0 visual baseline, Random Forest physiological baseline, and L2-regularized logistic-regression fusion. |
| 💓 | **Physiology-aware** — rPPG blood-volume pulse (CHROM/POS), EAR blink kinematics, and bilateral asymmetry. |
| 🖥️ | **Forensic Studio** — React + TypeScript workstation with upload, live progress, waveform telemetry, and verdict synthesis. |
| 📊 | **Explainability** — deterministic modality breakdowns, temporal evidence charts, and JSON/PDF case reports. |
| 🗂️ | **Audit trail** — browser-persisted case history reconciled with the live engine. |
| 🔒 | **Scientific guardrails** — uncalibrated scores are labeled as such; reports never claim binary guilt or innocence. |

---

## 🚀 Quick Start

### 1. Clone

```bash
git clone https://github.com/SravyaMummana2006/BioTrace.git
cd BioTrace
```

> No Git? Use **Code → Download ZIP** on GitHub, then unzip and `cd BioTrace`.

### 2. Prerequisites

| Tool | Version | Needed for |
| :--- | :--- | :--- |
| 🐍 **Python** | 3.11 – 3.13 | AI engine |
| 🟢 **Node.js + npm** | 18+ | React workstation |
| 🧰 **Git** | any | cloning / updates |

### 3. One-time setup

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r ai-engine/requirements.txt
.venv/bin/python scripts/download_models.py
npm --prefix frontend install --include=dev
```

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ai-engine/requirements.txt
.\.venv\Scripts\python.exe scripts/download_models.py
npm --prefix frontend install --include=dev
```

> 💡 `--include=dev` guarantees Vite and TypeScript install even if `NODE_ENV=production` is set in your shell.

### 4. Launch

**macOS / Linux**

```bash
./run_workstation.sh
```

**Windows**

```powershell
.\run_workstation.bat
```

The launcher picks a free port, starts the FastAPI engine, waits for the health check, and opens the React workstation in your browser. Close the dev server (or press `Ctrl+C`) to stop both.

> ⏱️ First launch downloads nothing extra if models are present; model inference initializes lazily.

---

## 💻 Run It Your Way

### Option A — One command (recommended)

```bash
./run_workstation.sh        # macOS / Linux
.\run_workstation.bat       # Windows
```

### Option B — Manual development (two terminals)

```bash
# Terminal 1 — AI engine
BIOTRACE_WORKER_THREADS=1 .venv/bin/python -m uvicorn biotrace.main:create_app \
  --factory --app-dir ai-engine/src --host 127.0.0.1 --port 8000

# Terminal 2 — React dev server (proxies /api -> :8000)
cd frontend
npm run dev
```

Open **http://localhost:5173**. The Vite proxy forwards `/api/*` to the engine.

### Option C — Production, single origin (one URL)

```bash
npm --prefix frontend run build
.venv/bin/python -m uvicorn biotrace.main:create_app \
  --factory --app-dir ai-engine/src --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** — FastAPI serves the built SPA and the API together.

> 🌐 Want it on your LAN? Swap `--host 127.0.0.1` for `--host 0.0.0.0` and open `http://<your-ip>:8000`.
> 🔌 Point the dev server at another backend with `VITE_API_TARGET=http://127.0.0.1:PORT npm run dev`.

---

## 🧠 How It Works

```mermaid
flowchart TD
    subgraph WebClient["React Forensic Workstation (frontend)"]
        UI["Forensic Studio UI\n(React + Tailwind CSS)"]
        Charts["Signal & Temporal Charts\n(Recharts)"]
        Hooks["Health & Job Polling\n(Async Hooks)"]
        History["Audit History\n(localStorage Snapshots)"]
        ApiClient["Typed REST Client\n(fetch + multipart upload)"]

        UI --> Hooks
        UI --> Charts
        Hooks --> History
        Hooks --> ApiClient
    end

    subgraph REST["REST API Gateway (Port 8000)"]
        Gateway["FastAPI Gateway\n(Pydantic v2 Schemas)"]
        Uploads["Upload Endpoint\n(data/uploads)"]
    end

    subgraph Backend["Python AI Engine (ai-engine)"]
        JobMgr["JobManager\n(ThreadPoolExecutor)"]
        Inspector["VideoInspector\n(OpenCV Container & Integrity)"]

        subgraph Subsystems["Inference Engines"]
            Visual["Visual Baseline Service\n(EfficientNet-B0, Mean-Logit)"]
            Phys["Physiological Extractor\n(MediaPipe + CHROM/POS rPPG)"]
            Fusion["Multimodal Fusion Service\n(Logistic Regression)"]
        end

        Gateway --> JobMgr
        Gateway --> Uploads
        JobMgr --> Inspector
        JobMgr --> Visual
        JobMgr --> Phys
        JobMgr --> Fusion
    end

    ApiClient <==>|HTTP POST / GET / multipart| Gateway
```

**The pipeline in one breath:** upload a video → sample 10 frames for the visual baseline → extract 10 physiological features (EAR kinematics, rPPG chromatic consistency, bilateral asymmetry) → fuse standardized probabilities → render a verdict, telemetry, and an explainable report.

### 🧪 Scientific integrity

- Scores are **uncalibrated heuristics**, not legal or clinical proof.
- Physiological consistency ≠ authenticity; unusual physiology ≠ manipulation.
- Protocol C splits are frozen and **identity-isolated** (zero leakage between train/validation/test).
- Reports explicitly separate what was measured from what could not be measured.

See [docs/RESEARCH_METHODOLOGY.md](docs/RESEARCH_METHODOLOGY.md) and [docs/RESULTS_AND_LIMITATIONS.md](docs/RESULTS_AND_LIMITATIONS.md).

---

## 📊 Empirical Benchmarks

Evaluated on **HiDF** under **Protocol C**:

- **Frozen manifest SHA-256**: `c15300c15ca78fb58ab16d8f01549534dffb05fb9d75664ac14b2d12c0af06b7`
- **Bipartite actor isolation**: train $N = 6{,}106$, validation $N = 1{,}308$, test $N = 1{,}308$ — zero identity overlap
- **Held-out test set**: 654 authentic + 654 manipulated videos

| Model | Threshold ($\theta$) | ROC-AUC (95% CI) | PR-AUC | Accuracy | Precision | Recall | F1 | EER | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Visual Baseline**<br>*(Phase 6 EfficientNet-B0)* | $0.5343^*$<br>$0.5000$ | $0.7821$<br>$(0.7571, 0.8054)$ | $0.7550$ | $71.64\%$<br>$72.25\%$ | $0.7180$<br>$0.6969$ | $0.7125$<br>$0.7875$ | $0.7153$<br>$0.7394$ | $28.13\%$ | $0.1991$ |
| **Physiological Baseline**<br>*(Phase 9 Random Forest)* | $0.5128^*$<br>$0.5000$ | $0.6267$<br>$(0.5975, 0.6581)$ | $0.6117$ | $58.33\%$<br>$57.95\%$ | $0.5832$<br>$0.5737$ | $0.5841$<br>$0.6193$ | $0.5837$<br>$0.5956$ | $41.67\%$ | $0.2380$ |
| **Multimodal Fusion**<br>*(Phase 10 Logistic Regression)* | $\mathbf{0.4999^*}$<br>$0.5000$ | $\mathbf{0.7952}$<br>$\mathbf{(0.7713, 0.8188)}$ | $\mathbf{0.7799}$ | $\mathbf{72.17\%}$<br>$72.09\%$ | $\mathbf{0.7224}$<br>$0.7220$ | $\mathbf{0.7202}$<br>$0.7187$ | $\mathbf{0.7213}$<br>$0.7203$ | $\mathbf{27.83\%}$ | $\mathbf{0.1866}$ |

$^*$ *Operating threshold optimized strictly on the validation partition.*

**Takeaways**

- Fusion improves ROC-AUC by **+0.0132** and PR-AUC by **+0.0249**, with Brier score **0.1991 → 0.1866**.
- Bootstrap $B = 10{,}000$ gives $\Delta\text{ROC-AUC}$ 95% CI $[-0.0007, +0.0274]$ ($p = 0.969$ one-tailed) — **modest, not statistically decisive**.
- Physiology recovered **104 of 224** visual-failure cases (net $+7$).
- ~2.96 s clips impose a Rayleigh resolution of $\Delta f \approx 0.338\,\text{Hz} \approx 20.3\,\text{BPM}$ — treat rPPG as exploratory, not clinical.

---

## 🖼 Screenshots

<details>
<summary><b>Legacy desktop-client captures (historical reference)</b></summary>

<br>

These images show the previous Java desktop client and are kept for provenance. The current frontend is the React workstation described above.

**Authentic sample**

![Authentic Multimodal Analysis](reports/screenshots/final_authentic_multimodal_analysis.png)

**Manipulated sample**

![Manipulated Multimodal Analysis](reports/screenshots/final_manipulated_multimodal_analysis.png)

</details>

---

## 🧰 Tech Stack

| Layer | Stack |
| :--- | :--- |
| **Frontend** | React 18 · TypeScript 5 · Vite 5 · Tailwind CSS 3.4 · Recharts 2 · React Router 6 |
| **Backend** | FastAPI 0.110+ · Uvicorn · Pydantic v2 |
| **ML / CV** | PyTorch 2.2+ · Torchvision · scikit-learn · MediaPipe 1.2+ · OpenCV · SciPy · NumPy |
| **Storage** | In-memory job store · browser `localStorage` history · `ai-engine/data/uploads` |
| **Testing** | pytest (backend) · Vitest + Testing Library (frontend) |

---

## 🧪 Testing

**Backend**

```bash
cd ai-engine
python -m pytest tests -q
```

**Frontend**

```bash
cd frontend
npm run typecheck
npm run build
npm test
```

<details>
<summary><b>Verified results & notes</b></summary>

<br>

- **Python** (macOS Apple Silicon, Python 3.13, MediaPipe 1.2.3): **306 passed, 8 skipped, 7 failed**. The 7 failures require uncommitted HiDF research artifacts (extracted videos, fusion score caches, Phase 8/9 feature inputs).
- **Frontend**: typecheck, production build, and **34 Vitest tests** covering API error mapping/upload, polling retry/reset, history reconciliation, verdict derivation, components, and the app shell.

</details>

---

## 📁 Project Layout

```text
BioTrace/
├── frontend/                 # React + TypeScript workstation (Vite)
│   ├── src/
│   │   ├── api/              # typed REST client + contracts
│   │   ├── components/       # cards, badges, charts, dropzone, layout
│   │   ├── hooks/            # health, job polling, history
│   │   ├── lib/              # verdict logic, formatting, report text
│   │   ├── views/            # Studio · Explainability · Audit · Diagnostics
│   │   └── test/             # Vitest + Testing Library
│   └── dist/                 # production build (gitignored)
├── ai-engine/                # FastAPI + PyTorch AI engine
│   └── src/biotrace/
│       ├── api/v1/           # health · jobs · uploads · baseline · multimodal
│       ├── services/         # job manager + video inspector
│       ├── visual_detection/ # EfficientNet-B0 baseline
│       ├── rppg/             # CHROM/POS signal extraction
│       ├── facial_dynamics/  # EAR + blink kinematics
│       └── multimodal/       # fusion orchestration
├── scripts/                  # dataset + model utilities
├── docs/                     # architecture, methodology, results
├── reports/                  # history, metrics, screenshots
├── run_workstation.sh        # one-command launcher (macOS/Linux)
└── run_workstation.bat       # one-command launcher (Windows)
```

---

## 🩺 Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `vite: not found` / `tsc: not found` | Dev deps were skipped (`NODE_ENV=production`). Run `npm --prefix frontend install --include=dev`. |
| Header shows **ENGINE: OFFLINE** | Backend isn't running or the wrong port is targeted. Start the launcher, or set `VITE_API_TARGET`. |
| `Address already in use` | Launcher picks a free port automatically; for manual runs, change `--port`. |
| Multimodal shows **MODELS_MISSING** | Run `.venv/bin/python scripts/download_models.py`, then check `/api/v1/multimodal/info`. |
| Upload returns **413** | Raise `BIOTRACE_MAX_VIDEO_SIZE_MB` (default 500) before starting the engine. |
| UI looks stale after a build | FastAPI mounts `frontend/dist` at startup — restart the backend. |
| Deep link 404 | Use the production single-origin mode, or the Vite dev server; both serve the SPA fallback. |

---

## 📚 Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system design, data contracts, SPA + upload flow
- [docs/RESEARCH_METHODOLOGY.md](docs/RESEARCH_METHODOLOGY.md) — Protocol C split, actor isolation, feature math
- [docs/RESULTS_AND_LIMITATIONS.md](docs/RESULTS_AND_LIMITATIONS.md) — metrics, bootstrap significance, validity limits
- [Phase 10 fusion report](reports/history/phase10_fusion_report.md) — experiment log and parameter disclosure
- [Final acceptance report](reports/history/final_application_acceptance_report.md) — end-to-end verification checklist

---

## 👤 Author & License

**Sravya Mummana** — [@SravyaMummana2006](https://github.com/SravyaMummana2006) · [Repository](https://github.com/SravyaMummana2006/BioTrace)

Released under the **MIT License** — see [LICENSE](LICENSE).

<div align="center">

**If BIOTrace helps your research or forensics work, consider starring the repo ⭐**

</div>

---

## 📝 Citation

```bibtex
@software{Mummana_BIOTrace_2026,
  author  = {Mummana, Sravya},
  title   = {{BIOTrace: Biological Intelligence \& Multimodal Media Authenticity}},
  url     = {https://github.com/SravyaMummana2006/BioTrace},
  version = {1.0.0},
  year    = {2026}
}
```

Machine-readable metadata: [CITATION.cff](CITATION.cff).
