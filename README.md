# 🧬 BIOTrace

**Biological Intelligence & Multimodal Media Authenticity**

*Detect synthetic and manipulated facial media with physiology, not just pixels.*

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

**[Quick Start](#-quick-start)** · **[Run It](#-run-it-your-way)** · **[How It Works](#-how-it-works)** · **[Results](#-empirical-benchmarks)** · **[Documentation](#-documentation)**

---

> **BIOTrace** is an open-source biological intelligence and multimodal media authenticity platform for investigating deepfakes, face swaps, and generative manipulation. It combines a convolutional visual model with **remote photoplethysmography (rPPG)** and **facial kinematic dynamics** using identity-isolated evaluation protocols.
>
> The central research question is whether physiological signals and facial dynamics provide complementary evidence beyond conventional pixel-based detection.

---

## 📖 Table of Contents

| | Section |
| :-: | :--- |
| ✨ | [Highlights](#-highlights) |
| 🚀 | [Quick Start](#-quick-start) |
| 💻 | [Run It Your Way](#-run-it-your-way) |
| 🧠 | [How It Works](#-how-it-works) |
| 🔬 | [Scientific Integrity](#-scientific-integrity) |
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
| 💓 | **Physiology-aware analysis** — rPPG blood-volume pulse estimation using CHROM/POS, EAR blink kinematics, and bilateral facial asymmetry. |
| 🖥️ | **Forensic Studio** — React and TypeScript workstation with media upload, processing progress, waveform telemetry, and evidence presentation. |
| 📊 | **Explainability** — Modality-level evidence breakdowns, temporal charts, and case-report generation. |
| 🗂️ | **Audit history** — Browser-persisted case history with reconciliation against the analysis engine. |
| 🔒 | **Scientific guardrails** — Uncalibrated scores are explicitly identified; reports distinguish measured evidence from unavailable evidence. |

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/SravyaMummana2006/BioTrace.git
cd BioTrace
```

Alternatively, select **Code → Download ZIP** on GitHub and extract the repository.

### 2. Prerequisites

| Tool | Version | Needed for |
| :--- | :--- | :--- |
| 🐍 Python | 3.11–3.13 | AI engine |
| 🟢 Node.js + npm | 18+ | React workstation |
| 🧰 Git | Any recent version | Cloning and updates |

### 3. Install dependencies

The backend uses a dedicated virtual environment inside `ai-engine/`. This is the environment used by the backend launcher.

**Windows (PowerShell)**

```powershell
# Create the backend environment
py -3.11 -m venv ai-engine\.venv

# Install backend dependencies
ai-engine\.venv\Scripts\python.exe -m pip install --upgrade pip
ai-engine\.venv\Scripts\python.exe -m pip install -r ai-engine\requirements.txt

# Ensure FastAPI multipart uploads are supported
ai-engine\.venv\Scripts\python.exe -m pip install python-multipart

# Download required model assets
ai-engine\.venv\Scripts\python.exe scripts\download_models.py

# Install frontend dependencies
npm --prefix frontend install --include=dev
```

**macOS / Linux**

```bash
# Create the backend environment
python3.11 -m venv ai-engine/.venv

# Install backend dependencies
ai-engine/.venv/bin/python -m pip install --upgrade pip
ai-engine/.venv/bin/python -m pip install -r ai-engine/requirements.txt

# Ensure FastAPI multipart uploads are supported
ai-engine/.venv/bin/python -m pip install python-multipart

# Download required model assets
ai-engine/.venv/bin/python scripts/download_models.py

# Install frontend dependencies
npm --prefix frontend install --include=dev
```

> **Note:** `python-multipart` is required by FastAPI for multipart/form-data upload endpoints. It should also be included in `ai-engine/requirements.txt` to make fresh installations reproducible without a separate installation command.

### 4. Launch the application

The development setup uses two processes: the FastAPI backend and the React frontend.

Follow the instructions in [Run It Your Way](#-run-it-your-way) to start both.

---

## 💻 Run It Your Way

### Option A — Manual development (recommended for development)

Start the backend and frontend in separate terminals.

**Terminal 1 — AI engine**

Windows PowerShell:

```powershell
cd ai-engine
.\.venv\Scripts\python.exe -m uvicorn biotrace.main:create_app --factory --app-dir src --host 127.0.0.1 --port 8000
```

macOS / Linux:

```bash
cd ai-engine
./.venv/bin/python -m uvicorn biotrace.main:create_app --factory --app-dir src --host 127.0.0.1 --port 8000
```

The backend API will be available at:

- API: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/api/v1/health

**Terminal 2 — React workstation**

```bash
cd frontend
npm run dev
```

Open:

**http://localhost:5173/**

The Vite development server proxies `/api` requests to the backend at `127.0.0.1:8000`.

Keep both terminals running while using the application.

### Option B — Repository launch scripts

The repository also includes platform-specific launcher scripts:

**Windows**

```powershell
.\run_workstation.bat
```

**macOS / Linux**

```bash
./run_workstation.sh
```

For backend-only startup on Windows:

```powershell
.\run_backend.ps1
```

The backend launcher uses the Python environment under `ai-engine/.venv` when available.

### Option C — Production build

Build the React application:

```bash
npm --prefix frontend run build
```

Start the FastAPI application:

**Windows**

```powershell
cd ai-engine
.\.venv\Scripts\python.exe -m uvicorn biotrace.main:create_app --factory --app-dir src --host 127.0.0.1 --port 8000
```

**macOS / Linux**

```bash
cd ai-engine
./.venv/bin/python -m uvicorn biotrace.main:create_app --factory --app-dir src --host 127.0.0.1 --port 8000
```

If the production application is configured to serve the built frontend, it can be accessed through the backend origin:

http://127.0.0.1:8000

> To expose the development server on your local network, configure the host appropriately and ensure your firewall permits access. Avoid exposing the backend publicly without appropriate security controls.

---

## 🧠 How It Works

BIOTrace combines visual, physiological, and facial-dynamics evidence to investigate media authenticity.

```mermaid
flowchart TD
    subgraph WebClient["React Forensic Workstation"]
        UI["Forensic Studio UI"]
        Charts["Signal and Temporal Charts"]
        Hooks["Health and Job Polling"]
        History["Audit History"]
        ApiClient["Typed REST Client"]
        
        UI --> Hooks
        UI --> Charts
        Hooks --> History
        Hooks --> ApiClient
    end

    subgraph REST["FastAPI REST API"]
        Gateway["FastAPI Gateway"]
        Uploads["Media Upload Endpoint"]
    end

    subgraph Backend["Python AI Engine"]
        JobMgr["Job Manager"]
        Inspector["Video Inspector"]

        subgraph Subsystems["Inference Engines"]
            Visual["Visual Baseline - EfficientNet-B0"]
            Phys["Physiological Extractor - CHROM/POS"]
            Dynamics["Facial Dynamics - EAR"]
            Fusion["Multimodal Fusion"]
        end

        Gateway --> JobMgr
        Gateway --> Uploads
        JobMgr --> Inspector
        JobMgr --> Visual
        JobMgr --> Phys
        JobMgr --> Dynamics
        Visual --> Fusion
        Phys --> Fusion
        Dynamics --> Fusion
    end

    ApiClient <--> Gateway
```

### Analysis pipeline

1. **Media upload:** A video is submitted through the React workstation.
2. **Video inspection:** The backend validates the uploaded media and extracts frames.
3. **Visual analysis:** An EfficientNet-B0 model evaluates visual evidence.
4. **Physiological analysis:** The system extracts rPPG and facial-dynamics features, including blink-related EAR measurements and bilateral asymmetry.
5. **Evidence fusion:** The visual and physiological baselines are combined using a logistic-regression fusion model.
6. **Report generation:** The workstation presents modality-level evidence, processing information, and an explainable analysis report.

The pipeline is designed to make evidence and limitations visible rather than presenting a single score without context.

---

## 🔬 Scientific Integrity

BIOTrace is an experimental research platform, not a certified forensic instrument.

- Model scores are **uncalibrated estimates**, not legal or clinical proof.
- Physiological consistency does not establish authenticity.
- Unusual physiological measurements do not establish manipulation.
- Identity-isolated evaluation is used to reduce subject leakage across train, validation, and test partitions.
- Reports distinguish between evidence that was measured and evidence that could not be reliably obtained.
- Short video duration limits the frequency resolution available for rPPG analysis.

The system should be treated as an evidence-assistance and research tool, not as an independent authority on authenticity.

See:

- [Research Methodology](docs/RESEARCH_METHODOLOGY.md)
- [Results and Limitations](docs/RESULTS_AND_LIMITATIONS.md)

---

## 📊 Empirical Benchmarks

Evaluated on **HiDF under Protocol C**.

### Evaluation setup

- **Frozen manifest SHA-256:** `c15300c15ca78fb58ab16d8f01549534dffb05fb9d75664ac14b2d12c0af06b7`
- **Bipartite actor isolation:** Train N = 6,106; validation N = 1,308; test N = 1,308.
- **Identity overlap:** Zero across the three partitions.
- **Held-out test set:** 654 authentic and 654 manipulated videos.

### Model performance

| Model | Threshold (optimized / 0.5000) | ROC-AUC (95% CI) | PR-AUC | Accuracy (optimized / 0.5000) | Precision (optimized / 0.5000) | Recall (optimized / 0.5000) | F1 (optimized / 0.5000) | EER | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Visual Baseline** (EfficientNet-B0) | 0.5343 / 0.5000 | 0.7821 (0.7571, 0.8054) | 0.7550 | 71.64% / 72.25% | 0.7180 / 0.6969 | 0.7125 / 0.7875 | 0.7153 / 0.7394 | 28.13% | 0.1991 |
| **Physiological Baseline** (Random Forest) | 0.5128 / 0.5000 | 0.6267 (0.5975, 0.6581) | 0.6117 | 58.33% / 57.95% | 0.5832 / 0.5737 | 0.5841 / 0.6193 | 0.5837 / 0.5956 | 41.67% | 0.2380 |
| **Multimodal Fusion** (Logistic Regression) | **0.4999 / 0.5000** | **0.7952 (0.7713, 0.8188)** | **0.7799** | **72.17% / 72.09%** | **0.7224 / 0.7220** | **0.7202 / 0.7187** | **0.7213 / 0.7203** | **27.83%** | **0.1866** |

*The first value in threshold and classification metric columns is the validation-optimized operating point; the second is the fixed 0.5000 operating point.*

### Key observations

- Multimodal fusion improves ROC-AUC by **+0.0132** over the visual baseline.
- PR-AUC improves by **+0.0249**.
- Brier score changes from **0.1991 to 0.1866**.
- Bootstrap evaluation with B = 10,000 gives a ΔROC-AUC 95% CI of **[-0.0007, +0.0274]** and one-tailed p = 0.969.
- The improvement is modest and not statistically decisive under this analysis.
- Physiological evidence recovered 104 of 224 visual-failure cases, with a net gain of seven cases.
- For approximately 2.96-second clips, the Rayleigh frequency resolution is approximately 0.338 Hz (20.3 BPM). This makes short-clip rPPG exploratory rather than clinically reliable.

These results are specific to the reported dataset, evaluation protocol, and experimental setup. They should not be interpreted as guarantees of performance on arbitrary real-world videos.

For full methodology and experimental disclosures, see [RESULTS_AND_LIMITATIONS.md](docs/RESULTS_AND_LIMITATIONS.md).

---

## 🖼 Screenshots

The repository contains historical captures from the earlier Java desktop client.

<details>
<summary><b>Legacy desktop-client captures (historical reference)</b></summary>

These images are retained for project history and provenance. The current application interface is the React-based Forensic Studio.

**Authentic sample**

![Authentic Multimodal Analysis](reports/screenshots/final_authentic_multimodal_analysis.png)

**Manipulated sample**

![Manipulated Multimodal Analysis](reports/screenshots/final_manipulated_multimodal_analysis.png)

</details>

*Current React workstation screenshots can be added here as the interface evolves.*

---

## 🧰 Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18 · TypeScript 5 · Vite 5 · Tailwind CSS 3.4 · Recharts 2 · React Router 6 |
| **Backend** | FastAPI · Uvicorn · Pydantic v2 |
| **Machine Learning / CV** | PyTorch · Torchvision · scikit-learn · MediaPipe · OpenCV · SciPy · NumPy |
| **Visual Detection** | EfficientNet-B0 |
| **Physiological Analysis** | rPPG · CHROM/POS · EAR blink kinematics |
| **Fusion** | L2-regularized Logistic Regression |
| **Storage** | In-memory job store · Browser localStorage · Backend upload storage |
| **Testing** | pytest · Vitest · Testing Library |

---

## 🧪 Testing

### Backend

```bash
cd ai-engine
python -m pytest tests -q
```

Use the backend virtual environment's Python when running tests:

**Windows**

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

**macOS / Linux**

```bash
./.venv/bin/python -m pytest tests -q
```

### Frontend

```bash
cd frontend

npm run typecheck
npm run build
npm test
```

### Verified results and notes

<details>
<summary><b>Verification details</b></summary>

**Frontend**

- TypeScript typecheck passed.
- Vitest test suite: **34 tests passed across 7 test files**.
- Tests cover API error handling and uploads, polling behavior, history reconciliation, verdict derivation, components, and the application shell.

**Backend**

- Previously recorded Python environment: macOS Apple Silicon, Python 3.13, MediaPipe 1.2.3.
- Recorded test result: 306 passed, 8 skipped, 7 failed.
- The seven failures required uncommitted HiDF research artifacts, including extracted videos, fusion score caches, and Phase 8/9 feature inputs.

Backend test results are environment-dependent. The research-artifact-dependent failures should not be interpreted as passing tests.

</details>

---

## 📁 Project Layout

```text
BioTrace/
├── frontend/                 # React + TypeScript workstation
│   ├── src/
│   │   ├── api/              # Typed REST client and contracts
│   │   ├── components/       # Cards, badges, charts, dropzone, layout
│   │   ├── hooks/            # Health, job polling, history
│   │   ├── lib/              # Verdict logic, formatting, report utilities
│   │   ├── views/            # Studio, Explainability, Audit, Diagnostics
│   │   └── test/             # Vitest + Testing Library
│   └── dist/                 # Production build output
│
├── ai-engine/                # FastAPI + PyTorch AI engine
│   ├── src/biotrace/
│   │   ├── api/v1/           # Health, jobs, uploads, baseline, multimodal
│   │   ├── services/         # Job manager and video inspector
│   │   ├── visual_detection/ # EfficientNet-B0 baseline
│   │   ├── rppg/             # CHROM/POS signal extraction
│   │   ├── facial_dynamics/  # EAR and blink kinematics
│   │   └── multimodal/       # Fusion orchestration
│   ├── tests/                # Backend tests
│   └── requirements.txt     # Python dependencies
│
├── scripts/                  # Dataset and model utilities
├── docs/                     # Architecture, methodology, results
├── reports/                  # Experimental reports and screenshots
├── research/                 # Research assets and experiments
├── datasets/                 # Dataset-related resources
├── java-client/              # Earlier desktop client
│
├── run_backend.ps1           # Windows backend launcher
├── run_backend.bat           # Windows backend launcher
├── run_workstation.ps1       # Windows workstation launcher
├── run_workstation.bat       # Windows workstation launcher
└── run_workstation.sh        # macOS/Linux workstation launcher
```

---

## 🩺 Troubleshooting

| Symptom | Possible cause and fix |
| :--- | :--- |
| `vite: not found` or `tsc: not found` | Frontend development dependencies may be missing. Run `npm --prefix frontend install --include=dev`. |
| `ENGINE: OFFLINE` | The backend may not be running, or the frontend may be targeting the wrong port. Start the backend and verify `http://127.0.0.1:8000/api/v1/health`. |
| `Connection refused` on port 8000 | Start the FastAPI backend before using the frontend. |
| `Form data requires "python-multipart"` | Install it into the backend environment: `ai-engine/.venv/bin/python -m pip install python-multipart` (Windows: `ai-engine\.venv\Scripts\python.exe -m pip install python-multipart`). |
| `Address already in use` | Another process is occupying the port. Stop that process or choose a different port and update the frontend API target. |
| `MODELS_MISSING` | Run the model download script using the backend virtual environment's Python. |
| Upload returns `413` | Check the configured `BIOTRACE_MAX_VIDEO_SIZE_MB` limit. |
| Frontend looks stale after a production build | Rebuild the frontend and restart the backend if it serves the built SPA. |
| Deep-link navigation returns 404 | Verify that the frontend development server or production SPA fallback is configured correctly. |

### Backend health check

Once the backend is running, open:

http://127.0.0.1:8000/api/v1/health

The interactive API documentation is available at:

http://127.0.0.1:8000/docs

---

## 📚 Documentation

| Document | Description |
| :--- | :--- |
| [Architecture](docs/ARCHITECTURE.md) | System design, API contracts, SPA, and upload flow |
| [Research Methodology](docs/RESEARCH_METHODOLOGY.md) | Protocol C split, actor isolation, and feature methodology |
| [Results and Limitations](docs/RESULTS_AND_LIMITATIONS.md) | Metrics, bootstrap analysis, and validity limitations |
| [Phase 10 Fusion Report](reports/history/phase10_fusion_report.md) | Experiment log and parameter disclosure |
| [Final Acceptance Report](reports/history/final_application_acceptance_report.md) | End-to-end verification checklist |

---

## 👤 Author & License

**Sravya Mummana**

[GitHub Profile](https://github.com/SravyaMummana2006) · [BIOTrace Repository](https://github.com/SravyaMummana2006/BioTrace)

Released under the **MIT License**. See [LICENSE](LICENSE).

<div align="center">

**If BIOTrace helps your research or forensics work, consider starring the repository ⭐**

</div>

---

## 📝 Citation

If you use BIOTrace in research or related work, please cite:

```bibtex
@software{Mummana_BIOTrace_2026,
  author  = {Mummana, Sravya},
  title   = {{BIOTrace: Biological Intelligence \& Multimodal Media Authenticity}},
  url     = {https://github.com/SravyaMummana2006/BioTrace},
  version = {1.0.0},
  year    = {2026}
}
```

Machine-readable citation metadata: [CITATION.cff](CITATION.cff).
