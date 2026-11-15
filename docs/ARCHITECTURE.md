# BIOTrace Architecture & System Design

BIOTrace is engineered as a decoupled, multi-tier forensic analysis platform combining a high-performance **Python FastAPI** AI backend with a scientific **React + TypeScript** web workstation.

---

## 1. High-Level Architectural Overview

```mermaid
flowchart TD
    subgraph Frontend["React Forensic Workstation (frontend/)"]
        UI["Forensic Studio UI\n(React + Tailwind CSS)"]
        Charts["Signal & Temporal Charts\n(Recharts)"]
        Hooks["Health / Job Polling Hooks\n(fetch + async polling)"]
        History["Local Audit History\n(localStorage snapshots)"]

        UI --> Hooks
        UI --> Charts
        Hooks --> History
    end

    subgraph REST["HTTP / JSON REST Gateway (Port 8000)"]
        API["FastAPI REST Gateway\n(Pydantic v2 Contracts)"]
        Upload["Upload Endpoint\n(python-multipart -> data/uploads)"]
    end

    subgraph Backend["Python AI Engine (ai-engine)"]
        JobMgr["JobManager\n(ThreadPoolExecutor)"]
        Inspector["VideoInspector\n(OpenCV Container & Integrity)"]

        subgraph Models["Model Inference Subsystems"]
            Visual["Visual Baseline Service\n(EfficientNet-B0, 10 frames, mean-logit)"]
            Phys["Physiological Extractors\n(MediaPipe + CHROM/POS rPPG)"]
            Fusion["Multimodal Fusion Service\n(L2-Regularized Logistic Regression)"]
        end

        API --> JobMgr
        API --> Upload
        JobMgr --> Inspector
        JobMgr --> Visual
        JobMgr --> Phys
        JobMgr --> Fusion
    end

    Hooks <==>|HTTP POST / GET / multipart| API
```

---

## 2. React Frontend Architecture (`frontend/`)

The web client provides forensic examiners with a responsive, research-grade environment for deepfake inspection and physiological telemetry review in any modern browser.

### 2.1 Toolchain
- **Runtime/build**: Vite + React 18 + TypeScript.
- **Styling**: Tailwind CSS, with a design-token palette that mirrors the original forensic workstation (deep teal accents, light scientific canvas, restrained success/alert/warning states).
- **Charts**: Recharts for rPPG waveform telemetry and temporal EAR/visual-score exploration.
- **Routing**: React Router with four workspace routes.

### 2.2 Application Layers
- `src/api/client.ts`: typed REST client for health, uploads, jobs, explanations, reports, baseline, and multimodal endpoints. Uploads stream through `XMLHttpRequest` to report real upload progress.
- `src/api/types.ts`: TypeScript mirrors of the Pydantic contracts (`JobProgress`, `AnalysisResult`, `ModalityVerdict`, `ForensicSignal`, `MultimodalAnalysisReport`, `ForensicReportData`, …).
- `src/hooks/useHealth.tsx`: single shared health poller driving the header badge and diagnostics tiles.
- `src/hooks/useJobPolling.ts`: submits/polls `GET /api/v1/jobs/{id}` at ~800 ms until terminal.
- `src/hooks/useHistory.tsx`: merges backend `GET /api/v1/jobs` with durable `localStorage` snapshots to form the audit trail (replacing the former SQLite store).
- `src/lib/verdict.ts`: ports the multimodal verdict-derivation rules so visual-only, fusion, inconclusive, and unassessed cases stay scientifically distinct.

### 2.3 Primary Views
- **Forensic Studio**: upload/dropzone ingestion, modality selection, pipeline execution with live stage/progress, concurrent three-model multimodal report, confidence cards, waveform telemetry, and verdict synthesis.
- **Explainability & Reports**: loads structured explanations plus Grad-CAM status, renders the temporal evidence explorer, and exports deterministic JSON/PDF case reports.
- **Audit Trail & History**: filterable table of cases with status badges, UUID copy, and direct navigation into a case.
- **Engine Diagnostics**: connectivity, latency, CUDA/worker telemetry, and supported-modality registry.

### 2.4 Ingestion Model
Browsers cannot supply server-side filesystem paths, so the client performs a multipart upload to `POST /api/v1/uploads`. The backend stores the file under `ai-engine/data/uploads/` and returns an absolute `video_path`, which is then passed unchanged to the existing job, baseline, and multimodal endpoints.

---

## 3. Python AI Engine Architecture (`ai-engine/`)

The backend is built with **FastAPI** and structured modularly for scalable model execution and signal processing.

```
ai-engine/src/biotrace/
├── main.py                          # FastAPI factory (create_app) + optional SPA hosting
├── core/
│   ├── config.py                    # Environment settings, upload/cache paths
│   └── exceptions.py                # Typed domain exceptions
├── domain/
│   ├── models.py                    # Pydantic v2 schemas and validation contracts
│   └── enums.py                     # Prediction labels, status codes
├── services/
│   ├── video_inspector.py           # Container validation & frame decodability
│   └── job_manager.py               # Asynchronous thread pool job manager
├── visual_detection/
│   └── baseline_service.py          # Phase 6 EfficientNet-B0 inference engine
├── multimodal/
│   └── multimodal_service.py        # Phase 10 multimodal fusion orchestrator
└── api/v1/
    ├── health.py                    # Engine health and GPU availability
    ├── uploads.py                   # Browser media upload -> data/uploads
    ├── baseline.py                  # Direct visual baseline prediction
    ├── multimodal.py                # Multimodal fusion prediction
    └── jobs.py                      # Asynchronous job submission & polling
```

### 3.1 REST API Gateway
- `POST /api/v1/uploads`: Accepts `multipart/form-data`, validates extension and size, stores the video, and returns its server-side path.
- `POST /api/v1/baseline/predict`: Uniformly samples 10 frames, resizes to 224×224, applies ImageNet normalization, runs EfficientNet-B0, and computes video-level mean-logit pooling.
- `POST /api/v1/multimodal/analyze`: Runs the visual baseline, the 10-feature physiological pipeline, and the L2-regularized logistic-regression fusion.
- `POST /api/v1/jobs` & `GET /api/v1/jobs/{job_id}`: Asynchronous execution endpoint for lengthy video analyses.
- `GET /api/v1/health`: Returns system uptime, active jobs, PyTorch version, and hardware execution device (CPU/CUDA).
- `GET /api/v1/jobs/{job_id}/explanation`, `/report/json`, `/report/pdf`, `/visual-explanation`: Explainability and report export.

### 3.2 Static Frontend Hosting
When `frontend/dist` exists (after `npm run build`), `create_app()` mounts the built assets and serves the SPA for non-API routes, enabling a single-origin production deployment. API, docs, and OpenAPI routes always take precedence.

### 3.3 Video Inspection & Validation (`VideoInspector`)
Before any frame is passed to machine learning models, `VideoInspector` performs rigorous container checks using OpenCV:
- Verification of container readability and format compatibility (`.mp4`, `.avi`, `.mov`, `.mkv`).
- Validation of frame count, frame rate (FPS), and spatial resolution.
- Frame decodability checks to guard against corrupted video streams.

### 3.4 Inference Engines
1. **Visual Baseline Service**:
   - Model: EfficientNet-B0 initialized from Torchvision weights and fine-tuned on the HiDF Protocol C dataset.
   - Strategy: Uniform sampling of $K=10$ frames across the video duration.
   - Pooling: Video-level mean-logit pooling:
     $$\bar{z} = \frac{1}{K} \sum_{k=1}^K z_k, \quad P(\text{Fake}) = \sigma(\bar{z})$$
2. **Physiological Feature Extractor**:
   - Facial Kinematics: Computes Eye Aspect Ratio (EAR) trajectories using MediaPipe FaceMesh, then extracts velocity, standard deviation, and maximum opening speed.
   - Remote Photoplethysmography (rPPG): Extracts blood volume pulse using CHROM and POS across forehead and cheek regions; computes cross-method correlation, SNR, and dominant peak frequency.
   - Bilateral Asymmetry: Quantifies inter-ocular blink disparity.
3. **Multimodal Fusion Engine**:
   - Model: L2-regularized Logistic Regression classifier fit on the Protocol C training split.
   - Input: 2-dimensional standardized probability vector: $[P_{\text{visual}}, P_{\text{phys}}]^T$.
   - Calibration: Tuned decision threshold derived strictly from the validation split.

---

## 4. End-to-End Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    actor Examiner as Forensic Examiner
    participant UI as Forensic Studio (React)
    participant Client as Typed REST Client
    participant API as FastAPI Gateway
    participant Engine as Multimodal Forensic Service
    participant History as localStorage Audit

    Examiner->>UI: Drop video & click "Execute Forensic Pipeline"
    UI->>Client: uploadVideo(file)
    Client->>API: POST /api/v1/uploads (multipart)
    API-->>Client: { video_path }
    UI->>Client: submitJob(video_path, modalities)
    Client->>API: POST /api/v1/jobs
    API-->>UI: { job_id }
    UI->>Client: analyzeMultimodal(video_path, job_id)
    Client->>API: POST /api/v1/multimodal/analyze
    API->>Engine: analyze_video_full(video_path)
    Engine->>Engine: Sample 10 frames -> EfficientNet-B0 (Mean Logit)
    Engine->>Engine: Extract 10 Physiological Features (MediaPipe + rPPG)
    Engine->>Engine: Standardize & Logistic Regression Fusion
    Engine-->>API: MultimodalAnalysisReport
    API-->>UI: 200 OK (JSON payload)
    UI->>Client: poll GET /api/v1/jobs/{id}
    Client-->>UI: progress / stage / result
    UI->>History: persist case snapshot
    UI->>UI: Render verdict banner, model cards, waveform & report
```

---

## 5. Persistence & Audit Trail
- **Backend jobs**: In-memory `JobManager` store (fast, ephemeral).
- **Frontend audit history**: `localStorage['biotrace.history.v1']` retains case snapshots across restarts, merged with `GET /api/v1/jobs` when the engine is online.
- **Exports**: Deterministic JSON and vector PDF reports are generated by the backend and downloaded directly by the browser.
