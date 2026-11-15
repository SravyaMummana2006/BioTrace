# BIOTrace System Architecture

BIOTrace is engineered as a decoupled, multi-tier forensic system designed for rigorous scientific media authenticity investigation.

```
+-------------------------------------------------------------------------+
|                     REACT + TYPESCRIPT WEB CLIENT                       |
|                                                                         |
|  +------------------------+   +-------------------+   +---------------+ |
|  |   Forensic Studio UI   |   | History / Audit   |   | Diagnostics   | |
|  | (React + Tailwind CSS) |   | (localStorage)    |   | (Live Engine) | |
|  +-----------+------------+   +---------+---------+   +-------+-------+ |
|              |                          |                     |         |
|              v                          v                     v         |
|  +--------------------------------------------------------------------+ |
|  |              Application Context & Hooks                           | |
|  |   * useHealth  * useJobPolling  * useHistory  * Typed API Client   | |
|  +----------------------------------+---------------------------------+ |
|                                     |                                   |
|                                     v                                   |
|  +--------------------------------------------------------------------+ |
|  |                 fetch / XMLHttpRequest (JSON + multipart)          | |
|  +----------------------------------+---------------------------------+ |
+-------------------------------------|-----------------------------------+
                                      | HTTP / REST (JSON)
                                      | localhost:8000
+-------------------------------------|-----------------------------------+
|                                     v                                   |
|  +--------------------------------------------------------------------+ |
|  |                    FASTAPI REST GATEWAY (v1)                       | |
|  |    * POST /api/v1/uploads        * POST /api/v1/jobs               | |
|  |    * GET /api/v1/jobs/{id}       * POST /api/v1/jobs/{id}/cancel   | |
|  |    * GET /api/v1/health          * POST /api/v1/multimodal/analyze | |
|  +----------------------------------+---------------------------------+ |
|                                     |                                   |
|                                     v                                   |
|  +--------------------------------------------------------------------+ |
|  |                  PYTHON AI ENGINE (biotrace-engine)                | |
|  |                                                                    | |
|  |  [JobManager & ThreadPool]  --->  [VideoInspector (OpenCV)]        | |
|  |                                                |                   | |
|  |                                                v                   | |
|  |  [Extensible Extractors]               [Validation Pipeline]       | |
|  |  * BaseSignalExtractor                 * Container Integrity       | |
|  |  * (rPPG / CHROM / POS)                * Resolution / FPS Guard    | |
|  |  * (Facial Kinematics / EAR)           * Frame Decodability        | |
|  +--------------------------------------------------------------------+ |
|                        PYTHON 3.11/3.12 / PYTORCH                       |
+-------------------------------------------------------------------------+
```

---

## 1. React Frontend (`frontend/`)

### Key Design Principles:
- **Separation of Concerns**: Views consume a typed API client and shared hooks; no network I/O leaks into presentational components.
- **Non-blocking UX**: Job progress is polled asynchronously while the UI remains interactive, with live progress bars and stage steppers.
- **Upload-based ingestion**: Browsers cannot provide server-side paths, so videos are uploaded to the backend which returns the path used by analysis endpoints.
- **Durable audit history**: Case snapshots persist in `localStorage` and merge with the backend job list.
- **Forensic visual language**: Tailwind design tokens preserve the deep-teal/scientific-workstation aesthetic, with Recharts waveform telemetry.

---

## 2. Python AI Engine (`ai-engine/`)

### Key Design Principles:
- **FastAPI Modern Asynchronous Gateway**: High-throughput REST endpoints with strict Pydantic model validation.
- **Worker Concurrency**: In-memory job scheduler powered by Python's `concurrent.futures.ThreadPoolExecutor` and cooperative cancellation tokens.
- **Media Inspection & Validation**: Uses OpenCV to test container integrity, frame decodability, spatial resolution, and fps prior to analysis.
- **Extensible Pluggable Architecture**: Modular signal extraction abstractions allow gradual introduction of physiological algorithms without artificial mock results.
- **Optional single-origin hosting**: When `frontend/dist` is built, FastAPI serves the SPA alongside the API.
