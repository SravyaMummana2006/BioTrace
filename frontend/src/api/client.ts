import type {
  BaselineResult,
  ForensicReportData,
  GradCamResult,
  HealthStatus,
  JobCreationResponse,
  JobProgress,
  Modality,
  MultimodalAnalysisReport,
  MultimodalSystemInfo,
  UploadResponse,
} from './types';

const API_BASE = (import.meta.env.VITE_API_BASE ?? '').replace(/\/$/, '');

export class ApiError extends Error {
  readonly status: number;
  readonly body: string;

  constructor(status: number, message: string, body = '') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.body = body;
  }
}

function detailFromBody(body: string, fallback: string): string {
  if (!body) return fallback;
  try {
    const parsed = JSON.parse(body) as Record<string, unknown>;
    const detail = parsed.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) => {
          if (item && typeof item === 'object' && 'msg' in item) {
            const msg = (item as { msg?: unknown }).msg;
            if (typeof msg === 'string') return msg;
          }
          return null;
        })
        .filter((msg): msg is string => msg !== null);
      if (messages.length > 0) return messages.join('; ');
    }
    const message = parsed.message ?? parsed.error_message;
    if (typeof message === 'string') return message;
  } catch {
    /* not JSON */
  }
  return body;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { Accept: 'application/json' },
    ...init,
  });
  if (!response.ok) {
    const body = await response.text();
    throw new ApiError(response.status, detailFromBody(body, response.statusText), body);
  }
  return (await response.json()) as T;
}

async function requestBlob(path: string): Promise<Blob> {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    const body = await response.text();
    throw new ApiError(response.status, detailFromBody(body, response.statusText), body);
  }
  return response.blob();
}

function jsonBody(body: unknown): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  };
}

export const api = {
  getHealth(): Promise<HealthStatus> {
    return request<HealthStatus>('/api/v1/health');
  },

  uploadVideo(file: File, onProgress?: (percent: number) => void): Promise<UploadResponse> {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append('file', file, file.name);
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/api/v1/uploads`);
      xhr.setRequestHeader('Accept', 'application/json');
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) {
          onProgress(Math.round((event.loaded / event.total) * 100));
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText) as UploadResponse);
          } catch {
            reject(
              new ApiError(
                xhr.status,
                'Upload completed but the server returned an invalid response.',
                xhr.responseText,
              ),
            );
          }
        } else {
          reject(new ApiError(xhr.status, detailFromBody(xhr.responseText, xhr.statusText), xhr.responseText));
        }
      };
      xhr.onerror = () => reject(new ApiError(0, 'Network error during upload'));
      xhr.onabort = () => reject(new ApiError(0, 'Upload was aborted'));
      xhr.ontimeout = () => reject(new ApiError(0, 'Upload timed out'));
      xhr.send(form);
    });
  },

  submitJob(videoPath: string, modalities: Modality[]): Promise<JobCreationResponse> {
    return request<JobCreationResponse>(
      '/api/v1/jobs',
      jsonBody({ video_path: videoPath, requested_modalities: modalities }),
    );
  },

  getJob(jobId: string): Promise<JobProgress> {
    return request<JobProgress>(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
  },

  listJobs(): Promise<JobProgress[]> {
    return request<JobProgress[]>('/api/v1/jobs');
  },

  cancelJob(jobId: string): Promise<{ status: string }> {
    return request<{ status: string }>(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    });
  },

  getExplanation(jobId: string): Promise<ForensicReportData> {
    return request<ForensicReportData>(`/api/v1/jobs/${encodeURIComponent(jobId)}/explanation`);
  },

  getVisualExplanation(jobId: string, frameIndex?: number): Promise<GradCamResult> {
    const query = frameIndex !== undefined ? `?frame_index=${frameIndex}` : '';
    return request<GradCamResult>(
      `/api/v1/jobs/${encodeURIComponent(jobId)}/visual-explanation${query}`,
    );
  },

  downloadReportJson(jobId: string): Promise<Blob> {
    return requestBlob(`/api/v1/jobs/${encodeURIComponent(jobId)}/report/json`);
  },

  downloadReportPdf(jobId: string): Promise<Blob> {
    return requestBlob(`/api/v1/jobs/${encodeURIComponent(jobId)}/report/pdf`);
  },

  predictBaseline(videoPath: string, numFrames = 10): Promise<BaselineResult> {
    return request<BaselineResult>(
      '/api/v1/baseline/predict',
      jsonBody({ video_path: videoPath, num_frames: numFrames }),
    );
  },

  analyzeMultimodal(videoPath: string, jobId?: string): Promise<MultimodalAnalysisReport> {
    return request<MultimodalAnalysisReport>(
      '/api/v1/multimodal/analyze',
      jsonBody({ video_path: videoPath, job_id: jobId ?? null }),
    );
  },

  getMultimodalInfo(): Promise<MultimodalSystemInfo> {
    return request<MultimodalSystemInfo>('/api/v1/multimodal/info');
  },
};

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
