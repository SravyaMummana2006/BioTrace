import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react';
import { api } from '../api/client';
import type { JobProgress, JobStatus, ProcessingStage } from '../api/types';
import { basename, displayFileName } from '../lib/format';

export interface HistoryRecord {
  job_id: string;
  video_path: string;
  file_name: string;
  status: JobStatus;
  stage: ProcessingStage;
  progress_percentage: number;
  created_at: string;
  completed_at?: string | null;
  error_message?: string | null;
  overall_authenticity_score?: number | null;
  is_manipulated?: boolean | null;
}

interface HistoryContextValue {
  records: HistoryRecord[];
  refresh: () => Promise<void>;
  record: (job: JobProgress) => void;
  clear: () => void;
}

const STORAGE_KEY = 'biotrace.history.v1';
const HistoryContext = createContext<HistoryContextValue | null>(null);

export function toRecord(job: JobProgress): HistoryRecord {
  return {
    job_id: job.job_id,
    video_path: job.video_path,
    file_name: displayFileName(job.metadata?.file_name ?? basename(job.video_path)),
    status: job.status,
    stage: job.stage,
    progress_percentage: job.progress_percentage,
    created_at: job.created_at,
    completed_at: job.completed_at ?? null,
    error_message: job.error_message ?? null,
    overall_authenticity_score: job.result?.overall_authenticity_score ?? null,
    is_manipulated: job.result?.is_manipulated ?? null,
  };
}

function loadStored(): HistoryRecord[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as HistoryRecord[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function upsert(records: HistoryRecord[], incoming: HistoryRecord): HistoryRecord[] {
  const map = new Map(records.map((item) => [item.job_id, item]));
  map.set(incoming.job_id, incoming);
  return [...map.values()].sort(
    (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime(),
  );
}

export function HistoryProvider({ children }: { children: ReactNode }) {
  const [records, setRecords] = useState<HistoryRecord[]>(loadStored);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(records));
    } catch {
      /* storage unavailable */
    }
  }, [records]);

  const record = useCallback((job: JobProgress) => {
    setRecords((prev) => upsert(prev, toRecord(job)));
  }, []);

  const refresh = useCallback(async () => {
    try {
      const jobs = await api.listJobs();
      const backendIds = new Set(jobs.map((job) => job.job_id));
      setRecords((prev) => {
        // Jobs the engine no longer knows about cannot still be running: the
        // backend store is in-memory, so a restart abandons them.
        const reconciled = prev.map((record) =>
          !backendIds.has(record.job_id) &&
          (record.status === 'RUNNING' || record.status === 'PENDING')
            ? {
                ...record,
                status: 'CANCELLED' as JobStatus,
                error_message:
                  record.error_message ?? 'Engine restarted; job state is no longer available.',
              }
            : record,
        );
        return jobs
          .map(toRecord)
          .reduce((acc, item) => upsert(acc, item), reconciled);
      });
    } catch {
      /* engine offline: keep stored history */
    }
  }, []);

  const clear = useCallback(() => setRecords([]), []);

  return (
    <HistoryContext.Provider value={{ records, refresh, record, clear }}>
      {children}
    </HistoryContext.Provider>
  );
}

export function useHistory(): HistoryContextValue {
  const context = useContext(HistoryContext);
  if (!context) {
    throw new Error('useHistory must be used within a HistoryProvider');
  }
  return context;
}
