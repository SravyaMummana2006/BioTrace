import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { JobProgress } from '../api/types';

const MAX_POLL_RETRIES = 3;

interface JobPollingState {
  job: JobProgress | null;
  error: string | null;
  active: boolean;
  track: (jobId: string) => void;
  stop: () => void;
  reset: () => void;
}

export function useJobPolling(pollIntervalMs = 800): JobPollingState {
  const [job, setJob] = useState<JobProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [active, setActive] = useState(false);
  const timer = useRef<number | null>(null);
  const jobIdRef = useRef<string | null>(null);
  const failures = useRef(0);

  const stop = useCallback(() => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
    jobIdRef.current = null;
    setActive(false);
  }, []);

  const track = useCallback(
    (jobId: string) => {
      if (timer.current !== null) {
        window.clearTimeout(timer.current);
        timer.current = null;
      }
      jobIdRef.current = jobId;
      failures.current = 0;
      setActive(true);
      setError(null);

      const tick = async () => {
        try {
          const updated = await api.getJob(jobId);
          if (jobIdRef.current !== jobId) return;
          failures.current = 0;
          setJob(updated);
          if (updated.status === 'PENDING' || updated.status === 'RUNNING') {
            timer.current = window.setTimeout(() => void tick(), pollIntervalMs);
          } else {
            setActive(false);
            timer.current = null;
          }
        } catch (err) {
          if (jobIdRef.current !== jobId) return;
          failures.current += 1;
          if (failures.current <= MAX_POLL_RETRIES) {
            // Transient failure: keep the job active and retry shortly.
            timer.current = window.setTimeout(() => void tick(), pollIntervalMs);
            return;
          }
          setError(err instanceof Error ? err.message : 'Failed to poll job');
          setActive(false);
          timer.current = null;
        }
      };

      void tick();
    },
    [pollIntervalMs],
  );

  const reset = useCallback(() => {
    stop();
    setJob(null);
    setError(null);
  }, [stop]);

  useEffect(() => {
    return () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    };
  }, []);

  return { job, error, active, track, stop, reset };
}
