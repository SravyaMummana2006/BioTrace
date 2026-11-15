import { act, renderHook } from '@testing-library/react';
import type { ReactNode } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { JobProgress } from '../api/types';
import { api } from '../api/client';
import { HistoryProvider, useHistory } from '../hooks/useHistory';

vi.mock('../api/client', () => ({
  api: { listJobs: vi.fn() },
}));

const listJobs = vi.mocked(api.listJobs);
const STORAGE_KEY = 'biotrace.history.v1';

function wrapper({ children }: { children: ReactNode }) {
  return <HistoryProvider>{children}</HistoryProvider>;
}

function makeJob(partial: Partial<JobProgress>): JobProgress {
  return {
    job_id: 'job-test',
    video_path: '/tmp/clip.mp4',
    status: 'COMPLETED',
    stage: 'COMPLETED',
    progress_percentage: 100,
    created_at: '2026-11-15T00:00:00Z',
    ...partial,
  };
}

beforeEach(() => {
  window.localStorage.clear();
  vi.clearAllMocks();
});

describe('useHistory reconciliation', () => {
  it('cancels stale non-terminal records the backend no longer knows', async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify([
        {
          job_id: 'stale',
          video_path: '/tmp/x.mp4',
          file_name: 'x.mp4',
          status: 'RUNNING',
          stage: 'EXTRACTING_RPPG',
          progress_percentage: 50,
          created_at: '2026-11-15T00:00:00Z',
        },
      ]),
    );
    listJobs.mockResolvedValue([]);

    const { result, unmount } = renderHook(() => useHistory(), { wrapper });
    await act(async () => {
      await result.current.refresh();
    });

    expect(result.current.records.find((record) => record.job_id === 'stale')?.status).toBe(
      'CANCELLED',
    );
    unmount();
  });

  it('merges backend jobs into stored history', async () => {
    listJobs.mockResolvedValue([makeJob({ job_id: 'fresh' })]);

    const { result, unmount } = renderHook(() => useHistory(), { wrapper });
    await act(async () => {
      await result.current.refresh();
    });

    expect(result.current.records.some((record) => record.job_id === 'fresh')).toBe(true);
    unmount();
  });

  it('keeps stored history when the backend is offline', async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify([
        {
          job_id: 'kept',
          video_path: '/tmp/x.mp4',
          file_name: 'x.mp4',
          status: 'RUNNING',
          stage: 'EXTRACTING_RPPG',
          progress_percentage: 50,
          created_at: '2026-11-15T00:00:00Z',
        },
      ]),
    );
    listJobs.mockRejectedValue(new Error('offline'));

    const { result, unmount } = renderHook(() => useHistory(), { wrapper });
    await act(async () => {
      await result.current.refresh();
    });

    expect(result.current.records.find((record) => record.job_id === 'kept')?.status).toBe(
      'RUNNING',
    );
    unmount();
  });
});
