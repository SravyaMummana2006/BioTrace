import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { JobProgress, JobStatus, ProcessingStage } from '../api/types';
import { api } from '../api/client';
import { useJobPolling } from '../hooks/useJobPolling';

vi.mock('../api/client', () => ({
  api: { getJob: vi.fn() },
}));

const getJob = vi.mocked(api.getJob);

function makeJob(status: JobStatus): JobProgress {
  const stage: ProcessingStage = status === 'COMPLETED' ? 'COMPLETED' : 'EXTRACTING_RPPG';
  return {
    job_id: 'job-test',
    video_path: '/tmp/clip.mp4',
    status,
    stage,
    progress_percentage: status === 'COMPLETED' ? 100 : 50,
    created_at: '2026-11-15T00:00:00Z',
  };
}

afterEach(() => {
  vi.clearAllMocks();
});

describe('useJobPolling', () => {
  it('retries a transient failure and then reaches completion', async () => {
    getJob
      .mockRejectedValueOnce(new Error('transient blip'))
      .mockResolvedValueOnce(makeJob('RUNNING'))
      .mockResolvedValueOnce(makeJob('COMPLETED'));

    const { result, unmount } = renderHook(() => useJobPolling(1));
    act(() => result.current.track('job-test'));

    await waitFor(() => expect(result.current.job?.status).toBe('COMPLETED'));
    expect(result.current.error).toBeNull();
    expect(result.current.active).toBe(false);
    expect(getJob).toHaveBeenCalledTimes(3);
    unmount();
  });

  it('surfaces an error after repeated failures', async () => {
    getJob.mockRejectedValue(new Error('engine down'));

    const { result, unmount } = renderHook(() => useJobPolling(1));
    act(() => result.current.track('job-test'));

    await waitFor(() => expect(result.current.error).toBe('engine down'));
    expect(result.current.active).toBe(false);
    unmount();
  });

  it('stops polling when reset is called', async () => {
    getJob.mockResolvedValue(makeJob('RUNNING'));

    const { result, unmount } = renderHook(() => useJobPolling(1));
    act(() => result.current.track('job-test'));
    await waitFor(() => expect(result.current.job?.status).toBe('RUNNING'));

    act(() => result.current.reset());
    expect(result.current.job).toBeNull();
    const callsAfterReset = getJob.mock.calls.length;
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(getJob.mock.calls.length).toBe(callsAfterReset);
    unmount();
  });
});
