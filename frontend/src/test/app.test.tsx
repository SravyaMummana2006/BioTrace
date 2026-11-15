import { render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';

const health = {
  status: 'healthy',
  version: '0.1.0-test',
  uptime_seconds: 12,
  python_version: '3.13.0',
  torch_version: '2.15.0',
  cuda_available: false,
  active_jobs: 0,
  worker_threads: 1,
  supported_modalities: ['rppg', 'blink', 'facial_dynamics'],
};

function jsonResponse(data: unknown): Response {
  return {
    ok: true,
    status: 200,
    json: async () => data,
    text: async () => JSON.stringify(data),
  } as unknown as Response;
}

describe('App shell', () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = typeof input === 'string' ? input : input.toString();
        if (url.includes('/api/v1/health')) return jsonResponse(health);
        if (url.includes('/api/v1/jobs')) return jsonResponse([]);
        return jsonResponse({});
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders navigation and records engine health without crashing', async () => {
    render(<App />);

    expect(screen.getByText('BIOTRACE')).toBeInTheDocument();
    expect(screen.getByText('Forensic Studio')).toBeInTheDocument();
    expect(screen.getByText('Explainability & Reports')).toBeInTheDocument();
    expect(screen.getByText('Audit Trail & History')).toBeInTheDocument();
    expect(screen.getByText('Engine Diagnostics')).toBeInTheDocument();

    await waitFor(() =>
      expect(screen.getByText(/ENGINE: ONLINE/)).toBeInTheDocument(),
    );
    expect(
      screen.getByRole('button', { name: /Execute Forensic Pipeline/i }),
    ).toBeInTheDocument();
  });
});
