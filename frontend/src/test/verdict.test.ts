import { describe, expect, it } from 'vitest';
import type { JobProgress, MultimodalAnalysisReport } from '../api/types';
import {
  deriveJobDetermination,
  deriveMultimodalDetermination,
  deriveStudioDetermination,
  isClassified,
} from '../lib/verdict';

function job(overrides: Partial<JobProgress> = {}): JobProgress {
  return {
    job_id: 'job-test',
    video_path: '/tmp/sample.mp4',
    status: 'PENDING',
    stage: 'QUEUED',
    progress_percentage: 0,
    created_at: '2026-11-15T00:00:00Z',
    ...overrides,
  };
}

function report(overrides: Partial<MultimodalAnalysisReport> = {}): MultimodalAnalysisReport {
  return {
    job_id: 'job-test',
    video_path: '/tmp/sample.mp4',
    timestamp: '',
    overall_verdict: 'REAL',
    overall_confidence: 0.9,
    visual_model: {
      prediction: 'REAL',
      fake_score: 0.2,
      sampled_frames_count: 10,
      mean_logit_score: -1,
    } as MultimodalAnalysisReport['visual_model'],
    physiological_model: {
      status: 'COMPLETED',
      prediction: 'REAL',
      fake_score: 0.3,
      operating_threshold: 0.5128,
    } as MultimodalAnalysisReport['physiological_model'],
    multimodal_fusion: {
      status: 'COMPLETED',
      prediction: 'REAL',
      fusion_score: 0.25,
      operating_threshold: 0.499895,
      uncertainty_level: 'DEFINITIVE',
    } as MultimodalAnalysisReport['multimodal_fusion'],
    evidence_synthesis: [],
    waveform_telemetry: null,
    telemetry_state: 'SIGNAL_UNAVAILABLE',
    verdict_basis: 'fusion',
    verdict_reason: '',
    execution_time_seconds: 1,
    provenance: {},
    ...overrides,
  };
}

describe('isClassified', () => {
  it('recognizes REAL and FAKE case-insensitively', () => {
    expect(isClassified('fake')).toBe(true);
    expect(isClassified('REAL')).toBe(true);
    expect(isClassified('UNAVAILABLE')).toBe(false);
    expect(isClassified(null)).toBe(false);
  });
});

describe('deriveMultimodalDetermination', () => {
  it('uses the API verdict and basis prefix', () => {
    const result = deriveMultimodalDetermination(report());
    expect(result.label).toBe('MULTIMODAL: LIKELY AUTHENTIC');
    expect(result.tone).toBe('success');
  });

  it('prefixes visual-only verdicts', () => {
    const result = deriveMultimodalDetermination(
      report({ overall_verdict: 'FAKE', verdict_basis: 'visual_only' }),
    );
    expect(result.label).toBe('VISUAL: LIKELY FAKE');
    expect(result.tone).toBe('alert');
  });

  it('reports unassessed with fallback notice', () => {
    const result = deriveMultimodalDetermination(report({ overall_verdict: 'UNASSESSED', verdict_reason: '' }));
    expect(result.label).toBe('AUTHENTICITY UNASSESSED');
    expect(result.tone).toBe('warning');
    expect(result.notice).toContain('Insufficient evidence');
  });

  it('flags inconclusive disagreement', () => {
    const result = deriveMultimodalDetermination(
      report({
        overall_verdict: 'INCONCLUSIVE',
        visual_model: { prediction: 'FAKE', fake_score: 0.9 } as MultimodalAnalysisReport['visual_model'],
      }),
    );
    expect(result.tone).toBe('warning');
    expect(result.label).toContain('INCONCLUSIVE');
  });
});

describe('deriveStudioDetermination', () => {
  it('surfaces FAILED with the engine error message', () => {
    const result = deriveStudioDetermination(
      job({ status: 'FAILED', error_message: 'worker exploded' }),
      null,
    );
    expect(result.label).toBe('EXECUTION FAILED');
    expect(result.tone).toBe('alert');
    expect(result.notice).toBe('worker exploded');
  });

  it('surfaces CANCELLED', () => {
    const result = deriveStudioDetermination(job({ status: 'CANCELLED' }), null);
    expect(result.label).toContain('CANCELLED');
    expect(result.tone).toBe('neutral');
  });

  it('shows in-progress for an active job', () => {
    const result = deriveStudioDetermination(job({ status: 'RUNNING' }), null);
    expect(result.label).toContain('IN PROGRESS');
    expect(result.tone).toBe('cyan');
  });

  it('prefers the multimodal report over job lifecycle state', () => {
    const result = deriveStudioDetermination(job({ status: 'FAILED' }), report());
    expect(result.label).toBe('MULTIMODAL: LIKELY AUTHENTIC');
  });
});

describe('deriveJobDetermination', () => {
  it('is neutral when no result exists', () => {
    expect(deriveJobDetermination(null).tone).toBe('neutral');
  });

  it('marks unassessed physiological-only results neutral', () => {
    const result = deriveJobDetermination({
      overall_authenticity_score: null,
    } as never);
    expect(result.label).toContain('UNASSESSED');
  });
});
