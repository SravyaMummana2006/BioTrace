import { useCallback, useEffect, useMemo, useState } from 'react';
import { Download, FileSearch, Loader2 } from 'lucide-react';
import { useSearchParams } from 'react-router-dom';
import { api, downloadBlob } from '../api/client';
import type { ForensicReportData, GradCamResult, TemporalObservationPoint } from '../api/types';
import { ScientificCard } from '../components/ScientificCard';
import { TemporalEvidenceChart } from '../components/TemporalEvidenceChart';

export function ExplainabilityView() {
  const [searchParams] = useSearchParams();
  const initialJob = searchParams.get('job') ?? '';

  const [jobId, setJobId] = useState(initialJob);
  const [currentJobId, setCurrentJobId] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<ForensicReportData | null>(null);
  const [visual, setVisual] = useState<GradCamResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [visualError, setVisualError] = useState<string | null>(null);
  const [exporting, setExporting] = useState<'json' | 'pdf' | null>(null);

  const load = useCallback(async (target: string) => {
    const trimmed = target.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    setVisualError(null);
    setVisual(null);
    setExplanation(null);
    setCurrentJobId(trimmed);

    try {
      const data = await api.getExplanation(trimmed);
      setExplanation(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load explanation');
    } finally {
      setLoading(false);
    }

    try {
      const gradcam = await api.getVisualExplanation(trimmed);
      setVisual(gradcam);
    } catch (err) {
      setVisualError(err instanceof Error ? err.message : 'Visual explanation unavailable');
    }
  }, []);

  useEffect(() => {
    if (initialJob) void load(initialJob);
  }, [initialJob, load]);

  const exportReport = async (format: 'json' | 'pdf') => {
    if (!currentJobId) return;
    setExporting(format);
    try {
      const blob =
        format === 'json'
          ? await api.downloadReportJson(currentJobId)
          : await api.downloadReportPdf(currentJobId);
      downloadBlob(blob, `biotrace_report_${currentJobId}.${format}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to export ${format.toUpperCase()} report`);
    } finally {
      setExporting(null);
    }
  };

  const consoleText = useMemo(() => {
    if (!explanation) {
      return [
        '[EXPLAINABILITY ENGINE INITIALIZED]',
        'Enter a completed Job UUID or execute a forensic pipeline to inspect:',
        '  • What was measured per physiological modality (sub-dermal pulse, EAR, kinematics)',
        '  • Engineering signal quality metrics & reliable vs. discarded observations',
        '  • Multimodal evidence synthesis rationale',
        '  • Rigorous scientific caveats and non-probabilistic boundaries',
      ].join('\n');
    }

    const modalityLines = Object.values(explanation.modality_explanations ?? {}).flatMap((modality) => [
      '',
      `  • Modality: ${modality.modality.toUpperCase()}`,
      `    Substrate: ${modality.what_was_measured}`,
      `    Quality: ${modality.engineering_quality_assessment}`,
      `    Confidence: ${(modality.quality_confidence * 100).toFixed(0)}% (engineering)`,
    ]);

    const limitations = (explanation.scientific_limitations ?? []).map(
      (item, index) => `  ${index + 1}. ${item}`,
    );

    return [
      '=================================================================',
      'BIOTRACE FORENSIC CASE AUDIT CONSOLE',
      `Case / Job UUID: ${explanation.job_id}`,
      '=================================================================',
      '',
      '[EXECUTIVE FORENSIC SUMMARY]',
      explanation.executive_summary,
      '',
      '[NEUTRAL CONCLUSION]',
      explanation.neutral_conclusion,
      '',
      '[INDIVIDUAL MODALITY EVIDENCE & QUALITY ASSESSMENTS]',
      ...modalityLines,
      '',
      '[SCIENTIFIC LIMITATIONS & ETHICAL BOUNDARIES]',
      ...limitations,
    ].join('\n');
  }, [explanation]);

  const points: TemporalObservationPoint[] = explanation?.temporal_timeline?.points ?? [];

  return (
    <div className="flex flex-col gap-4 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <label className="text-[13px] font-bold text-ink-900" htmlFor="job-id">
            Target Job UUID:
          </label>
          <input
            id="job-id"
            className="input mono w-72"
            value={jobId}
            placeholder="job-xxxxxxxxxxxx"
            onChange={(event) => setJobId(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && void load(jobId)}
          />
          <button className="btn-secondary" disabled={loading} onClick={() => void load(jobId)}>
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileSearch className="h-4 w-4" />}
            Load Explanations
          </button>
        </div>

        <div className="flex gap-2">
          <button
            className="btn-secondary"
            disabled={!explanation || exporting !== null}
            onClick={() => void exportReport('json')}
          >
            <Download className="h-4 w-4" /> Export JSON Report
          </button>
          <button
            className="btn-primary"
            disabled={!explanation || exporting !== null}
            onClick={() => void exportReport('pdf')}
          >
            <Download className="h-4 w-4" /> Export Forensic PDF
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-alert-border bg-alert-bg px-3 py-2 text-[11px] font-medium text-alert">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <ScientificCard
          title="Explainable Evidence Console"
          subtitle="Deterministic modality breakdown, evidence synthesis, and scientific limitations"
        >
          <pre className="mono h-[420px] overflow-auto whitespace-pre-wrap rounded-md border border-border-subtle bg-panel p-3 text-[11px] leading-relaxed text-ink-700">
            {consoleText}
          </pre>
        </ScientificCard>

        <div className="flex flex-col gap-4">
          <ScientificCard
            title="Temporal Evidence Explorer"
            subtitle="Bilateral Eye Aspect Ratio vs. convolutional deepfake scores across time"
          >
            <TemporalEvidenceChart points={points} />
          </ScientificCard>

          <ScientificCard
            title="Visual Sensitivity Viewer (Grad-CAM)"
            subtitle="Gradient-weighted class activation mapping status and layer telemetry"
          >
            <pre className="mono h-[180px] overflow-auto whitespace-pre-wrap rounded-md border border-border-subtle bg-panel p-3 text-[11px] leading-relaxed text-ink-700">
              {visualError
                ? `Visual Sensitivity Notice:\n${visualError}`
                : visual
                  ? [
                      '[GRAD-CAM SENSITIVITY STATUS]',
                      `Status: ${visual.status}`,
                      `Target Convolutional Layer: ${visual.target_layer ?? 'N/A'}`,
                      '',
                      'Scientific Attribution Notice:',
                      visual.interpretation_notice,
                      '',
                      'Forensic Guardrails:',
                      '  • Gradient sensitivity indicates feature map responsiveness.',
                      '  • It is NOT proof of manipulation, face swaps, or synthesis.',
                    ].join('\n')
                  : [
                      '[CONVOLUTIONAL SENSITIVITY STATUS]',
                      'Awaiting job selection.',
                      '',
                      'Forensic Integrity Safeguards:',
                      '  • Visual detection baseline is UNCALIBRATED.',
                      '  • Grad-CAM reflects gradient sensitivity, NOT causal deepfake proof.',
                      '  • When model weights are uninitialized, MODEL_UNAVAILABLE is reported explicitly.',
                      '  • Fabricated, random, or synthetic heatmaps are strictly prohibited.',
                    ].join('\n')}
            </pre>
          </ScientificCard>
        </div>
      </div>
    </div>
  );
}
