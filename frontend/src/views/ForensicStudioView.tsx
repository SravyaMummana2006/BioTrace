import { useEffect, useMemo, useRef, useState } from 'react';
import { Ban, Play, ScanSearch } from 'lucide-react';
import { api } from '../api/client';
import type {
  BaselineResult,
  MultimodalAnalysisReport,
  UploadResponse,
} from '../api/types';
import { FileDropzone } from '../components/FileDropzone';
import { MetricBadge } from '../components/MetricBadge';
import { ModelStatusCard } from '../components/ModelStatusCard';
import { ProgressStepper } from '../components/ProgressStepper';
import { ScientificCard } from '../components/ScientificCard';
import { SignalWaveformChart } from '../components/SignalWaveformChart';
import { StatusBadge } from '../components/StatusBadge';
import { VerdictBanner } from '../components/VerdictBanner';
import { useHistory } from '../hooks/useHistory';
import { useJobPolling } from '../hooks/useJobPolling';
import { formatScore, stageLabel } from '../lib/format';
import { buildBaselineText, buildJobEvidenceText, buildMultimodalReportText } from '../lib/report';
import { deriveStudioDetermination, isClassified, resolveModelStatus } from '../lib/verdict';

type StudioModality = 'rppg' | 'blink' | 'facial_dynamics';

const MODALITY_OPTIONS: Array<{ key: StudioModality; title: string; description: string }> = [
  {
    key: 'rppg',
    title: 'Remote Photoplethysmography (rPPG BVP)',
    description: 'Sub-dermal capillary blood volume pulse and cardiac rhythmicity',
  },
  {
    key: 'blink',
    title: 'Eye-Blink Kinematics (EAR Dynamics)',
    description: 'Bilateral Eye Aspect Ratio and involuntary blink closure duration',
  },
  {
    key: 'facial_dynamics',
    title: 'Facial Kinematics & Blink Dynamics',
    description: 'Landmark temporal kinematics, eyelid velocity, and dynamic asymmetry',
  },
];

export function ForensicStudioView() {
  const { job, error: jobError, active, track, reset } = useJobPolling();
  const { record } = useHistory();

  // Guards against stale async responses overwriting newer state.
  const uploadGeneration = useRef(0);
  const runGeneration = useRef(0);
  const baselineGeneration = useRef(0);

  const [file, setFile] = useState<File | null>(null);
  const [upload, setUpload] = useState<UploadResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPercent, setUploadPercent] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [modalities, setModalities] = useState<Record<StudioModality, boolean>>({
    rppg: true,
    blink: true,
    facial_dynamics: true,
  });

  const [submitError, setSubmitError] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState(false);

  const [multimodal, setMultimodal] = useState<MultimodalAnalysisReport | null>(null);
  const [multimodalLoading, setMultimodalLoading] = useState(false);
  const [multimodalError, setMultimodalError] = useState<string | null>(null);

  const [baseline, setBaseline] = useState<BaselineResult | null>(null);
  const [baselineLoading, setBaselineLoading] = useState(false);
  const [baselineError, setBaselineError] = useState<string | null>(null);

  useEffect(() => {
    if (job) record(job);
  }, [job, record]);

  const handleSelect = async (selected: File) => {
    uploadGeneration.current += 1;
    runGeneration.current += 1;
    baselineGeneration.current += 1;
    const generation = uploadGeneration.current;

    setFile(selected);
    setUpload(null);
    setUploadError(null);
    setUploadPercent(0);
    setUploading(true);
    setMultimodal(null);
    setMultimodalError(null);
    setMultimodalLoading(false);
    setBaseline(null);
    setBaselineError(null);
    setSubmitError(null);
    reset();
    try {
      const response = await api.uploadVideo(selected, (percent) => {
        if (generation === uploadGeneration.current) setUploadPercent(percent);
      });
      if (generation !== uploadGeneration.current) return;
      setUpload(response);
    } catch (err) {
      if (generation !== uploadGeneration.current) return;
      setUploadError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      if (generation === uploadGeneration.current) setUploading(false);
    }
  };

  const runMultimodal = async (videoPath: string, jobId: string, generation: number) => {
    setMultimodalLoading(true);
    setMultimodalError(null);
    try {
      const report = await api.analyzeMultimodal(videoPath, jobId);
      if (generation !== runGeneration.current) return;
      setMultimodal(report);
    } catch (err) {
      if (generation !== runGeneration.current) return;
      setMultimodalError(err instanceof Error ? err.message : 'Multimodal analysis failed');
    } finally {
      if (generation === runGeneration.current) setMultimodalLoading(false);
    }
  };

  const execute = async () => {
    if (!upload) return;
    const selected = (Object.keys(modalities) as StudioModality[]).filter((key) => modalities[key]);
    if (selected.length === 0) {
      setSubmitError('Select at least one biometric modality.');
      return;
    }
    const generation = runGeneration.current + 1;
    runGeneration.current = generation;
    const videoPath = upload.video_path;

    setSubmitError(null);
    setMultimodal(null);
    setMultimodalError(null);
    setBaseline(null);
    try {
      const created = await api.submitJob(videoPath, selected);
      if (generation !== runGeneration.current) return;
      track(created.job_id);
      void runMultimodal(videoPath, created.job_id, generation);
    } catch (err) {
      if (generation !== runGeneration.current) return;
      setSubmitError(err instanceof Error ? err.message : 'Failed to submit analysis job');
    }
  };

  const abort = async () => {
    if (!job) return;
    const generation = runGeneration.current;
    setCancelling(true);
    try {
      await api.cancelJob(job.job_id);
      if (generation === runGeneration.current) {
        // Dismiss any in-flight multimodal analysis that belongs to this run.
        runGeneration.current += 1;
        setMultimodal(null);
        setMultimodalLoading(false);
        setMultimodalError(null);
        track(job.job_id);
      }
    } catch (err) {
      if (generation === runGeneration.current) {
        setSubmitError(err instanceof Error ? err.message : 'Failed to cancel job');
      }
    } finally {
      setCancelling(false);
    }
  };

  const runBaseline = async () => {
    if (!upload) return;
    baselineGeneration.current += 1;
    const generation = baselineGeneration.current;
    setBaselineLoading(true);
    setBaselineError(null);
    try {
      const result = await api.predictBaseline(upload.video_path, 10);
      if (generation !== baselineGeneration.current) return;
      setBaseline(result);
    } catch (err) {
      if (generation !== baselineGeneration.current) return;
      setBaselineError(err instanceof Error ? err.message : 'Baseline prediction failed');
    } finally {
      if (generation === baselineGeneration.current) setBaselineLoading(false);
    }
  };

  const visual = multimodal?.visual_model;
  const physiological = multimodal?.physiological_model;
  const fusion = multimodal?.multimodal_fusion;

  const visualAvailable = !!visual && isClassified(visual.prediction) && visual.fake_score != null;
  const physStatus = resolveModelStatus(physiological?.status, physiological?.prediction);
  const physAvailable =
    physStatus.toUpperCase() === 'COMPLETED' && !!physiological && isClassified(physiological.prediction) && physiological.fake_score != null;
  const fusionStatus = resolveModelStatus(fusion?.status, fusion?.prediction);
  const fusionAvailable =
    fusionStatus.toUpperCase() === 'COMPLETED' && !!fusion && isClassified(fusion.prediction) && fusion.fusion_score != null;

  const determination = useMemo(() => deriveStudioDetermination(job, multimodal), [multimodal, job]);

  const signal =
    multimodal?.waveform_telemetry ??
    job?.result?.modality_verdicts.find((verdict) => verdict.raw_signal)?.raw_signal ??
    null;

  const reportText = useMemo(() => {
    if (multimodal) return buildMultimodalReportText(multimodal);
    if (job?.status === 'FAILED') {
      return [
        '[FORENSIC PIPELINE FAILED]',
        job.error_message ?? 'The analysis pipeline failed without a diagnostic message.',
        '',
        'Ensure the AI engine is running and the uploaded media file is readable.',
      ].join('\n');
    }
    if (job?.status === 'CANCELLED') {
      return '[ANALYSIS CANCELLED]\nNo forensic result was produced for this run.';
    }
    if (baseline) return buildBaselineText(baseline);
    if (job?.result) return buildJobEvidenceText(job.result);
    return [
      '[FORENSIC EVIDENCE PROTOCOL]',
      "No video currently analyzed. Select a target MP4 video and click 'Execute Forensic Pipeline'.",
      '',
      'Scientific Principles:',
      '  • Multi-modal physiological evidence synthesis.',
      '  • rPPG pulse rhythmicity evaluated against temporal landmarks.',
      '  • Rigorous Protocol C evaluation with zero identity leakage.',
    ].join('\n');
  }, [multimodal, baseline, job]);

  const duration = job?.result?.execution_time_seconds ?? multimodal?.execution_time_seconds;
  const scoreValue = fusionAvailable
    ? `${formatScore(fusion?.fusion_score)} (raw)`
    : job?.result?.overall_authenticity_score != null
      ? formatScore(job.result.overall_authenticity_score)
      : '—';
  const baselineValue = visualAvailable
    ? `${visual?.prediction} (${formatScore(visual?.fake_score, 2)})`
    : baseline
      ? `${baseline.prediction} (${formatScore(baseline.fake_score, 2)})`
      : 'Not Run';

  return (
    <div className="flex flex-col gap-4 p-5">
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <ScientificCard
          title="Target Media Ingestion"
          subtitle="Select digital video evidence for biological consistency analysis"
        >
          <FileDropzone
            file={file}
            upload={upload}
            uploading={uploading}
            uploadPercent={uploadPercent}
            error={uploadError}
            disabled={active || multimodalLoading}
            onSelect={(selected) => void handleSelect(selected)}
          />

          <div className="mt-3 flex flex-wrap gap-2">
            <button
              className="btn-primary"
              disabled={!upload || active || multimodalLoading}
              onClick={() => void execute()}
            >
              <Play className="h-4 w-4" /> Execute Forensic Pipeline
            </button>
            <button
              className="btn-secondary"
              disabled={!upload || active || baselineLoading}
              onClick={() => void runBaseline()}
            >
              <ScanSearch className="h-4 w-4" /> Run Baseline Model (CNN)
            </button>
            <button
              className="btn-danger"
              disabled={!job || !active || cancelling}
              onClick={() => void abort()}
            >
              <Ban className="h-4 w-4" /> Abort Analysis
            </button>
          </div>

          {(submitError || jobError) && (
            <div className="mt-3 rounded-md border border-alert-border bg-alert-bg px-3 py-2 text-[11px] font-medium text-alert">
              {submitError ?? jobError}
            </div>
          )}
        </ScientificCard>

        <ScientificCard
          title="Biometric Modality Configuration"
          subtitle="Enable complementary physiological and spatial feature extractors"
        >
          <div className="flex flex-col gap-2">
            {MODALITY_OPTIONS.map((option) => (
              <label
                key={option.key}
                className="flex cursor-pointer items-start gap-2 rounded-md border border-border-subtle bg-panel px-3 py-2"
              >
                <input
                  type="checkbox"
                  className="mt-0.5 h-4 w-4 accent-teal"
                  checked={modalities[option.key]}
                  onChange={(event) =>
                    setModalities((prev) => ({ ...prev, [option.key]: event.target.checked }))
                  }
                />
                <span>
                  <span className="block text-[12px] font-bold text-ink-900">{option.title}</span>
                  <span className="block text-[11px] text-ink-500">{option.description}</span>
                </span>
              </label>
            ))}
          </div>
        </ScientificCard>
      </div>

      <ScientificCard
        title="Pipeline Execution Telemetry"
        subtitle="Monitors extraction stages, frame processing velocity, and job lifecycle"
      >
        <div className="mb-3 flex items-center justify-between gap-3">
          <div className="text-[12px] font-semibold text-ink-900">
            {job ? `Stage: ${stageLabel(job.stage)}` : 'Status: Awaiting media ingestion'}
          </div>
          <StatusBadge status={job?.status ?? 'PENDING'} />
        </div>
        <div className="h-6 w-full overflow-hidden rounded-md border border-border-subtle bg-panel">
          <div
            className="flex h-full items-center justify-end bg-teal px-2 text-[10px] font-bold text-white transition-all"
            style={{ width: `${Math.max(job?.progress_percentage ?? 0, 2)}%` }}
          >
            {Math.round(job?.progress_percentage ?? 0)}%
          </div>
        </div>
        <div className="mt-3">
          <ProgressStepper stage={job?.stage} />
        </div>
      </ScientificCard>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <ScientificCard
          title="Signal Waveform Telemetry"
          subtitle="Photoplethysmography and physiological pulse trace"
        >
          <SignalWaveformChart signal={signal} telemetryState={multimodal?.telemetry_state} />
        </ScientificCard>

        <ScientificCard
          title="Forensic Verdict & Evidence Synthesis"
          subtitle="Multimodal fusion verdict, authenticity scores, and anomaly assessments"
        >
          <VerdictBanner label={determination.label} tone={determination.tone} notice={determination.notice || undefined} />

          {multimodalLoading && (
            <div className="mt-2 text-[11px] font-medium text-[#0284C7]">
              Running multimodal fusion (visual + physiological + fusion)…
            </div>
          )}
          {multimodalError && (
            <div className="mt-2 rounded-md border border-warning-border bg-warning-bg px-3 py-1.5 text-[11px] font-medium text-warning">
              Multimodal: {multimodalError}
            </div>
          )}
          {baselineError && (
            <div className="mt-2 rounded-md border border-warning-border bg-warning-bg px-3 py-1.5 text-[11px] font-medium text-warning">
              Baseline: {baselineError}
            </div>
          )}

          <div className="mt-3 grid grid-cols-3 gap-2">
            <ModelStatusCard
              title="1. Visual (CNN B0)"
              available={visualAvailable}
              prediction={visual?.prediction}
              fakeScore={visual?.fake_score}
              threshold={0.5}
              detail={visualAvailable ? `${visual?.sampled_frames_count} Frames` : undefined}
              unavailableReason="Visual model unavailable — no score reported"
            />
            <ModelStatusCard
              title="2. Physiological (RF)"
              available={physAvailable}
              prediction={physiological?.prediction}
              fakeScore={physiological?.fake_score}
              threshold={physiological?.operating_threshold ?? 0.5128}
              detail={physAvailable ? '10 Feats' : undefined}
              unavailableReason={`Status: ${physStatus} — no score reported`}
            />
            <ModelStatusCard
              title="3. Multimodal Fusion (LR)"
              available={fusionAvailable}
              prediction={fusion?.prediction}
              fakeScore={fusion?.fusion_score}
              threshold={fusion?.operating_threshold ?? 0.499895}
              detail={fusion?.uncertainty_level}
              unavailableReason={`Status: ${fusionStatus} — no score reported`}
            />
          </div>

          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <MetricBadge label="Fusion Fake Score" value={scoreValue} />
            <MetricBadge label="CNN Baseline" value={baselineValue} />
            <MetricBadge
              label="Pipeline Duration"
              value={duration != null ? `${formatScore(duration, 2)}s` : '—'}
            />
            <MetricBadge label="Job UUID" value={job ? `${job.job_id.slice(0, 8)}…` : 'None'} mono />
          </div>

          <pre className="mono mt-3 max-h-64 overflow-auto whitespace-pre-wrap rounded-md border border-border-subtle bg-panel p-3 text-[11px] leading-relaxed text-ink-700">
            {reportText}
          </pre>
        </ScientificCard>
      </div>
    </div>
  );
}
