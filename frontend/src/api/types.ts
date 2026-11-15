export type JobStatus = 'PENDING' | 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED';

export type ProcessingStage =
  | 'QUEUED'
  | 'VALIDATING_CONTAINER'
  | 'EXTRACTING_FRAMES'
  | 'DETECTING_ROIS'
  | 'EXTRACTING_RPPG'
  | 'ANALYZING_DYNAMICS'
  | 'ANALYZING_SPATIAL_CONSISTENCY'
  | 'ANALYZING_VISUAL_DETECTION'
  | 'FUSING_EVIDENCE'
  | 'FINALIZING'
  | 'COMPLETED';

export type Modality = 'rppg' | 'blink' | 'facial_dynamics' | 'spatial_consistency' | 'visual_detection' | 'respiratory';

export interface HealthStatus {
  status: string;
  version: string;
  uptime_seconds: number;
  python_version: string;
  torch_version: string;
  cuda_available: boolean;
  active_jobs: number;
  worker_threads: number;
  supported_modalities: string[];
}

export interface UploadResponse {
  video_path: string;
  file_name: string;
  size_bytes: number;
  uploaded_at: string;
}

export interface JobCreationResponse {
  job_id: string;
  status: JobStatus;
  created_at: string;
  message: string;
}

export interface VideoMetadata {
  file_path: string;
  file_name: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_seconds: number;
  codec: string;
  file_size_bytes: number;
}

export interface SignalPoint {
  timestamp_seconds: number;
  frame_index: number;
  value: number;
  confidence: number;
}

export interface ForensicSignal {
  modality: string;
  signal_type: string;
  sampling_rate_hz: number;
  points: SignalPoint[];
  metadata?: Record<string, unknown>;
}

export interface ModalityVerdict {
  modality: string;
  authenticity_score: number | null;
  is_authenticity_assessed: boolean;
  anomaly_detected: boolean;
  confidence: number;
  raw_signal: ForensicSignal | null;
  explanation: string;
}

export interface AnalysisResult {
  job_id: string;
  metadata: VideoMetadata;
  overall_authenticity_score: number | null;
  is_manipulated: boolean | null;
  modality_verdicts: ModalityVerdict[];
  execution_time_seconds: number;
  summary_explanation: string;
  fused_evidence?: unknown;
  visual_detection?: unknown;
  multimodal_report?: unknown;
}

export interface JobProgress {
  job_id: string;
  video_path: string;
  status: JobStatus;
  stage: ProcessingStage;
  progress_percentage: number;
  created_at: string;
  completed_at?: string | null;
  error_message?: string | null;
  metadata?: VideoMetadata | null;
  result?: AnalysisResult | null;
}

export interface FrameScoreDetail {
  frame_index: number;
  timestamp_seconds: number;
  raw_logit: number;
  raw_sigmoid_score: number;
  fake_score: number;
  real_score: number;
}

export interface BaselineResult {
  video_path: string;
  status: string;
  error_message?: string | null;
  prediction: string;
  predicted_class: string;
  real_score: number;
  fake_score: number;
  raw_sigmoid_score: number;
  mean_logit_score: number;
  aggregated_video_score: number;
  is_calibrated: boolean;
  sampled_frames_count: number;
  number_of_frames_evaluated: number;
  model_name: string;
  model_version: string;
  operating_threshold: number;
  checkpoint_sha256: string;
  inter_frame_variance: number;
  disclaimer: string;
  frame_scores: FrameScoreDetail[];
  timestamp: string;
}

export interface PhysiologicalAnalysisResult {
  status: string;
  prediction: string;
  fake_score: number | null;
  real_score: number | null;
  operating_threshold: number;
  features_extracted: Record<string, number | null>;
  signal_traces: ForensicSignal[];
  limitations: string[];
}

export interface MultimodalFusionResult {
  status: string;
  prediction: string;
  fusion_score: number | null;
  authenticity_score: number | null;
  operating_threshold: number;
  uncertainty_level: string;
  weights: Record<string, number>;
  limitations: string[];
}

export interface ForensicEvidenceItem {
  category: string;
  observation: string;
  responsible_model: string;
  confidence_or_quality: string;
  interpretation: string;
  limitations: string;
}

export interface MultimodalAnalysisReport {
  job_id: string;
  video_path: string;
  timestamp: string;
  overall_verdict: string;
  overall_confidence: number;
  visual_model: BaselineResult;
  physiological_model: PhysiologicalAnalysisResult;
  multimodal_fusion: MultimodalFusionResult;
  evidence_synthesis: ForensicEvidenceItem[];
  waveform_telemetry: ForensicSignal | null;
  telemetry_state: string;
  verdict_basis: string;
  verdict_reason: string;
  execution_time_seconds: number;
  provenance: Record<string, string>;
}

export interface MultimodalSystemInfo {
  pipeline_version: string;
  status: string;
  models: Record<string, Record<string, unknown>>;
  missing_models: string[];
  manifest_provenance: string;
  governance_notice: string;
}

export interface GradCamResult {
  status: string;
  target_layer?: string | null;
  frame_index?: number | null;
  timestamp_seconds?: number | null;
  raw_heatmap?: number[][] | null;
  heatmap_png_base64?: string | null;
  overlay_png_base64?: string | null;
  interpretation_notice: string;
  error_message?: string | null;
}

export interface ModalityExplanation {
  modality: string;
  what_was_measured: string;
  measurements_observed: Record<string, unknown>;
  usable_observations: string[];
  unreliable_or_unavailable_observations: string[];
  engineering_quality_assessment: string;
  quality_confidence: number;
  scientific_caveats: string[];
  unsupported_conclusions: string[];
}

export interface TemporalObservationPoint {
  timestamp_seconds: number;
  frame_index: number;
  visual_score?: number | null;
  visual_logit?: number | null;
  rppg_snr_db?: number | null;
  rppg_pulse_bpm?: number | null;
  ear_left?: number | null;
  ear_right?: number | null;
  blink_event?: string | null;
  spatial_consistency_state?: string | null;
  is_tracking_valid: boolean;
  has_missing_data: boolean;
  missing_reasons: string[];
}

export interface TemporalTimeline {
  points: TemporalObservationPoint[];
  gaps: Array<{
    start_seconds: number;
    end_seconds: number;
    duration_seconds: number;
    missing_modalities: string[];
    reason: string;
  }>;
  duration_seconds: number;
  total_frames: number;
  valid_frames_ratio: number;
  sampling_rate_hz: number;
}

export interface EvidenceSynthesisExplanation {
  fused_state: string;
  is_sufficient: boolean;
  physiological_evidence_summary: string;
  visual_detector_summary: string;
  agreements: string[];
  conflicts: string[];
  insufficient_reasons: string[];
  scientific_limits_summary: string;
  synthesis_rationale: string;
}

export interface ForensicReportData {
  report_id: string;
  generated_at: string;
  job_id: string;
  case_reference: string;
  executive_summary: string;
  video_metadata: Record<string, unknown>;
  analysis_config: Record<string, unknown>;
  modality_explanations: Record<string, ModalityExplanation>;
  visual_explanation?: Record<string, unknown> | null;
  temporal_timeline: TemporalTimeline;
  evidence_synthesis: EvidenceSynthesisExplanation;
  quality_warnings: string[];
  provenance: Record<string, unknown>;
  scientific_limitations: string[];
  neutral_conclusion: string;
}
