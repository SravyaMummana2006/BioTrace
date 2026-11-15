import type { ProcessingStage } from '../api/types';

const STEPS = ['1. INGESTION', '2. EXTRACTION', '3. rPPG / EAR', '4. EVIDENCE FUSION', '5. VERDICT'];

const STAGE_INDEX: Record<ProcessingStage, number> = {
  QUEUED: 0,
  VALIDATING_CONTAINER: 0,
  EXTRACTING_FRAMES: 1,
  DETECTING_ROIS: 1,
  EXTRACTING_RPPG: 2,
  ANALYZING_DYNAMICS: 2,
  ANALYZING_SPATIAL_CONSISTENCY: 2,
  ANALYZING_VISUAL_DETECTION: 3,
  FUSING_EVIDENCE: 3,
  FINALIZING: 4,
  COMPLETED: 4,
};

export function ProgressStepper({ stage }: { stage?: ProcessingStage }) {
  const activeIndex = stage ? STAGE_INDEX[stage] : 0;
  return (
    <div className="grid grid-cols-5 gap-2">
      {STEPS.map((label, index) => {
        const active = index <= activeIndex;
        return (
          <div
            key={label}
            className={`rounded-md border px-1.5 py-1.5 text-center text-[10px] font-semibold tracking-wide ${
              active
                ? 'border-teal-border bg-teal-light text-teal'
                : 'border-border-subtle bg-panel text-ink-500'
            }`}
          >
            {label}
          </div>
        );
      })}
    </div>
  );
}
