import { formatScore } from '../lib/format';

interface ModelStatusCardProps {
  title: string;
  available: boolean;
  prediction?: string | null;
  fakeScore?: number | null;
  threshold?: number;
  detail?: string;
  unavailableReason?: string;
}

export function ModelStatusCard({
  title,
  available,
  prediction,
  fakeScore,
  threshold,
  detail,
  unavailableReason,
}: ModelStatusCardProps) {
  const isFake = prediction?.toUpperCase() === 'FAKE';
  const isReal = prediction?.toUpperCase() === 'REAL';

  let badge = 'Not Run';
  let badgeClass = 'text-ink-500';

  if (available && isFake) {
    badge = `FAKE (${formatScore(fakeScore)})`;
    badgeClass = 'text-alert';
  } else if (available && isReal) {
    badge = `REAL (${formatScore(fakeScore)})`;
    badgeClass = 'text-success';
  } else if (!available) {
    badge = 'UNAVAILABLE';
    badgeClass = 'text-warning';
  }

  return (
    <div className="rounded-lg border border-border-subtle bg-panel px-2.5 py-2">
      <div className="text-[10px] font-semibold uppercase tracking-wide text-ink-500">{title}</div>
      <div className={`mt-1 text-[13px] font-bold ${badgeClass}`}>{badge}</div>
      <div className="mt-1 text-[10px] leading-tight text-ink-500">
        {!available
          ? unavailableReason ?? 'No score reported'
          : threshold !== undefined
            ? `Threshold: ${threshold.toFixed(3)}${detail ? ` | ${detail}` : ''} (Uncalibrated)`
            : detail}
      </div>
    </div>
  );
}
