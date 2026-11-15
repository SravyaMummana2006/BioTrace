import type { JobStatus } from '../api/types';

const STATUS_CLASSES: Record<JobStatus, string> = {
  PENDING: 'bg-neutral-bg text-neutral border-neutral-border',
  RUNNING: 'bg-active text-teal border-teal-border',
  COMPLETED: 'bg-success-bg text-success border-success-border',
  FAILED: 'bg-alert-bg text-alert border-alert-border',
  CANCELLED: 'bg-neutral-bg text-neutral border-neutral-border',
};

export function StatusBadge({ status }: { status: JobStatus }) {
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2.5 py-1 text-[11px] font-bold uppercase tracking-wide ${STATUS_CLASSES[status]}`}
    >
      {status}
    </span>
  );
}
