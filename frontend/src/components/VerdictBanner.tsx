import type { ReactNode } from 'react';
import type { Tone } from '../lib/verdict';

const TONE_CLASSES: Record<Tone, string> = {
  alert: 'border-alert-border bg-alert-bg text-alert',
  success: 'border-success-border bg-success-bg text-success',
  warning: 'border-warning-border bg-warning-bg text-warning',
  neutral: 'border-neutral-border bg-neutral-bg text-neutral',
  cyan: 'border-[#BAE6FD] bg-[#F0F9FF] text-[#0284C7]',
};

export function VerdictBanner({
  label,
  tone,
  notice,
  children,
}: {
  label: string;
  tone: Tone;
  notice?: string;
  children?: ReactNode;
}) {
  return (
    <div className={`rounded-lg border px-4 py-3 ${TONE_CLASSES[tone]}`}>
      <div className="text-[13px] font-bold leading-snug">{label}</div>
      {notice && <div className="mt-1 text-[11px] font-medium opacity-90">{notice}</div>}
      {children}
    </div>
  );
}
