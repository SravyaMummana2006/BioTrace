import { ShieldCheck } from 'lucide-react';
import { useHealth } from '../../hooks/useHealth';

export function Header() {
  const { health, online } = useHealth();

  return (
    <header className="flex items-center justify-between border-b border-border-subtle bg-surface px-6 py-3">
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal text-white">
          <ShieldCheck className="h-5 w-5" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <span className="text-[16px] font-bold tracking-wide text-ink-900">BIOTRACE</span>
            <span className="rounded border border-teal-border bg-teal-light px-1.5 py-0.5 text-[9px] font-bold tracking-wide text-teal">
              RESEARCH WORKSTATION
            </span>
          </div>
          <div className="text-[11px] text-ink-500">
            Multimodal Physiological & Visual Forensics Platform
          </div>
        </div>
      </div>

      <div className="flex items-center gap-3">
        <span
          className={`rounded-md border px-3 py-1 text-[11px] font-bold tracking-wide ${
            online
              ? 'border-success-border bg-success-bg text-success'
              : 'border-alert-border bg-alert-bg text-alert'
          }`}
        >
          {online ? `ENGINE: ONLINE (v${health?.version ?? '—'})` : 'ENGINE: OFFLINE'}
        </span>
        <span className="rounded-md border border-border-subtle bg-panel px-3 py-1 text-[11px] font-bold tracking-wide text-ink-700">
          PROTOCOL C FROZEN
        </span>
      </div>
    </header>
  );
}
