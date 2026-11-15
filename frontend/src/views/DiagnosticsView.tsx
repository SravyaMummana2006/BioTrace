import { RefreshCw } from 'lucide-react';
import { ScientificCard } from '../components/ScientificCard';
import { useHealth } from '../hooks/useHealth';
import { formatDate } from '../lib/format';

function Tile({ title, value, tone }: { title: string; value: string; tone?: 'success' | 'alert' }) {
  const valueClass =
    tone === 'success' ? 'text-success' : tone === 'alert' ? 'text-alert' : 'text-ink-900';
  return (
    <div className="rounded-lg border border-border-subtle bg-panel px-3 py-3 text-center">
      <div className="text-[10px] font-semibold uppercase tracking-wide text-ink-500">{title}</div>
      <div className={`mt-1.5 text-[13px] font-bold ${valueClass}`}>{value}</div>
    </div>
  );
}

export function DiagnosticsView() {
  const { health, online, latencyMs, lastChecked, error, refresh } = useHealth();

  return (
    <div className="flex flex-col gap-4 p-5">
      <ScientificCard
        title="AI Forensic Engine & Hardware Telemetry"
        subtitle="Monitors FastAPI backend connectivity, CUDA acceleration, and worker pooling"
      >
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
          <Tile
            title="Engine Status"
            value={online ? 'HEALTHY' : 'DISCONNECTED'}
            tone={online ? 'success' : 'alert'}
          />
          <Tile title="Engine Version" value={health ? `v${health.version}` : '—'} />
          <Tile
            title="Hardware (CUDA)"
            value={health ? (health.cuda_available ? 'ENABLED (CUDA GPU)' : 'CPU ONLY') : '—'}
            tone={health?.cuda_available ? 'success' : undefined}
          />
          <Tile title="Worker Threads" value={health ? `${health.worker_threads} Threads` : '—'} />
          <Tile title="Ping Roundtrip" value={latencyMs != null ? `${latencyMs} ms` : '—'} />
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] text-ink-500">
            Last verified: {lastChecked ? formatDate(lastChecked.toISOString()) : 'Never'}
            {error && <span className="ml-2 font-semibold text-alert">({error})</span>}
          </span>
          <button className="btn-primary" onClick={() => void refresh()}>
            <RefreshCw className="h-4 w-4" /> Ping AI Engine Now
          </button>
        </div>
      </ScientificCard>

      <ScientificCard
        title="Supported Biometric & Visual Modality Registry"
        subtitle="Active feature extractors registered in the running AI Engine pipeline"
      >
        <pre className="mono min-h-[220px] whitespace-pre-wrap rounded-md border border-border-subtle bg-panel p-3 text-[11px] leading-relaxed text-ink-700">
          {health
            ? [
                '=================================================================',
                'REGISTERED FORENSIC EXTRACTORS & SUBSYSTEMS',
                '=================================================================',
                '',
                ...health.supported_modalities.map(
                  (modality) => `  ✔ [${modality.toUpperCase()}] Active Extractor Pipeline`,
                ),
                '',
                'Pipeline Configuration:',
                '  • Protocol C Validation: Enabled (Bipartite separation enforced)',
                '  • Calibration Integrity: Raw outputs preserved',
                '  • Temporal Continuity: Bilateral EAR & BVP windowing',
                `  • Runtime: Python ${health.python_version} · Torch ${health.torch_version}`,
                `  • Active Jobs: ${health.active_jobs} · Uptime: ${Math.round(health.uptime_seconds)}s`,
              ].join('\n')
            : [
                'Connection Notice:',
                'Cannot connect to the FastAPI engine at the configured endpoint.',
                '',
                'Start the AI backend with:',
                '  ./run_workstation.sh   (or run_workstation.bat on Windows)',
                '',
                'Error details:',
                `  ${error ?? 'Engine offline'}`,
              ].join('\n')}
        </pre>
      </ScientificCard>
    </div>
  );
}
