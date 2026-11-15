import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ForensicSignal, SignalPoint } from '../api/types';

const MAX_POINTS = 1500;

function downsample(points: SignalPoint[]): SignalPoint[] {
  if (points.length <= MAX_POINTS) return points;
  const stride = Math.ceil(points.length / MAX_POINTS);
  return points.filter((_, index) => index % stride === 0);
}

export function SignalWaveformChart({
  signal,
  telemetryState,
}: {
  signal: ForensicSignal | null;
  telemetryState?: string | null;
}) {
  const points = signal?.points ?? [];
  if (points.length === 0) {
    return (
      <div className="flex h-full min-h-[220px] flex-col items-center justify-center rounded-lg border border-dashed border-border-subtle bg-panel text-center">
        <div className="text-[12px] font-semibold text-ink-500">No waveform telemetry</div>
        <div className="mt-1 text-[11px] text-ink-400">
          {telemetryState ? `Telemetry status: ${telemetryState}` : 'Awaiting signal acquisition'}
        </div>
      </div>
    );
  }

  const data = downsample(points).map((point) => ({
    t: point.timestamp_seconds,
    v: point.value,
  }));

  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    if (point.value < min) min = point.value;
    if (point.value > max) max = point.value;
  }
  const lastTs = points[points.length - 1]?.timestamp_seconds ?? 0;

  return (
    <div className="flex h-full flex-col">
      <div className="min-h-0 flex-1">
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis
              dataKey="t"
              type="number"
              domain={['dataMin', 'dataMax']}
              tick={{ fontSize: 10, fill: '#64748B' }}
              stroke="#CBD5E1"
              tickFormatter={(value: number) => value.toFixed(2)}
            />
            <YAxis tick={{ fontSize: 10, fill: '#64748B' }} stroke="#CBD5E1" width={44} />
            <Tooltip
              contentStyle={{ fontSize: 11, borderRadius: 8, border: '1px solid #E2E8F0' }}
              formatter={(value: number) => [value.toFixed(4), 'Amplitude']}
              labelFormatter={(value) => `t = ${Number(value).toFixed(2)}s`}
            />
            <Line type="monotone" dataKey="v" stroke="#0D9488" strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-1 border-t border-border-subtle pt-1 text-[10px] text-ink-500">
        {signal?.signal_type ?? 'signal'} · {signal?.modality ?? 'rppg'} · {points.length} samples ·{' '}
        {lastTs.toFixed(2)}s · range [{min.toFixed(3)}, {max.toFixed(3)}]
      </div>
    </div>
  );
}
