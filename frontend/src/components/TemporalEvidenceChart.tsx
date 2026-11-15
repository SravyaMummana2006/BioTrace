import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { TemporalObservationPoint } from '../api/types';

export function TemporalEvidenceChart({ points }: { points: TemporalObservationPoint[] }) {
  if (!points || points.length === 0) {
    return (
      <div className="flex h-full min-h-[180px] items-center justify-center rounded-lg border border-dashed border-border-subtle bg-panel text-[11px] text-ink-500">
        No temporal observations recorded for this case.
      </div>
    );
  }

  const data = points
    .filter((point) => point.ear_left != null || point.visual_score != null)
    .map((point) => ({
      t: point.timestamp_seconds,
      ear: point.ear_left ?? null,
      visual: point.visual_score ?? null,
    }));

  if (data.length === 0) {
    return (
      <div className="flex h-full min-h-[180px] items-center justify-center rounded-lg border border-dashed border-border-subtle bg-panel text-[11px] text-ink-500">
        No usable EAR or visual-score observations in this case.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={200}>
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
        <XAxis
          dataKey="t"
          type="number"
          domain={['dataMin', 'dataMax']}
          tick={{ fontSize: 10, fill: '#64748B' }}
          stroke="#CBD5E1"
          tickFormatter={(value: number) => `${value.toFixed(1)}s`}
        />
        <YAxis domain={[-0.05, 1.05]} tick={{ fontSize: 10, fill: '#64748B' }} stroke="#CBD5E1" width={40} />
        <Tooltip contentStyle={{ fontSize: 11, borderRadius: 8, border: '1px solid #E2E8F0' }} />
        <Legend wrapperStyle={{ fontSize: 10 }} />
        <Line
          type="monotone"
          dataKey="ear"
          name="Bilateral EAR"
          stroke="#0F766E"
          strokeWidth={2}
          dot={false}
          connectNulls
          isAnimationActive={false}
        />
        <Line
          type="monotone"
          dataKey="visual"
          name="Visual detector score"
          stroke="#7C3AED"
          strokeWidth={2}
          dot={false}
          connectNulls
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
