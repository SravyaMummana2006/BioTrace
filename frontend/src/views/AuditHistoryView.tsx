import { useEffect, useMemo, useState } from 'react';
import { ClipboardCopy, FileSearch, RefreshCw, Trash2 } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { ScientificCard } from '../components/ScientificCard';
import { StatusBadge } from '../components/StatusBadge';
import { useHistory } from '../hooks/useHistory';
import { displayFileName, formatDate, formatPercent, formatScore, stageLabel } from '../lib/format';

const STATUS_OPTIONS = ['ALL', 'PENDING', 'RUNNING', 'COMPLETED', 'FAILED', 'CANCELLED'];

export function AuditHistoryView() {
  const { records, refresh, clear } = useHistory();
  const navigate = useNavigate();

  const [search, setSearch] = useState('');
  const [status, setStatus] = useState('ALL');
  const [selected, setSelected] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const hasActiveJobs = records.some(
    (record) => record.status === 'RUNNING' || record.status === 'PENDING',
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const id = window.setInterval(() => void refresh(), 2500);
    return () => window.clearInterval(id);
  }, [hasActiveJobs, refresh]);

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase();
    return records.filter((record) => {
      const matchesQuery =
        !query || displayFileName(record.file_name).toLowerCase().includes(query);
      const matchesStatus = status === 'ALL' || record.status === status;
      return matchesQuery && matchesStatus;
    });
  }, [records, search, status]);

  const selectedRecord = filtered.find((record) => record.job_id === selected) ?? null;

  const copyId = async () => {
    if (!selectedRecord) return;
    try {
      await navigator.clipboard.writeText(selectedRecord.job_id);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="p-5">
      <ScientificCard
        title="Forensic Case Audit Trail & History"
        subtitle="Record of completed and in-flight media authenticity investigations"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <label className="text-[12px] font-bold text-ink-900" htmlFor="filter">
              Filter Media:
            </label>
            <input
              id="filter"
              className="input w-56"
              value={search}
              placeholder="Search file name…"
              onChange={(event) => setSearch(event.target.value)}
            />
            <label className="text-[12px] font-bold text-ink-900" htmlFor="status-filter">
              Status:
            </label>
            <select
              id="status-filter"
              className="input w-36"
              value={status}
              onChange={(event) => setStatus(event.target.value)}
            >
              {STATUS_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
            <button className="btn-secondary" onClick={() => void refresh()}>
              <RefreshCw className="h-4 w-4" /> Refresh Audit Log
            </button>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-[11px] text-ink-500">
              Displaying {filtered.length} of {records.length} forensic cases
            </span>
            {records.length > 0 && (
              <button
                className="btn-secondary"
                onClick={() => {
                  clear();
                  setSelected(null);
                }}
              >
                <Trash2 className="h-4 w-4" /> Clear History
              </button>
            )}
          </div>
        </div>

        <div className="mt-3 overflow-auto rounded-lg border border-border-subtle">
          <table className="w-full border-collapse text-[12px]">
            <thead>
              <tr className="bg-panel text-left text-[11px] font-bold text-ink-700">
                <th className="px-3 py-2">Job UUID</th>
                <th className="px-3 py-2">Target Media File</th>
                <th className="px-3 py-2">Forensic Status</th>
                <th className="px-3 py-2">Pipeline Stage</th>
                <th className="px-3 py-2">Progress</th>
                <th className="px-3 py-2">Ingestion Timestamp</th>
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-3 py-8 text-center text-[11px] text-ink-500">
                    No forensic cases recorded yet. Run an analysis in the Forensic Studio.
                  </td>
                </tr>
              )}
              {filtered.map((record, index) => {
                const isSelected = record.job_id === selected;
                return (
                  <tr
                    key={record.job_id}
                    onClick={() => setSelected(record.job_id)}
                    onDoubleClick={() => navigate(`/explain?job=${encodeURIComponent(record.job_id)}`)}
                    className={`cursor-pointer border-t border-border-subtle ${
                      isSelected ? 'bg-active' : index % 2 === 0 ? 'bg-surface' : 'bg-hover/60'
                    }`}
                  >
                    <td className="mono px-3 py-2 text-[11px] text-ink-900">{record.job_id}</td>
                    <td className="px-3 py-2 font-semibold text-ink-900">
                      {displayFileName(record.file_name)}
                    </td>
                    <td className="px-3 py-2">
                      <StatusBadge status={record.status} />
                    </td>
                    <td className="px-3 py-2 text-ink-700">{stageLabel(record.stage)}</td>
                    <td className="px-3 py-2 text-ink-700">
                      {formatPercent((record.progress_percentage ?? 0) / 100, 1)}
                    </td>
                    <td className="px-3 py-2 text-ink-500">{formatDate(record.created_at)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] text-ink-500">
            {selectedRecord
              ? `Selected ${selectedRecord.job_id} · authenticity score: ${
                  selectedRecord.overall_authenticity_score != null
                    ? formatScore(selectedRecord.overall_authenticity_score)
                    : 'unassessed'
                }`
              : 'Select a row to inspect or copy its case UUID.'}
            {copied && <span className="ml-2 font-semibold text-success">Copied.</span>}
          </span>
          <div className="flex gap-2">
            <button className="btn-secondary" disabled={!selectedRecord} onClick={() => void copyId()}>
              <ClipboardCopy className="h-4 w-4" /> Copy Job UUID
            </button>
            <button
              className="btn-primary"
              disabled={!selectedRecord}
              onClick={() =>
                selectedRecord && navigate(`/explain?job=${encodeURIComponent(selectedRecord.job_id)}`)
              }
            >
              <FileSearch className="h-4 w-4" /> Inspect Case
            </button>
          </div>
        </div>
      </ScientificCard>
    </div>
  );
}
