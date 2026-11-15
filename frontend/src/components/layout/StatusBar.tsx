import { useHealth } from '../../hooks/useHealth';

export function StatusBar() {
  const { health, error } = useHealth();
  const apiBase = import.meta.env.VITE_API_BASE || window.location.origin;

  return (
    <footer className="flex items-center justify-between border-t border-border-subtle bg-surface px-5 py-1.5 text-[10px] text-ink-500">
      <span>
        System: BIOTrace Workstation Ready · Protocol C frozen manifest · History stored locally
      </span>
      <span className="flex items-center gap-4">
        {error && <span className="font-semibold text-alert">Engine: unreachable</span>}
        {health && <span>Uptime: {Math.round(health.uptime_seconds)}s</span>}
        <span>AI Engine: {apiBase}</span>
      </span>
    </footer>
  );
}
