import { Activity, FileSearch, History, Microscope } from 'lucide-react';
import { NavLink } from 'react-router-dom';

const NAV_ITEMS = [
  { to: '/', label: 'Forensic Studio', icon: Microscope, end: true },
  { to: '/explain', label: 'Explainability & Reports', icon: FileSearch, end: false },
  { to: '/audit', label: 'Audit Trail & History', icon: History, end: false },
  { to: '/diagnostics', label: 'Engine Diagnostics', icon: Activity, end: false },
];

export function Sidebar() {
  return (
    <aside className="flex w-60 shrink-0 flex-col border-r border-border-subtle bg-panel px-3 py-4">
      <div className="px-2 text-[10px] font-semibold tracking-wide text-ink-400">
        NAVIGATION CONSOLE
      </div>

      <nav className="mt-3 flex flex-col gap-1">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              `flex items-center gap-2.5 rounded-md border-l-[3px] px-3 py-2 text-[13px] transition-colors ${
                isActive
                  ? 'border-teal bg-teal-light font-bold text-teal'
                  : 'border-transparent text-ink-700 hover:bg-hover'
              }`
            }
          >
            <Icon className="h-4 w-4" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="mt-auto rounded-lg border border-border-subtle bg-surface px-3 py-2.5">
        <div className="text-[10px] font-semibold tracking-wide text-ink-500">WORKSPACE STATUS</div>
        <div className="mono mt-1 text-[10px] text-ink-700">Web Forensic Client</div>
        <div className="mt-0.5 text-[10px] font-semibold text-success">
          Bipartite Graph: Leakage-Free
        </div>
      </div>
    </aside>
  );
}
