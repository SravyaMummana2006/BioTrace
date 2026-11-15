import type { ReactNode } from 'react';

interface ScientificCardProps {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  className?: string;
  bodyClassName?: string;
  children: ReactNode;
}

export function ScientificCard({
  title,
  subtitle,
  actions,
  className = '',
  bodyClassName = '',
  children,
}: ScientificCardProps) {
  return (
    <section
      className={`flex min-h-0 flex-col rounded-xl border border-border-subtle bg-surface shadow-card ${className}`}
    >
      <header className="flex items-start justify-between gap-4 border-b border-border-subtle px-5 py-3">
        <div>
          <h2 className="text-[13px] font-bold text-ink-900">{title}</h2>
          {subtitle && <p className="mt-0.5 text-[11px] text-ink-500">{subtitle}</p>}
        </div>
        {actions}
      </header>
      <div className={`min-h-0 flex-1 p-4 ${bodyClassName}`}>{children}</div>
    </section>
  );
}
