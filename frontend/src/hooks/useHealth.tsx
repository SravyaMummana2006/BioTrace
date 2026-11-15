import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { api } from '../api/client';
import type { HealthStatus } from '../api/types';

interface HealthContextValue {
  health: HealthStatus | null;
  online: boolean;
  latencyMs: number | null;
  lastChecked: Date | null;
  error: string | null;
  refresh: () => Promise<void>;
}

const HealthContext = createContext<HealthContextValue | null>(null);

export function HealthProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [online, setOnline] = useState(false);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false);

  const refresh = useCallback(async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    const start = performance.now();
    try {
      const next = await api.getHealth();
      setHealth(next);
      setOnline(true);
      setError(null);
      setLatencyMs(Math.round(performance.now() - start));
    } catch (err) {
      setOnline(false);
      setHealth(null);
      setLatencyMs(null);
      setError(err instanceof Error ? err.message : 'Engine unreachable');
    } finally {
      inFlight.current = false;
      setLastChecked(new Date());
    }
  }, []);

  useEffect(() => {
    void refresh();
    const id = window.setInterval(() => void refresh(), 3000);
    return () => window.clearInterval(id);
  }, [refresh]);

  return (
    <HealthContext.Provider value={{ health, online, latencyMs, lastChecked, error, refresh }}>
      {children}
    </HealthContext.Provider>
  );
}

export function useHealth(): HealthContextValue {
  const context = useContext(HealthContext);
  if (!context) {
    throw new Error('useHealth must be used within a HealthProvider');
  }
  return context;
}
