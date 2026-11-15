import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { StatusBar } from './components/layout/StatusBar';
import { HealthProvider } from './hooks/useHealth';
import { HistoryProvider } from './hooks/useHistory';
import { AuditHistoryView } from './views/AuditHistoryView';
import { DiagnosticsView } from './views/DiagnosticsView';
import { ExplainabilityView } from './views/ExplainabilityView';
import { ForensicStudioView } from './views/ForensicStudioView';

export default function App() {
  return (
    <HealthProvider>
      <HistoryProvider>
        <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <div className="flex h-screen flex-col bg-canvas">
            <Header />
            <div className="flex min-h-0 flex-1">
              <Sidebar />
              <main className="min-w-0 flex-1 overflow-auto">
                <Routes>
                  <Route path="/" element={<ForensicStudioView />} />
                  <Route path="/explain" element={<ExplainabilityView />} />
                  <Route path="/audit" element={<AuditHistoryView />} />
                  <Route path="/diagnostics" element={<DiagnosticsView />} />
                  <Route path="*" element={<Navigate to="/" replace />} />
                </Routes>
              </main>
            </div>
            <StatusBar />
          </div>
        </BrowserRouter>
      </HistoryProvider>
    </HealthProvider>
  );
}
