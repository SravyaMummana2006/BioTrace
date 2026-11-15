import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { MetricBadge } from '../components/MetricBadge';
import { ModelStatusCard } from '../components/ModelStatusCard';
import { ProgressStepper } from '../components/ProgressStepper';
import { StatusBadge } from '../components/StatusBadge';
import { VerdictBanner } from '../components/VerdictBanner';

describe('StatusBadge', () => {
  it('renders the job status label', () => {
    render(<StatusBadge status="COMPLETED" />);
    expect(screen.getByText('COMPLETED')).toBeInTheDocument();
  });
});

describe('VerdictBanner', () => {
  it('renders label and notice', () => {
    render(<VerdictBanner label="INCONCLUSIVE" tone="warning" notice="Models disagree" />);
    expect(screen.getByText('INCONCLUSIVE')).toBeInTheDocument();
    expect(screen.getByText('Models disagree')).toBeInTheDocument();
  });
});

describe('MetricBadge', () => {
  it('shows label and value', () => {
    render(<MetricBadge label="Duration" value="1.25s" />);
    expect(screen.getByText('Duration')).toBeInTheDocument();
    expect(screen.getByText('1.25s')).toBeInTheDocument();
  });
});

describe('ModelStatusCard', () => {
  it('renders FAKE with score', () => {
    render(<ModelStatusCard title="Visual" available prediction="FAKE" fakeScore={0.812} threshold={0.5} />);
    expect(screen.getByText('FAKE (0.812)')).toBeInTheDocument();
  });

  it('renders unavailable state', () => {
    render(<ModelStatusCard title="Fusion" available={false} unavailableReason="Status: UNAVAILABLE" />);
    expect(screen.getByText('UNAVAILABLE')).toBeInTheDocument();
  });
});

describe('ProgressStepper', () => {
  it('renders all pipeline stages', () => {
    render(<ProgressStepper stage="FUSING_EVIDENCE" />);
    expect(screen.getByText('4. EVIDENCE FUSION')).toBeInTheDocument();
    expect(screen.getByText('1. INGESTION')).toBeInTheDocument();
  });
});
