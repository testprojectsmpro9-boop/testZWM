import React, { useEffect, useState } from 'react';
import { Images, CheckCircle2, Cpu, PenLine, Target, RefreshCw, Lock, Rocket } from 'lucide-react';
import { fetchLabelingAnalytics } from '../services/api';

// Block A9: image labeling/training cards and milestone progress. Every number comes
// from /api/admin/analytics/labeling (lifecycle records); missing data shows "Not Available".

const NA = 'Not Available';
const num = (v) => (v === null || v === undefined ? NA : v.toLocaleString());
const when = (iso) => (iso ? new Date(iso).toLocaleString() : null);

const JOB_COLORS = {
  completed: ['#dcfce7', '#15803d'],
  running: ['#e0e7ff', '#4338ca'],
  queued: ['#fef3c7', '#b45309'],
  failed: ['#fee2e2', '#b91c1c'],
};

const Card = ({ icon, label, value, hint, accent, testId }) => (
  <div className="dashboard-card a9-admin-card" data-testid={testId} style={{ borderTop: `3px solid ${accent}` }}>
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: accent }}>
      {icon}
      <span style={{ fontSize: 11, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.5px' }}>{label}</span>
    </div>
    <div className="a9-admin-value" style={{ color: value === NA ? '#9ca3af' : '#38240d' }}>{value}</div>
    <div style={{ fontSize: 12, color: 'var(--color-text-muted)' }}>{hint}</div>
  </div>
);

const Row = ({ label, value, testId }) => (
  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, padding: '7px 0', borderBottom: '1px dashed var(--color-border)' }}>
    <span style={{ color: 'var(--color-text-muted)', fontSize: 13 }}>{label}</span>
    <span data-testid={testId} style={{ fontWeight: 700, color: value === NA ? '#9ca3af' : '#38240d', fontSize: 13, textAlign: 'right' }}>
      {value}
    </span>
  </div>
);

const Stage = ({ icon, title, body, sub, testId }) => (
  <div data-testid={testId} style={{ flex: '1 1 200px', border: '1px solid var(--color-border)', borderRadius: 12, padding: '12px 14px', background: '#fffdf8' }}>
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 800, color: '#38240d', fontSize: 13 }}>
      {icon} {title}
    </div>
    <div style={{ marginTop: 6, fontWeight: 700, color: body === NA || body.startsWith('None') ? '#9ca3af' : '#38240d' }}>{body}</div>
    {sub && <div style={{ fontSize: 12, color: 'var(--color-text-muted)', marginTop: 2 }}>{sub}</div>}
  </div>
);

const LabelingOverview = () => {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      setData(await fetchLabelingAnalytics());
      setError('');
    } catch (err) {
      setError(err.message || 'Labeling analytics could not be loaded.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    const t = setInterval(load, 30000);           // metrics follow uploads, finalization and training
    return () => clearInterval(t);
  }, []);

  if (!data) {
    return (
      <section className="dashboard-card" data-testid="a9-admin-overview" style={{ padding: 22, marginBottom: 24 }}>
        {error ? (
          <div style={{ color: '#b91c1c', fontWeight: 600 }}>
            {error}{' '}
            <button type="button" onClick={load} className="a9-admin-refresh">Retry</button>
          </div>
        ) : (
          <span style={{ color: 'var(--color-text-muted)' }}>Loading labeling analytics…</span>
        )}
      </section>
    );
  }

  const t = data.training;
  const job = data.latest_job;
  const [jobBg, jobFg] = JOB_COLORS[job?.status] || ['#f3f4f6', '#374151'];
  const progressPct = t && t.threshold > 0 ? Math.min(100, Math.round((t.images_since_last_milestone / t.threshold) * 100)) : 0;
  const lastTrained = data.last_trained_milestone;
  const active = data.active_model;

  return (
    <section data-testid="a9-admin-overview" style={{ marginBottom: 24 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 12, flexWrap: 'wrap' }}>
        <h2 className="card-title" style={{ fontSize: 18, fontWeight: 800, color: '#38240d', margin: 0 }}>Image Labeling &amp; Training</h2>
        <button type="button" onClick={load} className="a9-admin-refresh" disabled={loading}>
          <RefreshCw size={14} /> {loading ? 'Refreshing…' : 'Refresh'}
        </button>
      </div>
      {error && <div style={{ color: '#b91c1c', fontSize: 13, marginBottom: 8 }}>Showing the last loaded values: {error}</div>}

      <div className="a9-admin-grid">
        <Card testId="admin-card-total" icon={<Images size={16} />} label="Total Images" accent="#78350f"
              value={num(data.total_images)} hint="All accepted images, all users" />
        <Card testId="admin-card-labeled" icon={<CheckCircle2 size={16} />} label="Labeled Images" accent="#15803d"
              value={num(data.labeled_images)}
              hint={data.awaiting_review_images ? `${data.awaiting_review_images} awaiting admin review` : 'Current label finalized'} />
        <Card testId="admin-card-trained" icon={<Cpu size={16} />} label="Trained Images" accent="#4f46e5"
              value={num(data.trained_images)} hint="In completed training milestones (distinct)" />
        <Card testId="admin-card-not-labeled" icon={<PenLine size={16} />} label="Not Labeled Images" accent="#d97706"
              value={num(data.not_labeled_images)}
              hint={data.unavailable_images ? `${data.unavailable_images} expired/rejected excluded` : 'Uploaded, waiting for a label'} />
        <Card testId="admin-card-required" icon={<Target size={16} />} label="Required for Next Training" accent="#be123c"
              value={num(data.images_required_for_next_training)}
              hint={t ? (t.milestone_reached ? 'Milestone reached — snapshot locks automatically' : `eligible images to reach ${num(t.next_milestone)}`) : NA} />
      </div>

      <div className="dashboard-card" data-testid="a9-training-progress" style={{ padding: 22, marginTop: 16 }}>
        <h3 style={{ margin: '0 0 10px', fontSize: 15, fontWeight: 800, color: '#38240d' }}>Training progress</h3>
        {t ? (
          <>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--color-text-muted)' }}>
              <span>
                {num(t.images_since_last_milestone)} of {num(t.threshold)} eligible images toward milestone {num(t.next_milestone)}
              </span>
              <span>{progressPct}%</span>
            </div>
            <div style={{ height: 10, borderRadius: 6, background: '#f3ead8', overflow: 'hidden', margin: '6px 0 14px' }}>
              <div data-testid="a9-progress-bar" style={{ width: `${progressPct}%`, height: '100%', background: 'linear-gradient(90deg, #d97706, #b45309)' }} />
            </div>
            <div className="a9-progress-rows">
              <div>
                <Row label="Configured threshold (images per milestone)" value={num(t.threshold)} testId="tp-threshold" />
                <Row label="Total training-eligible images" value={num(t.eligible_images)} testId="tp-eligible" />
                <Row label="Last locked milestone" value={t.last_locked_milestone ? num(t.last_locked_milestone) : 'None yet'} testId="tp-last-locked" />
                <Row label="Next training milestone" value={num(t.next_milestone)} testId="tp-next" />
              </div>
              <div>
                <Row label="Accumulated toward next target" value={num(t.images_since_last_milestone)} testId="tp-accumulated" />
                <Row label="Remaining eligible images" value={num(t.remaining_to_next_milestone)} testId="tp-remaining" />
                <Row label="Locked snapshots" value={num(t.snapshot_count)} testId="tp-snapshots" />
                <Row label="Latest training job" testId="tp-job" value={
                  job ? (
                    <span style={{ background: jobBg, color: jobFg, padding: '2px 10px', borderRadius: 999, fontSize: 12 }}>
                      {job.status}{job.milestone ? ` · milestone ${num(job.milestone)}` : ' · manual'}
                    </span>
                  ) : 'No training jobs'
                } />
              </div>
            </div>
          </>
        ) : (
          <p style={{ color: '#9ca3af', margin: 0 }}>Training progress is Not Available.</p>
        )}

        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginTop: 16 }}>
          <Stage testId="stage-locked" icon={<Lock size={14} />} title="Locked milestone"
                 body={t ? (t.last_locked_milestone ? `${num(t.last_locked_milestone)} images` : 'None yet') : NA}
                 sub="Dataset frozen as a cumulative snapshot; not yet proof of training" />
          <Stage testId="stage-trained" icon={<Cpu size={14} />} title="Successfully trained milestone"
                 body={lastTrained ? `${num(lastTrained.milestone)} images (V${lastTrained.version})` : 'None yet'}
                 sub={lastTrained?.completed_at ? `Training job completed ${when(lastTrained.completed_at)}` : 'Only completed training jobs count'} />
          <Stage testId="stage-active" icon={<Rocket size={14} />} title="Activated model"
                 body={active ? `${active.version || 'unnamed'}${active.milestone ? ` (milestone ${num(active.milestone)})` : ''}` : 'None recorded'}
                 sub={active ? (active.source === 'deployment' ? `Active deployment record${active.activated_at ? `, ${when(active.activated_at)}` : ''}` : 'Legacy current model (no deployment record)') : 'No active deployment or current model in the database'} />
        </div>
        {data.legacy_completed_jobs_without_snapshot > 0 && (
          <p style={{ fontSize: 12, color: 'var(--color-text-muted)', marginTop: 10 }}>
            {data.legacy_completed_jobs_without_snapshot} completed legacy training job(s) have no snapshot, so their images cannot be identified and are not counted as trained.
          </p>
        )}
      </div>
    </section>
  );
};

export default LabelingOverview;
