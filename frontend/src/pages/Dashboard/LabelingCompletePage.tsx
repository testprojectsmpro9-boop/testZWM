import React, { useEffect, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { CheckCircle2, Loader2 } from 'lucide-react';
import { Button } from '../../components/common/Button';
import { uploadBatchService, BatchLabeling } from '../../services/uploadBatchService';

// Block A8: shown after a batch is fully labeled. The count and the completion itself
// are confirmed by the server; an unfinished batch never shows the thank-you message.
export const LabelingCompletePage: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const { batchId } = (location.state || {}) as { batchId?: string };
  const [summary, setSummary] = useState<BatchLabeling | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!batchId) {
      navigate('/dashboard/upload', { replace: true });
      return;
    }
    uploadBatchService
      .getLabeling(batchId)
      .then(setSummary)
      .catch((err) => setError(err.message || 'This batch could not be loaded.'));
  }, [batchId, navigate]);

  const card: React.CSSProperties = {
    maxWidth: 640,
    margin: '40px auto',
    background: '#ffffff',
    border: '1px solid #e2e8f0',
    borderRadius: 'var(--radius-lg)',
    padding: '36px 32px',
    textAlign: 'center',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    gap: 16,
  };

  const primary: React.CSSProperties = {
    background: 'linear-gradient(135deg, #16a34a 0%, #15803d 100%)',
    color: '#ffffff',
    border: 'none',
  };
  const secondary: React.CSSProperties = { background: '#f1f5f9', color: '#166534', border: '1px solid #bbf7d0' };

  if (error) {
    return (
      <div style={card} data-testid="labeling-complete-error">
        <p style={{ color: '#b91c1c', fontWeight: 600 }}>{error}</p>
        <Button variant="primary" style={primary} onClick={() => navigate('/dashboard/upload')}>Back to Upload</Button>
      </div>
    );
  }
  if (!summary) {
    return (
      <div style={card}>
        <Loader2 size={28} className="animate-spin" />
      </div>
    );
  }
  if (!summary.labeling_complete) {
    const left = summary.labelable_count - summary.labeled_count;
    return (
      <div style={card} data-testid="labeling-incomplete">
        <h2 style={{ margin: 0 }}>Labeling not finished yet</h2>
        <p style={{ color: '#475569', margin: 0 }}>
          {summary.labeled_count} of {summary.labelable_count} images are labeled
          {left > 0 ? `; ${left} still need${left === 1 ? 's' : ''} a label.` : '.'}
        </p>
        {summary.first_pending_image_id && (
          <Button
            variant="primary"
            style={primary}
            onClick={() =>
              navigate('/dashboard/annotate', { state: { imageId: summary.first_pending_image_id, batchId } })
            }
          >
            Continue labeling
          </Button>
        )}
      </div>
    );
  }

  const unavailable = summary.items.length - summary.labelable_count;
  return (
    <div style={card} data-testid="labeling-complete">
      <CheckCircle2 size={56} color="#16a34a" />
      <h2 style={{ margin: 0 }}>Labeling complete</h2>
      <p style={{ color: '#334155', fontSize: '1.02rem', lineHeight: 1.6, margin: 0 }}>
        Thank you for labeling the images. Your contribution has been successfully saved and will help improve the
        Zero Waste Management dataset and AI model.
      </p>
      <p data-testid="labeled-count" style={{ color: '#166534', fontWeight: 700, margin: 0 }}>
        {summary.labeled_count} {summary.labeled_count === 1 ? 'image' : 'images'} labeled successfully.
      </p>
      {unavailable > 0 && (
        <p style={{ color: '#64748b', fontSize: '0.88rem', margin: 0 }}>
          {unavailable} {unavailable === 1 ? 'image was' : 'images were'} not available for labeling (failed, removed
          or expired uploads).
        </p>
      )}
      <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', justifyContent: 'center', marginTop: 8 }}>
        <Button variant="secondary" style={secondary} onClick={() => navigate('/dashboard')}>Back to Dashboard</Button>
        <Button variant="primary" style={primary} onClick={() => navigate('/dashboard/upload')}>Upload More Images</Button>
      </div>
    </div>
  );
};

export default LabelingCompletePage;
