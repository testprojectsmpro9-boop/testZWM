import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { userService, PendingImage } from '../../services/userService';
import { openForLabeling } from '../../utils/labelingNav';

// Block A9: the logged-in user's images that still need a finalized label.
const PAGE = 20;

const btn: React.CSSProperties = {
  padding: '7px 14px',
  borderRadius: 8,
  border: 'none',
  background: 'linear-gradient(135deg, #16a34a 0%, #15803d 100%)',
  color: '#ffffff',
  fontWeight: 600,
  fontSize: '0.85rem',
  cursor: 'pointer',
  whiteSpace: 'nowrap',
};

export const PendingImagesPanel: React.FC<{ onClose: () => void }> = ({ onClose }) => {
  const navigate = useNavigate();
  const [images, setImages] = useState<PendingImage[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async (offset: number) => {
    setLoading(true);
    setError(null);
    try {
      const page = await userService.getPendingImages(PAGE, offset);
      setTotal(page.total);
      setImages((prev) => (offset === 0 ? page.images : [...prev, ...page.images]));
    } catch (err: any) {
      setError(err.message || 'Pending images could not be loaded.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(0);
  }, []);

  return (
    <section
      data-testid="pending-images-panel"
      style={{ backgroundColor: '#ffffff', borderRadius: 16, border: '1px solid #e5e7eb', padding: '20px', marginTop: 24 }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
        <div>
          <h2 style={{ fontSize: '1.15rem', fontWeight: 700, color: '#166534', margin: 0 }}>Images waiting for labels</h2>
          <p style={{ color: '#6b7280', fontSize: '0.85rem', margin: '4px 0 0' }}>
            Batch images open in the batch labeling queue; single uploads open in the editor.
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          style={{ background: 'none', border: '1px solid #d1d5db', borderRadius: 8, padding: '6px 12px', cursor: 'pointer', color: '#374151' }}
        >
          Close
        </button>
      </div>

      {error ? (
        <div style={{ color: '#b91c1c', fontWeight: 600 }}>
          {error}{' '}
          <button type="button" onClick={() => load(0)} style={{ ...btn, marginLeft: 8 }}>
            Retry
          </button>
        </div>
      ) : !loading && images.length === 0 ? (
        <p data-testid="pending-empty" style={{ color: '#6b7280', margin: 0 }}>
          Nothing to label — every uploaded image has a finalized label.
        </p>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {images.map((img) => (
            <div
              key={img.image_id}
              data-testid={`pending-${img.image_id}`}
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 12,
                flexWrap: 'wrap',
                padding: '10px 12px',
                borderRadius: 10,
                border: '1px solid #f3f4f6',
                background: '#f9fafb',
              }}
            >
              <div style={{ minWidth: 0, flex: '1 1 220px' }}>
                <div style={{ fontWeight: 600, color: '#111827', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {img.filename}
                </div>
                <div style={{ fontSize: '0.8rem', color: '#6b7280' }}>
                  {img.uploaded_at ? new Date(img.uploaded_at).toLocaleString() : 'N/A'} ·{' '}
                  {img.label_state === 'in_progress' ? `In progress (${img.annotation_count} saved)` : 'Not labeled'} ·{' '}
                  {img.batch_id ? 'Batch upload' : 'Single upload'}
                </div>
              </div>
              <button type="button" style={btn} onClick={() => openForLabeling(navigate, img, '/dashboard?view=pending')}>
                Open for Labeling
              </button>
            </div>
          ))}
          {loading && <p style={{ color: '#6b7280', margin: 0 }}>Loading…</p>}
          {!loading && images.length < total && (
            <button
              type="button"
              onClick={() => load(images.length)}
              style={{ ...btn, background: '#f0fdf4', color: '#166534', border: '1px solid #bbf7d0', alignSelf: 'center' }}
            >
              Show more ({total - images.length} more)
            </button>
          )}
        </div>
      )}
    </section>
  );
};
