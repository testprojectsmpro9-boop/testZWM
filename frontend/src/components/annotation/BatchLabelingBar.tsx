import React, { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Check, Loader2 } from 'lucide-react';
import { fetchImageObjectUrl } from '../../services/api';
import { BatchLabeling, LabelState } from '../../services/uploadBatchService';

// Block A8: queue of a batch's images on the annotation page. Status always comes
// from the server summary; the current image is only highlighted.

const STATE_TEXT: Record<LabelState, string> = {
  pending: 'Pending',
  in_progress: 'In Progress',
  labeled: 'Labeled',
  unavailable: 'Unavailable',
};

const STATE_COLOR: Record<LabelState, string> = {
  pending: '#94a3b8',
  in_progress: '#f59e0b',
  labeled: '#22c55e',
  unavailable: '#ef4444',
};

/** Thumbnails through the authenticated file endpoint, fetched once per image id. */
export function useBatchThumbnails(labeling: BatchLabeling | null): Record<string, string> {
  const [thumbs, setThumbs] = useState<Record<string, string>>({});
  const requested = useRef(new Set<string>());
  const urls = useRef<string[]>([]);

  useEffect(() => {
    if (!labeling) return;
    for (const item of labeling.items) {
      const id = item.image_id;
      if (!id || item.label_state === 'unavailable' || requested.current.has(id)) continue;
      requested.current.add(id);
      fetchImageObjectUrl(id)
        .then((url) => {
          urls.current.push(url);
          setThumbs((prev) => ({ ...prev, [id]: url }));
        })
        .catch(() => requested.current.delete(id));
    }
  }, [labeling]);

  useEffect(() => () => urls.current.forEach((u) => URL.revokeObjectURL(u)), []);
  return thumbs;
}

interface Props {
  labeling: BatchLabeling | null;
  error: string | null;
  thumbs: Record<string, string>;
  currentImageId?: string;
  saving: boolean;
  readOnly: boolean;
  onSelect: (imageId: string) => void;
  onPrevious: () => void;
  onAdvance: () => void;
}

const navBtn = (enabled: boolean, primary = false): React.CSSProperties => ({
  display: 'flex',
  alignItems: 'center',
  gap: 6,
  padding: '8px 16px',
  borderRadius: 10,
  border: primary ? 'none' : '1px solid rgba(255,255,255,0.12)',
  background: primary ? (enabled ? 'linear-gradient(135deg, #10b981 0%, #059669 100%)' : 'rgba(51,65,85,0.6)') : 'rgba(51,65,85,0.5)',
  color: '#fff',
  fontWeight: 700,
  fontSize: '0.85rem',
  cursor: enabled ? 'pointer' : 'not-allowed',
  opacity: enabled ? 1 : 0.55,
  whiteSpace: 'nowrap',
  flexShrink: 0,
});

export const BatchLabelingBar: React.FC<Props> = ({
  labeling, error, thumbs, currentImageId, saving, readOnly, onSelect, onPrevious, onAdvance,
}) => {
  const labelable = labeling ? labeling.items.filter((i) => i.label_state !== 'unavailable' && i.image_id) : [];
  const index = labelable.findIndex((i) => i.image_id === currentImageId);
  const isLast = index === labelable.length - 1;
  const advanceText = readOnly ? (isLast ? 'Finish' : 'Next') : isLast ? 'Save & Finish' : 'Save & Next';

  return (
    <div
      data-testid="batch-labeling-bar"
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 12,
        padding: '8px 16px',
        backgroundColor: 'rgba(15, 23, 42, 0.92)',
        borderBottom: '1px solid rgba(255,255,255,0.08)',
        flexShrink: 0,
        zIndex: 45,
        minHeight: 84,
      }}
    >
      <button type="button" style={navBtn(index > 0 && !saving)} disabled={index <= 0 || saving} onClick={onPrevious}>
        <ChevronLeft size={16} /> Previous
      </button>

      <div data-testid="labeling-position" style={{ color: '#e2e8f0', fontWeight: 700, fontSize: '0.85rem', whiteSpace: 'nowrap' }}>
        {error
          ? error
          : !labeling
            ? 'Loading batch…'
            : index >= 0
              ? `Image ${index + 1} of ${labelable.length}`
              : `${labeling.labeled_count} of ${labeling.labelable_count} labeled`}
      </div>

      <div style={{ display: 'flex', gap: 8, overflowX: 'auto', flex: 1, padding: '2px 0' }}>
        {labeling?.items.map((item) => {
          const current = !!item.image_id && item.image_id === currentImageId;
          const selectable = item.label_state !== 'unavailable' && !!item.image_id && !saving;
          const text = STATE_TEXT[item.label_state] + (item.awaiting_review ? ' · awaiting review' : '');
          return (
            <button
              key={item.position}
              type="button"
              data-testid={`queue-item-${item.position}`}
              data-state={item.label_state}
              data-current={current ? 'true' : 'false'}
              title={`${item.original_filename}: ${text}`}
              disabled={!selectable || current}
              onClick={() => item.image_id && onSelect(item.image_id)}
              style={{
                width: 92,
                flexShrink: 0,
                padding: 3,
                borderRadius: 8,
                border: current ? '2px solid #a855f7' : '1px solid rgba(255,255,255,0.12)',
                background: current ? 'rgba(168,85,247,0.18)' : 'rgba(30,41,59,0.8)',
                cursor: selectable && !current ? 'pointer' : 'default',
                opacity: item.label_state === 'unavailable' ? 0.55 : 1,
                color: '#e2e8f0',
                textAlign: 'left',
              }}
            >
              <div style={{ height: 46, borderRadius: 5, overflow: 'hidden', background: '#0f172a', position: 'relative' }}>
                {item.image_id && thumbs[item.image_id] && (
                  <img src={thumbs[item.image_id]} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                )}
                {item.label_state === 'labeled' && (
                  <span style={{ position: 'absolute', top: 2, right: 2, background: '#22c55e', borderRadius: 10, padding: 1, display: 'flex' }}>
                    <Check size={11} color="#fff" />
                  </span>
                )}
              </div>
              <div style={{ fontSize: '0.68rem', marginTop: 3, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {item.position + 1}. {item.original_filename}
              </div>
              <div style={{ fontSize: '0.66rem', fontWeight: 700, color: STATE_COLOR[item.label_state] }}>{text}</div>
            </button>
          );
        })}
      </div>

      <button
        type="button"
        data-testid="labeling-advance"
        style={navBtn(index >= 0 && !saving, true)}
        disabled={index < 0 || saving}
        onClick={onAdvance}
      >
        {saving ? <Loader2 size={16} className="animate-spin" /> : null}
        {saving ? 'Saving...' : advanceText}
        {!saving && !(isLast && !readOnly) && <ChevronRight size={16} />}
      </button>
    </div>
  );
};
