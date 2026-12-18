import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, CheckCircle2, Loader2, PenTool, RefreshCw, UploadCloud, XCircle } from 'lucide-react';
import { uploadBatchService, UploadBatch, UploadBatchItem } from '../../services/uploadBatchService';
import { sha256File } from '../../utils/sha256';

// Block A7.1 Part 2: uploads a multi-image batch (or resumes one), with per-image
// progress, separate success/failure lists, safe retries and links to labeling.

type EntryStatus =
  | 'queued'
  | 'uploading'
  | 'waiting'
  | 'uploaded'
  | 'failed'
  | 'needs-file'
  | 'expired'
  | 'removed';

interface Entry {
  position: number;
  filename: string;
  size: number;
  sha256: string;
  file?: File;
  previewUrl?: string;
  status: EntryStatus;
  progress: number;
  message?: string;
  imageId?: string | null;
}

export type BatchSource = { kind: 'new'; files: File[] } | { kind: 'resume'; batchId: string };

interface Props {
  source: BatchSource;
  onFinished?: () => void;
  onClose: () => void;
}

const CONCURRENCY = 2;
const MAX_RATE_LIMIT_WAIT_S = 60;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function entryFromItem(item: UploadBatchItem, file?: File): Entry {
  const base = {
    position: item.position,
    filename: item.original_filename,
    size: item.size_bytes,
    sha256: item.sha256,
    file,
    progress: item.state === 'uploaded' ? 1 : 0,
    imageId: item.image_id,
  };
  switch (item.state) {
    case 'uploaded':
      return { ...base, status: 'uploaded' };
    case 'expired':
      return { ...base, status: 'expired', message: 'This image expired after 7 days without labeling.' };
    case 'removed':
      return { ...base, status: 'removed', message: 'This image was deleted.' };
    case 'failed':
      return { ...base, status: 'failed', message: item.error_message || 'Upload failed.' };
    default:
      return { ...base, status: file ? 'queued' : 'needs-file' };
  }
}

const formatSize = (bytes: number) => `${(bytes / (1024 * 1024)).toFixed(2)} MB`;

export const BatchUploadPanel: React.FC<Props> = ({ source, onFinished, onClose }) => {
  const navigate = useNavigate();
  const [batch, setBatch] = useState<UploadBatch | null>(null);
  const [entries, setEntries] = useState<Entry[]>([]);
  const [phase, setPhase] = useState<'preparing' | 'ready' | 'error'>('preparing');
  const [fatal, setFatal] = useState<string | null>(null);
  const [unmatched, setUnmatched] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const entriesRef = useRef<Entry[]>([]);
  const batchIdRef = useRef<string | null>(null);
  const runningRef = useRef(false);
  const mountedRef = useRef(true);
  const reselectRef = useRef<HTMLInputElement>(null);
  // StrictMode runs effects twice in development: start only once, and keep one
  // idempotency key so even a repeated create returns the same batch.
  const startedRef = useRef(false);
  const batchKeyRef = useRef(uploadBatchService.newBatchKey());

  const commit = (next: Entry[]) => {
    entriesRef.current = next;
    if (mountedRef.current) setEntries(next);
  };
  const update = (position: number, patch: Partial<Entry>) =>
    commit(entriesRef.current.map((e) => (e.position === position ? { ...e, ...patch } : e)));

  const withPreview = (e: Entry): Entry =>
    e.file && !e.previewUrl ? { ...e, previewUrl: URL.createObjectURL(e.file) } : e;

  // Server state is authoritative; local File objects (and previews) are kept.
  const syncFromServer = useCallback(async () => {
    if (!batchIdRef.current) return;
    try {
      const fresh = await uploadBatchService.getBatch(batchIdRef.current);
      if (!mountedRef.current) return;
      setBatch(fresh);
      const local = new Map(entriesRef.current.map((e) => [e.position, e]));
      commit(
        (fresh.items || []).map((item) => {
          const prev = local.get(item.position);
          const next = { ...entryFromItem(item, prev?.file), previewUrl: prev?.previewUrl };
          // keep a client-side failure message (e.g. network) the server could not record
          if (prev?.status === 'failed' && next.status !== 'uploaded' && prev.message) {
            return { ...next, status: 'failed' as EntryStatus, message: prev.message };
          }
          return next;
        })
      );
    } catch {
      /* keep the local view; the next action retries */
    }
  }, []);

  const uploadOne = async (entry: Entry) => {
    const batchId = batchIdRef.current;
    if (!batchId || !entry.file) return;
    update(entry.position, { status: 'uploading', progress: 0, message: undefined });
    for (;;) {
      const res = await uploadBatchService.uploadToBatch(batchId, entry.position, entry.file, (p) =>
        update(entry.position, { progress: p })
      );
      if (res.ok) {
        update(entry.position, { status: 'uploaded', progress: 1, imageId: res.imageId, message: undefined });
        return;
      }
      if (res.status === 429) {
        const wait = Math.min(res.retryAfterSeconds ?? 10, MAX_RATE_LIMIT_WAIT_S);
        update(entry.position, { status: 'waiting', message: `Upload limit reached. Retrying in ${wait} s…` });
        await sleep(wait * 1000);
        if (!mountedRef.current) return;
        update(entry.position, { status: 'uploading', progress: 0, message: undefined });
        continue;
      }
      update(entry.position, { status: 'failed', progress: 0, message: res.message });
      return;
    }
  };

  const runQueue = useCallback(async () => {
    if (runningRef.current) return;
    runningRef.current = true;
    setBusy(true);
    try {
      const worker = async () => {
        for (;;) {
          if (!mountedRef.current) return;
          const next = entriesRef.current.find((e) => e.status === 'queued' && e.file);
          if (!next) return;
          update(next.position, { status: 'uploading' });          // claim before awaiting
          await uploadOne(next);
        }
      };
      await Promise.all(Array.from({ length: CONCURRENCY }, worker));
      await syncFromServer();
      onFinished?.();
    } finally {
      runningRef.current = false;
      if (mountedRef.current) setBusy(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [syncFromServer, onFinished]);

  // Start a new batch, or load one to resume.
  useEffect(() => {
    mountedRef.current = true;
    const cleanup = () => {
      mountedRef.current = false;
      entriesRef.current.forEach((e) => e.previewUrl && URL.revokeObjectURL(e.previewUrl));
    };
    if (startedRef.current) return cleanup;
    startedRef.current = true;
    (async () => {
      try {
        if (source.kind === 'new') {
          const hashes: string[] = [];
          for (const f of source.files) hashes.push(await sha256File(f));
          const created = await uploadBatchService.createBatch(
            batchKeyRef.current,
            source.files.map((f, i) => ({ position: i, sha256: hashes[i], filename: f.name, size_bytes: f.size }))
          );
          if (!mountedRef.current) return;
          batchIdRef.current = created.batch_id;
          setBatch(created);
          commit((created.items || []).map((item) => withPreview(entryFromItem(item, source.files[item.position]))));
          setPhase('ready');
          runQueue();
        } else {
          const loaded = await uploadBatchService.getBatch(source.batchId);
          if (!mountedRef.current) return;
          batchIdRef.current = loaded.batch_id;
          setBatch(loaded);
          commit((loaded.items || []).map((item) => entryFromItem(item)));
          setPhase('ready');
        }
      } catch (err: any) {
        if (!mountedRef.current) return;
        setFatal(err?.message || 'Could not start the batch upload.');
        setPhase('error');
      }
    })();
    return cleanup;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const retry = (positions: number[]) => {
    const missingFile = positions.some((p) => !entriesRef.current.find((e) => e.position === p)?.file);
    commit(
      entriesRef.current.map((e) =>
        positions.includes(e.position) && e.file ? { ...e, status: 'queued', progress: 0, message: undefined } : e
      )
    );
    if (missingFile) reselectRef.current?.click();
    runQueue();
  };

  // Re-selected files are matched to positions by SHA-256; identical content fills
  // every position that registered it.
  const handleReselect = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const notMatched: string[] = [];
    let next = [...entriesRef.current];
    for (const file of Array.from(files)) {
      const sha = await sha256File(file);
      let matched = false;
      next = next.map((e) => {
        if (!e.file && e.sha256 === sha && (e.status === 'needs-file' || e.status === 'failed')) {
          matched = true;
          return withPreview({ ...e, file, status: 'queued', progress: 0, message: undefined });
        }
        return e;
      });
      if (!matched) notMatched.push(file.name);
    }
    commit(next);
    setUnmatched(notMatched);
    if (reselectRef.current) reselectRef.current.value = '';
    runQueue();
  };

  const discard = async () => {
    if (batchIdRef.current) {
      try {
        await uploadBatchService.closeBatch(batchIdRef.current);
      } catch {
        /* closing is best effort; the batch also expires on its own */
      }
    }
    onClose();
  };

  const openForLabeling = (imageId?: string | null) => {
    // Block A8: with the batch id the annotation page labels the whole batch in order.
    if (imageId) navigate('/dashboard/annotate', { state: { imageId, batchId: batchIdRef.current } });
  };

  const uploaded = entries.filter((e) => e.status === 'uploaded');
  const failed = entries.filter((e) => e.status === 'failed');
  const inProgress = entries.filter((e) => ['queued', 'uploading', 'waiting', 'needs-file'].includes(e.status));
  const unavailable = entries.filter((e) => e.status === 'expired' || e.status === 'removed');
  const needsFile = entries.filter((e) => !e.file && (e.status === 'needs-file' || e.status === 'failed'));
  const total = entries.length || batch?.expected_count || (source.kind === 'new' ? source.files.length : 0);
  const doneFraction = total ? uploaded.length / total : 0;

  const card: React.CSSProperties = {
    background: '#ffffff', borderRadius: 'var(--radius-lg)', padding: '24px', border: '1px solid #edf5ed',
    boxShadow: 'var(--shadow-sm)', display: 'flex', flexDirection: 'column', gap: '18px', width: '100%',
  };
  const btn = (primary = false): React.CSSProperties => ({
    display: 'inline-flex', alignItems: 'center', gap: '6px', padding: '8px 14px', borderRadius: '20px',
    border: primary ? 'none' : '1.5px solid #cbd5e1', background: primary ? '#16a34a' : '#f1f5f9',
    color: primary ? '#ffffff' : '#334155', fontWeight: 600, fontSize: '0.85rem', cursor: 'pointer',
  });

  const row = (e: Entry, extra?: React.ReactNode) => (
    <div
      key={e.position}
      data-testid={`batch-item-${e.position}`}
      data-state={e.status}
      style={{ display: 'flex', alignItems: 'center', gap: '12px', padding: '10px 12px', borderRadius: '10px',
               background: '#f8fafc', border: '1px solid #edf2f7' }}
    >
      <div style={{ width: 44, height: 44, borderRadius: 8, overflow: 'hidden', background: '#e2e8f0', flexShrink: 0 }}>
        {e.previewUrl && <img src={e.previewUrl} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />}
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontWeight: 600, color: 'var(--neutral-800)', fontSize: '0.9rem', overflow: 'hidden',
                      textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          #{e.position + 1} · {e.filename}
        </div>
        <div style={{ fontSize: '0.78rem', color: e.status === 'failed' ? '#dc2626' : 'var(--neutral-500)' }}>
          {e.message ||
            {
              queued: 'Waiting to upload',
              uploading: `Uploading… ${Math.round(e.progress * 100)}%`,
              waiting: 'Waiting',
              uploaded: `Uploaded · ${formatSize(e.size)}`,
              failed: 'Upload failed',
              'needs-file': 'Select this file again to continue',
              expired: 'Expired',
              removed: 'Removed',
            }[e.status]}
        </div>
        {(e.status === 'uploading' || e.status === 'waiting') && (
          <div style={{ height: 4, background: '#e2e8f0', borderRadius: 2, marginTop: 6 }}>
            <div style={{ width: `${Math.round(e.progress * 100)}%`, height: '100%', background: '#16a34a',
                          borderRadius: 2, transition: 'width 0.2s' }} />
          </div>
        )}
      </div>
      {extra}
    </div>
  );

  return (
    <div style={card} data-testid="batch-panel" data-batch-id={batch?.batch_id || ''}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
        <h3 style={{ margin: 0, fontSize: '1.15rem', fontWeight: 700, color: 'var(--neutral-800)' }}>
          {source.kind === 'resume' ? 'Resume batch upload' : 'Batch upload'}
        </h3>
        <span data-testid="batch-summary" style={{ fontSize: '0.9rem', color: 'var(--neutral-600)', fontWeight: 600 }}>
          {uploaded.length} of {total} uploaded{failed.length ? ` · ${failed.length} failed` : ''}
        </span>
      </div>

      <div style={{ height: 8, background: '#e2e8f0', borderRadius: 4 }}>
        <div style={{ width: `${Math.round(doneFraction * 100)}%`, height: '100%', background: '#16a34a',
                      borderRadius: 4, transition: 'width 0.3s' }} />
      </div>

      {phase === 'preparing' && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--neutral-600)' }}>
          <Loader2 size={18} className="spin" /> Preparing {total} images…
        </div>
      )}

      {phase === 'error' && (
        <div role="alert" style={{ display: 'flex', gap: 8, color: '#dc2626', alignItems: 'center' }}>
          <AlertCircle size={18} /> {fatal}
        </div>
      )}

      <input
        ref={reselectRef}
        type="file"
        multiple
        accept="image/png,image/jpeg,image/jpg,image/webp"
        style={{ display: 'none' }}
        data-testid="batch-reselect-input"
        onChange={(e) => handleReselect(e.target.files)}
      />

      {phase === 'ready' && needsFile.length > 0 && (
        <div style={{ padding: '12px 14px', borderRadius: 10, background: '#fffbeb', border: '1px solid #fde68a',
                      display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
          <span style={{ fontSize: '0.88rem', color: '#92400e' }}>
            {needsFile.length} image{needsFile.length === 1 ? '' : 's'} still need{needsFile.length === 1 ? 's' : ''} its
            file. Select the same files again; they are matched automatically.
          </span>
          <button type="button" style={btn(true)} onClick={() => reselectRef.current?.click()}>
            <UploadCloud size={16} /> Select files
          </button>
        </div>
      )}
      {unmatched.length > 0 && (
        <div data-testid="batch-unmatched" style={{ fontSize: '0.82rem', color: '#b45309' }}>
          Not part of this batch: {unmatched.join(', ')}
        </div>
      )}

      {inProgress.length > 0 && (
        <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <h4 style={{ margin: 0, fontSize: '0.95rem', color: 'var(--neutral-700)' }}>In progress ({inProgress.length})</h4>
          {inProgress.map((e) => row(e))}
        </section>
      )}

      {failed.length > 0 && (
        <section data-testid="batch-failed" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h4 style={{ margin: 0, fontSize: '0.95rem', color: '#b91c1c', display: 'flex', gap: 6, alignItems: 'center' }}>
              <XCircle size={16} /> Failed ({failed.length})
            </h4>
            <button type="button" style={btn()} disabled={busy} onClick={() => retry(failed.map((e) => e.position))}>
              <RefreshCw size={14} /> Retry all failed
            </button>
          </div>
          {failed.map((e) =>
            row(e,
              <button type="button" style={btn()} disabled={busy} onClick={() => retry([e.position])}>
                <RefreshCw size={14} /> Retry
              </button>)
          )}
        </section>
      )}

      {uploaded.length > 0 && (
        <section data-testid="batch-uploaded" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <h4 style={{ margin: 0, fontSize: '0.95rem', color: '#15803d', display: 'flex', gap: 6, alignItems: 'center' }}>
            <CheckCircle2 size={16} /> Uploaded ({uploaded.length})
          </h4>
          {uploaded.map((e) =>
            row(e,
              <button type="button" style={btn(true)} onClick={() => openForLabeling(e.imageId)}>
                <PenTool size={14} /> Open for labeling
              </button>)
          )}
        </section>
      )}

      {unavailable.length > 0 && (
        <section style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <h4 style={{ margin: 0, fontSize: '0.95rem', color: 'var(--neutral-600)' }}>No longer available ({unavailable.length})</h4>
          {unavailable.map((e) => row(e))}
        </section>
      )}

      <div style={{ display: 'flex', gap: 10, justifyContent: 'flex-end', flexWrap: 'wrap' }}>
        {batch?.status === 'open' && uploaded.length < total && (
          <button type="button" style={btn()} disabled={busy} onClick={discard}>
            Discard remaining
          </button>
        )}
        <button type="button" style={btn(true)} disabled={busy} onClick={onClose}>
          {busy ? 'Uploading…' : 'Done'}
        </button>
      </div>
    </div>
  );
};
