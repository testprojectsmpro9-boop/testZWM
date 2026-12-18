import { API_BASE, request } from './api';

// Block A7.1 Part 2: persistent multi-image upload batches. The server is the source
// of truth (owner, order, per-image state); the browser only holds the File objects.

export type BatchItemState = 'pending' | 'uploaded' | 'failed' | 'expired' | 'removed';

export interface UploadBatchItem {
  position: number;
  state: BatchItemState;
  original_filename: string;
  size_bytes: number;
  sha256: string;
  image_id: string | null;
  image_status: string | null;
  error_code: string | null;
  error_message: string | null;
  attempt_count: number;
  last_attempt_at: string | null;
}

export interface UploadBatch {
  batch_id: string;
  client_batch_key: string;
  status: 'open' | 'completed' | 'abandoned';
  expected_count: number;
  counts: Record<BatchItemState, number>;
  created_at: string;
  updated_at: string;
  closed_at: string | null;
  expires_at: string;
  items?: UploadBatchItem[];
  labeling?: { labelable_count: number; labeled_count: number; first_pending_image_id: string | null };
}

// Block A8: label progress of a batch, always recomputed by the server.
export type LabelState = 'pending' | 'in_progress' | 'labeled' | 'unavailable';

export interface LabelingItem {
  position: number;
  image_id: string | null;
  original_filename: string;
  upload_state: BatchItemState;
  label_state: LabelState;
  annotation_count: number;
  awaiting_review: boolean;
}

export interface BatchLabeling {
  batch_id: string;
  status: UploadBatch['status'];
  expected_count: number;
  created_at: string;
  labelable_count: number;
  labeled_count: number;
  first_pending_image_id: string | null;
  labeling_complete: boolean;
  items: LabelingItem[];
}

export interface SavedAnnotation {
  annotation_id: string;
  category_id: number | null;
  annotation_type: string | null;
  label_data_json: any;
  ai_generated: boolean;
  image_width: number | null;
  image_height: number | null;
}

export interface NewBatchItem {
  position: number;
  sha256: string;
  filename: string;
  size_bytes: number;
}

export interface UploadAttempt {
  ok: boolean;
  status: number;            // 0 = network error / no response
  imageId?: string;
  message: string;
  retryAfterSeconds?: number;
  timedOut?: boolean;
}

const UPLOAD_TIMEOUT_MS = 120_000;

const newBatchKey = (): string =>
  globalThis.crypto?.randomUUID?.().replace(/-/g, '') ??
  Array.from({ length: 32 }, () => Math.floor(Math.random() * 16).toString(16)).join('');

export const uploadBatchService = {
  newBatchKey,

  createBatch(clientBatchKey: string, items: NewBatchItem[]): Promise<UploadBatch> {
    return request<UploadBatch>('/upload-batches', {
      method: 'POST',
      body: JSON.stringify({ client_batch_key: clientBatchKey, items }),
    });
  },

  listOpenBatches(): Promise<{ batches: UploadBatch[]; count: number }> {
    return request<{ batches: UploadBatch[]; count: number }>('/upload-batches?status=open');
  },

  getBatch(batchId: string): Promise<UploadBatch> {
    return request<UploadBatch>(`/upload-batches/${encodeURIComponent(batchId)}`);
  },

  closeBatch(batchId: string): Promise<UploadBatch> {
    return request<UploadBatch>(`/upload-batches/${encodeURIComponent(batchId)}/close`, { method: 'POST' });
  },

  listLabelingPending(): Promise<{ batches: UploadBatch[]; count: number }> {
    return request<{ batches: UploadBatch[]; count: number }>('/upload-batches?labeling=pending');
  },

  getLabeling(batchId: string): Promise<BatchLabeling> {
    return request<BatchLabeling>(`/upload-batches/${encodeURIComponent(batchId)}/labeling`);
  },

  getImageAnnotations(batchId: string, imageId: string): Promise<{ annotations: SavedAnnotation[]; count: number }> {
    return request<{ annotations: SavedAnnotation[]; count: number }>(
      `/upload-batches/${encodeURIComponent(batchId)}/images/${encodeURIComponent(imageId)}/annotations`
    );
  },

  /**
   * Upload one file into a batch position through the existing /images/upload endpoint.
   * XMLHttpRequest (not fetch) so upload progress can be reported. Never throws.
   */
  uploadToBatch(
    batchId: string,
    position: number,
    file: File,
    onProgress?: (fraction: number) => void
  ): Promise<UploadAttempt> {
    return new Promise((resolve) => {
      const token =
        localStorage.getItem('zwm_token') ||
        localStorage.getItem('zwm_admin_token') ||
        sessionStorage.getItem('zwm_admin_token');
      const form = new FormData();
      form.append('file', file);
      form.append('batch_id', batchId);
      form.append('batch_position', String(position));

      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/images/upload`);
      xhr.timeout = UPLOAD_TIMEOUT_MS;
      if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
      };
      xhr.onload = () => {
        let body: any = {};
        try {
          body = JSON.parse(xhr.responseText || '{}');
        } catch {
          body = {};
        }
        if (xhr.status === 401) {
          localStorage.removeItem('zwm_token');
          localStorage.removeItem('zwm_user');
          localStorage.removeItem('zwm_stats');
        }
        const ok = xhr.status === 200 || xhr.status === 201;
        const retryAfter = Number(xhr.getResponseHeader('Retry-After'));
        resolve({
          ok,
          status: xhr.status,
          imageId: ok ? body.image_id : undefined,
          message: ok
            ? 'Uploaded'
            : body?.error?.message || body?.detail || body?.message || `Upload failed (HTTP ${xhr.status}).`,
          retryAfterSeconds: Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : undefined,
        });
      };
      xhr.onerror = () =>
        resolve({ ok: false, status: 0, message: 'Unable to reach the server. Please check your connection and retry.' });
      xhr.ontimeout = () =>
        resolve({
          ok: false,
          status: 0,
          timedOut: true,
          message: `The server did not respond within ${UPLOAD_TIMEOUT_MS / 1000} seconds. Please retry.`,
        });
      xhr.send(form);
    });
  },
};
