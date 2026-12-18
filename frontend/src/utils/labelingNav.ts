import type { NavigateFunction } from 'react-router-dom';

// Block A9: one way to open an image for labeling from anywhere. Images of an
// (unexpired) A7.1 batch reuse the A8 batch queue; standalone images open in the
// single-image editor with their saved annotations restored.
export const openForLabeling = (
  navigate: NavigateFunction,
  image: { image_id: string; batch_id?: string | null },
  returnTo?: string
) => {
  navigate('/dashboard/annotate', {
    state: image.batch_id
      ? { imageId: image.image_id, batchId: image.batch_id, returnTo }
      : { imageId: image.image_id, resume: true, returnTo },
  });
};
