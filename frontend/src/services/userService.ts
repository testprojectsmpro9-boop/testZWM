import { request } from './api';
import { UserStats, UserHistoryItem, RewardTransaction } from '../types/user';

export interface UserDashboardData {
  user: {
    id: string;
    email: string;
    full_name: string;
  };
  stats: {
    total_submissions: number;
    points: number;
    rank: number;
  };
  recent_submissions: Array<{
    id: string;
    filename: string;
    status: string;
    is_validated: boolean;
    credits_awarded: number;
    uploaded_at: string | null;
    // Block A9: from persisted lifecycle state; batch_id = unexpired A7.1 batch, if any
    label_state?: LabelState;
    batch_id?: string | null;
  }>;
}

export type LabelState = 'pending' | 'in_progress' | 'labeled' | 'unavailable';

export interface LabelingSummary {
  total_images: number;
  labeled_images: number;
  not_labeled_images: number;
  unavailable_images: number;
  awaiting_review_images: number;
  trained_images: number;
}

export interface PendingImage {
  image_id: string;
  filename: string;
  status: string;
  uploaded_at: string | null;
  annotation_count: number;
  label_state: LabelState;
  batch_id: string | null;
}

export interface PendingImagesPage {
  total: number;
  limit: number;
  offset: number;
  images: PendingImage[];
}

export const userService = {
  async getDashboard(): Promise<UserDashboardData> {
    return request<UserDashboardData>('/users/me/dashboard');
  },

  async getLabelingSummary(): Promise<LabelingSummary> {
    return request<LabelingSummary>('/users/me/labeling-summary');
  },

  async getPendingImages(limit = 20, offset = 0): Promise<PendingImagesPage> {
    return request<PendingImagesPage>(`/users/me/pending-images?limit=${limit}&offset=${offset}`);
  },

  async getStats(): Promise<UserStats> {
    return request<UserStats>('/user/stats');
  },

  async getHistory(): Promise<{ history: UserHistoryItem[] }> {
    return request<{ history: UserHistoryItem[] }>('/user/history');
  },

  async getRewards(): Promise<{ reward_points: number; total_images_contributed: number }> {
    return request<{ reward_points: number; total_images_contributed: number }>('/user/rewards');
  },

  async getRewardHistory(): Promise<{ history: RewardTransaction[] }> {
    return request<{ history: RewardTransaction[] }>('/user/rewards/history');
  },
};
