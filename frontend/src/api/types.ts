export interface HealthResponse {
  status: string;
  supported_categories: string[];
  loaded_categories: string[];
  database_configured: boolean;
}

export interface ModelInfo {
  category: string;
  status: string;
  loaded: boolean;
  model_version: string | null;
  threshold: number | null;
  comparison_rule: string | null;
  bank_sha256: string | null;
  backbone_name: string | null;
  backbone_weights: string | null;
  image_size: number | null;
  detail: string | null;
}

export interface ModelsResponse {
  models: ModelInfo[];
}

export interface InspectionResponse {
  inspection_id: number | null;
  created_at: string | null;
  category: string;
  score: number;
  threshold: number;
  flagged: boolean;
  comparison_rule: string;
  model_version: string;
  image_size: [number, number]; // [height, width]
  patch_grid: [number, number]; // [h_p, w_p]
  heatmap_media_type: string;
  heatmap_png_base64: string;
  heatmap_norm_min: number;
  heatmap_norm_max: number;
}

export interface InspectionRecordResponse {
  id: number;
  model_run_id: number;
  model_version: string;
  category: string;
  score: number;
  threshold: number;
  flagged: boolean;
  comparison_rule: string;
  image_size: [number, number]; // [height, width]
  patch_grid: [number, number]; // [h_p, w_p]
  created_at: string;
}

export interface InspectionListResponse {
  items: InspectionRecordResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface ListInspectionsParams {
  limit?: number;
  offset?: number;
  category?: string;
}
