import type {
  HealthResponse,
  InspectionListResponse,
  InspectionRecordResponse,
  InspectionResponse,
  ListInspectionsParams,
  ModelsResponse,
} from "./types";

const DEFAULT_API_BASE = "/api";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL as string | undefined;
  const raw = configured?.trim() || DEFAULT_API_BASE;
  return raw.endsWith("/") ? raw.slice(0, -1) : raw;
}

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    // Ignore non-JSON error bodies and fall back to status text.
  }
  return response.statusText || `Request failed with status ${response.status}.`;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (err) {
    const reason = err instanceof Error ? err.message : "Network error";
    throw new ApiError(`Unable to reach inspection API: ${reason}`, 0);
  }

  if (!response.ok) {
    throw new ApiError(await parseErrorMessage(response), response.status);
  }
  return (await response.json()) as T;
}

export function fetchHealth(baseUrl: string = getApiBaseUrl(), signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>(`${baseUrl}/health`, { signal });
}

export function fetchModels(baseUrl: string = getApiBaseUrl(), signal?: AbortSignal): Promise<ModelsResponse> {
  return requestJson<ModelsResponse>(`${baseUrl}/models`, { signal });
}

export function submitInspection(
  category: string,
  imageFile: File,
  baseUrl: string = getApiBaseUrl(),
  signal?: AbortSignal,
): Promise<InspectionResponse> {
  const formData = new FormData();
  formData.append("category", category);
  formData.append("image", imageFile);

  return requestJson<InspectionResponse>(`${baseUrl}/inspections`, {
    method: "POST",
    body: formData,
    signal,
  });
}

export function fetchInspections(
  params: ListInspectionsParams = {},
  baseUrl: string = getApiBaseUrl(),
  signal?: AbortSignal,
): Promise<InspectionListResponse> {
  const search = new URLSearchParams();
  if (params.limit !== undefined) {
    search.set("limit", String(params.limit));
  }
  if (params.offset !== undefined) {
    search.set("offset", String(params.offset));
  }
  if (params.category && params.category.trim()) {
    search.set("category", params.category.trim());
  }
  const query = search.toString();
  const path = query ? `/inspections?${query}` : "/inspections";
  return requestJson<InspectionListResponse>(`${baseUrl}${path}`, { signal });
}

export function fetchInspectionById(
  inspectionId: number,
  baseUrl: string = getApiBaseUrl(),
  signal?: AbortSignal,
): Promise<InspectionRecordResponse> {
  return requestJson<InspectionRecordResponse>(`${baseUrl}/inspections/${inspectionId}`, { signal });
}

export function heatmapDataUrl(result: Pick<InspectionResponse, "heatmap_media_type" | "heatmap_png_base64">): string {
  return `data:${result.heatmap_media_type};base64,${result.heatmap_png_base64}`;
}
