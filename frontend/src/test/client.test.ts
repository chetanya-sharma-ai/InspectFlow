import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  fetchInspectionById,
  fetchInspections,
  fetchModels,
  heatmapDataUrl,
  submitInspection,
} from "../api/client";

describe("typed API client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("fetches models from configured base URL", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          models: [
            {
              category: "bottle",
              status: "ready",
              loaded: true,
              model_version: "resnet18-abc-thr-v1",
              threshold: 1.5954,
              comparison_rule: "score_gt_threshold",
              bank_sha256: "abc",
              backbone_name: "resnet18",
              backbone_weights: "IMAGENET1K_V1",
              image_size: 224,
              detail: null,
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const res = await fetchModels("/api");
    expect(fetchMock).toHaveBeenCalledWith("/api/models", { signal: undefined });
    expect(res.models[0].category).toBe("bottle");
  });

  it("submits multipart FormData for POST /inspections", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          inspection_id: 1,
          created_at: "2026-12-27T07:00:00Z",
          category: "bottle",
          score: 2.1,
          threshold: 1.5954,
          flagged: true,
          comparison_rule: "score_gt_threshold",
          model_version: "resnet18-abc-thr-v1",
          image_size: [900, 900],
          patch_grid: [28, 28],
          heatmap_media_type: "image/png",
          heatmap_png_base64: "AAAA",
          heatmap_norm_min: 0,
          heatmap_norm_max: 2.1,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const file = new File(["img"], "sample.png", { type: "image/png" });
    const result = await submitInspection("bottle", file, "/api");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/inspections");
    expect(init?.method).toBe("POST");
    expect(init?.body).toBeInstanceOf(FormData);
    const form = init?.body as FormData;
    expect(form.get("category")).toBe("bottle");
    expect(form.get("image")).toBe(file);
    expect(heatmapDataUrl(result)).toBe("data:image/png;base64,AAAA");
  });

  it("surfaces FastAPI detail message as ApiError", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Invalid or unreadable image upload." }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(
      submitInspection("bottle", new File(["x"], "bad.png", { type: "image/png" }), "/api"),
    ).rejects.toMatchObject({
      name: "ApiError",
      status: 400,
      message: "Invalid or unreadable image upload.",
    });
  });

  it("wraps network failures as ApiError with status 0", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await expect(fetchModels("/api")).rejects.toBeInstanceOf(ApiError);
  });

  it("fetches paginated inspections with query parameters", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          items: [],
          total: 0,
          limit: 10,
          offset: 20,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const res = await fetchInspections({ limit: 10, offset: 20, category: "bottle" }, "/api");
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/inspections?limit=10&offset=20&category=bottle",
      { signal: undefined },
    );
    expect(res.total).toBe(0);
  });

  it("fetches a single inspection by ID and surfaces 404 errors", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Inspection 99 not found." }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(fetchInspectionById(99, "/api")).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      message: "Inspection 99 not found.",
    });
    expect(fetchMock).toHaveBeenCalledWith("/api/inspections/99", { signal: undefined });
  });
});
