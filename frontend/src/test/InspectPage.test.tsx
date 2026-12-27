import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { InspectPage } from "../pages/InspectPage";
import * as client from "../api/client";

const mockModels = {
  models: [
    {
      category: "bottle",
      status: "ready",
      loaded: true,
      model_version: "resnet18-2befeab0e335-thr-v1",
      threshold: 1.5954,
      comparison_rule: "score_gt_threshold",
      bank_sha256: "2befeab0e335",
      backbone_name: "resnet18",
      backbone_weights: "IMAGENET1K_V1",
      image_size: 224,
      detail: null,
    },
  ],
};

const mockInspection = {
  inspection_id: 7,
  created_at: "2026-12-27T07:30:00Z",
  category: "bottle",
  score: 2.3456,
  threshold: 1.5954,
  flagged: true,
  comparison_rule: "score_gt_threshold",
  model_version: "resnet18-2befeab0e335-thr-v1",
  image_size: [900, 900] as [number, number],
  patch_grid: [28, 28] as [number, number],
  heatmap_media_type: "image/png",
  heatmap_png_base64: "iVBORw0KGgo=",
  heatmap_norm_min: 0,
  heatmap_norm_max: 2.3456,
};

describe("InspectPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("loads models, uploads image, displays score/threshold/flag, and adjusts opacity", async () => {
    vi.spyOn(client, "fetchModels").mockResolvedValueOnce(mockModels);
    const inspectSpy = vi.spyOn(client, "submitInspection").mockResolvedValueOnce(mockInspection);
    const user = userEvent.setup();

    render(<InspectPage />);

    // Category populated from GET /models
    const select = await screen.findByLabelText(/category/i);
    expect(select).toHaveValue("bottle");

    // Upload image -> preview appears and submit button enables
    const fileInput = screen.getByLabelText(/image upload/i);
    const file = new File(["pngbytes"], "bottle_001.png", { type: "image/png" });
    await user.upload(fileInput, file);

    expect(screen.getByAltText(/uploaded inspection preview/i)).toBeInTheDocument();

    const submitBtn = screen.getByRole("button", { name: /run inspection/i });
    expect(submitBtn).toBeEnabled();
    await user.click(submitBtn);

    await waitFor(() => {
      expect(inspectSpy).toHaveBeenCalledWith("bottle", file);
    });

    expect(await screen.findByText("Flagged")).toBeInTheDocument();
    expect(screen.getByText("2.3456")).toBeInTheDocument();
    expect(screen.getAllByText("1.5954").length).toBeGreaterThanOrEqual(1);

    const overlay = screen.getByAltText(/aligned anomaly heatmap overlay/i);
    expect(overlay).toHaveAttribute("src", "data:image/png;base64,iVBORw0KGgo=");
    expect(overlay).toHaveStyle({ opacity: "0.55" });

    // Adjust opacity slider
    const slider = screen.getByLabelText(/heatmap opacity/i);
    fireEvent.change(slider, { target: { value: "80" } });
    expect(overlay).toHaveStyle({ opacity: "0.8" });
    expect(slider).toHaveAttribute("aria-valuetext", "80%");
  });

  it("shows clear error state when inspection fails", async () => {
    vi.spyOn(client, "fetchModels").mockResolvedValueOnce(mockModels);
    vi.spyOn(client, "submitInspection").mockRejectedValueOnce(
      new client.ApiError("Invalid or unreadable image upload.", 400),
    );
    const user = userEvent.setup();

    render(<InspectPage />);
    await screen.findByLabelText(/category/i);

    const file = new File(["bad"], "corrupt.png", { type: "image/png" });
    await user.upload(screen.getByLabelText(/image upload/i), file);
    await user.click(screen.getByRole("button", { name: /run inspection/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Invalid or unreadable image upload.");
  });

  it("shows error when GET /models fails", async () => {
    vi.spyOn(client, "fetchModels").mockRejectedValueOnce(
      new client.ApiError("Unable to reach inspection API", 0),
    );

    render(<InspectPage />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Unable to reach inspection API");
    expect(screen.getByRole("button", { name: /run inspection/i })).toBeDisabled();
  });
});
