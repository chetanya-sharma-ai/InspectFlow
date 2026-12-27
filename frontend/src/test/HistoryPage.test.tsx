import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as client from "../api/client";
import type { InspectionRecordResponse } from "../api/types";
import { HistoryPage } from "../pages/HistoryPage";

function makeRecord(overrides: Partial<InspectionRecordResponse> = {}): InspectionRecordResponse {
  return {
    id: 1,
    model_run_id: 3,
    model_version: "resnet18-2befeab0e335-thr-v1",
    category: "bottle",
    score: 2.3456,
    threshold: 1.5954,
    flagged: true,
    comparison_rule: "score_gt_threshold",
    image_size: [900, 900],
    patch_grid: [28, 28],
    created_at: "2026-12-27T07:30:00Z",
    ...overrides,
  };
}

describe("HistoryPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders history table, paginates, and loads inspection details", async () => {
    const page1Items = Array.from({ length: 10 }, (_, idx) =>
      makeRecord({
        id: 12 - idx,
        score: idx === 0 ? 2.3456 : 1.2 + idx * 0.01,
        flagged: idx === 0,
      }),
    );
    const page2Items = [
      makeRecord({ id: 2, score: 1.1111, flagged: false }),
      makeRecord({ id: 1, score: 0.9999, flagged: false }),
    ];

    const listSpy = vi
      .spyOn(client, "fetchInspections")
      .mockResolvedValueOnce({ items: page1Items, total: 12, limit: 10, offset: 0 })
      .mockResolvedValueOnce({ items: page2Items, total: 12, limit: 10, offset: 10 })
      .mockResolvedValueOnce({ items: page1Items, total: 12, limit: 10, offset: 0 });

    const detailSpy = vi
      .spyOn(client, "fetchInspectionById")
      .mockResolvedValueOnce(makeRecord({ id: 12, score: 2.3456, flagged: true }));

    const user = userEvent.setup();
    render(<HistoryPage />);

    expect(await screen.findByText("Showing 1–10 of 12")).toBeInTheDocument();
    expect(screen.getByText("Page 1 of 2")).toBeInTheDocument();
    expect(screen.getByText("#12")).toBeInTheDocument();
    expect(screen.getByText("2.3456")).toBeInTheDocument();
    expect(screen.getAllByText("resnet18-2befeab0e335-thr-v1").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("button", { name: /previous/i })).toBeDisabled();

    // Load details for row #12 via GET /inspections/{id}
    const row12 = screen.getByText("#12").closest("tr")!;
    await user.click(within(row12).getByRole("button", { name: /view details/i }));

    await waitFor(() => {
      expect(detailSpy).toHaveBeenCalledWith(12, undefined, expect.any(AbortSignal));
    });
    const detailPanel = screen.getByRole("complementary", { name: /inspection details/i });
    expect(await within(detailPanel).findByText("Inspection #12")).toBeInTheDocument();
    expect(within(detailPanel).getByText("900×900 px")).toBeInTheDocument();
    expect(within(detailPanel).getByText("28×28")).toBeInTheDocument();
    expect(within(detailPanel).getByText(/raw images and heatmaps are not stored/i)).toBeInTheDocument();

    // Paginate forward to page 2
    await user.click(screen.getByRole("button", { name: /next/i }));
    expect(await screen.findByText("Showing 11–12 of 12")).toBeInTheDocument();
    expect(screen.getByText("Page 2 of 2")).toBeInTheDocument();
    expect(screen.getByText("#2")).toBeInTheDocument();
    expect(screen.getByText("1.1111")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /next/i })).toBeDisabled();
    expect(listSpy).toHaveBeenNthCalledWith(
      2,
      { limit: 10, offset: 10 },
      undefined,
      expect.any(AbortSignal),
    );

    // Paginate back to page 1
    await user.click(screen.getByRole("button", { name: /previous/i }));
    expect(await screen.findByText("Page 1 of 2")).toBeInTheDocument();
    expect(listSpy).toHaveBeenNthCalledWith(
      3,
      { limit: 10, offset: 0 },
      undefined,
      expect.any(AbortSignal),
    );
  });

  it("shows empty state when no inspections exist", async () => {
    vi.spyOn(client, "fetchInspections").mockResolvedValueOnce({
      items: [],
      total: 0,
      limit: 10,
      offset: 0,
    });

    render(<HistoryPage />);
    expect(await screen.findByText(/no inspections recorded yet/i)).toBeInTheDocument();
  });

  it("shows error state when history API fails", async () => {
    vi.spyOn(client, "fetchInspections").mockRejectedValueOnce(
      new client.ApiError(
        "Database is not configured (set DATABASE_URL to enable inspection history).",
        503,
      ),
    );

    render(<HistoryPage />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/database is not configured/i);
  });

  it("shows error state when fetching inspection detail fails", async () => {
    vi.spyOn(client, "fetchInspections").mockResolvedValueOnce({
      items: [makeRecord({ id: 5 })],
      total: 1,
      limit: 10,
      offset: 0,
    });
    vi.spyOn(client, "fetchInspectionById").mockRejectedValueOnce(
      new client.ApiError("Inspection 5 not found.", 404),
    );

    const user = userEvent.setup();
    render(<HistoryPage />);

    await screen.findByText("#5");
    await user.click(screen.getByRole("button", { name: /view details/i }));

    const detailPanel = screen.getByRole("complementary", { name: /inspection details/i });
    const alert = await within(detailPanel).findByRole("alert");
    expect(alert).toHaveTextContent("Inspection 5 not found.");
  });
});
