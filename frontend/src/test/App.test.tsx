import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as client from "../api/client";
import App from "../App";

describe("App navigation", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.location.hash = "";
  });

  it("switches between Inspect and History views with aria-current", async () => {
    vi.spyOn(client, "fetchHealth").mockResolvedValue({
      status: "ok",
      supported_categories: ["bottle"],
      loaded_categories: ["bottle"],
      database_configured: true,
    });
    vi.spyOn(client, "fetchModels").mockResolvedValue({ models: [] });
    vi.spyOn(client, "fetchInspections").mockResolvedValue({
      items: [],
      total: 0,
      limit: 10,
      offset: 0,
    });

    const user = userEvent.setup();
    render(<App />);

    const inspectLink = screen.getByRole("link", { name: "Inspect" });
    const historyLink = screen.getByRole("link", { name: "History" });
    expect(inspectLink).toHaveAttribute("aria-current", "page");
    expect(historyLink).not.toHaveAttribute("aria-current");
    expect(screen.getByRole("heading", { name: /inspect image/i })).toBeInTheDocument();

    await user.click(historyLink);
    expect(historyLink).toHaveAttribute("aria-current", "page");
    expect(inspectLink).not.toHaveAttribute("aria-current");
    expect(await screen.findByRole("heading", { name: /inspection history/i })).toBeInTheDocument();
    expect(await screen.findByText(/no inspections recorded yet/i)).toBeInTheDocument();

    await user.click(inspectLink);
    expect(inspectLink).toHaveAttribute("aria-current", "page");
    expect(await screen.findByRole("heading", { name: /inspect image/i })).toBeInTheDocument();
  });
});
