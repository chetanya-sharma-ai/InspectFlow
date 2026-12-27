import { useCallback, useEffect, useId, useState } from "react";
import { fetchInspectionById, fetchInspections } from "../api/client";
import type { InspectionRecordResponse } from "../api/types";
import { formatComparisonRule, formatNumber, formatTimestamp } from "../utils/format";

const DEFAULT_PAGE_SIZE = 10;

export function HistoryPage() {
  const tableHeadingId = useId();
  const detailHeadingId = useId();

  const [items, setItems] = useState<InspectionRecordResponse[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [offset, setOffset] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState<number>(0);

  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [detail, setDetail] = useState<InspectionRecordResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchInspections({ limit: DEFAULT_PAGE_SIZE, offset }, undefined, controller.signal)
      .then((res) => {
        setItems(res.items);
        setTotal(res.total);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setItems([]);
        setTotal(0);
        setError(err instanceof Error ? err.message : "Failed to load inspection history.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [offset, refreshTick]);

  useEffect(() => {
    if (selectedId === null) {
      setDetail(null);
      setDetailError(null);
      setDetailLoading(false);
      return;
    }

    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);
    setDetail(null);

    fetchInspectionById(selectedId, undefined, controller.signal)
      .then((res) => {
        setDetail(res);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setDetail(null);
        setDetailError(err instanceof Error ? err.message : "Failed to load inspection details.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setDetailLoading(false);
        }
      });

    return () => controller.abort();
  }, [selectedId]);

  const handleRefresh = useCallback(() => {
    setRefreshTick((t) => t + 1);
  }, []);

  const currentPage = Math.floor(offset / DEFAULT_PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / DEFAULT_PAGE_SIZE));
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(offset + items.length, total);
  const hasPrevious = offset > 0;
  const hasNext = offset + DEFAULT_PAGE_SIZE < total;

  return (
    <section className="history-layout" aria-label="Inspection history">
      <div className="panel history-panel">
        <div className="viewer-header">
          <div>
            <h2 id={tableHeadingId} className="panel-title">
              Inspection History
            </h2>
            {!loading && !error && total > 0 && (
              <p className="inline-hint history-range">
                Showing {rangeStart}–{rangeEnd} of {total}
              </p>
            )}
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={handleRefresh}
            disabled={loading}
          >
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </div>

        {loading && items.length === 0 ? (
          <p className="inline-hint" role="status">
            Loading inspection history…
          </p>
        ) : error ? (
          <div className="alert alert-error" role="alert">
            {error}
          </div>
        ) : items.length === 0 ? (
          <div className="empty-history" role="status">
            <p className="empty-stage">No inspections recorded yet.</p>
            <p className="inline-hint">
              Run an inspection from the Inspect page with database persistence enabled to see results here.
            </p>
          </div>
        ) : (
          <>
            <div
              tabIndex={0}
              role="region"
              aria-labelledby={tableHeadingId}
              className="table-wrapper"
            >
              <table className="history-table">
                <thead>
                  <tr>
                    <th scope="col">ID</th>
                    <th scope="col">Timestamp</th>
                    <th scope="col">Category</th>
                    <th scope="col">Score</th>
                    <th scope="col">Threshold</th>
                    <th scope="col">Status</th>
                    <th scope="col">Model version</th>
                    <th scope="col">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((item) => {
                    const isSelected = selectedId === item.id;
                    return (
                      <tr key={item.id} className={isSelected ? "row-selected" : undefined}>
                        <th scope="row" className="mono">
                          #{item.id}
                        </th>
                        <td className="nowrap">{formatTimestamp(item.created_at)}</td>
                        <td>{item.category}</td>
                        <td className="mono">{formatNumber(item.score)}</td>
                        <td className="mono">{formatNumber(item.threshold)}</td>
                        <td>
                          <span
                            className={`decision-badge ${item.flagged ? "decision-flagged" : "decision-pass"}`}
                          >
                            {item.flagged ? "Flagged" : "Normal"}
                          </span>
                        </td>
                        <td className="mono model-version-cell" title={item.model_version}>
                          {item.model_version}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="btn-link"
                            aria-pressed={isSelected}
                            onClick={() => setSelectedId(item.id)}
                          >
                            {isSelected ? "Viewing" : "View details"}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="pagination-bar" aria-label="History pagination">
              <span className="inline-hint pagination-status">
                Page {currentPage} of {totalPages}
              </span>
              <div className="pagination-actions">
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={!hasPrevious || loading}
                  onClick={() => setOffset((prev) => Math.max(0, prev - DEFAULT_PAGE_SIZE))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={!hasNext || loading}
                  onClick={() => setOffset((prev) => prev + DEFAULT_PAGE_SIZE)}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </div>

      <aside className="panel detail-panel" aria-labelledby={detailHeadingId}>
        <div className="viewer-header">
          <h2 id={detailHeadingId} className="panel-title">
            Inspection Details
          </h2>
          {selectedId !== null && (
            <button
              type="button"
              className="btn-link"
              onClick={() => setSelectedId(null)}
            >
              Clear
            </button>
          )}
        </div>

        {selectedId === null ? (
          <p className="empty-stage detail-empty">
            Select an inspection row to load its full metadata.
          </p>
        ) : detailLoading ? (
          <p className="inline-hint" role="status">
            Loading inspection #{selectedId}…
          </p>
        ) : detailError ? (
          <div className="alert alert-error" role="alert">
            {detailError}
          </div>
        ) : detail ? (
          <div className="result-card detail-card">
            <div className="result-header">
              <span className="mono result-label">Inspection #{detail.id}</span>
              <span
                className={`decision-badge ${detail.flagged ? "decision-flagged" : "decision-pass"}`}
              >
                {detail.flagged ? "Flagged" : "Normal"}
              </span>
            </div>

            <dl className="metrics-grid">
              <div className="metric-box">
                <dt>Image score</dt>
                <dd className="mono metric-value">{formatNumber(detail.score)}</dd>
              </div>
              <div className="metric-box">
                <dt>Threshold</dt>
                <dd className="mono metric-value">{formatNumber(detail.threshold)}</dd>
              </div>
              <div className="metric-box">
                <dt>Category</dt>
                <dd>{detail.category}</dd>
              </div>
              <div className="metric-box">
                <dt>Comparison</dt>
                <dd className="mono">{formatComparisonRule(detail.comparison_rule)}</dd>
              </div>
              <div className="metric-box metric-span-2">
                <dt>Timestamp</dt>
                <dd>{formatTimestamp(detail.created_at)}</dd>
              </div>
              <div className="metric-box metric-span-2">
                <dt>Model version</dt>
                <dd className="mono metric-wrap">{detail.model_version}</dd>
              </div>
              <div className="metric-box">
                <dt>Image size</dt>
                <dd className="mono">
                  {detail.image_size[1]}×{detail.image_size[0]} px
                </dd>
              </div>
              <div className="metric-box">
                <dt>Patch grid</dt>
                <dd className="mono">
                  {detail.patch_grid[0]}×{detail.patch_grid[1]}
                </dd>
              </div>
              <div className="metric-box metric-span-2">
                <dt>Model run ID</dt>
                <dd className="mono">{detail.model_run_id}</dd>
              </div>
            </dl>

            <p className="inline-hint detail-note">
              Raw images and heatmaps are not stored in the database for this milestone.
            </p>
          </div>
        ) : null}
      </aside>
    </section>
  );
}
