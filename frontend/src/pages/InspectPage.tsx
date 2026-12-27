import { type ChangeEvent, type CSSProperties, type FormEvent, useEffect, useId, useMemo, useState } from "react";
import { fetchModels, heatmapDataUrl, submitInspection } from "../api/client";
import type { InspectionResponse, ModelInfo } from "../api/types";
import { formatComparisonRule, formatNumber } from "../utils/format";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function InspectPage() {
  const categoryId = useId();
  const fileInputId = useId();
  const opacityId = useId();

  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelsLoading, setModelsLoading] = useState<boolean>(true);
  const [modelsError, setModelsError] = useState<string | null>(null);

  const [selectedCategory, setSelectedCategory] = useState<string>("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const [inspecting, setInspecting] = useState<boolean>(false);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [result, setResult] = useState<InspectionResponse | null>(null);
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(0.55);

  useEffect(() => {
    const controller = new AbortController();
    setModelsLoading(true);
    setModelsError(null);

    fetchModels(undefined, controller.signal)
      .then((res) => {
        setModels(res.models);
        const firstReady = res.models.find((m) => m.loaded || m.status === "ready" || m.status === "available");
        setSelectedCategory((prev) => {
          if (prev && res.models.some((m) => m.category === prev)) return prev;
          return firstReady?.category ?? res.models[0]?.category ?? "";
        });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setModels([]);
        setModelsError(err instanceof Error ? err.message : "Failed to load models.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setModelsLoading(false);
        }
      });

    return () => controller.abort();
  }, []);

  // Create and revoke object URL cleanly whenever the selected file changes.
  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const activeModel = useMemo(
    () => models.find((m) => m.category === selectedCategory) ?? null,
    [models, selectedCategory],
  );

  const overlaySrc = useMemo(() => (result ? heatmapDataUrl(result) : null), [result]);

  function handleCategoryChange(event: ChangeEvent<HTMLSelectElement>) {
    setSelectedCategory(event.target.value);
    setResult(null);
    setInspectError(null);
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    setSelectedFile(file);
    setResult(null);
    setInspectError(null);
  }

  function handleClearImage() {
    setSelectedFile(null);
    setResult(null);
    setInspectError(null);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedCategory || !selectedFile || inspecting) return;

    setInspecting(true);
    setInspectError(null);
    setResult(null);
    try {
      const response = await submitInspection(selectedCategory, selectedFile);
      setResult(response);
    } catch (err: unknown) {
      setInspectError(err instanceof Error ? err.message : "Inspection request failed.");
    } finally {
      setInspecting(false);
    }
  }

  const sliderStyle = {
    "--attr-min": "0",
    "--attr-max": "100",
    "--control-value": String(Math.round(heatmapOpacity * 100)),
  } as CSSProperties;

  const canSubmit = Boolean(selectedCategory && selectedFile && !modelsLoading && !inspecting);
  const opacityPercent = Math.round(heatmapOpacity * 100);

  return (
    <section className="inspect-layout" aria-label="Image anomaly inspection">
      <div className="panel controls-panel">
        <h2 className="panel-title">Inspect Image</h2>

        <form className="inspect-form" onSubmit={handleSubmit}>
          <div className="field">
            <label className="field-label" htmlFor={categoryId}>
              Category
            </label>
            {modelsLoading ? (
              <p className="inline-hint" role="status">
                Loading configured models…
              </p>
            ) : modelsError ? (
              <div className="alert alert-error" role="alert">
                {modelsError}
              </div>
            ) : models.length === 0 ? (
              <div className="alert alert-warn" role="alert">
                No categories returned by GET /models.
              </div>
            ) : (
              <select
                id={categoryId}
                className="select-input"
                value={selectedCategory}
                onChange={handleCategoryChange}
                disabled={inspecting}
              >
                {models.map((m) => (
                  <option key={m.category} value={m.category}>
                    {m.category} ({m.status})
                  </option>
                ))}
              </select>
            )}

            {activeModel?.detail && (
              <p className="field-error" role="alert">
                {activeModel.detail}
              </p>
            )}
            {activeModel && !activeModel.detail && (
              <dl className="model-meta">
                <div>
                  <dt>Threshold</dt>
                  <dd>{activeModel.threshold !== null ? formatNumber(activeModel.threshold) : "—"}</dd>
                </div>
                <div>
                  <dt>Version</dt>
                  <dd className="mono">{activeModel.model_version ?? "—"}</dd>
                </div>
              </dl>
            )}
          </div>

          <div className="field">
            <label className="field-label" htmlFor={fileInputId}>
              Image upload
            </label>
            <input
              id={fileInputId}
              className="file-input"
              type="file"
              accept="image/png,image/jpeg,image/bmp,image/tiff,image/webp,image/*"
              onChange={handleFileChange}
              disabled={inspecting}
            />
            {selectedFile && (
              <div className="file-summary">
                <span className="file-name">{selectedFile.name}</span>
                <span className="file-size">{formatBytes(selectedFile.size)}</span>
                <button
                  type="button"
                  className="btn-link"
                  onClick={handleClearImage}
                  disabled={inspecting}
                >
                  Clear
                </button>
              </div>
            )}
          </div>

          <button type="submit" className="btn-primary" disabled={!canSubmit}>
            {inspecting ? "Inspecting…" : "Run inspection"}
          </button>
        </form>

        {inspectError && (
          <div className="alert alert-error" role="alert">
            {inspectError}
          </div>
        )}

        <div className="result-section" aria-live="polite">
          {inspecting && (
            <p className="inline-hint">Running feature extraction and nearest-neighbor scoring…</p>
          )}
          {result && (
            <div className="result-card">
              <div className="result-header">
                <span className="result-label">Decision</span>
                <span className={`decision-badge ${result.flagged ? "decision-flagged" : "decision-pass"}`}>
                  {result.flagged ? "Flagged" : "Normal"}
                </span>
              </div>

              <dl className="metrics-grid">
                <div className="metric-box">
                  <dt>Image score</dt>
                  <dd className="mono metric-value">{formatNumber(result.score)}</dd>
                </div>
                <div className="metric-box">
                  <dt>Threshold</dt>
                  <dd className="mono metric-value">{formatNumber(result.threshold)}</dd>
                </div>
                <div className="metric-box">
                  <dt>Comparison</dt>
                  <dd className="mono">{formatComparisonRule(result.comparison_rule)}</dd>
                </div>
                <div className="metric-box">
                  <dt>Model version</dt>
                  <dd className="mono metric-wrap">{result.model_version}</dd>
                </div>
              </dl>

              <div className="slider-field">
                <div className="slider-header">
                  <label className="field-label" htmlFor={opacityId}>
                    Heatmap opacity
                  </label>
                  <span className="mono slider-value">{opacityPercent}%</span>
                </div>
                <input
                  id={opacityId}
                  className="opacity-slider"
                  type="range"
                  min={0}
                  max={100}
                  step={1}
                  value={opacityPercent}
                  aria-valuetext={`${opacityPercent}%`}
                  style={sliderStyle}
                  onChange={(e) => setHeatmapOpacity(Number(e.target.value) / 100)}
                />
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="panel viewer-panel">
        <div className="viewer-header">
          <h2 className="panel-title">Preview &amp; Heatmap Overlay</h2>
          {result && (
            <span className="viewer-dims mono">
              {result.image_size[1]}×{result.image_size[0]} px · grid {result.patch_grid[0]}×{result.patch_grid[1]}
            </span>
          )}
        </div>

        <div className="viewer-stage">
          {!previewUrl ? (
            <p className="empty-stage">Upload an image to preview and inspect it.</p>
          ) : (
            <div className="overlay-container">
              <img className="stage-image" src={previewUrl} alt="Uploaded inspection preview" />
              {overlaySrc && (
                <img
                  className="stage-heatmap"
                  src={overlaySrc}
                  alt="Aligned anomaly heatmap overlay"
                  style={{ opacity: heatmapOpacity }}
                />
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
