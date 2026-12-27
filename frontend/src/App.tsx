import { useEffect, useState } from "react";
import { fetchHealth } from "./api/client";
import type { HealthResponse } from "./api/types";
import { HistoryPage } from "./pages/HistoryPage";
import { InspectPage } from "./pages/InspectPage";

type PageView = "inspect" | "history";

function getInitialPage(): PageView {
  if (typeof window !== "undefined" && window.location.hash === "#history") {
    return "history";
  }
  return "inspect";
}

export default function App() {
  const [activePage, setActivePage] = useState<PageView>(getInitialPage);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(undefined, controller.signal)
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setHealth(null);
        setHealthError(err instanceof Error ? err.message : "API unavailable");
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const handleHashChange = () => {
      setActivePage(getInitialPage());
    };
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  function navigate(page: PageView) {
    setActivePage(page);
    if (typeof window !== "undefined") {
      window.location.hash = page === "history" ? "#history" : "#inspect";
    }
  }

  const apiBadge = healthError
    ? { label: "API offline", tone: "error" }
    : !health
      ? { label: "Connecting…", tone: "neutral" }
      : health.status === "ok"
        ? { label: "API ready", tone: "ok" }
        : { label: "API degraded", tone: "warn" };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <div>
            <h1 className="brand-title">InspectFlow</h1>
            <p className="brand-subtitle">Visual anomaly inspection workbench</p>
          </div>
        </div>

        <nav className="primary-nav" aria-label="Primary">
          <ul className="nav-list">
            <li>
              <a
                href="#inspect"
                className="nav-link"
                aria-current={activePage === "inspect" ? "page" : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  navigate("inspect");
                }}
              >
                Inspect
              </a>
            </li>
            <li>
              <a
                href="#history"
                className="nav-link"
                aria-current={activePage === "history" ? "page" : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  navigate("history");
                }}
              >
                History
              </a>
            </li>
          </ul>
        </nav>

        <div className="header-status">
          <span
            className={`status-pill status-${apiBadge.tone}`}
            role="status"
            title={healthError ?? undefined}
          >
            {apiBadge.label}
          </span>
        </div>
      </header>
      <main className="app-main">
        {activePage === "inspect" ? <InspectPage /> : <HistoryPage />}
      </main>
    </div>
  );
}
