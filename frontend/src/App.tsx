import React, { useState } from "react";
import { Download, CheckCircle2 } from "lucide-react";
import "./styles/macos.css";
import { LiveDigitalTwinTab } from "./components/LiveDigitalTwinTab";

export const App: React.FC = () => {
  const [exportState, setExportState] = useState<"idle" | "running" | "done">("idle");

  const handleExportAssets = async () => {
    setExportState("running");
    try {
      await fetch("/api/export-paper-assets", { method: "POST" });
      setExportState("done");
      setTimeout(() => setExportState("idle"), 4000);
    } catch {
      setExportState("idle");
    }
  };

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      {/* Native Apple macOS Sequoia Frosted Toolbar */}
      <header className="macos-toolbar">
        <div className="brand-group">
          <div className="traffic-lights">
            <span className="traffic-dot" style={{ background: "#FF5F57" }} />
            <span className="traffic-dot" style={{ background: "#FEBC2E" }} />
            <span className="traffic-dot" style={{ background: "#28C840" }} />
          </div>
          <div className="app-badge">DT</div>
          <div>
            <div className="brand-title">DriveTwin-3D</div>
            <div className="brand-subtitle">Physics-Informed Spatiotemporal 3D Digital Twin · Apple Silicon</div>
          </div>
        </div>

        {/* Centered Apple Segmented Control */}
        <nav className="segmented-picker" aria-label="Workspace Switcher">
          <button className="seg-btn active" type="button">
            Live 3D Digital Twin
          </button>
        </nav>

        {/* Subtle Top-Right Export Pill */}
        <button className="export-pill-btn" onClick={handleExportAssets} disabled={exportState === "running"}>
          {exportState === "done" ? <CheckCircle2 size={14} color="#34C759" /> : <Download size={14} />}
          {exportState === "running"
            ? "Exporting..."
            : exportState === "done"
            ? "Exported"
            : "Export Paper Assets"}
        </button>
      </header>

      <main className="workspace-body" style={{ flex: 1, width: "100%" }}>
        <LiveDigitalTwinTab />
      </main>
    </div>
  );
};

export default App;
