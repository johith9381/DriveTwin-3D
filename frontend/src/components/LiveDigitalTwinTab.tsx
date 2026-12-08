import React, { useEffect, useState } from "react";
import { Play, Pause, AlertTriangle, ShieldCheck, Activity, Layers, Eye, Gauge } from "lucide-react";
import { ShowcaseClipDetail, ShowcaseClipSummary } from "../types";
import { SpatialDigitalTwin3D } from "./SpatialDigitalTwin3D";

export const LiveDigitalTwinTab: React.FC = () => {
  const [clips, setClips] = useState<ShowcaseClipSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detail, setDetail] = useState<ShowcaseClipDetail | null>(null);
  const [frameIdx, setFrameIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(true);

  const [showPills, setShowPills] = useState<boolean>(true);
  const [showGat, setShowGat] = useState<boolean>(true);
  const [showDepth, setShowDepth] = useState<boolean>(false);
  const [showHud, setShowHud] = useState<boolean>(true);
  const [showTraj, setShowTraj] = useState<boolean>(true);

  useEffect(() => {
    fetch("/api/showcase-clips")
      .then((r) => r.json())
      .then((rows: ShowcaseClipSummary[]) => {
        setClips(rows);
        if (rows.length > 0) setSelectedId(rows[0].sample_id);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    fetch(`/api/showcase-clips/${selectedId}`)
      .then((r) => r.json())
      .then((d: ShowcaseClipDetail) => {
        setDetail(d);
        setFrameIdx(Math.max(0, Math.min(24, d.frames.length - 1)));
      })
      .catch(() => {});
  }, [selectedId]);

  useEffect(() => {
    if (!playing || !detail || detail.frames.length === 0) return;
    const timer = setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % detail.frames.length);
    }, 340);
    return () => clearInterval(timer);
  }, [playing, detail]);

  const frame = detail?.frames[frameIdx];
  const risk = frame?.risk_drivetwin ?? 0;
  const riskState =
    risk >= 0.7
      ? { label: "CRITICAL COLLISION ALERT", bg: "var(--tint-coral)", color: "#FF3B30", badge: "Critical Alert" }
      : risk >= 0.35
      ? { label: "EARLY CAUTION PRE-ALERT", bg: "var(--tint-amber)", color: "#FF9500", badge: "Caution" }
      : { label: "SMOOTH SAFE FLOW", bg: "var(--tint-mint)", color: "#34C759", badge: "Safe" };

  const chartW = 700;
  const chartH = 148;
  const padL = 38;
  const padR = 14;
  const padT = 12;
  const padB = 22;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const frames = detail?.frames ?? [];
  const toX = (i: number) => padL + (frames.length > 1 ? (i / (frames.length - 1)) * plotW : 0);
  const toY = (v: number) => padT + (1.0 - Math.max(0, Math.min(1, v))) * plotH;
  const makePath = (vals: number[]) =>
    vals.map((v, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(v).toFixed(1)}`).join(" ");

  const riskVals = frames.map((f) => f.risk_drivetwin);
  const riskLine = makePath(riskVals);
  const riskArea =
    frames.length > 0
      ? `${riskLine} L ${toX(frames.length - 1).toFixed(1)} ${toY(0).toFixed(1)} L ${toX(0).toFixed(1)} ${toY(0).toFixed(1)} Z`
      : "";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Frosted Playback & Layer Control Bar */}
      <div
        className="frosted-card"
        style={{
          padding: "11px 16px",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ink-secondary)" }}>Held-Out Stream:</span>
          <select
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            style={{
              padding: "6px 14px",
              borderRadius: 980,
              border: "1px solid var(--hairline)",
              background: "#FFFFFF",
              fontSize: 12.5,
              fontWeight: 600,
              color: "var(--ink-primary)",
            }}
          >
            {clips.map((c) => (
              <option key={c.sample_id} value={c.sample_id}>
                {c.sample_id} · {c.event_type} · {c.scene} ({c.weather})
              </option>
            ))}
          </select>

          <button className="pill-toggle" onClick={() => setPlaying((p) => !p)}>
            {playing ? <Pause size={13} /> : <Play size={13} />}
            {playing ? "Pause" : "Play"}
          </button>

          <input
            type="range"
            min={0}
            max={Math.max(0, frames.length - 1)}
            value={frameIdx}
            onChange={(e) => {
              setPlaying(false);
              setFrameIdx(Number(e.target.value));
            }}
            style={{ width: 120, accentColor: "#007AFF" }}
          />
          <span className="mono-num" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
            {frameIdx + 1}/{frames.length} · {frame ? `${frame.timestamp_s.toFixed(2)}s` : "0.00s"}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
          <button className={`pill-toggle ${showPills ? "on" : ""}`} onClick={() => setShowPills((s) => !s)}>
            <Layers size={12} /> YOLOv11n Agents
          </button>
          <button className={`pill-toggle ${showGat ? "on-indigo" : ""}`} onClick={() => setShowGat((s) => !s)}>
            <Activity size={12} /> GATv2 Vectors
          </button>
          <button className={`pill-toggle ${showDepth ? "on-amber" : ""}`} onClick={() => setShowDepth((s) => !s)}>
            <Eye size={12} /> Depth Heatmap
          </button>
          <button className={`pill-toggle ${showHud ? "on-teal" : ""}`} onClick={() => setShowHud((s) => !s)}>
            AR Windshield
          </button>
          <button className={`pill-toggle ${showTraj ? "on-teal" : ""}`} onClick={() => setShowTraj((s) => !s)}>
            3D Ribbons
          </button>
        </div>
      </div>

      {/* Main Dual Viewport: Left Dashcam AR + Right Three.js 3D Twin */}
      <div style={{ display: "grid", gridTemplateColumns: "1.05fr 1fr", gap: 16 }}>
        {/* Left Viewport */}
        <div className="apple-card" style={{ padding: 14, display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 13.5, fontWeight: 700 }}>Causal Dashcam Vision &amp; AR Windshield</span>
            <span className="status-badge" style={{ background: riskState.bg, color: riskState.color }}>
              {risk >= 0.7 ? <AlertTriangle size={12} /> : <ShieldCheck size={12} />}
              {riskState.badge} · {(risk * 100).toFixed(0)}%
            </span>
          </div>

          <div
            style={{
              position: "relative",
              width: "100%",
              height: 380,
              borderRadius: 14,
              overflow: "hidden",
              background: "#ECEEF2",
              border: "1px solid var(--hairline)",
            }}
          >
            {frame && (
              <img
                src={showDepth ? frame.depth_url : frame.raw_url}
                alt="Road Stream Frame"
                style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
              />
            )}

            <svg
              viewBox="0 0 640 360"
              preserveAspectRatio="none"
              style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
            >
              {showGat &&
                frame?.agents.map((ag, idx) => {
                  const w = ag.gatv2_ego_weight ?? 0.08;
                  if (w < 0.04) return null;
                  const ax = ag.bbox_norm[0] * 640;
                  const ay = ag.bbox_norm[1] * 360;
                  const edgeCol = w > 0.2 ? "#FF3B30" : "#5856D6";
                  return (
                    <g key={`vec-${idx}`}>
                      <line
                        x1={320}
                        y1={352}
                        x2={ax}
                        y2={ay}
                        stroke={edgeCol}
                        strokeWidth={Math.max(1.6, w * 18)}
                        strokeOpacity={Math.min(0.92, 0.35 + w * 2.5)}
                        strokeDasharray={w > 0.2 ? undefined : "5 4"}
                      />
                      <circle cx={ax} cy={ay} r={4 + w * 11} fill={edgeCol} fillOpacity={0.35} />
                    </g>
                  );
                })}

              {showPills &&
                frame?.agents.map((ag, idx) => {
                  const [xc, yc, bw, bh] = ag.bbox_norm;
                  const x = (xc - bw / 2) * 640;
                  const y = (yc - bh / 2) * 360;
                  const w = bw * 640;
                  const h = bh * 360;
                  return (
                    <g key={`box-${idx}`}>
                      <rect x={x} y={y} width={w} height={h} rx={7} fill="none" stroke={ag.color} strokeWidth={2.2} />
                      <rect
                        x={x}
                        y={Math.max(2, y - 19)}
                        width={Math.max(92, ag.cls_name.length * 6.4 + 42)}
                        height={17}
                        rx={8.5}
                        fill={ag.color}
                        fillOpacity={0.92}
                      />
                      <text x={x + 6} y={Math.max(14, y - 7)} fill="#FFFFFF" fontSize="10.5" fontWeight="700">
                        {ag.cls_name} · {ag.z_m.toFixed(1)}m
                      </text>
                    </g>
                  );
                })}
            </svg>

            {showHud && frame && (
              <div
                style={{
                  position: "absolute",
                  top: 12,
                  left: 12,
                  right: 12,
                  padding: "9px 15px",
                  borderRadius: 14,
                  background: "rgba(255, 255, 255, 0.86)",
                  backdropFilter: "blur(20px)",
                  WebkitBackdropFilter: "blur(20px)",
                  border: `1.5px solid ${
                    risk >= 0.7 ? "rgba(255,59,48,0.45)" : risk >= 0.35 ? "rgba(255,149,0,0.45)" : "rgba(0,199,190,0.45)"
                  }`,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  boxShadow: "0 4px 16px rgba(0,0,0,0.08)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ width: 9, height: 9, borderRadius: "50%", background: riskState.color }} />
                  <span style={{ fontSize: 12, fontWeight: 700 }}>{riskState.label}</span>
                </div>
                <div className="mono-num" style={{ display: "flex", gap: 14, fontSize: 11.5, fontWeight: 700 }}>
                  <span>
                    TTA:{" "}
                    <span style={{ color: riskState.color }}>
                      {frame.tta_gt_s !== null ? `${frame.tta_gt_s.toFixed(2)}s` : `${frame.tta_pred_s.toFixed(2)}s`}
                    </span>
                  </span>
                  <span>
                    Closing: <span style={{ color: "#007AFF" }}>{frame.max_closing_v_mps.toFixed(1)} m/s</span>
                  </span>
                  <span>
                    FOE Div: <span style={{ color: "#00C7BE" }}>{frame.flow_divergence.toFixed(2)}</span>
                  </span>
                  <span>
                    Z: <span style={{ color: "#5856D6" }}>{frame.min_depth_z_m.toFixed(1)} m</span>
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Viewport: Three.js 3D Spatial Twin */}
        <div className="apple-card" style={{ padding: 14, display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 13.5, fontWeight: 700 }}>3D Spatial Digital Twin</span>
            <span className="mono-num" style={{ fontSize: 12, fontWeight: 600, color: "var(--sys-blue)" }}>
              {frame?.agents.length ?? 0} Scale-Calibrated Agents
            </span>
          </div>
          <SpatialDigitalTwin3D
            agents={frame?.agents ?? []}
            riskScore={risk}
            closingSpeed={frame?.max_closing_v_mps ?? 0}
            showTrajectories={showTraj}
            showGatEdges={showGat}
          />
        </div>
      </div>

      {/* Bottom Colorful Live Telemetry Deck */}
      <div
        className="apple-card"
        style={{ padding: 16, display: "grid", gridTemplateColumns: "1.8fr 1.2fr", gap: 18, alignItems: "center" }}
      >
        <div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <span style={{ fontSize: 13.5, fontWeight: 700, display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Gauge size={15} color="#007AFF" /> Live Causal Collision Risk Curve
            </span>
            <span className="mono-num" style={{ fontSize: 12.5, fontWeight: 700, color: riskState.color }}>
              {(risk * 100).toFixed(1)}% Risk
            </span>
          </div>
          <svg viewBox={`0 0 ${chartW} ${chartH}`} style={{ width: "100%", height: 148, display: "block" }}>
            <rect x={padL} y={toY(0.35)} width={plotW} height={toY(0) - toY(0.35)} fill="#EAFBF5" fillOpacity={0.8} />
            <rect x={padL} y={toY(0.7)} width={plotW} height={toY(0.35) - toY(0.7)} fill="#FFF8EB" fillOpacity={0.8} />
            <rect x={padL} y={toY(1.0)} width={plotW} height={toY(0.7) - toY(1.0)} fill="#FFF2F1" fillOpacity={0.85} />
            <line x1={padL} y1={toY(0.7)} x2={padL + plotW} y2={toY(0.7)} stroke="#FF3B30" strokeWidth={1.2} strokeDasharray="4 4" />
            {[0.0, 0.35, 0.7, 1.0].map((tick) => (
              <text key={tick} x={padL - 6} y={toY(tick) + 4} textAnchor="end" fontSize="10" fill="#86868B" className="mono-num">
                {tick.toFixed(2)}
              </text>
            ))}
            {riskArea && <path d={riskArea} fill="#007AFF" fillOpacity={0.16} />}
            {riskLine && <path d={riskLine} fill="none" stroke="#007AFF" strokeWidth={2.8} />}
            {frames.length > 0 && (
              <g>
                <line x1={toX(frameIdx)} y1={padT} x2={toX(frameIdx)} y2={padT + plotH} stroke="#1D1D1F" strokeWidth={1.5} />
                <circle cx={toX(frameIdx)} cy={toY(risk)} r={5.5} fill={riskState.color} stroke="#FFFFFF" strokeWidth={2} />
              </g>
            )}
          </svg>
        </div>

        {/* Soft-Tinted Native Apple Telemetry Cards */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div className="stat-tile" style={{ background: "var(--tint-sky)" }}>
            <span className="stat-label">Apple Silicon MPS</span>
            <span className="stat-value mono-num" style={{ color: "var(--sys-blue)" }}>
              {frame ? `${frame.mps_fps.toFixed(0)} FPS` : "--"}
            </span>
            <span style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
              {frame ? `${frame.mps_latency_ms.toFixed(2)} ms / frame` : "--"}
            </span>
          </div>

          <div className="stat-tile" style={{ background: risk >= 0.7 ? "var(--tint-coral)" : "var(--tint-mint)" }}>
            <span className="stat-label">TTA Countdown</span>
            <span className="stat-value mono-num" style={{ color: riskState.color }}>
              {frame
                ? `${(frame.tta_gt_s !== null ? frame.tta_gt_s : frame.tta_pred_s).toFixed(2)} s`
                : "--"}
            </span>
            <span style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
              {risk >= 0.7 ? "Early Warning Active" : "Causal Horizon Margin"}
            </span>
          </div>

          <div className="stat-tile" style={{ background: "var(--tint-amber)" }}>
            <span className="stat-label">Closing Speed (-dZ/dt)</span>
            <span className="stat-value mono-num" style={{ color: "#C96A00" }}>
              {frame ? `${frame.max_closing_v_mps.toFixed(1)} m/s` : "--"}
            </span>
            <span style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
              {frame ? `FOE Div: ${frame.flow_divergence.toFixed(2)}` : "Optical Flow"}
            </span>
          </div>

          <div className="stat-tile" style={{ background: "var(--tint-indigo)" }}>
            <span className="stat-label">Closest Agent Range Z</span>
            <span className="stat-value mono-num" style={{ color: "var(--sys-indigo)" }}>
              {frame ? `${frame.min_depth_z_m.toFixed(1)} m` : "--"}
            </span>
            <span style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>Scale-Calibrated Prior</span>
          </div>
        </div>
      </div>
    </div>
  );
};
