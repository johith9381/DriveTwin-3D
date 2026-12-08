export interface ShowcaseClipSummary {
  sample_id: string;
  event_type: string;
  label: number;
  weather: string;
  lighting: string;
  scene: string;
  n_frames: number;
  holdout_prob_500ms: number;
  peak_risk: number;
}

export interface AgentDetection {
  track_id: number;
  cls_name: string;
  ui_group: string;
  color: string;
  conf: number;
  bbox_norm: [number, number, number, number];
  z_m: number;
  x_m: number;
  v_rel: number;
  v_lat: number;
  inv_ttc: number;
  gatv2_ego_weight?: number;
  traj_2s?: Array<{ dx: number; dz: number }>;
}

export interface FrameTelemetry {
  t_idx: number;
  timestamp_s: number;
  tta_gt_s: number | null;
  tta_pred_s: number;
  min_depth_z_m: number;
  max_closing_v_mps: number;
  flow_divergence: number;
  risk_drivetwin: number;
  mps_fps: number;
  mps_latency_ms: number;
  raw_url: string;
  depth_url: string;
  agents: AgentDetection[];
}

export interface ShowcaseClipDetail {
  sample_id: string;
  dataset: string;
  event_type: string;
  label: number;
  weather: string;
  lighting: string;
  scene: string;
  time_of_event: number | null;
  holdout_prob_500ms: number;
  frames: FrameTelemetry[];
}
