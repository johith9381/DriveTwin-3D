import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { AgentDetection } from "../types";

interface Props {
  agents: AgentDetection[];
  riskScore: number;
  closingSpeed: number;
  showTrajectories: boolean;
  showGatEdges: boolean;
}

export const SpatialDigitalTwin3D: React.FC<Props> = ({
  agents,
  riskScore,
  closingSpeed,
  showTrajectories,
  showGatEdges,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneStateRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    dynamicGroup: THREE.Group;
    egoRing: THREE.Mesh;
    orbitAngle: number;
    orbitPitch: number;
    zoom: number;
  } | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 380;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#F0F2F5");
    scene.fog = new THREE.Fog("#F0F2F5", 45, 95);

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 180);
    camera.position.set(0, 11.5, 13.5);
    camera.lookAt(0, 0.6, -16);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    // Bright daylight architectural lighting
    const hemi = new THREE.HemisphereLight("#FFFFFF", "#DCE3EC", 1.15);
    scene.add(hemi);

    const sun = new THREE.DirectionalLight("#FFFFFF", 1.1);
    sun.position.set(14, 28, 12);
    sun.castShadow = true;
    sun.shadow.mapSize.width = 1024;
    sun.shadow.mapSize.height = 1024;
    scene.add(sun);

    // Architectural daylight ground plane (#F0F2F5)
    const groundGeo = new THREE.PlaneGeometry(110, 150);
    const groundMat = new THREE.MeshStandardMaterial({ color: "#F0F2F5", roughness: 0.92, metalness: 0.02 });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.z = -35;
    ground.receiveShadow = true;
    scene.add(ground);

    // Road asphalt slab (bright architectural slate-pearl)
    const roadGeo = new THREE.PlaneGeometry(14.0, 120);
    const roadMat = new THREE.MeshStandardMaterial({ color: "#E5E8EE", roughness: 0.85 });
    const road = new THREE.Mesh(roadGeo, roadMat);
    road.rotation.x = -Math.PI / 2;
    road.position.set(0, 0.01, -35);
    road.receiveShadow = true;
    scene.add(road);

    // Crisp #D2D2D7 lane & shoulder markings + distance rings
    const lineMat = new THREE.MeshBasicMaterial({ color: "#B8BAC2" });
    for (const lx of [-7.0, 7.0]) {
      const edge = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 120), lineMat);
      edge.rotation.x = -Math.PI / 2;
      edge.position.set(lx, 0.02, -35);
      scene.add(edge);
    }
    for (const lx of [-2.4, 2.4]) {
      for (let z = 4; z >= -85; z -= 5.0) {
        const dash = new THREE.Mesh(new THREE.PlaneGeometry(0.12, 2.4), lineMat);
        dash.rotation.x = -Math.PI / 2;
        dash.position.set(lx, 0.02, z);
        scene.add(dash);
      }
    }
    // Distance grid arcs every 15m
    const ringMat = new THREE.MeshBasicMaterial({ color: "#D2D2D7", side: THREE.DoubleSide });
    for (const dist of [12, 24, 36, 48]) {
      const arc = new THREE.Mesh(new THREE.RingGeometry(dist - 0.06, dist + 0.06, 64, 1, Math.PI * 0.25, Math.PI * 0.5), ringMat);
      arc.rotation.x = -Math.PI / 2;
      arc.position.set(0, 0.025, 0);
      scene.add(arc);
    }

    // Ego Vehicle (System Blue #007AFF)
    const egoGroup = new THREE.Group();
    const egoBody = new THREE.Mesh(
      new THREE.BoxGeometry(1.85, 1.05, 4.1),
      new THREE.MeshStandardMaterial({ color: "#007AFF", roughness: 0.28, metalness: 0.18 })
    );
    egoBody.position.y = 0.62;
    egoBody.castShadow = true;
    egoGroup.add(egoBody);

    const egoCabin = new THREE.Mesh(
      new THREE.BoxGeometry(1.55, 0.6, 2.1),
      new THREE.MeshStandardMaterial({ color: "#EBF5FF", roughness: 0.15, metalness: 0.35 })
    );
    egoCabin.position.set(0, 1.32, 0.15);
    egoGroup.add(egoCabin);

    // Ego forward safe trajectory cone (System Teal #00C7BE)
    const coneGeo = new THREE.PlaneGeometry(2.4, 14.0);
    const coneMat = new THREE.MeshBasicMaterial({
      color: "#00C7BE",
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
    });
    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.rotation.x = -Math.PI / 2;
    cone.position.set(0, 0.04, -9.2);
    egoGroup.add(cone);

    // Pulsing spatial risk ring around Ego
    const egoRingGeo = new THREE.RingGeometry(2.6, 3.05, 48);
    const egoRingMat = new THREE.MeshBasicMaterial({
      color: "#34C759",
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
    });
    const egoRing = new THREE.Mesh(egoRingGeo, egoRingMat);
    egoRing.rotation.x = -Math.PI / 2;
    egoRing.position.set(0, 0.05, 0);
    egoGroup.add(egoRing);

    scene.add(egoGroup);

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);

    sceneStateRef.current = {
      scene,
      camera,
      renderer,
      dynamicGroup,
      egoRing,
      orbitAngle: 0.0,
      orbitPitch: 0.52,
      zoom: 17.5,
    };

    // Interactive mouse drag orbit
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    const onDown = (e: MouseEvent) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    };
    const onMove = (e: MouseEvent) => {
      if (!dragging || !sceneStateRef.current) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      sceneStateRef.current.orbitAngle = Math.max(-0.9, Math.min(0.9, sceneStateRef.current.orbitAngle - dx * 0.005));
      sceneStateRef.current.orbitPitch = Math.max(0.25, Math.min(1.15, sceneStateRef.current.orbitPitch + dy * 0.004));
    };
    const onUp = () => {
      dragging = false;
    };
    const dom = renderer.domElement;
    dom.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);

    let rafId = 0;
    const clock = new THREE.Clock();
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const st = sceneStateRef.current;
      if (!st) return;
      const t = clock.getElapsedTime();
      const pulse = 1.0 + 0.12 * Math.sin(t * 4.5);
      st.egoRing.scale.set(pulse, pulse, 1.0);

      // Smooth orbital camera around ego-forward center (0, 0, -10)
      const cx = Math.sin(st.orbitAngle) * st.zoom;
      const cz = 5.0 + Math.cos(st.orbitAngle) * st.zoom * 0.65;
      const cy = st.orbitPitch * st.zoom * 0.95;
      st.camera.position.set(cx, cy, cz);
      st.camera.lookAt(0, 0.7, -14);
      st.renderer.render(st.scene, st.camera);
    };
    animate();

    const handleResize = () => {
      if (!container || !sceneStateRef.current) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 380;
      sceneStateRef.current.camera.aspect = w / h;
      sceneStateRef.current.camera.updateProjectionMatrix();
      sceneStateRef.current.renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(rafId);
      dom.removeEventListener("mousedown", onDown);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("resize", handleResize);
      renderer.dispose();
    };
  }, []);

  // Update dynamic 3D traffic actors, trajectory ribbons, risk rings, and GATv2 beams
  useEffect(() => {
    const st = sceneStateRef.current;
    if (!st) return;

    const ringMat = st.egoRing.material as THREE.MeshBasicMaterial;
    if (riskScore >= 0.7) {
      ringMat.color.set("#FF3B30");
      ringMat.opacity = 0.75;
    } else if (riskScore >= 0.35) {
      ringMat.color.set("#FF9500");
      ringMat.opacity = 0.62;
    } else {
      ringMat.color.set("#34C759");
      ringMat.opacity = 0.48;
    }

    while (st.dynamicGroup.children.length > 0) {
      const child = st.dynamicGroup.children[0];
      st.dynamicGroup.remove(child);
    }

    agents.forEach((ag) => {
      const ax = Math.max(-9.5, Math.min(9.5, ag.x_m));
      const az = -Math.max(2.8, Math.min(58.0, ag.z_m));

      // Dimensions by road-agent class
      let dims: [number, number, number] = [1.8, 1.35, 3.8];
      if (ag.ui_group === "Two-Wheeler") dims = [0.75, 1.25, 2.0];
      else if (ag.ui_group === "Truck/Bus" || ag.cls_name === "truck" || ag.cls_name === "bus") dims = [2.35, 2.6, 6.2];
      else if (ag.ui_group === "Pedestrian" || ag.cls_name === "person") dims = [0.65, 1.65, 0.65];

      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(dims[0], dims[1], dims[2]),
        new THREE.MeshStandardMaterial({ color: ag.color, roughness: 0.32, metalness: 0.15 })
      );
      mesh.position.set(ax, dims[1] / 2 + 0.02, az);
      mesh.castShadow = true;
      st.dynamicGroup.add(mesh);

      const attnW = ag.gatv2_ego_weight ?? 0.08;
      const isHazard = ag.inv_ttc > 0.22 || attnW > 0.18 || (riskScore >= 0.7 && Math.abs(ax) < 2.8 && Math.abs(az) < 22);

      // Pulsing spatial risk ring around hazardous agents
      if (isHazard || riskScore >= 0.35) {
        const ringColor = isHazard && riskScore >= 0.65 ? "#FF3B30" : isHazard ? "#FF9500" : "#00C7BE";
        const rMesh = new THREE.Mesh(
          new THREE.RingGeometry(1.5, 1.85, 32),
          new THREE.MeshBasicMaterial({ color: ringColor, transparent: true, opacity: 0.68, side: THREE.DoubleSide })
        );
        rMesh.rotation.x = -Math.PI / 2;
        rMesh.position.set(ax, 0.04, az);
        st.dynamicGroup.add(rMesh);
      }

      // 2.0s Predicted Trajectory Ribbon (Teal / Amber / Crimson)
      if (showTrajectories) {
        const ribbonColor =
          isHazard && riskScore >= 0.65 ? "#FF3B30" : isHazard || ag.v_rel > 2.5 ? "#FF9500" : "#00C7BE";
        const pts: THREE.Vector3[] = [new THREE.Vector3(ax, 0.12, az)];
        const steps = ag.traj_2s && ag.traj_2s.length > 0 ? ag.traj_2s : [
          { dx: ag.v_lat * 0.5, dz: ag.v_rel * 0.5 },
          { dx: ag.v_lat * 1.0, dz: ag.v_rel * 1.0 },
          { dx: ag.v_lat * 1.5, dz: ag.v_rel * 1.5 },
          { dx: ag.v_lat * 2.0, dz: ag.v_rel * 2.0 },
        ];
        steps.forEach((s, i) => {
          const frac = (i + 1) * 0.5;
          const px = ax + Math.max(-3.0, Math.min(3.0, s.dx * 0.35 + ag.v_lat * frac * 0.25));
          const pz = az + Math.max(-8.0, Math.min(10.0, ag.v_rel * frac * 0.45));
          pts.push(new THREE.Vector3(px, 0.12, pz));
        });
        const curve = new THREE.CatmullRomCurve3(pts);
        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 14, 0.16, 6, false),
          new THREE.MeshBasicMaterial({ color: ribbonColor, transparent: true, opacity: 0.65 })
        );
        st.dynamicGroup.add(tube);
      }

      // GATv2 Attention Beam from Ego (0, 0.7, 0) to Agent
      if (showGatEdges && attnW > 0.05) {
        const beamCol = attnW > 0.2 ? "#FF3B30" : "#5856D6";
        const beamCurve = new THREE.LineCurve3(
          new THREE.Vector3(0, 0.55, -1.2),
          new THREE.Vector3(ax, 0.55, az)
        );
        const beam = new THREE.Mesh(
          new THREE.TubeGeometry(beamCurve, 4, 0.03 + attnW * 0.16, 5, false),
          new THREE.MeshBasicMaterial({ color: beamCol, transparent: true, opacity: Math.min(0.85, 0.25 + attnW * 2.2) })
        );
        st.dynamicGroup.add(beam);
      }
    });
  }, [agents, riskScore, closingSpeed, showTrajectories, showGatEdges]);

  return (
    <div style={{ position: "relative", width: "100%", height: "375px", borderRadius: "12px", overflow: "hidden", border: "1px solid rgba(0,0,0,0.08)" }}>
      <div ref={mountRef} style={{ width: "100%", height: "100%", cursor: "grab" }} />
      <div
        className="frosted-card"
        style={{
          position: "absolute",
          top: 10,
          left: 10,
          padding: "6px 11px",
          fontSize: 11.5,
          fontWeight: 600,
          display: "flex",
          gap: 10,
          alignItems: "center",
          borderRadius: 10,
        }}
      >
        <span style={{ color: "#1D1D1F" }}>3D Spatial Twin</span>
        <span style={{ color: "#007AFF" }}>● Car/SUV</span>
        <span style={{ color: "#5856D6" }}>● Truck/Bus</span>
        <span style={{ color: "#FF9500" }}>● Two-Wheeler</span>
        <span style={{ color: "#00C7BE" }}>━ 2.0s Ribbon</span>
      </div>
      <div
        style={{
          position: "absolute",
          bottom: 10,
          right: 12,
          fontSize: 11,
          color: "#515154",
          background: "rgba(255,255,255,0.82)",
          padding: "3px 8px",
          borderRadius: 8,
        }}
      >
        Drag to orbit 3D scene
      </div>
    </div>
  );
};
