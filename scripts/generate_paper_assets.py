"""Orchestrator to export all 300-DPI DriveTwin-3D selection/evaluation figures (PNG + PDF) and UI showcase screenshots."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

from scripts.generate_eval_figures import generate_all_eval_figures
from scripts.generate_selection_figures import generate_all_selection_figures


def capture_ui_showcase_screenshots(ui_url: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ui_dir = out_dir / "ui_states"
    ui_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1520, "height": 960}, device_scale_factor=2)
        page.goto(ui_url, wait_until="networkidle")
        page.wait_for_timeout(1600)

        # Pause playback so frame state is crisp and deterministic for each UI case
        pause_btn = page.locator("button:has-text('Pause')")
        if pause_btn.count() > 0:
            pause_btn.first.click()
            page.wait_for_timeout(400)

        # Case 1: Positive Collision/Near-Miss default state (YOLOv11n + GATv2 + HUD + 3D Ribbons)
        case_pos = ui_dir / "ui_case1_positive_ar_3d.png"
        page.screenshot(path=str(case_pos), full_page=False)

        # Case 2: Toggle Depth Heatmap ON cleanly on positive clip
        depth_btn = page.locator("button:has-text('Depth Heatmap')")
        if depth_btn.count() > 0:
            depth_btn.first.click()
            page.wait_for_timeout(500)
            page.screenshot(path=str(ui_dir / "ui_case2_depth_heatmap.png"), full_page=False)
            depth_btn.first.click()
            page.wait_for_timeout(300)

        # Case 3: Switch to a Normal held-out clip via dropdown
        opts = page.locator("select option").all_text_contents()
        normal_idx = next((i for i, txt in enumerate(opts) if "normal" in txt.lower()), len(opts) - 1)
        if normal_idx >= 0 and len(opts) > 1:
            val = page.locator("select option").nth(normal_idx).get_attribute("value")
            if val:
                page.select_option("select", val)
                page.wait_for_timeout(900)
        page.screenshot(path=str(ui_dir / "ui_case3_normal_safe_flow.png"), full_page=False)
        browser.close()

    # Save primary UI composite figure (300 DPI PNG + PDF)
    img = Image.open(ui_dir / "ui_case1_positive_ar_3d.png").convert("RGB")
    img.save(out_dir / "fig21_demo_ui_showcase.png", dpi=(300, 300))
    img.save(out_dir / "fig21_demo_ui_showcase.pdf", resolution=300.0)
    print(f"Captured DriveTwin-3D UI screenshots (3 cases) -> {ui_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("exports/paper_assets"))
    parser.add_argument("--ui-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--skip-ui", action="store_true")
    args = parser.parse_args()

    generate_all_selection_figures(out_dir=args.out_dir)
    generate_all_eval_figures(out_dir=args.out_dir)
    if not args.skip_ui:
        try:
            capture_ui_showcase_screenshots(args.ui_url, args.out_dir)
        except Exception as exc:
            print(f"[warn] Playwright UI screenshot capture skipped/failed: {exc}")


if __name__ == "__main__":
    main()
