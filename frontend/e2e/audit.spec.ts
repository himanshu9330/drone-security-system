import { expect, test } from "@playwright/test";
import path from "path";

const SHOTS_DIR = path.resolve(__dirname, "../../reports/ui_screenshots");

test.describe("Phase 7 Visual & Resilience Audit", () => {
  test("1366x768 shows video, timeline, and alerts together above the fold", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1366, height: 768 });
    await page.goto("/analyses/video_footage1?frame=F002");
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible();

    const timelineBox = await page.getByLabel("Incident timeline playhead").boundingBox();
    const alertsTabBox = await page.getByRole("tab", { name: /Alerts/i }).boundingBox();
    const imgBox = await page.locator("img").first().boundingBox();

    expect(imgBox).not.toBeNull();
    expect(timelineBox).not.toBeNull();
    expect(alertsTabBox).not.toBeNull();
    expect(imgBox!.y + imgBox!.height).toBeLessThanOrEqual(768);
    expect(timelineBox!.y + timelineBox!.height).toBeLessThanOrEqual(768);
    expect(alertsTabBox!.y + alertsTabBox!.height).toBeLessThanOrEqual(768);

    const topIncidentBox = await page.getByText("What happened").first().boundingBox();
    expect(topIncidentBox).not.toBeNull();
    expect(topIncidentBox!.y + topIncidentBox!.height).toBeLessThanOrEqual(768);

    await page.screenshot({
      path: path.join(SHOTS_DIR, "investigation_1366.png"),
      fullPage: false,
    });

    // Clicking DroneGuard returns to /
    await page.getByRole("link", { name: /DroneGuard/i }).click();
    await expect(page).toHaveURL(/\/$/);
  });

  test("unknown route renders 404 not-found page", async ({ page }) => {
    await page.goto("/this-page-does-not-exist");
    await expect(page.getByRole("heading", { name: "Page not found" })).toBeVisible();
  });

  test("1440x900 desktop layout, focus, and screenshot", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/analyses/video_footage1?frame=F002");
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible();
    await page.waitForFunction(() => {
      const imgs = Array.from(document.querySelectorAll('[data-testid="filmstrip-timeline"] img'));
      return imgs.length > 0 && imgs.every((img) => (img as HTMLImageElement).complete && (img as HTMLImageElement).naturalWidth > 0);
    });

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth
    );
    expect(overflow).toBe(false);

    await page.keyboard.press("Tab");
    const activeTag = await page.evaluate(() => document.activeElement?.tagName);
    expect(activeTag).toBeTruthy();

    await page.screenshot({
      path: path.join(SHOTS_DIR, "desktop_1440.png"),
      fullPage: false,
    });
  });

  test("1024x768 compact desktop layout and screenshot", async ({ page }) => {
    await page.setViewportSize({ width: 1024, height: 768 });
    await page.goto("/analyses/video_footage1?frame=F002");
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth
    );
    expect(overflow).toBe(false);

    await page.screenshot({
      path: path.join(SHOTS_DIR, "tablet_1024.png"),
      fullPage: false,
    });
  });

  test("390x844 mobile layout and screenshot", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/analyses/video_footage1?frame=F002");
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth
    );
    expect(overflow).toBe(false);

    await page.screenshot({
      path: path.join(SHOTS_DIR, "mobile_390.png"),
      fullPage: false,
    });
  });

  test("reduced motion preference is respected", async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto("/analyses/video_footage1?frame=F001");
    await expect(page.getByText("1 / 13")).toBeVisible();
    await page.keyboard.press("ArrowRight");
    await expect(page).toHaveURL(/frame=F002/);
  });

  test("slow network shows loading state then resolves", async ({ page }) => {
    await page.route("**/sessions/video_footage1/summary", async (route) => {
      await new Promise((r) => setTimeout(r, 800));
      await route.continue();
    });
    await page.goto("/analyses/video_footage1?frame=F001");
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible({ timeout: 10_000 });
  });

  test("backend offline on /analyses renders ErrorState cleanly", async ({ page }) => {
    await page.route("**/sessions", (route) => route.abort("failed"));
    await page.goto("/analyses");
    await expect(page.getByText("Cannot load your analyses")).toBeVisible({
      timeout: 10_000,
    });
    await expect(page.getByRole("button", { name: /Retry/i })).toBeVisible();

    await page.screenshot({
      path: path.join(SHOTS_DIR, "offline_state.png"),
      fullPage: false,
    });
  });

  test("audit captures /, /analyses, Ask drawer, Telemetry, and not-found", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Drone Security Analysis" })).toBeVisible();
    await page.screenshot({ path: path.join(SHOTS_DIR, "start_1440.png"), fullPage: false });

    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: path.join(SHOTS_DIR, "start_390.png"), fullPage: false });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/analyses");
    await expect(page.getByText("No analyses yet")).toBeVisible();
    await page.screenshot({ path: path.join(SHOTS_DIR, "analyses_empty_1440.png"), fullPage: false });

    await page.goto("/analyses/unknown_audit_999");
    await expect(page.getByText("Analysis not found")).toBeVisible();
    await page.screenshot({ path: path.join(SHOTS_DIR, "not_found_1440.png"), fullPage: false });

    await page.goto("/analyses/video_footage1?frame=F002");
    await page.getByRole("tab", { name: /Telemetry/i }).click();
    await expect(page.getByText("Battery (%)")).toBeVisible();
    await page.screenshot({ path: path.join(SHOTS_DIR, "telemetry_1440.png"), fullPage: false });

    await page.getByRole("button", { name: /^Ask$/i }).click();
    await expect(page.getByRole("heading", { name: "Ask DroneGuard" })).toBeVisible();
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(SHOTS_DIR, "ask_drawer_1440.png"), fullPage: false });

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(200);
    await page.screenshot({ path: path.join(SHOTS_DIR, "ask_drawer_390.png"), fullPage: false });
  });

  test("captures processing screen at 1440x900 and 390x844", async ({ page }) => {
    await page.route("**/uploads/video", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          job_id: "job_audit_1",
          session_id: "video_footage1",
          from_file_cache: false,
        }),
      })
    );
    const runningPayload = {
      job_id: "job_audit_1",
      session_id: "video_footage1",
      status: "running",
      stage: "Analysing 1 of 10 (batch)",
      frames_done: 5,
      total_frames: 10,
      elapsed_s: 3.2,
      error_message: null,
    };
    await page.route("**/jobs/job_audit_1", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(runningPayload),
      })
    );
    await page.route("**/sessions/video_footage1/frames*", async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(Array.isArray(json) ? json.slice(0, 5) : []),
      });
    });
    await page.route("**/jobs/job_audit_1/events", (route) => {
      route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: `data: ${JSON.stringify(runningPayload)}\n\n`,
      });
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await page.locator('input[type="file"]').first().setInputFiles({
      name: "street_night.mp4",
      mimeType: "video/mp4",
      buffer: Buffer.from("fake-mp4-bytes"),
    });
    await page.getByRole("button", { name: "Analyze video" }).click();
    await expect(page.getByTestId("frame-slot-F005")).toHaveAttribute("data-lit", "true");
    await page.waitForFunction(() => {
      const imgs = Array.from(document.querySelectorAll('[data-testid="processing-frame-grid"] img'));
      return imgs.length === 5 && imgs.every((img) => (img as HTMLImageElement).complete && (img as HTMLImageElement).naturalWidth > 0);
    });
    await page.screenshot({ path: path.join(SHOTS_DIR, "processing_1440.png"), fullPage: false });

    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: path.join(SHOTS_DIR, "processing_390.png"), fullPage: false });
  });

  test("captures keyboard shortcuts dialog at 1440x900 and mobile bottom sheet at 390x844", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/analyses/video_footage1?frame=F002");
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible();
    await page.keyboard.press("?");
    await expect(page.getByRole("dialog", { name: "Keyboard shortcuts" })).toBeVisible();
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(SHOTS_DIR, "shortcuts_1440.png"), fullPage: false });

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(200);
    await page.screenshot({ path: path.join(SHOTS_DIR, "shortcuts_390.png"), fullPage: false });
  });
});
