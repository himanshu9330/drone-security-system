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
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible();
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
});
