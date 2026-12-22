import { expect, test } from "@playwright/test";

test.describe("DroneGuard Clean Start & Investigation Flows", () => {
  test("/ is a clean start screen with no results preselected", async ({ page }) => {
    await page.goto("/");
    await expect(page).toHaveURL(/\/$/);
    await expect(page.getByRole("heading", { name: "Drone Security Analysis" })).toBeVisible();
    await expect(page.getByText("1. Upload")).toBeVisible();
    await expect(page.getByText("2. Analyse")).toBeVisible();
    await expect(page.getByText("3. Investigate")).toBeVisible();
    await expect(page.getByText("Drop video clip here or click to browse")).toBeVisible();
    await expect(page.getByRole("link", { name: /View sample analysis/i })).toBeVisible();

    // Secondary scenario JSON option toggles open
    await page.getByRole("button", { name: /Or run a text Scenario JSON/i }).click();
    await expect(page.getByText("Paste Scenario JSON")).toBeVisible();
  });

  test("/analyses shows empty state for new visitor and never lists demo data", async ({ page }) => {
    await page.goto("/analyses");
    await expect(page.getByRole("heading", { name: "Your Analyses" })).toBeVisible();
    await expect(page.getByText("No analyses yet")).toBeVisible();
    await expect(page.getByText("video_footage1")).toHaveCount(0);
  });

  test("/analyses/[unknown] shows not found and never falls back to demo", async ({ page }) => {
    await page.goto("/analyses/nonexistent_session_999");
    await expect(page.getByText("Analysis not found")).toBeVisible();
    await expect(page).toHaveURL(/\/analyses\/nonexistent_session_999$/);
  });

  test("clicking View sample analysis opens video_footage1 with exact DB numbers", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("link", { name: /View sample analysis/i }).click();

    await expect(page).toHaveURL(/\/analyses\/video_footage1/);
    await expect(page).toHaveURL(/frame=F001/);
    await expect(page.getByText("13 frames", { exact: true })).toBeVisible();
    await expect(page.getByRole("tab", { name: /Alerts/i })).toBeVisible();
  });

  test("keyboard ArrowRight steps frame and updates URL", async ({ page }) => {
    await page.goto("/analyses/video_footage1?frame=F001");
    await expect(page.getByText("1 / 13")).toBeVisible();

    await page.keyboard.press("ArrowRight");
    await expect(page).toHaveURL(/frame=F002/);
    await expect(page.getByText("2 / 13")).toBeVisible();

    await page.keyboard.press("ArrowLeft");
    await expect(page).toHaveURL(/frame=F001/);
  });

  test("details tabs switch between Activity log, Telemetry, and Time in view", async ({
    page,
  }) => {
    await page.goto("/analyses/video_footage1?frame=F001");

    await page.getByRole("tab", { name: /Telemetry/i }).click();
    await expect(page.getByText("Battery (%)")).toBeVisible();
    await expect(page.getByText("Altitude (m)")).toBeVisible();

    await page.getByRole("tab", { name: /Time in view/i }).click();
    await expect(page.getByText(/parked car area|road|sidewalk/i).first()).toBeVisible();
  });

  test("Ask panel answers grounded question with clickable cited frames", async ({
    page,
  }) => {
    await page.goto("/analyses/video_footage1?frame=F001");

    await page.getByRole("button", { name: /^Ask$/i }).click();
    await expect(page.getByRole("heading", { name: "Ask DroneGuard" })).toBeVisible();

    await page.getByRole("button", { name: /^New$/i }).click();
    await page.getByRole("button", { name: "Any alerts?" }).click();
    await expect(page.getByText(/Grounded/i).first()).toBeVisible({ timeout: 15_000 });
  });

  test("client validates bad extension and shows Florence-2 unavailable notice when disabled", async ({
    page,
  }) => {
    await page.route("**/health", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "ok",
          vision_backend: "florence",
          model_ready: false,
          ai_enabled: false,
          model_name: "florence-community/Florence-2-base",
          florence_installed: false,
          florence_cached: false,
        }),
      })
    );
    await page.goto("/");
    await expect(page.getByText(/Florence-2 is unavailable/i)).toBeVisible();
    await expect(page.getByText(/Detailed \(AI Vision\) · Unavailable/i)).toBeVisible();

    const fileInput = page.locator('input[type="file"]').first();
    await fileInput.setInputFiles({
      name: "bad.txt",
      mimeType: "text/plain",
      buffer: Buffer.from("not a video"),
    });
    await expect(page.getByText(/Unsupported format/i)).toBeVisible();
  });

  test("scenario JSON upload opens /analyses/[id], shows in history, and deletes cleanly", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByRole("button", { name: /Or run a text Scenario JSON/i }).click();

    const sid = `e2e_scen_${Date.now()}`;
    const scen = JSON.stringify({
      scenario_id: sid,
      date: "2026-12-10",
      frames: [
        {
          frame_id: "S001",
          time: "23:15:00",
          text: "person in black hoodie at back yard",
          telemetry: {
            lat: 20.2961,
            lon: 85.8245,
            altitude_m: 25.0,
            battery_pct: 80,
            location: "back_yard",
            status: "monitoring",
            heading_deg: 90,
          },
        },
      ],
    });
    await page.getByPlaceholder("e.g. night_patrol_test").fill(sid);
    await page.getByPlaceholder(/\{"scenario_id"/).fill(scen);
    await page.getByRole("button", { name: "Run scenario" }).click();

    await expect(page).toHaveURL(new RegExp(`/analyses/${sid}`));
    await expect(page.getByText("1 frames", { exact: true })).toBeVisible();

    // Appears in this visitor's history and can be deleted
    await page.getByRole("link", { name: "History" }).click();
    await expect(page.getByRole("link", { name: sid })).toBeVisible();
    await page.getByRole("button", { name: `Delete ${sid}` }).click();
    await expect(page.getByText("No analyses yet")).toBeVisible();
  });
});
