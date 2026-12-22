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

    // Three steps sit on a single horizontal row
    const b1 = await page.getByText("1. Upload").boundingBox();
    const b2 = await page.getByText("2. Analyse").boundingBox();
    const b3 = await page.getByText("3. Investigate").boundingBox();
    expect(b1).not.toBeNull();
    expect(b2).not.toBeNull();
    expect(b3).not.toBeNull();
    expect(Math.abs(b1!.y - b2!.y)).toBeLessThan(4);
    expect(Math.abs(b2!.y - b3!.y)).toBeLessThan(4);

    // Dragging over the upload zone displays the cyan scan line
    const dropzone = page.getByTestId("upload-dropzone");
    await expect(page.getByTestId("upload-scan-line")).toHaveCount(0);
    await dropzone.dispatchEvent("dragover");
    await expect(page.getByTestId("upload-scan-line")).toBeVisible();
    await dropzone.dispatchEvent("dragleave");
    await expect(page.getByTestId("upload-scan-line")).toHaveCount(0);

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
    const citedChip = page.getByRole("dialog", { name: "Ask DroneGuard" }).locator("button", { hasText: /^F\d{3}$/ }).first();
    await expect(citedChip).toBeVisible();
    const chipFrame = (await citedChip.textContent())?.trim();
    await citedChip.click();
    await expect(page).toHaveURL(new RegExp(`frame=${chipFrame}`));
  });

  test("client validates bad extension and shows Gemini unavailable notice when disabled", async ({
    page,
  }) => {
    await page.route("**/health", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "ok",
          vision_backend: "gemini",
          model_ready: false,
          ai_enabled: false,
          model_name: "gemini-3.5-flash-lite",
          rpm_limit: 15,
          rpd_limit: 1000,
          requests_used_today: 0,
          requests_remaining_today: 1000,
          daily_limit_reached: false,
        }),
      })
    );
    await page.goto("/");
    await expect(page.getByText(/Gemini API key not configured/i).first()).toBeVisible();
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

  test("processing screen lights up batch frames together, shows cancel, and renders quota errors clearly", async ({
    page,
  }) => {
    await page.route("**/uploads/video", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          job_id: "job_mock_1",
          session_id: "video_footage1",
          from_file_cache: false,
        }),
      })
    );

    const runningPayload = {
      job_id: "job_mock_1",
      session_id: "video_footage1",
      status: "running",
      stage: "Analysing 1 of 10 (batch)",
      frames_done: 5,
      total_frames: 10,
      elapsed_s: 2.4,
      error_message: null,
    };

    await page.route("**/jobs/job_mock_1", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(runningPayload),
      })
    );

    await page.route("**/jobs/job_mock_1/events", (route) => {
      route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: `data: ${JSON.stringify(runningPayload)}\n\n`,
      });
    });

    await page.route("**/sessions/video_footage1/frames*", async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(Array.isArray(json) ? json.slice(0, 5) : []),
      });
    });

    await page.route("**/jobs/job_mock_1/cancel", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ job_id: "job_mock_1", cancelled: true }),
      })
    );

    await page.goto("/");
    const fileInput = page.locator('input[type="file"]').first();
    await fileInput.setInputFiles({
      name: "clip.mp4",
      mimeType: "video/mp4",
      buffer: Buffer.from("fake-mp4-bytes"),
    });
    await page.getByRole("button", { name: "Analyze video" }).click();

    await expect(page.getByTestId("processing-panel")).toBeVisible();
    await expect(page.getByText("Analysing 1 of 10 (batch)")).toBeVisible();
    await expect(page.getByText("5 of 10 frames analysed")).toBeVisible();

    // First 5 frames in the batch light up together; remaining 5 stay waiting
    await expect(page.getByTestId("frame-slot-F001")).toHaveAttribute("data-lit", "true");
    await expect(page.getByTestId("frame-slot-F005")).toHaveAttribute("data-lit", "true");
    await expect(page.getByTestId("frame-slot-F006")).toHaveAttribute("data-lit", "false");
    await expect(page.getByTestId("frame-slot-F010")).toHaveAttribute("data-lit", "false");

    // Cancel button is visible and clickable
    const cancelBtn = page.getByRole("button", { name: "Cancel" });
    await expect(cancelBtn).toBeVisible();
    await cancelBtn.click();

    // Quota error banner renders clearly when daily limit is reached
    await page.route("**/uploads/video", (route) =>
      route.fulfill({
        status: 429,
        contentType: "application/json",
        body: JSON.stringify({
          detail: "Daily free limit reached (1000/1000 requests used).",
        }),
      })
    );
    await page.evaluate(() => window.sessionStorage.clear());
    await page.goto("/");
    await page.locator('input[type="file"]').first().setInputFiles({
      name: "clip.mp4",
      mimeType: "video/mp4",
      buffer: Buffer.from("fake-mp4-bytes"),
    });
    await page.getByRole("button", { name: "Analyze video" }).click();
    await expect(page.getByTestId("quota-error-banner")).toBeVisible();
    await expect(page.getByRole("button", { name: "Use Quick mode" })).toBeVisible();
  });

  test("investigation desk shows compact stats, filmstrip, grouped incidents, and bidirectional box hover", async ({
    page,
  }) => {
    await page.goto("/analyses/video_footage1?frame=F002");

    await expect(page.getByTestId("summary-compact-stats")).toBeVisible();
    await expect(page.getByTestId("filmstrip-timeline")).toBeVisible();
    await expect(page.getByTestId("incidents-time-groups")).toBeVisible();
    await expect(page.getByText("What happened")).toBeVisible();
    await expect(page.getByText("Evidence frames")).toBeVisible();
    await expect(page.getByText("Recommended action")).toBeVisible();

    // Switch to Objects tab and verify bidirectional hover between object row and SVG box
    await page.getByRole("tab", { name: /Objects/i }).click();
    const firstRow = page.locator('[data-testid^="object-row-"]').first();
    await expect(firstRow).toBeVisible();
    const testId = await firstRow.getAttribute("data-testid");
    const detId = testId!.replace("object-row-", "");

    const matchingBox = page.getByTestId(`bbox-${detId}`);
    await expect(matchingBox).toBeVisible();

    await firstRow.hover();
    await expect(matchingBox).toHaveAttribute("data-selected", "true");

    await matchingBox.hover({ force: true });
    await expect(firstRow).toHaveAttribute("data-selected", "true");
  });

  test("? opens keyboard shortcuts help, A toggles Ask drawer, and mobile touch targets are >= 44px", async ({
    page,
  }) => {
    await page.goto("/analyses/video_footage1?frame=F001");
    await expect(page.getByText("1 / 13")).toBeVisible();

    // ? opens keyboard shortcuts dialog
    await page.keyboard.press("?");
    const helpDialog = page.getByRole("dialog", { name: "Keyboard shortcuts" });
    await expect(helpDialog).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(helpDialog).toHaveCount(0);

    // A opens Ask drawer, Escape closes it
    await page.keyboard.press("a");
    await expect(page.getByRole("dialog", { name: "Ask DroneGuard" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog", { name: "Ask DroneGuard" })).toHaveCount(0);

    // Mobile touch targets >= 44px
    await page.setViewportSize({ width: 390, height: 844 });
    const askBtnBox = await page.getByRole("button", { name: /^Ask$/i }).boundingBox();
    const newAnalysisBox = await page.getByRole("link", { name: "New analysis" }).boundingBox();
    expect(askBtnBox).not.toBeNull();
    expect(newAnalysisBox).not.toBeNull();
    expect(askBtnBox!.height).toBeGreaterThanOrEqual(44);
    expect(newAnalysisBox!.height).toBeGreaterThanOrEqual(44);
  });
});
