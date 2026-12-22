import { defineConfig } from "@playwright/test";

const pythonBin =
  process.platform === "win32"
    ? "C:\\Users\\HP\\AppData\\Local\\Programs\\Python\\Python311\\python.exe"
    : "python";

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  retries: 0,
  use: {
    baseURL: "http://localhost:3012",
    headless: true,
  },
  webServer: [
    {
      command: `"${pythonBin}" -m uvicorn backend.app:create_app --factory --host localhost --port 8000`,
      cwd: "..",
      env: {
        FRONTEND_ORIGIN: "http://localhost:3012",
      },
      url: "http://localhost:8000/health",
      reuseExistingServer: !process.env.CI,
      timeout: 30_000,
    },
    {
      command: "npx next start -p 3012",
      url: "http://localhost:3012/",
      reuseExistingServer: !process.env.CI,
      timeout: 30_000,
    },
  ],
});
