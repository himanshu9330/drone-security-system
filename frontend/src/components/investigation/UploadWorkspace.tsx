"use client";

import React, { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  FileCode2,
  Film,
  RefreshCw,
  Upload,
} from "lucide-react";
import {
  cancelJob,
  fetchFrames,
  fetchJobStatus,
  jobEventsUrl,
  uploadScenario,
  uploadVideo,
  type HealthResponse,
  type JobEventPayload,
} from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { useToast } from "@/components/ui/Toast";
import { ProcessingPanel } from "@/components/investigation/ProcessingPanel";

interface UploadWorkspaceProps {
  demoMode?: boolean;
  health?: HealthResponse;
  onSessionReady: (sessionId: string) => void;
}

const MAX_BYTES = 50 * 1024 * 1024;
const MAX_DURATION_S = 60;
const ALLOWED_EXTS = [".mp4", ".mov", ".avi"];
const ACTIVE_JOB_STORAGE_KEY = "dg_active_job";

function readStoredJob(): {
  jobId: string;
  sessionId: string;
  fromCache: boolean;
} | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.sessionStorage.getItem(ACTIVE_JOB_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed?.jobId && parsed?.sessionId) return parsed;
  } catch {
    // ignore
  }
  return null;
}

function writeStoredJob(
  job: { jobId: string; sessionId: string; fromCache: boolean } | null
) {
  if (typeof window === "undefined") return;
  try {
    if (job) {
      window.sessionStorage.setItem(ACTIVE_JOB_STORAGE_KEY, JSON.stringify(job));
    } else {
      window.sessionStorage.removeItem(ACTIVE_JOB_STORAGE_KEY);
    }
  } catch {
    // ignore
  }
}

function probeVideoDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    if (typeof document === "undefined") {
      resolve(null);
      return;
    }
    const url = URL.createObjectURL(file);
    const video = document.createElement("video");
    video.preload = "metadata";
    const cleanup = () => {
      URL.revokeObjectURL(url);
      video.removeAttribute("src");
    };
    video.onloadedmetadata = () => {
      const dur = Number.isFinite(video.duration) ? video.duration : null;
      cleanup();
      resolve(dur);
    };
    video.onerror = () => {
      cleanup();
      resolve(null);
    };
    video.src = url;
  });
}

function isQuotaErrorMessage(msg: string | null): boolean {
  if (!msg) return false;
  const s = msg.toLowerCase();
  return (
    s.includes("daily free limit") ||
    s.includes("quota") ||
    s.includes("rate limit") ||
    s.includes("resource_exhausted") ||
    s.includes("429")
  );
}

export function UploadWorkspace({
  demoMode = false,
  health,
  onSessionReady,
}: UploadWorkspaceProps) {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const dailyLimitReached = Boolean(health?.daily_limit_reached);
  const visionUnavailable = Boolean(health && !health.ai_enabled);

  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [modeChoice, setModeChoice] = useState<"auto" | "basic">("auto");
  const [customSessionId, setCustomSessionId] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [activeJob, setActiveJob] = useState<{
    jobId: string;
    sessionId: string;
    fromCache: boolean;
  } | null>(null);
  const [jobEvent, setJobEvent] = useState<JobEventPayload | null>(null);

  const [showScenario, setShowScenario] = useState(false);
  const [scenarioText, setScenarioText] = useState("");
  const [scenarioSessionId, setScenarioSessionId] = useState("");

  const effectiveMode: "auto" | "basic" = visionUnavailable ? "basic" : modeChoice;

  // Recover in-progress job across page refresh
  useEffect(() => {
    const stored = readStoredJob();
    if (!stored) return;
    let cancelled = false;
    fetchJobStatus(stored.jobId)
      .then((status) => {
        if (cancelled) return;
        if (status.status === "done") {
          writeStoredJob(null);
          queryClient.invalidateQueries({ queryKey: ["sessions"] });
          onSessionReady(status.session_id || stored.sessionId);
        } else if (status.status === "error") {
          writeStoredJob(null);
          setErrorMsg(status.error_message || "Video processing failed.");
        } else if (status.status === "cancelled") {
          writeStoredJob(null);
        } else {
          setJobEvent(status);
          setActiveJob(stored);
        }
      })
      .catch(() => {
        if (!cancelled) writeStoredJob(null);
      });
    return () => {
      cancelled = true;
    };
  }, [onSessionReady, queryClient]);

  const validateAndSetFile = async (file: File | null) => {
    setErrorMsg(null);
    if (!file) {
      setSelectedFile(null);
      return;
    }
    const lower = file.name.toLowerCase();
    const okExt = ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
    if (!okExt) {
      setSelectedFile(null);
      setErrorMsg("Unsupported format. Please choose an .mp4, .mov, or .avi file.");
      return;
    }
    if (file.size === 0) {
      setSelectedFile(null);
      setErrorMsg("The selected file is empty.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setSelectedFile(null);
      setErrorMsg("File exceeds the 50 MB limit.");
      return;
    }
    const dur = await probeVideoDuration(file);
    if (dur !== null && dur > MAX_DURATION_S + 0.5) {
      setSelectedFile(null);
      setErrorMsg(
        `Video duration is ${dur.toFixed(1)} s, exceeding the ${MAX_DURATION_S} s limit.`
      );
      return;
    }
    setSelectedFile(file);
  };

  useEffect(() => {
    if (!activeJob) return;
    let disposed = false;
    let pollTimer: ReturnType<typeof setTimeout> | null = null;
    const es = new EventSource(jobEventsUrl(activeJob.jobId), {
      withCredentials: true,
    });

    const handlePayload = (data: JobEventPayload) => {
      if (disposed) return;
      setJobEvent(data);
      if (data.status === "done") {
        es.close();
        writeStoredJob(null);
        queryClient.invalidateQueries({ queryKey: ["sessions"] });
        pushToast(
          data.stage?.toLowerCase().includes("daily free limit")
            ? "Analysis finished (partial results — daily limit reached)"
            : "Analysis complete",
          data.stage?.toLowerCase().includes("daily free limit") ? "info" : "success"
        );
        const finishedSid = data.session_id || activeJob.sessionId;
        setActiveJob(null);
        setJobEvent(null);
        setSelectedFile(null);
        setCustomSessionId("");
        onSessionReady(finishedSid);
      } else if (data.status === "error") {
        es.close();
        writeStoredJob(null);
        setErrorMsg(data.error_message || "Video processing failed.");
        setActiveJob(null);
      } else if (data.status === "cancelled") {
        es.close();
        writeStoredJob(null);
        setActiveJob(null);
        setJobEvent(null);
        pushToast("Analysis cancelled", "info");
      }
    };

    const pollStatusFallback = () => {
      if (disposed) return;
      fetchJobStatus(activeJob.jobId)
        .then((status) => {
          if (disposed) return;
          handlePayload(status);
          if (status.status !== "done" && status.status !== "error" && status.status !== "cancelled") {
            pollTimer = setTimeout(pollStatusFallback, 1500);
          }
        })
        .catch(() => {
          if (disposed) return;
          setErrorMsg("Lost connection to job progress stream.");
          setActiveJob(null);
        });
    };

    es.onmessage = (ev) => {
      try {
        handlePayload(JSON.parse(ev.data) as JobEventPayload);
      } catch {
        // ignore malformed chunk
      }
    };

    es.onerror = () => {
      es.close();
      pollStatusFallback();
    };

    return () => {
      disposed = true;
      if (pollTimer) clearTimeout(pollTimer);
      es.close();
    };
  }, [activeJob, onSessionReady, pushToast, queryClient]);

  const videoMutation = useMutation({
    mutationFn: () => {
      if (!selectedFile) throw new Error("Choose a video file first.");
      return uploadVideo(selectedFile, effectiveMode, customSessionId);
    },
    onMutate: () => {
      setErrorMsg(null);
      setJobEvent(null);
    },
    onSuccess: (res) => {
      const nextJob = {
        jobId: res.job_id,
        sessionId: res.session_id,
        fromCache: res.from_file_cache,
      };
      writeStoredJob(nextJob);
      setActiveJob(nextJob);
    },
    onError: (err: Error) => {
      writeStoredJob(null);
      setErrorMsg(err.message || "Failed to start video analysis.");
    },
  });

  const cancelMutation = useMutation({
    mutationFn: () => {
      if (!activeJob) throw new Error("No active job");
      return cancelJob(activeJob.jobId);
    },
    onError: (err: Error) => {
      setErrorMsg(err.message || "Could not cancel job.");
    },
  });

  const scenarioMutation = useMutation({
    mutationFn: () => uploadScenario(scenarioText, scenarioSessionId),
    onMutate: () => setErrorMsg(null),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["sessions"] });
      pushToast(`Scenario "${res.session_id}" processed`, "success");
      setScenarioText("");
      setScenarioSessionId("");
      onSessionReady(res.session_id);
    },
    onError: (err: Error) => {
      setErrorMsg(err.message || "Invalid scenario JSON.");
    },
  });

  const isUploading = videoMutation.isPending && !activeJob;
  const isRunning = Boolean(activeJob) || videoMutation.isPending;
  const framesDone = jobEvent?.frames_done ?? 0;
  const quotaError = isQuotaErrorMessage(errorMsg);

  const arrivedFramesQuery = useQuery({
    queryKey: ["job-frames", activeJob?.sessionId, framesDone],
    queryFn: () => fetchFrames(activeJob!.sessionId),
    enabled: Boolean(activeJob?.sessionId) && framesDone > 0,
    staleTime: 0,
  });

  return (
    <div className="space-y-4">
      {demoMode && (
        <div className="flex items-center gap-2.5 rounded-lg border border-medium/40 bg-medium/10 px-4 py-3 text-xs text-text-primary">
          <AlertTriangle className="h-4 w-4 shrink-0 text-medium" />
          <span>
            Hosted demo serves prebuilt sample data with video upload disabled. Live Florence-2 analysis runs locally.
          </span>
        </div>
      )}

      {!demoMode && dailyLimitReached && (
        <div
          role="alert"
          data-testid="quota-error-banner"
          className="flex flex-col gap-2 rounded-lg border border-critical/50 bg-critical/10 px-4 py-3 text-xs text-text"
        >
          <div className="flex items-center gap-2 font-semibold text-critical">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>Daily free limit reached</span>
          </div>
          <p className="text-muted">
            {health?.requests_used_today ?? 0} of {health?.rpd_limit ?? 1000} daily requests used; resets at midnight Pacific. Switch to{" "}
            <strong className="text-text">Quick (Basic heuristics)</strong> to process without AI vision.
          </p>
        </div>
      )}

      {!demoMode && !dailyLimitReached && visionUnavailable && (
        <div className="flex items-center gap-2.5 rounded-lg border border-medium/40 bg-medium/10 px-4 py-3 text-xs text-text-primary">
          <AlertTriangle className="h-4 w-4 shrink-0 text-medium" />
          <span>
            <strong>Gemini API key not configured</strong>. Live uploads will run{" "}
            <strong>Quick (Basic)</strong> motion heuristics only — not AI vision.
          </span>
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          data-testid={quotaError ? "quota-error-banner" : "upload-error-banner"}
          className="flex flex-col gap-2.5 rounded-lg border border-critical/50 bg-critical/10 p-3.5 text-xs"
        >
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-2">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-critical" />
              <div className="space-y-1">
                {quotaError && (
                  <p className="font-semibold text-critical">
                    {errorMsg.toLowerCase().includes("daily")
                      ? "Daily free limit reached"
                      : "Gemini API quota / rate limit reached"}
                  </p>
                )}
                <p className="text-text">{errorMsg}</p>
                {quotaError && (
                  <p className="text-muted">
                    Daily free quota resets at midnight Pacific. You can retry after a brief pause or run Quick (Basic heuristics).
                  </p>
                )}
              </div>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              {quotaError && effectiveMode !== "basic" && !isRunning && !demoMode && (
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    setModeChoice("basic");
                    setErrorMsg(null);
                  }}
                >
                  Use Quick mode
                </Button>
              )}
              {selectedFile && !isRunning && !demoMode && (
                <Button
                  variant="secondary"
                  size="sm"
                  icon={<RefreshCw className="h-3 w-3" />}
                  onClick={() => videoMutation.mutate()}
                >
                  Retry
                </Button>
              )}
              <Button variant="ghost" size="sm" onClick={() => setErrorMsg(null)}>
                Clear
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* Primary Drag & Drop Card */}
      <div className="rounded-xl border border-line bg-panel p-5 sm:p-6 space-y-5">
        {isRunning ? (
          <ProcessingPanel
            sessionId={activeJob?.sessionId ?? ""}
            fromCache={Boolean(activeJob?.fromCache)}
            isUploading={isUploading}
            jobEvent={jobEvent}
            arrivedFrames={arrivedFramesQuery.data ?? []}
            isCancelling={cancelMutation.isPending}
            canCancel={Boolean(activeJob)}
            onCancel={() => cancelMutation.mutate()}
          />
        ) : (
          <>
            <div
              data-testid="upload-dropzone"
              data-drag-over={dragOver ? "true" : "false"}
              onDragOver={(e) => {
                if (demoMode) return;
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                if (demoMode) return;
                e.preventDefault();
                setDragOver(false);
                void validateAndSetFile(e.dataTransfer.files?.[0] ?? null);
              }}
              onClick={() => {
                if (!demoMode) fileInputRef.current?.click();
              }}
              className={`relative overflow-hidden flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 sm:py-16 text-center transition-colors ${
                demoMode
                  ? "cursor-not-allowed border-line/60 bg-bg/40 opacity-60"
                  : dragOver
                  ? "cursor-pointer border-accent bg-accent/10"
                  : "cursor-pointer border-line bg-bg/60 hover:border-accent/60"
              }`}
            >
              {dragOver && (
                <div
                  aria-hidden="true"
                  data-testid="upload-scan-line"
                  className="pointer-events-none absolute inset-0 overflow-hidden"
                >
                  <div className="h-full w-full animate-scan-line">
                    <div className="h-[2px] w-full bg-accent shadow-[0_0_12px_2px_rgba(77,232,244,0.75)]" />
                  </div>
                </div>
              )}
              <input
                ref={fileInputRef}
                type="file"
                disabled={demoMode}
                accept=".mp4,.mov,.avi,video/mp4,video/quicktime,video/x-msvideo"
                className="hidden"
                onChange={(e) => void validateAndSetFile(e.target.files?.[0] ?? null)}
              />
              <span className="pointer-events-none mb-3 flex h-12 w-12 items-center justify-center rounded-full border border-accent/30 bg-accent/10 text-accent">
                <Film className="h-6 w-6" />
              </span>
              {selectedFile ? (
                <div className="pointer-events-none space-y-1">
                  <p className="text-base font-medium text-text">
                    {selectedFile.name}
                  </p>
                  <p className="font-mono text-xs text-muted tabular-nums">
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Click or drop to replace
                  </p>
                </div>
              ) : (
                <div className="pointer-events-none space-y-1">
                  <p className="text-base font-medium text-text">
                    {demoMode
                      ? "Video upload disabled in hosted demo"
                      : "Drop video clip here or click to browse"}
                  </p>
                  <p className="text-xs text-muted">
                    MP4, MOV, or AVI · max 60 s · max 50 MB
                  </p>
                </div>
              )}
            </div>

            {!demoMode && (
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted">
                <span>
                  Frames are sent to Google (Gemini API) — avoid sensitive footage on the free tier.
                </span>
                {health && !dailyLimitReached && !visionUnavailable && (
                  <span className="font-mono tabular-nums">
                    Quota: {health.requests_remaining_today ?? health.rpd_limit ?? 1000}/{health.rpd_limit ?? 1000} today
                  </span>
                )}
              </div>
            )}

            <div className="grid gap-3 sm:grid-cols-2">
              <button
                type="button"
                disabled={demoMode || visionUnavailable}
                onClick={() => setModeChoice("auto")}
                className={`rounded-lg border p-3 text-left text-xs transition-colors ${
                  visionUnavailable
                    ? "cursor-not-allowed border-line/60 bg-ink/30 text-text-muted opacity-60"
                    : effectiveMode === "auto"
                    ? "border-sodium bg-sodium/10 text-text-primary"
                    : "border-line bg-ink/40 text-text-muted hover:text-text-primary"
                }`}
              >
                <div className="font-semibold text-text-primary">
                  Detailed (AI Vision){visionUnavailable ? " · Unavailable" : ""}
                </div>
                <div className="mt-0.5 text-[11px] text-text-muted">
                  {dailyLimitReached
                    ? "Daily free limit reached"
                    : visionUnavailable
                    ? "Gemini API key not configured"
                    : "Gemini Vision batch analysis (10 frames/request)"}
                </div>
              </button>
              <button
                type="button"
                disabled={demoMode}
                onClick={() => setModeChoice("basic")}
                className={`rounded-lg border p-3 text-left text-xs transition-colors ${
                  effectiveMode === "basic"
                    ? "border-sodium bg-sodium/10 text-text-primary"
                    : "border-line bg-ink/40 text-text-muted hover:text-text-primary"
                }`}
              >
                <div className="font-semibold text-text-primary">
                  Quick (Basic heuristics)
                </div>
                <div className="mt-0.5 text-[11px] text-text-muted">
                  Fast motion &amp; size heuristics only (no AI vision)
                </div>
              </button>
            </div>

            <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
              <label className="flex-1 space-y-1 text-xs">
                <span className="text-text-muted">Analysis name (optional)</span>
                <input
                  type="text"
                  disabled={demoMode}
                  value={customSessionId}
                  onChange={(e) => setCustomSessionId(e.target.value)}
                  placeholder="Auto-generated from filename if blank"
                  className="w-full rounded-md border border-line bg-ink px-3 py-2 text-sm text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
                />
              </label>

              <Button
                variant="primary"
                size="md"
                disabled={demoMode || !selectedFile}
                icon={<Upload className="h-4 w-4" />}
                onClick={() => videoMutation.mutate()}
              >
                {demoMode ? "Upload (local only)" : "Analyze video"}
              </Button>
            </div>
          </>
        )}
      </div>

      {/* Secondary Scenario JSON Option */}
      <div className="rounded-xl border border-line bg-panel/70 overflow-hidden">
        <button
          type="button"
          onClick={() => setShowScenario((v) => !v)}
          className="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-medium text-text-muted hover:text-text-primary transition-colors"
        >
          <span className="inline-flex items-center gap-2">
            <FileCode2 className="h-4 w-4 text-sodium" />
            <span>Or run a text Scenario JSON</span>
          </span>
          {showScenario ? (
            <ChevronUp className="h-4 w-4" />
          ) : (
            <ChevronDown className="h-4 w-4" />
          )}
        </button>

        {showScenario && (
          <div className="space-y-3 border-t border-line p-4">
            <label className="block space-y-1 text-xs">
              <span className="text-text-muted">Analysis name (optional)</span>
              <input
                type="text"
                value={scenarioSessionId}
                onChange={(e) => setScenarioSessionId(e.target.value)}
                placeholder="e.g. night_patrol_test"
                className="w-full rounded-md border border-line bg-ink px-3 py-1.5 text-sm text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
              />
            </label>

            <label className="block space-y-1 text-xs">
              <span className="text-text-muted">Paste Scenario JSON</span>
              <textarea
                rows={6}
                value={scenarioText}
                onChange={(e) => setScenarioText(e.target.value)}
                placeholder='{"scenario_id": "custom_1", "date": "2026-12-10", "frames": [...]}'
                className="w-full rounded-md border border-line bg-ink p-3 font-mono text-xs text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
              />
            </label>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-line bg-elevated px-2.5 py-1.5 text-xs text-text-primary hover:border-sodium">
                <FileCode2 className="h-3.5 w-3.5 text-sodium" />
                <span>Load .json file</span>
                <input
                  type="file"
                  accept=".json,application/json"
                  className="hidden"
                  onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      setScenarioText(await f.text());
                      setErrorMsg(null);
                    }
                  }}
                />
              </label>

              <Button
                variant="secondary"
                size="sm"
                disabled={!scenarioText.trim() || scenarioMutation.isPending}
                onClick={() => scenarioMutation.mutate()}
              >
                {scenarioMutation.isPending ? "Processing..." : "Run scenario"}
              </Button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
