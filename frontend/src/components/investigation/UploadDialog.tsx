"use client";

import React, { useEffect, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  FileCode2,
  Film,
  Loader2,
  RefreshCw,
  Upload,
  XCircle,
} from "lucide-react";
import {
  cancelJob,
  jobEventsUrl,
  uploadScenario,
  uploadVideo,
  type JobEventPayload,
} from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { Dialog } from "@/components/ui/Dialog";
import { Tabs } from "@/components/ui/Tabs";
import { useToast } from "@/components/ui/Toast";

interface UploadDialogProps {
  open: boolean;
  onClose: () => void;
  onSessionReady: (sessionId: string) => void;
}

const MAX_BYTES = 50 * 1024 * 1024;
const ALLOWED_EXTS = [".mp4", ".mov", ".avi"];

export function UploadDialog({
  open,
  onClose,
  onSessionReady,
}: UploadDialogProps) {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [tab, setTab] = useState("video");
  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [mode, setMode] = useState<"auto" | "basic">("auto");
  const [customSessionId, setCustomSessionId] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [activeJob, setActiveJob] = useState<{
    jobId: string;
    sessionId: string;
    fromCache: boolean;
  } | null>(null);
  const [jobEvent, setJobEvent] = useState<JobEventPayload | null>(null);

  const [scenarioText, setScenarioText] = useState("");
  const [scenarioSessionId, setScenarioSessionId] = useState("");

  const validateAndSetFile = (file: File | null) => {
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
    setSelectedFile(file);
  };

  // Subscribe to real SSE job progress events
  useEffect(() => {
    if (!activeJob) return;
    const es = new EventSource(jobEventsUrl(activeJob.jobId), {
      withCredentials: true,
    });

    es.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data) as JobEventPayload;
        setJobEvent(data);
        if (data.status === "done") {
          es.close();
          queryClient.invalidateQueries({ queryKey: ["sessions"] });
          pushToast("Analysis complete", "success");
          const finishedSid = data.session_id || activeJob.sessionId;
          setActiveJob(null);
          setJobEvent(null);
          setSelectedFile(null);
          setCustomSessionId("");
          onSessionReady(finishedSid);
          onClose();
        } else if (data.status === "error") {
          es.close();
          setErrorMsg(data.error_message || "Video processing failed.");
          setActiveJob(null);
        } else if (data.status === "cancelled") {
          es.close();
          setActiveJob(null);
          setJobEvent(null);
          pushToast("Analysis cancelled", "info");
        }
      } catch {
        // ignore malformed SSE chunk
      }
    };

    es.onerror = () => {
      es.close();
      setErrorMsg("Lost connection to job progress stream.");
      setActiveJob(null);
    };

    return () => {
      es.close();
    };
  }, [activeJob, onClose, onSessionReady, pushToast, queryClient]);

  const videoMutation = useMutation({
    mutationFn: () => {
      if (!selectedFile) throw new Error("Choose a video file first.");
      return uploadVideo(selectedFile, mode, customSessionId);
    },
    onMutate: () => {
      setErrorMsg(null);
      setJobEvent(null);
    },
    onSuccess: (res) => {
      setActiveJob({
        jobId: res.job_id,
        sessionId: res.session_id,
        fromCache: res.from_file_cache,
      });
    },
    onError: (err: Error) => {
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
      onClose();
    },
    onError: (err: Error) => {
      setErrorMsg(err.message || "Invalid scenario JSON.");
    },
  });

  const isRunning = Boolean(activeJob) || videoMutation.isPending;
  const framesDone = jobEvent?.frames_done ?? 0;
  const totalFrames = jobEvent?.total_frames ?? 0;
  const pct =
    totalFrames > 0 ? Math.min(100, Math.round((framesDone / totalFrames) * 100)) : 0;

  return (
    <Dialog
      open={open}
      onClose={() => {
        if (!isRunning) onClose();
      }}
      title="Upload Footage or Scenario"
      subtitle="Videos are capped at 60 s / 50 MB. Processing runs in the background."
      maxWidth="max-w-xl"
    >
      <div className="mt-4 space-y-4">
        <Tabs
          layoutId="upload-dialog-tabs"
          activeId={tab}
          onChange={(next) => {
            if (!isRunning) {
              setTab(next);
              setErrorMsg(null);
            }
          }}
          items={[
            { id: "video", label: "Video (.mp4 / .mov / .avi)" },
            { id: "scenario", label: "Scenario JSON" },
          ]}
        />

        {errorMsg && (
          <div
            role="alert"
            className="flex items-start justify-between gap-3 rounded-lg border border-critical/40 bg-critical/10 p-3 text-xs"
          >
            <div className="flex items-start gap-2 text-critical">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span className="text-text-primary">{errorMsg}</span>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              {tab === "video" && selectedFile && !isRunning && (
                <Button
                  variant="secondary"
                  size="sm"
                  icon={<RefreshCw className="h-3 w-3" />}
                  onClick={() => videoMutation.mutate()}
                >
                  Retry
                </Button>
              )}
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setErrorMsg(null)}
              >
                Clear
              </Button>
            </div>
          </div>
        )}

        {tab === "video" ? (
          isRunning ? (
            <div className="space-y-3 rounded-lg border border-line bg-ink/60 p-4">
              <div className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2 font-medium text-text-primary">
                  <Loader2 className="h-4 w-4 animate-spin text-sodium" />
                  <span>{jobEvent?.stage || "Starting analysis..."}</span>
                </div>
                <span className="font-mono text-text-muted tabular-nums">
                  {jobEvent ? `${jobEvent.elapsed_s.toFixed(1)} s` : "0.0 s"}
                </span>
              </div>

              <div className="h-2 w-full overflow-hidden rounded-full bg-elevated">
                <div
                  style={{ width: `${pct}%` }}
                  className="h-full rounded-full bg-sodium transition-all duration-300"
                />
              </div>

              <div className="flex items-center justify-between text-[11px] text-text-muted">
                <span className="font-mono tabular-nums">
                  {totalFrames > 0
                    ? `Frame ${framesDone} of ${totalFrames} (${pct}%)`
                    : "Preparing frames..."}
                </span>
                {activeJob?.fromCache && (
                  <span className="text-ok">Matched file hash cache</span>
                )}
              </div>

              <div className="flex justify-end pt-1">
                <Button
                  variant="danger"
                  size="sm"
                  icon={<XCircle className="h-3.5 w-3.5" />}
                  disabled={cancelMutation.isPending}
                  onClick={() => cancelMutation.mutate()}
                >
                  Cancel
                </Button>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Drag and drop zone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  const f = e.dataTransfer.files?.[0] ?? null;
                  validateAndSetFile(f);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
                  dragOver
                    ? "border-sodium bg-sodium/10"
                    : "border-line bg-ink/50 hover:border-sodium/60"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".mp4,.mov,.avi,video/mp4,video/quicktime,video/x-msvideo"
                  className="hidden"
                  onChange={(e) => validateAndSetFile(e.target.files?.[0] ?? null)}
                />
                <Film className="mb-2 h-7 w-7 text-sodium" />
                {selectedFile ? (
                  <div className="space-y-1">
                    <p className="text-sm font-medium text-text-primary">
                      {selectedFile.name}
                    </p>
                    <p className="font-mono text-xs text-text-muted tabular-nums">
                      {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Click or drop to replace
                    </p>
                  </div>
                ) : (
                  <div className="space-y-1">
                    <p className="text-sm font-medium text-text-primary">
                      Drop video here or click to browse
                    </p>
                    <p className="text-xs text-text-muted">
                      Supports .mp4, .mov, .avi up to 50 MB / 60 seconds
                    </p>
                  </div>
                )}
              </div>

              {/* Mode choice */}
              <div className="space-y-1.5">
                <span className="text-xs font-medium uppercase tracking-wider text-text-muted">
                  Analysis Mode
                </span>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => setMode("auto")}
                    className={`rounded-lg border p-3 text-left text-xs transition-colors ${
                      mode === "auto"
                        ? "border-sodium bg-sodium/10 text-text-primary"
                        : "border-line bg-ink/40 text-text-muted hover:text-text-primary"
                    }`}
                  >
                    <div className="font-semibold text-text-primary">
                      Detailed (AI Vision)
                    </div>
                    <div className="mt-0.5 text-[11px] text-text-muted">
                      Local Florence-2 object & scene attributes
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => setMode("basic")}
                    className={`rounded-lg border p-3 text-left text-xs transition-colors ${
                      mode === "basic"
                        ? "border-sodium bg-sodium/10 text-text-primary"
                        : "border-line bg-ink/40 text-text-muted hover:text-text-primary"
                    }`}
                  >
                    <div className="font-semibold text-text-primary">
                      Quick (Basic)
                    </div>
                    <div className="mt-0.5 text-[11px] text-text-muted">
                      Fast motion & size heuristics only
                    </div>
                  </button>
                </div>
              </div>

              <label className="block space-y-1 text-xs">
                <span className="text-text-muted">Session ID (optional)</span>
                <input
                  type="text"
                  value={customSessionId}
                  onChange={(e) => setCustomSessionId(e.target.value)}
                  placeholder="Auto-generated from filename & hash if blank"
                  className="w-full rounded-md border border-line bg-ink px-3 py-1.5 text-sm text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
                />
              </label>

              <div className="flex justify-end gap-2 pt-1">
                <Button variant="ghost" onClick={onClose}>
                  Close
                </Button>
                <Button
                  variant="primary"
                  disabled={!selectedFile}
                  icon={<Upload className="h-3.5 w-3.5" />}
                  onClick={() => videoMutation.mutate()}
                >
                  Analyze video
                </Button>
              </div>
            </div>
          )
        ) : (
          /* Scenario JSON tab */
          <div className="space-y-3">
            <label className="block space-y-1 text-xs">
              <span className="text-text-muted">Session ID (optional)</span>
              <input
                type="text"
                value={scenarioSessionId}
                onChange={(e) => setScenarioSessionId(e.target.value)}
                placeholder="e.g. custom_night_patrol"
                className="w-full rounded-md border border-line bg-ink px-3 py-1.5 text-sm text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
              />
            </label>

            <label className="block space-y-1 text-xs">
              <span className="text-text-muted">Paste Scenario JSON</span>
              <textarea
                rows={7}
                value={scenarioText}
                onChange={(e) => setScenarioText(e.target.value)}
                placeholder='{"session_id": "demo_custom", "frames": [...]}'
                className="w-full rounded-md border border-line bg-ink p-3 font-mono text-xs text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
              />
            </label>

            <div className="flex items-center justify-between gap-2 pt-1">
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

              <div className="flex gap-2">
                <Button variant="ghost" onClick={onClose}>
                  Close
                </Button>
                <Button
                  variant="primary"
                  disabled={!scenarioText.trim() || scenarioMutation.isPending}
                  onClick={() => scenarioMutation.mutate()}
                >
                  {scenarioMutation.isPending ? "Processing..." : "Run scenario"}
                </Button>
              </div>
            </div>
          </div>
        )}
      </div>
    </Dialog>
  );
}
