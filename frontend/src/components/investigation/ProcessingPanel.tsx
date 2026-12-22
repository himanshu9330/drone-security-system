"use client";

import React from "react";
import { CheckCircle2, Film, Loader2, XCircle } from "lucide-react";
import { frameImageUrl, type FrameItem, type JobEventPayload } from "@/lib/api";
import { Button } from "@/components/ui/Button";

interface ProcessingPanelProps {
  sessionId: string;
  fromCache: boolean;
  isUploading: boolean;
  jobEvent: JobEventPayload | null;
  arrivedFrames: FrameItem[];
  isCancelling: boolean;
  canCancel: boolean;
  onCancel: () => void;
}

const STAGE_LABELS = [
  "Uploading",
  "Sampling frames",
  "Analysing",
  "Applying rules",
  "Done",
];

function stageStepIndex(stage: string, isUploading: boolean): number {
  if (isUploading) return 0;
  const s = stage.toLowerCase();
  if (s.includes("done") || s.includes("complete")) return 4;
  if (s.includes("applying rules") || s.includes("building report")) return 3;
  if (s.includes("analysing") || s.includes("analyzing")) return 2;
  if (s.includes("sampling") || s.includes("extracting")) return 1;
  return 0;
}

function formatFrameId(index: number): string {
  return `F${String(index + 1).padStart(3, "0")}`;
}

export function ProcessingPanel({
  sessionId,
  fromCache,
  isUploading,
  jobEvent,
  arrivedFrames,
  isCancelling,
  canCancel,
  onCancel,
}: ProcessingPanelProps) {
  const framesDone = jobEvent?.frames_done ?? 0;
  const totalFrames = jobEvent?.total_frames ?? 0;
  const hasFrameCounts = !isUploading && totalFrames > 0;
  const ratioPct = hasFrameCounts
    ? Math.min(100, Math.round((framesDone / totalFrames) * 100))
    : null;

  const stageText = isUploading
    ? "Uploading video..."
    : jobEvent?.stage || "Queued";
  const currentStep = stageStepIndex(stageText, isUploading);

  const arrivedById = new Map<string, FrameItem>();
  for (const frame of arrivedFrames) {
    arrivedById.set(frame.frame_id, frame);
  }

  return (
    <div
      data-testid="processing-panel"
      className="space-y-4 rounded-lg border border-line bg-bg/70 p-4 sm:p-5"
    >
      {/* Real stage indicators */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        {STAGE_LABELS.map((lbl, idx) => {
          const done = idx < currentStep;
          const active = idx === currentStep;
          return (
            <div
              key={lbl}
              data-stage-state={done ? "done" : active ? "active" : "pending"}
              className={`inline-flex items-center gap-1.5 font-medium ${
                active
                  ? "text-accent"
                  : done
                  ? "text-ok"
                  : "text-muted"
              }`}
            >
              {done ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : active ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <span className="h-1.5 w-1.5 rounded-full bg-line" />
              )}
              <span>{lbl}</span>
            </div>
          );
        })}
      </div>

      {/* Active stage & real elapsed timer */}
      <div className="flex items-center justify-between gap-3 text-sm">
        <div className="flex items-center gap-2 font-medium text-text min-w-0">
          <Loader2 className="h-4 w-4 shrink-0 animate-spin text-accent" />
          <span className="truncate">{stageText}</span>
        </div>
        <span className="font-mono text-xs text-muted tabular-nums shrink-0">
          {jobEvent ? `${jobEvent.elapsed_s.toFixed(1)} s` : "—"}
        </span>
      </div>

      {/* Progress track: real ratio only when totalFrames > 0; never fake percentages */}
      <div className="h-2 w-full overflow-hidden rounded-full bg-raised">
        {ratioPct !== null ? (
          <div
            data-testid="real-progress-bar"
            style={{ width: `${ratioPct}%` }}
            className="h-full rounded-full bg-accent transition-all duration-300"
          />
        ) : (
          <div
            data-testid="indeterminate-progress-bar"
            className="h-full w-full rounded-full bg-accent/25 animate-pulse"
          />
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
        <span className="font-mono tabular-nums">
          {isUploading
            ? "Transferring video..."
            : totalFrames > 0
            ? `${framesDone} of ${totalFrames} frames analysed`
            : "Sampling video frames..."}
        </span>
        {fromCache && (
          <span className="text-ok">Matched file hash cache</span>
        )}
      </div>

      {/* Real sampled frames lighting up as batch results arrive */}
      {totalFrames > 0 && (
        <div className="space-y-2 pt-1">
          <div className="flex items-center justify-between text-[11px] text-muted">
            <span>Sampled frames</span>
            <span className="font-mono tabular-nums">
              {Math.min(arrivedFrames.length, totalFrames)} / {totalFrames} ready
            </span>
          </div>
          <div
            data-testid="processing-frame-grid"
            className="grid grid-cols-3 sm:grid-cols-5 gap-2"
          >
            {Array.from({ length: totalFrames }, (_, idx) => {
              const fid = formatFrameId(idx);
              const frame = arrivedById.get(fid) ?? arrivedFrames[idx];
              const isLit = Boolean(frame);

              return (
                <div
                  key={fid}
                  data-testid={`frame-slot-${fid}`}
                  data-lit={isLit ? "true" : "false"}
                  className={`relative overflow-hidden rounded-md border transition-all duration-200 ${
                    isLit
                      ? "border-accent/70 bg-surface shadow-[0_0_12px_rgba(77,232,244,0.18)]"
                      : "border-line bg-surface/40 opacity-60"
                  }`}
                >
                  {frame ? (
                    <div className="relative aspect-video w-full bg-bg">
                      <img
                        src={frameImageUrl(sessionId, frame.frame_id)}
                        alt={frame.frame_id}
                        className="h-full w-full object-cover"
                      />
                      <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-bg/85 px-1.5 py-0.5 font-mono text-[10px] tabular-nums">
                        <span className="text-accent font-semibold">
                          {frame.frame_id}
                        </span>
                        <span className="text-muted">
                          {frame.ts ? frame.ts.slice(11, 19) : ""}
                        </span>
                      </div>
                    </div>
                  ) : (
                    <div className="flex aspect-video w-full flex-col items-center justify-center gap-1 px-1">
                      <Film className="h-3.5 w-3.5 text-muted/60" />
                      <span className="font-mono text-[10px] text-muted">
                        {fid}
                      </span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {canCancel && (
        <div className="flex justify-end pt-1">
          <Button
            variant="danger"
            size="sm"
            icon={<XCircle className="h-3.5 w-3.5" />}
            disabled={isCancelling}
            onClick={onCancel}
          >
            {isCancelling ? "Cancelling..." : "Cancel"}
          </Button>
        </div>
      )}
    </div>
  );
}
