"use client";

import React, { useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Play,
  Pause,
  AlertTriangle,
  Moon,
  Sun,
  FileText,
} from "lucide-react";
import type { DetectionItem, FrameItem } from "@/lib/api";
import {
  cleanZoneLabel,
  formatClock,
  frameImageUrl,
  humanizeWarning,
} from "@/lib/api";
import { Button } from "@/components/ui/Button";

interface FrameViewerProps {
  sessionId: string;
  frame: FrameItem | null;
  frameIndex: number;
  totalFrames: number;
  detections: DetectionItem[];
  isPlaying: boolean;
  onPrev: () => void;
  onNext: () => void;
  onTogglePlay: () => void;
  selectedDetectionId?: number | null;
  onSelectDetection?: (id: number | null) => void;
}

function boxColor(det: DetectionItem, isSelected: boolean): string {
  if (isSelected) return "#F2B33D";
  if (det.adjacent_to_vehicle) return "#F0525B";
  if (det.label === "person") return "#F2B33D";
  if (det.label === "car" || det.label === "truck" || det.label === "bus" || det.label === "motorcycle") {
    return "#5BA8E5";
  }
  return "#93A0B8";
}

function normalizeBbox(
  bbox: number[],
  natW: number,
  natH: number
): [number, number, number, number] | null {
  if (!Array.isArray(bbox) || bbox.length !== 4) return null;
  let [x1, y1, x2, y2] = bbox.map(Number);
  if ([x1, y1, x2, y2].some((n) => Number.isNaN(n))) return null;

  // Handle pixel coordinates if any value > 1.01
  if (Math.max(x1, y1, x2, y2) > 1.01) {
    if (natW <= 0 || natH <= 0) return null;
    x1 /= natW;
    x2 /= natW;
    y1 /= natH;
    y2 /= natH;
  }

  const cx1 = Math.max(0, Math.min(1, x1));
  const cy1 = Math.max(0, Math.min(1, y1));
  const cx2 = Math.max(0, Math.min(1, x2));
  const cy2 = Math.max(0, Math.min(1, y2));
  if (cx2 <= cx1 || cy2 <= cy1) return null;
  return [cx1 * 100, cy1 * 100, (cx2 - cx1) * 100, (cy2 - cy1) * 100];
}

export function FrameViewer({
  sessionId,
  frame,
  frameIndex,
  totalFrames,
  detections,
  isPlaying,
  onPrev,
  onNext,
  onTogglePlay,
  selectedDetectionId,
  onSelectDetection,
}: FrameViewerProps) {
  const [natSize, setNatSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [showBoxes, setShowBoxes] = useState(true);

  if (!frame) {
    return (
      <div className="rounded-lg border border-line bg-panel p-8 text-center text-sm text-text-muted">
        No frames available in this session.
      </div>
    );
  }

  const boxDetections = detections.filter(
    (d) => Array.isArray(d.bbox) && d.bbox.length === 4
  );

  return (
    <div className="rounded-lg border border-line bg-panel overflow-hidden">
      {/* Stage */}
      <div className="relative flex min-h-[190px] sm:min-h-[220px] max-h-[345px] items-center justify-center bg-black/80 p-2">
        {frame.has_image ? (
          <div className="relative inline-block max-w-full">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              key={`${sessionId}-${frame.frame_id}`}
              src={frameImageUrl(sessionId, frame.frame_id)}
              alt={`Frame ${frame.frame_id} at ${formatClock(frame.ts)}`}
              onLoad={(e) => {
                const img = e.currentTarget;
                setNatSize({ w: img.naturalWidth, h: img.naturalHeight });
              }}
              className="block max-h-[320px] xl:max-h-[330px] w-auto max-w-full rounded object-contain select-none"
            />
            {showBoxes && boxDetections.length > 0 && (
              <svg
                className="pointer-events-none absolute inset-0 h-full w-full"
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                aria-label="Object bounding boxes"
              >
                {boxDetections.map((det) => {
                  const rect = normalizeBbox(det.bbox!, natSize.w, natSize.h);
                  if (!rect) return null;
                  const [x, y, w, h] = rect;
                  const isSelected = selectedDetectionId === det.id;
                  const color = boxColor(det, isSelected);
                  const labelText = `${det.label}${det.adjacent_to_vehicle ? " · near car" : ""}`;
                  const labelY = y > 6 ? y - 1.2 : y + 4.2;

                  return (
                    <g key={det.id}>
                      <rect
                        x={x}
                        y={y}
                        width={w}
                        height={h}
                        fill="none"
                        stroke={color}
                        strokeWidth={isSelected ? 0.75 : 0.45}
                        vectorEffect="non-scaling-stroke"
                      />
                      <rect
                        x={x}
                        y={Math.max(0, labelY - 3.6)}
                        width={Math.min(46, Math.max(12, labelText.length * 1.45))}
                        height={3.8}
                        fill={color}
                        fillOpacity={0.92}
                        rx={0.5}
                      />
                      <text
                        x={x + 0.8}
                        y={Math.max(2.6, labelY - 0.8)}
                        fill="#0E1420"
                        fontSize={2.4}
                        fontWeight={700}
                        fontFamily="sans-serif"
                      >
                        {labelText}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        ) : (
          <div className="flex max-w-xl flex-col items-center gap-3 p-6 text-center">
            <span className="flex h-10 w-10 items-center justify-center rounded-full border border-line bg-elevated text-text-muted">
              <FileText className="h-5 w-5" />
            </span>
            <div className="text-xs font-mono uppercase tracking-wider text-sodium">
              Text Telemetry Frame · {frame.frame_id}
            </div>
            <p className="text-sm text-text-primary leading-relaxed">
              {frame.description || "No description recorded for this frame."}
            </p>
            {frame.location && (
              <span className="text-xs text-text-muted">
                Location: {cleanZoneLabel(frame.location)}
              </span>
            )}
          </div>
        )}

        {/* Overlay badges */}
        <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2">
          <span className="rounded bg-ink/85 px-2 py-0.5 font-mono text-xs font-semibold text-sodium tabular-nums border border-line">
            {frame.frame_id} · {formatClock(frame.ts)}
          </span>
          {frame.lighting && frame.lighting !== "unknown" && (
            <span className="inline-flex items-center gap-1 rounded bg-ink/85 px-2 py-0.5 text-xs text-text-muted border border-line">
              {frame.lighting === "night" ? (
                <Moon className="h-3 w-3 text-sodium" />
              ) : (
                <Sun className="h-3 w-3 text-medium" />
              )}
              {frame.lighting.replace(/_/g, " ")}
            </span>
          )}
        </div>
      </div>

      {/* Controls bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line bg-elevated/40 px-3 py-2">
        <div className="flex items-center gap-1.5">
          <Button
            variant="secondary"
            size="sm"
            onClick={onPrev}
            disabled={frameIndex <= 0}
            aria-label="Previous frame (Left Arrow)"
            icon={<ChevronLeft className="h-4 w-4" />}
          >
            Prev
          </Button>
          <Button
            variant={isPlaying ? "primary" : "secondary"}
            size="sm"
            onClick={onTogglePlay}
            aria-label={isPlaying ? "Pause playback (Space)" : "Play frames (Space)"}
            icon={isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          >
            {isPlaying ? "Pause" : "Play"}
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={onNext}
            disabled={frameIndex >= totalFrames - 1}
            aria-label="Next frame (Right Arrow)"
          >
            Next
            <ChevronRight className="h-4 w-4 ml-1" />
          </Button>
          <span className="ml-2 font-mono text-xs text-text-muted tabular-nums">
            {frameIndex + 1} / {totalFrames}
          </span>
        </div>

        <div className="flex items-center gap-3">
          {frame.has_image && (
            <button
              type="button"
              onClick={() => {
                setShowBoxes((v) => !v);
                onSelectDetection?.(null);
              }}
              className="rounded border border-line bg-panel px-2.5 py-1 text-xs font-medium text-text-primary hover:border-sodium/60 transition-colors"
            >
              Boxes: {showBoxes ? `On (${boxDetections.length})` : "Off"}
            </button>
          )}
          <span className="hidden sm:inline text-[11px] text-text-muted">
            Keys: ← → step · Space play
          </span>
        </div>
      </div>

      {/* Scene description & warnings */}
      <div className="space-y-2 border-t border-line px-4 py-3">
        <p className="text-sm text-text-primary leading-relaxed">
          {frame.description || "No scene description recorded."}
        </p>

        {(frame.warnings ?? []).length > 0 && (
          <div className="flex flex-wrap gap-2 pt-1">
            {Array.from(
              new Map(
                (frame.warnings ?? []).map((w) => {
                  const info = humanizeWarning(w);
                  return [info.title, info] as const;
                })
              ).values()
            ).map((info) => (
              <div
                key={info.title}
                className="inline-flex items-center gap-1.5 rounded-md border border-medium/40 bg-medium/10 px-2.5 py-1 text-xs text-text-primary"
                title={info.detail}
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-medium" />
                <span className="font-medium">{info.title}:</span>
                <span className="text-text-muted">{info.detail}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
