"use client";

import React, { useCallback, useRef } from "react";
import { motion } from "motion/react";
import type { AlertItem, FrameItem } from "@/lib/api";
import { formatClock } from "@/lib/api";

interface IncidentTimelineProps {
  frames: FrameItem[];
  alerts: AlertItem[];
  currentIndex: number;
  onSelectIndex: (index: number) => void;
}

function severityBarColor(sev: string): string {
  switch (sev.toLowerCase()) {
    case "critical":
      return "bg-critical";
    case "high":
      return "bg-high";
    case "medium":
      return "bg-medium";
    case "low":
      return "bg-low";
    default:
      return "bg-text-muted";
  }
}

export function IncidentTimeline({
  frames,
  alerts,
  currentIndex,
  onSelectIndex,
}: IncidentTimelineProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  const indexFromClientX = useCallback(
    (clientX: number) => {
      const el = trackRef.current;
      if (!el || frames.length <= 1) return 0;
      const rect = el.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      return Math.round(ratio * (frames.length - 1));
    },
    [frames.length]
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (frames.length === 0) return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    onSelectIndex(indexFromClientX(e.clientX));
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    onSelectIndex(indexFromClientX(e.clientX));
  };

  const handlePointerUp = () => {
    draggingRef.current = false;
  };

  if (frames.length === 0) return null;

  const frameIndexMap = new Map<string, number>();
  frames.forEach((f, idx) => frameIndexMap.set(f.frame_id, idx));

  const denom = Math.max(1, frames.length - 1);
  const playheadPct = (currentIndex / denom) * 100;
  const currentFrame = frames[currentIndex] ?? frames[0];

  return (
    <div className="rounded-lg border border-line bg-panel px-4 py-3 select-none">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-medium uppercase tracking-wider text-text-muted">
          Incident Timeline
        </span>
        <span className="font-mono text-sodium tabular-nums">
          {currentFrame.frame_id} · {formatClock(currentFrame.ts)}
        </span>
      </div>

      {/* Scrubbable Track */}
      <div
        ref={trackRef}
        role="slider"
        aria-label="Incident timeline playhead"
        aria-valuemin={1}
        aria-valuemax={frames.length}
        aria-valuenow={currentIndex + 1}
        tabIndex={0}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className="relative h-12 cursor-pointer touch-none rounded-md border border-line bg-ink/80 px-1"
      >
        {/* Alert Spans */}
        {alerts.map((al, rowIdx) => {
          const indices = (al.frame_ids ?? [])
            .map((fid) => frameIndexMap.get(fid))
            .filter((n): n is number => n !== undefined);
          if (indices.length === 0) return null;
          const minI = Math.min(...indices);
          const maxI = Math.max(...indices);
          const leftPct = (minI / denom) * 100;
          const rawWidthPct = ((maxI - minI) / denom) * 100;
          const widthPct = Math.max(2.5, rawWidthPct);
          const topPx = 6 + (rowIdx % 3) * 8;

          return (
            <div
              key={al.alert_id}
              title={`[${al.severity.toUpperCase()}] ${al.message}`}
              style={{
                left: `${leftPct}%`,
                width: `${Math.min(100 - leftPct, widthPct)}%`,
                top: `${topPx}px`,
              }}
              className={`absolute h-1.5 rounded-full opacity-90 ${severityBarColor(al.severity)}`}
            />
          );
        })}

        {/* Frame Ticks */}
        <div className="absolute inset-x-0 bottom-1.5 flex items-end justify-between px-0.5 pointer-events-none">
          {frames.map((f, idx) => {
            const hasWarn = (f.warnings ?? []).length > 0;
            const isCurrent = idx === currentIndex;
            return (
              <span
                key={f.frame_id}
                className={`w-0.5 rounded-full transition-colors ${
                  isCurrent
                    ? "h-3.5 bg-sodium"
                    : hasWarn
                    ? "h-2.5 bg-medium/80"
                    : "h-1.5 bg-line"
                }`}
              />
            );
          })}
        </div>

        {/* Playhead */}
        <motion.div
          animate={{ left: `${playheadPct}%` }}
          transition={{ type: "spring", stiffness: 420, damping: 36, mass: 0.5 }}
          style={{ transform: "translateX(-50%)" }}
          className="pointer-events-none absolute top-0 bottom-0 flex flex-col items-center"
        >
          <div className="h-2.5 w-2.5 rounded-b-sm bg-sodium shadow-sm" />
          <div className="w-0.5 flex-1 bg-sodium" />
        </motion.div>
      </div>

      {/* Start / End timestamps */}
      <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-text-muted tabular-nums">
        <span>
          {frames[0].frame_id} · {formatClock(frames[0].ts)}
        </span>
        <span>{frames.length} frames</span>
        <span>
          {frames[frames.length - 1].frame_id} · {formatClock(frames[frames.length - 1].ts)}
        </span>
      </div>
    </div>
  );
}
