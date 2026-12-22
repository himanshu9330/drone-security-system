"use client";

import React, { useCallback, useRef } from "react";
import { motion } from "motion/react";
import type { AlertItem, FrameItem } from "@/lib/api";
import { formatClock, frameImageUrl } from "@/lib/api";

interface IncidentTimelineProps {
  sessionId: string;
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
      return "bg-muted";
  }
}

export function IncidentTimeline({
  sessionId,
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

  const unanalysedGaps: Array<{
    key: string;
    startIdx: number;
    endIdx: number;
    startTs: string;
    endTs: string;
    gapS: number;
  }> = [];
  for (let i = 0; i < frames.length - 1; i++) {
    const dt = frames[i + 1].ts_epoch - frames[i].ts_epoch;
    if (dt > 2.5) {
      unanalysedGaps.push({
        key: `${frames[i].frame_id}-${frames[i + 1].frame_id}`,
        startIdx: i,
        endIdx: i + 1,
        startTs: formatClock(frames[i].ts),
        endTs: formatClock(frames[i + 1].ts),
        gapS: Math.round(dt),
      });
    }
  }

  return (
    <div className="rounded-lg border border-line bg-surface px-3.5 py-2.5 select-none">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-medium uppercase tracking-wider text-muted">
          Filmstrip Timeline
        </span>
        <span className="font-mono text-accent tabular-nums">
          {currentFrame.frame_id} · {formatClock(currentFrame.ts)}
        </span>
      </div>

      {/* Scrubbable Filmstrip Track */}
      <motion.div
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
        data-testid="filmstrip-timeline"
        initial={{ scaleX: 0, opacity: 0 }}
        animate={{ scaleX: 1, opacity: 1 }}
        transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
        style={{ transformOrigin: "left center" }}
        className="relative h-12 sm:h-14 cursor-ew-resize touch-none overflow-hidden rounded-md border border-line bg-bg"
      >
        {/* Filmstrip Thumbnails */}
        <div className="pointer-events-none flex h-full w-full">
          {frames.map((f, idx) => {
            const isCurrent = idx === currentIndex;
            const hasWarn = (f.warnings ?? []).length > 0;
            return (
              <div
                key={f.frame_id}
                className={`relative flex-1 min-w-0 h-full border-r border-line/60 last:border-r-0 overflow-hidden transition-opacity duration-150 ${
                  isCurrent ? "opacity-100" : "opacity-50"
                }`}
              >
                {f.has_image ? (
                  /* eslint-disable-next-line @next/next/no-img-element */
                  <img
                    src={frameImageUrl(sessionId, f.frame_id)}
                    alt=""
                    aria-hidden="true"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center bg-raised/50 font-mono text-[9px] text-muted">
                    {f.frame_id}
                  </div>
                )}
                {hasWarn && (
                  <span className="absolute bottom-1 right-1 h-1.5 w-1.5 rounded-full bg-medium" />
                )}
              </div>
            );
          })}
        </div>

        {/* Severity Alert Spans */}
        {alerts.map((al, rowIdx) => {
          const indices = (al.frame_ids ?? [])
            .map((fid) => frameIndexMap.get(fid))
            .filter((n): n is number => n !== undefined);
          if (indices.length === 0) return null;
          const minI = Math.min(...indices);
          const maxI = Math.max(...indices);
          const leftPct = (minI / denom) * 100;
          const rawWidthPct = ((maxI - minI) / denom) * 100;
          const widthPct = Math.max(3, rawWidthPct);
          const topPx = 3 + (rowIdx % 2) * 5;

          return (
            <div
              key={al.alert_id}
              title={`[${al.severity.toUpperCase()}] ${al.message}`}
              style={{
                left: `${leftPct}%`,
                width: `${Math.min(100 - leftPct, widthPct)}%`,
                top: `${topPx}px`,
              }}
              className={`pointer-events-none absolute h-1 rounded-full shadow-sm ${severityBarColor(al.severity)}`}
            />
          );
        })}

        {/* Unanalysed Gap Spans */}
        {unanalysedGaps.map((g) => {
          const leftPct = (g.startIdx / denom) * 100;
          const widthPct = Math.max(2, ((g.endIdx - g.startIdx) / denom) * 100);
          return (
            <div
              key={g.key}
              title={`Not analysed: ${g.startTs}–${g.endTs} (${g.gapS} s skipped)`}
              style={{
                left: `${leftPct}%`,
                width: `${Math.min(100 - leftPct, widthPct)}%`,
              }}
              className="pointer-events-none absolute bottom-0.5 h-1 border-b-2 border-dashed border-muted/80"
            />
          );
        })}

        {/* Draggable Cyan Playhead */}
        <motion.div
          animate={{ left: `${playheadPct}%` }}
          transition={{ type: "spring", stiffness: 420, damping: 36, mass: 0.5 }}
          style={{ transform: "translateX(-50%)" }}
          className="pointer-events-none absolute top-0 bottom-0 z-10 flex flex-col items-center"
        >
          <div className="h-2.5 w-3 rounded-b-sm bg-accent shadow-[0_0_8px_rgba(77,232,244,0.85)]" />
          <div className="w-[2px] flex-1 bg-accent shadow-[0_0_8px_rgba(77,232,244,0.7)]" />
        </motion.div>
      </motion.div>

      {/* Start / End timestamps */}
      <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-muted tabular-nums">
        <span>
          {frames[0].frame_id} · {formatClock(frames[0].ts)}
        </span>
        <span>{frames.length} sampled</span>
        <span>
          {frames[frames.length - 1].frame_id} · {formatClock(frames[frames.length - 1].ts)}
        </span>
      </div>

      {unanalysedGaps.length > 0 && (
        <div className="mt-1.5 flex flex-wrap items-center gap-1.5 border-t border-line/60 pt-1.5 text-[11px] text-muted">
          <span className="font-medium text-text">Not analysed:</span>
          {unanalysedGaps.map((g) => (
            <span
              key={g.key}
              className="rounded border border-dashed border-line bg-bg/60 px-1.5 py-0.5 font-mono tabular-nums"
            >
              {g.startTs}–{g.endTs} ({g.gapS}s)
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
