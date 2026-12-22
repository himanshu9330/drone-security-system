"use client";

import React, { useMemo, useState } from "react";
import { Activity, Battery, Clock, Gauge, Info, Search } from "lucide-react";
import type { EventItem, TelemetryPoint } from "@/lib/api";
import { cleanZoneLabel, formatClock } from "@/lib/api";
import { EmptyState } from "@/components/ui/StateBox";
import { Tabs } from "@/components/ui/Tabs";

interface DetailsStripProps {
  events: EventItem[];
  telemetry: TelemetryPoint[];
  currentFrameId: string | null;
  onJumpToFrame: (frameId: string) => void;
}

export function DetailsStrip({
  events,
  telemetry,
  currentFrameId,
  onJumpToFrame,
}: DetailsStripProps) {
  const [tab, setTab] = useState("log");
  const [searchText, setSearchText] = useState("");
  const [labelFilter, setLabelFilter] = useState("all");
  const [simInfoOpen, setSimInfoOpen] = useState(false);

  const uniqueLabels = useMemo(() => {
    const set = new Set<string>();
    events.forEach((e) => {
      if (e.label) set.add(e.label);
    });
    return ["all", ...Array.from(set)];
  }, [events]);

  const filteredEvents = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return events.filter((ev) => {
      if (labelFilter !== "all" && ev.label !== labelFilter) return false;
      if (!q) return true;
      const haystack = [
        ev.summary,
        ev.label,
        ev.zone,
        ev.event_type,
        ...(ev.frame_ids ?? []),
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [events, labelFilter, searchText]);

  const timeInViewRows = useMemo(() => {
    const byEntity = new Map<
      string,
      {
        entityId: string;
        label: string;
        zone: string;
        totalDwell: number;
        firstTs: string;
        lastTs: string;
        frameIds: string[];
      }
    >();
    events.forEach((ev) => {
      const key = ev.entity_id || ev.event_id;
      const existing = byEntity.get(key);
      const fids = ev.frame_ids ?? [];
      if (!existing) {
        byEntity.set(key, {
          entityId: key,
          label: ev.label,
          zone: ev.zone,
          totalDwell: ev.dwell_s || 0,
          firstTs: ev.start_ts,
          lastTs: ev.end_ts,
          frameIds: [...fids],
        });
      } else {
        existing.totalDwell += ev.dwell_s || 0;
        if (ev.start_ts < existing.firstTs) existing.firstTs = ev.start_ts;
        if (ev.end_ts > existing.lastTs) existing.lastTs = ev.end_ts;
        fids.forEach((f) => {
          if (!existing.frameIds.includes(f)) existing.frameIds.push(f);
        });
      }
    });
    return Array.from(byEntity.values()).sort((a, b) => b.totalDwell - a.totalDwell);
  }, [events]);

  const maxDwell = useMemo(
    () => Math.max(1, ...timeInViewRows.map((r) => r.totalDwell)),
    [timeInViewRows]
  );

  return (
    <section className="rounded-lg border border-line bg-panel overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-2.5">
        <Tabs
          layoutId="details-strip-tabs"
          activeId={tab}
          onChange={setTab}
          items={[
            { id: "log", label: "Activity log", count: events.length },
            { id: "telemetry", label: "Telemetry", count: telemetry.length },
            { id: "dwell", label: "Time in view", count: timeInViewRows.length },
          ]}
        />
        <span className="text-[11px] text-text-muted">
          Click any frame chip or chart point to jump the playhead
        </span>
      </div>

      <div className="p-4">
        {tab === "log" && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="relative flex-1 min-w-[200px] max-w-sm">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-text-muted" />
                <input
                  type="text"
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                  placeholder="Filter activity by object, zone, or frame..."
                  aria-label="Filter activity log"
                  className="w-full rounded-md border border-line bg-ink py-1.5 pl-8 pr-3 text-xs text-text-primary placeholder:text-text-muted focus:border-sodium focus:outline-none"
                />
              </div>

              <div className="flex flex-wrap gap-1.5">
                {uniqueLabels.map((lbl) => (
                  <button
                    key={lbl}
                    type="button"
                    onClick={() => setLabelFilter(lbl)}
                    className={`rounded-full px-2.5 py-0.5 text-xs font-medium capitalize transition-colors ${
                      labelFilter === lbl
                        ? "bg-sodium text-ink"
                        : "border border-line bg-elevated/50 text-text-muted hover:text-text-primary"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {filteredEvents.length === 0 ? (
              <EmptyState
                icon={<Activity className="h-5 w-5" />}
                title="No activity events match"
                description="Try clearing the search text or selecting a different object filter."
              />
            ) : (
              <div className="max-h-[300px] overflow-y-auto divide-y divide-line rounded-md border border-line bg-ink/50">
                {filteredEvents.map((ev) => {
                  const fids = ev.frame_ids ?? [];
                  const isActive = Boolean(currentFrameId && fids.includes(currentFrameId));
                  return (
                    <div
                      key={ev.event_id}
                      className={`flex flex-col gap-1.5 px-3 py-2.5 sm:flex-row sm:items-center sm:justify-between transition-colors ${
                        isActive ? "bg-sodium/10" : ""
                      }`}
                    >
                      <div className="space-y-0.5 min-w-0">
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <span className="font-mono text-text-muted tabular-nums">
                            {formatClock(ev.start_ts)}–{formatClock(ev.end_ts)}
                          </span>
                          <span className="rounded bg-elevated px-1.5 py-0.5 font-medium capitalize text-text-primary">
                            {ev.label}
                          </span>
                          <span className="text-text-muted">
                            {cleanZoneLabel(ev.zone)}
                          </span>
                          <span className="font-mono text-[11px] text-sodium tabular-nums">
                            {Math.round(ev.dwell_s)}s
                          </span>
                        </div>
                        {ev.summary && (
                          <p className="text-xs text-text-primary/90 truncate">
                            {ev.summary}
                          </p>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-1 shrink-0">
                        {fids.slice(0, 6).map((fid) => (
                          <button
                            key={fid}
                            type="button"
                            onClick={() => onJumpToFrame(fid)}
                            className={`rounded px-1.5 py-0.5 font-mono text-[11px] transition-colors ${
                              fid === currentFrameId
                                ? "bg-sodium text-ink font-semibold"
                                : "border border-line bg-panel text-sodium hover:border-sodium"
                            }`}
                          >
                            {fid}
                          </button>
                        ))}
                        {fids.length > 6 && (
                          <span className="text-[11px] text-text-muted">
                            +{fids.length - 6}
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {tab === "telemetry" && (
          <div className="space-y-3">
            <div className="relative flex items-center justify-end">
              <button
                type="button"
                onClick={() => setSimInfoOpen((v) => !v)}
                aria-expanded={simInfoOpen}
                aria-label="Simulated telemetry information"
                className="inline-flex items-center gap-1 rounded-md border border-line bg-ink/60 px-2 py-1 text-[11px] text-text-muted hover:text-text-primary transition-colors"
              >
                <Info className="h-3 w-3 text-sodium" />
                <span>Simulated telemetry</span>
              </button>
              {simInfoOpen && (
                <div
                  role="dialog"
                  aria-label="Telemetry simulation note"
                  className="absolute right-0 top-8 z-20 w-72 rounded-lg border border-line bg-elevated p-3 text-xs text-text-primary shadow-xl"
                >
                  Telemetry, clock timestamps, and fixed-camera coordinates are simulated for demonstration.
                </div>
              )}
            </div>
            {telemetry.length === 0 ? (
              <EmptyState
                icon={<Gauge className="h-5 w-5" />}
                title="No telemetry recorded"
                description="This session has no telemetry points."
              />
            ) : (
              <div className="grid gap-4 md:grid-cols-2">
                <TelemetryChart
                  title="Battery (%)"
                  icon={<Battery className="h-4 w-4 text-ok" />}
                  points={telemetry}
                  getValue={(p) => p.battery_pct ?? null}
                  min={0}
                  max={100}
                  threshold={20}
                  thresholdLabel="Low battery (20%)"
                  thresholdColor="#FF3B5C"
                  lineColor="#34D399"
                  unit="%"
                  currentFrameId={currentFrameId}
                  onSelectFrame={onJumpToFrame}
                />
                <TelemetryChart
                  title="Altitude (m)"
                  icon={<Gauge className="h-4 w-4 text-low" />}
                  points={telemetry}
                  getValue={(p) => p.altitude_m ?? null}
                  min={0}
                  max={140}
                  threshold={120}
                  thresholdLabel="Max ceiling (120 m)"
                  thresholdColor="#FFD23F"
                  lineColor="#8B9CFF"
                  unit=" m"
                  currentFrameId={currentFrameId}
                  onSelectFrame={onJumpToFrame}
                />
              </div>
            )}
          </div>
        )}

        {tab === "dwell" && (
          <div className="space-y-2">
            {timeInViewRows.length === 0 ? (
              <EmptyState
                icon={<Clock className="h-5 w-5" />}
                title="No tracked presence intervals"
                description="No object dwell intervals were recorded in this session."
              />
            ) : (
              <div className="space-y-2 max-h-[300px] overflow-y-auto pr-1">
                {timeInViewRows.map((row) => {
                  const pct = Math.max(4, Math.round((row.totalDwell / maxDwell) * 100));
                  const firstFrame = row.frameIds[0];
                  return (
                    <div
                      key={row.entityId}
                      className="rounded-md border border-line bg-ink/50 px-3 py-2 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <div className="flex items-center gap-2">
                          <span className="font-medium capitalize text-text-primary">
                            {row.label}
                          </span>
                          <span className="text-text-muted">
                            {cleanZoneLabel(row.zone)}
                          </span>
                        </div>
                        <div className="flex items-center gap-2 font-mono text-text-muted tabular-nums">
                          <span>
                            {formatClock(row.firstTs)}–{formatClock(row.lastTs)}
                          </span>
                          <span className="font-semibold text-sodium">
                            {Math.round(row.totalDwell)} s
                          </span>
                          {firstFrame && (
                            <button
                              type="button"
                              onClick={() => onJumpToFrame(firstFrame)}
                              className="rounded border border-line bg-panel px-1.5 py-0.5 text-[11px] text-sodium hover:border-sodium"
                            >
                              {firstFrame}
                            </button>
                          )}
                        </div>
                      </div>
                      <div className="h-2 w-full rounded-full bg-elevated overflow-hidden">
                        <div
                          style={{ width: `${pct}%` }}
                          className="h-full rounded-full bg-sodium"
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

function TelemetryChart({
  title,
  icon,
  points,
  getValue,
  min,
  max,
  threshold,
  thresholdLabel,
  thresholdColor,
  lineColor,
  unit,
  currentFrameId,
  onSelectFrame,
}: {
  title: string;
  icon: React.ReactNode;
  points: TelemetryPoint[];
  getValue: (p: TelemetryPoint) => number | null;
  min: number;
  max: number;
  threshold: number;
  thresholdLabel: string;
  thresholdColor: string;
  lineColor: string;
  unit: string;
  currentFrameId: string | null;
  onSelectFrame: (frameId: string) => void;
}) {
  const valid = points
    .map((p, idx) => ({ p, idx, val: getValue(p) }))
    .filter((x): x is { p: TelemetryPoint; idx: number; val: number } => x.val !== null);

  if (valid.length === 0) {
    return (
      <div className="rounded-md border border-line bg-ink/50 p-4 text-xs text-text-muted">
        {title}: no data recorded.
      </div>
    );
  }

  const W = 400;
  const H = 120;
  const padX = 16;
  const padY = 12;
  const innerW = W - padX * 2;
  const innerH = H - padY * 2;
  const span = Math.max(1, max - min);
  const denom = Math.max(1, points.length - 1);

  const toX = (idx: number) => padX + (idx / denom) * innerW;
  const toY = (val: number) => {
    const norm = Math.max(0, Math.min(1, (val - min) / span));
    return padY + (1 - norm) * innerH;
  };

  const polyPoints = valid.map((d) => `${toX(d.idx)},${toY(d.val)}`).join(" ");
  const threshY = toY(threshold);
  const currentPoint = valid.find((d) => d.p.frame_id === currentFrameId);

  return (
    <div className="rounded-md border border-line bg-ink/50 p-3 space-y-2">
      <div className="flex items-center justify-between text-xs">
        <div className="flex items-center gap-1.5 font-medium text-text-primary">
          {icon}
          <span>{title}</span>
        </div>
        <span className="font-mono text-text-muted tabular-nums">
          {currentPoint ? `${currentPoint.val.toFixed(1)}${unit}` : "--"}
        </span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-28 overflow-visible">
        {/* Threshold line */}
        <line
          x1={padX}
          y1={threshY}
          x2={W - padX}
          y2={threshY}
          stroke={thresholdColor}
          strokeWidth={1}
          strokeDasharray="4 4"
          opacity={0.75}
        />
        <text
          x={W - padX}
          y={Math.max(10, threshY - 4)}
          textAnchor="end"
          fill={thresholdColor}
          fontSize={9}
        >
          {thresholdLabel}
        </text>

        {/* Data line */}
        <polyline
          fill="none"
          stroke={lineColor}
          strokeWidth={2}
          points={polyPoints}
        />

        {/* Interactive points */}
        {valid.map((d) => {
          const isCur = d.p.frame_id === currentFrameId;
          const cx = toX(d.idx);
          const cy = toY(d.val);
          return (
            <g
              key={d.p.frame_id}
              className="cursor-pointer"
              onClick={() => onSelectFrame(d.p.frame_id)}
            >
              <circle
                cx={cx}
                cy={cy}
                r={isCur ? 5 : 3}
                fill={isCur ? "#4DE8F4" : lineColor}
                stroke="#000000"
                strokeWidth={1.5}
              >
                <title>{`${d.p.frame_id} (${formatClock(d.p.ts)}): ${d.val.toFixed(1)}${unit}`}</title>
              </circle>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
