"use client";

import React, { useMemo, useState } from "react";
import { motion } from "motion/react";
import { Check, CheckCircle2, ChevronDown, ChevronRight, MapPin, ShieldAlert, Box } from "lucide-react";
import type { AlertItem, DetectionItem } from "@/lib/api";
import { cleanZoneLabel, formatClock } from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { SeverityBadge } from "@/components/ui/SeverityBadge";
import { EmptyState } from "@/components/ui/StateBox";
import { Tabs } from "@/components/ui/Tabs";

interface RightRailProps {
  alerts: AlertItem[];
  detections: DetectionItem[];
  currentFrameId: string | null;
  onJumpToFrame: (frameId: string) => void;
  onAckAlert: (alertId: string, acknowledged: boolean) => void;
  ackPendingId?: string | null;
  selectedDetectionId?: number | null;
  onSelectDetection?: (id: number | null) => void;
}

const SEV_FILTERS = ["all", "critical", "high", "medium", "low"] as const;

export function RightRail({
  alerts,
  detections,
  currentFrameId,
  onJumpToFrame,
  onAckAlert,
  ackPendingId,
  selectedDetectionId,
  onSelectDetection,
}: RightRailProps) {
  const [tab, setTab] = useState("alerts");
  const [sevFilter, setSevFilter] = useState<(typeof SEV_FILTERS)[number]>("all");
  const [objectScope, setObjectScope] = useState<"frame" | "session">("frame");
  const [selectedAlertId, setSelectedAlertId] = useState<string | null>(null);

  const filteredAlerts = useMemo(() => {
    const base =
      sevFilter === "all"
        ? alerts
        : alerts.filter((a) => a.severity.toLowerCase() === sevFilter);
    return [...base].sort((a, b) => a.ts.localeCompare(b.ts));
  }, [alerts, sevFilter]);

  const activeAlertId = useMemo(() => {
    if (filteredAlerts.length === 0) return null;
    if (selectedAlertId && filteredAlerts.some((a) => a.alert_id === selectedAlertId)) {
      return selectedAlertId;
    }
    return filteredAlerts[0].alert_id;
  }, [filteredAlerts, selectedAlertId]);

  const groupedAlerts = useMemo(() => {
    const groups: Array<{ timeLabel: string; items: AlertItem[] }> = [];
    for (const al of filteredAlerts) {
      const timeLabel = formatClock(al.ts);
      const last = groups[groups.length - 1];
      if (last && last.timeLabel === timeLabel) {
        last.items.push(al);
      } else {
        groups.push({ timeLabel, items: [al] });
      }
    }
    return groups;
  }, [filteredAlerts]);

  const visibleDetections = useMemo(() => {
    if (objectScope === "session") return detections;
    if (!currentFrameId) return [];
    return detections.filter((d) => d.frame_id === currentFrameId);
  }, [detections, objectScope, currentFrameId]);

  const frameDetectionsCount = useMemo(() => {
    if (!currentFrameId) return 0;
    return detections.filter((d) => d.frame_id === currentFrameId).length;
  }, [detections, currentFrameId]);

  return (
    <aside className="flex flex-col rounded-lg border border-line bg-surface overflow-hidden">
      <div className="border-b border-line px-3 py-2">
        <Tabs
          activeId={tab}
          onChange={setTab}
          items={[
            { id: "alerts", label: "Alerts", count: alerts.length },
            { id: "objects", label: "Objects", count: frameDetectionsCount },
          ]}
        />
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3 max-h-[540px]">
        {tab === "alerts" ? (
          <>
            <div className="flex flex-wrap gap-1.5">
              {SEV_FILTERS.map((sev) => (
                <button
                  key={sev}
                  type="button"
                  onClick={() => setSevFilter(sev)}
                  className={`rounded-full px-2.5 py-0.5 text-xs font-medium capitalize transition-colors ${
                    sevFilter === sev
                      ? "bg-accent text-accent-ink font-semibold"
                      : "border border-line bg-raised/60 text-muted hover:text-text"
                  }`}
                >
                  {sev}
                </button>
              ))}
            </div>

            {groupedAlerts.length === 0 ? (
              <EmptyState
                icon={<ShieldAlert className="h-5 w-5" />}
                title="No alerts match"
                description={
                  sevFilter === "all"
                    ? "No security alerts were raised in this session."
                    : `No ${sevFilter} alerts found in this session.`
                }
              />
            ) : (
              <div className="space-y-3" data-testid="incidents-time-groups">
                {groupedAlerts.map((group) => (
                  <div key={group.timeLabel} className="space-y-1.5">
                    <div className="flex items-center gap-2 px-1">
                      <span className="font-mono text-[11px] font-medium text-muted tabular-nums">
                        {group.timeLabel}
                      </span>
                      <div className="h-px flex-1 bg-line/70" />
                    </div>

                    <div className="space-y-2">
                      {group.items.map((al, idx) => {
                        const isExpanded = activeAlertId === al.alert_id;
                        const isBusy = ackPendingId === al.alert_id;
                        const isCritical = al.severity.toLowerCase() === "critical";
                        return (
                          <motion.div
                            key={al.alert_id}
                            data-testid={`incident-card-${al.alert_id}`}
                            data-expanded={isExpanded ? "true" : "false"}
                            initial={{ opacity: 0, y: 6 }}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{
                              duration: 0.22,
                              delay: Math.min(idx * 0.06, 0.45),
                              ease: "easeOut",
                            }}
                            className={`relative overflow-hidden rounded-md border transition-colors ${
                              al.acknowledged
                                ? "border-line/60 bg-bg/50 opacity-75"
                                : isExpanded
                                ? "border-accent/50 bg-raised/70"
                                : "border-line bg-raised/35 hover:border-line"
                            }`}
                          >
                            {isCritical && !al.acknowledged && (
                              <motion.div
                                aria-hidden="true"
                                initial={{ scaleY: 0, opacity: 0.9 }}
                                animate={{ scaleY: 1, opacity: 1 }}
                                transition={{ duration: 0.45, ease: "easeOut" }}
                                style={{ transformOrigin: "top center" }}
                                className="pointer-events-none absolute inset-y-0 left-0 w-[3px] bg-critical"
                              />
                            )}
                            <button
                              type="button"
                              onClick={() => {
                                setSelectedAlertId(al.alert_id);
                                const firstFrame = al.frame_ids?.[0];
                                if (firstFrame) onJumpToFrame(firstFrame);
                              }}
                              className="flex w-full items-start justify-between gap-2 p-2.5 text-left"
                            >
                              <div className="min-w-0 space-y-1">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <SeverityBadge severity={al.severity} />
                                  {al.acknowledged && (
                                    <span className="inline-flex items-center gap-1 rounded border border-ok/30 bg-ok/10 px-1.5 py-0.5 text-[10px] font-medium text-ok">
                                      Acked
                                    </span>
                                  )}
                                </div>
                                {!isExpanded && (
                                  <p className="truncate text-xs font-medium text-text">
                                    {al.message}
                                  </p>
                                )}
                              </div>
                              <span className="mt-0.5 shrink-0 text-muted">
                                {isExpanded ? (
                                  <ChevronDown className="h-4 w-4 text-accent" />
                                ) : (
                                  <ChevronRight className="h-4 w-4" />
                                )}
                              </span>
                            </button>

                            {isExpanded && (
                              <div className="border-t border-line/70 px-3 pb-3 pt-2.5 space-y-2.5">
                                <div className="space-y-1">
                                  <div className="text-[10px] font-semibold uppercase tracking-wider text-muted">
                                    What happened
                                  </div>
                                  <p className="text-sm font-medium text-text leading-snug">
                                    {al.message}
                                  </p>
                                </div>

                                {al.zone && al.zone.toLowerCase() !== "unknown" && (
                                  <div className="inline-flex items-center gap-1 rounded border border-line bg-bg px-2 py-0.5 text-[11px] text-muted">
                                    <MapPin className="h-3 w-3 text-accent" />
                                    {cleanZoneLabel(al.zone)}
                                  </div>
                                )}

                                {(al.frame_ids ?? []).length > 0 && (
                                  <div className="space-y-1">
                                    <div className="text-[10px] font-semibold uppercase tracking-wider text-muted">
                                      Evidence frames
                                    </div>
                                    <div className="flex flex-wrap items-center gap-1">
                                      {(al.frame_ids ?? []).map((fid) => (
                                        <button
                                          key={fid}
                                          type="button"
                                          onClick={() => onJumpToFrame(fid)}
                                          className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-medium transition-colors ${
                                            fid === currentFrameId
                                              ? "bg-accent text-accent-ink font-semibold"
                                              : "border border-line bg-bg text-accent hover:border-accent"
                                          }`}
                                        >
                                          {fid}
                                        </button>
                                      ))}
                                    </div>
                                  </div>
                                )}

                                {al.recommendation && (
                                  <div className="rounded border border-line bg-bg/80 p-2 space-y-0.5">
                                    <div className="text-[10px] font-semibold uppercase tracking-wider text-accent">
                                      Recommended action
                                    </div>
                                    <p className="text-xs text-text leading-relaxed">
                                      {al.recommendation}
                                    </p>
                                  </div>
                                )}

                                <div className="flex justify-end pt-0.5">
                                  <Button
                                    variant={al.acknowledged ? "ghost" : "secondary"}
                                    size="sm"
                                    disabled={isBusy}
                                    onClick={() => onAckAlert(al.alert_id, !al.acknowledged)}
                                    icon={
                                      al.acknowledged ? (
                                        <CheckCircle2 className="h-3.5 w-3.5 text-ok" />
                                      ) : (
                                        <Check className="h-3.5 w-3.5" />
                                      )
                                    }
                                  >
                                    {al.acknowledged ? "Acked" : "Acknowledge"}
                                  </Button>
                                </div>
                              </div>
                            )}
                          </motion.div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </>
        ) : (
          <>
            <div className="flex items-center justify-between gap-2">
              <div className="flex rounded-md border border-line bg-bg p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setObjectScope("frame")}
                  className={`rounded px-2.5 py-1 font-medium transition-colors ${
                    objectScope === "frame"
                      ? "bg-raised text-accent"
                      : "text-muted hover:text-text"
                  }`}
                >
                  This frame ({frameDetectionsCount})
                </button>
                <button
                  type="button"
                  onClick={() => setObjectScope("session")}
                  className={`rounded px-2.5 py-1 font-medium transition-colors ${
                    objectScope === "session"
                      ? "bg-raised text-accent"
                      : "text-muted hover:text-text"
                  }`}
                >
                  All ({detections.length})
                </button>
              </div>
            </div>

            {visibleDetections.length === 0 ? (
              <EmptyState
                icon={<Box className="h-5 w-5" />}
                title="No objects detected"
                description={
                  objectScope === "frame"
                    ? "No objects were detected in this frame."
                    : "No object detections recorded for this session."
                }
              />
            ) : (
              <div className="space-y-2">
                {visibleDetections.map((det) => {
                  const hasBox = Array.isArray(det.bbox) && det.bbox.length === 4;
                  const isSelected = selectedDetectionId === det.id;
                  return (
                    <div
                      key={det.id}
                      data-testid={`object-row-${det.id}`}
                      data-selected={isSelected ? "true" : "false"}
                      onMouseEnter={() => onSelectDetection?.(det.id)}
                      onMouseLeave={() => onSelectDetection?.(null)}
                      onClick={() => {
                        if (objectScope === "session") onJumpToFrame(det.frame_id);
                      }}
                      className={`rounded-md border p-2.5 text-xs space-y-1 transition-colors ${
                        objectScope === "session" ? "cursor-pointer" : ""
                      } ${
                        isSelected
                          ? "border-accent bg-accent/10"
                          : "border-line bg-raised/40 hover:border-line"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 font-medium text-text">
                          <span className="capitalize text-sm">{det.label}</span>
                          {det.color && (
                            <span className="text-muted">({det.color})</span>
                          )}
                          {det.adjacent_to_vehicle && (
                            <span className="rounded bg-critical/20 px-1.5 py-0.5 text-[10px] font-semibold text-critical">
                              near vehicle
                            </span>
                          )}
                        </div>
                        <span className="font-mono text-muted tabular-nums">
                          {det.frame_id} · {Math.round(det.confidence * 100)}%
                        </span>
                      </div>

                      {det.description && (
                        <p className="text-text/90 leading-snug">
                          {det.description}
                        </p>
                      )}

                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted">
                        <span>Zone: {cleanZoneLabel(det.zone)}</span>
                        {det.activity && det.activity !== "unknown" && (
                          <span>· {det.activity}</span>
                        )}
                        {!hasBox && (
                          <span className="rounded border border-line px-1 py-0.2 text-[10px]">
                            no box
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
