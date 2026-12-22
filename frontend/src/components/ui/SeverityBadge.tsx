import React from "react";
import { AlertOctagon, AlertTriangle, CheckCircle2, Info, ShieldAlert } from "lucide-react";

export type SeverityLevel = "critical" | "high" | "medium" | "low" | "ok" | "info";

interface SeverityMeta {
  label: string;
  classes: string;
  icon: React.ReactNode;
}

const META: Record<SeverityLevel, SeverityMeta> = {
  critical: {
    label: "CRITICAL",
    classes: "bg-critical/15 text-critical border-critical/40",
    icon: <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />,
  },
  high: {
    label: "HIGH",
    classes: "bg-high/15 text-high border-high/40",
    icon: <AlertOctagon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />,
  },
  medium: {
    label: "MEDIUM",
    classes: "bg-medium/15 text-medium border-medium/40",
    icon: <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />,
  },
  low: {
    label: "LOW",
    classes: "bg-low/15 text-low border-low/40",
    icon: <Info className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />,
  },
  info: {
    label: "INFO",
    classes: "bg-low/15 text-low border-low/40",
    icon: <Info className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />,
  },
  ok: {
    label: "CLEAR",
    classes: "bg-ok/15 text-ok border-ok/40",
    icon: <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />,
  },
};

export function SeverityBadge({ severity }: { severity: string }) {
  const key = (severity.toLowerCase() in META ? severity.toLowerCase() : "low") as SeverityLevel;
  const item = META[key];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-bold tracking-wider uppercase ${item.classes}`}
    >
      {item.icon}
      <span>{item.label}</span>
    </span>
  );
}
