"use client";

import React from "react";
import { motion } from "motion/react";

export interface TabItem {
  id: string;
  label: string;
  count?: number;
  icon?: React.ReactNode;
}

export function Tabs({
  items,
  activeId,
  onChange,
  layoutId = "tabs-indicator",
}: {
  items: TabItem[];
  activeId: string;
  onChange: (id: string) => void;
  layoutId?: string;
}) {
  return (
    <div
      role="tablist"
      className="inline-flex items-center gap-1 rounded-lg bg-ink/70 p-1 border border-line"
    >
      {items.map((item) => {
        const active = item.id === activeId;
        return (
          <button
            key={item.id}
            role="tab"
            aria-selected={active}
            onClick={() => onChange(item.id)}
            className={`relative inline-flex min-h-[44px] sm:min-h-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors ${
              active ? "text-text" : "text-muted hover:text-text"
            }`}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                transition={{ type: "spring", stiffness: 450, damping: 35 }}
                className="absolute inset-0 rounded-md bg-elevated border border-line"
              />
            )}
            <span className="relative z-10 inline-flex items-center gap-1.5">
              {item.icon}
              <span>{item.label}</span>
              {typeof item.count === "number" && (
                <span className="tabular-nums rounded bg-ink/70 px-1.5 py-0.5 text-[10px] text-muted">
                  {item.count}
                </span>
              )}
            </span>
          </button>
        );
      })}
    </div>
  );
}
