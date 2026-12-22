"use client";

import React from "react";
import { Dialog } from "@/components/ui/Dialog";

const SHORTCUTS = [
  { keys: ["←", "→"], description: "Step to previous / next frame" },
  { keys: ["Space"], description: "Play or pause frame sequence" },
  { keys: ["A"], description: "Open or close Ask DroneGuard drawer" },
  { keys: ["?"], description: "Open or close keyboard shortcuts" },
  { keys: ["Esc"], description: "Close open drawer or dialog" },
];

export function KeyboardHelpDialog({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Keyboard shortcuts"
      subtitle="Navigate frames and incidents without leaving the keyboard."
      maxWidth="max-w-md"
    >
      <ul className="divide-y divide-line">
        {SHORTCUTS.map((item) => (
          <li
            key={item.description}
            className="flex items-center justify-between gap-4 py-2.5 text-xs"
          >
            <span className="text-text">{item.description}</span>
            <span className="flex items-center gap-1 shrink-0">
              {item.keys.map((k) => (
                <kbd
                  key={k}
                  className="rounded border border-line bg-raised px-2 py-0.5 font-mono text-[11px] font-semibold text-accent"
                >
                  {k}
                </kbd>
              ))}
            </span>
          </li>
        ))}
      </ul>
    </Dialog>
  );
}
