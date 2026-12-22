"use client";

import React, { useSyncExternalStore } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { History, MessageSquare, PlusCircle, Shield, WifiOff } from "lucide-react";
import type { HealthResponse } from "@/lib/api";
import { Button } from "@/components/ui/Button";
import { ThemeToggle } from "@/components/ui/ThemeToggle";

interface HeaderBarProps {
  health?: HealthResponse;
  activeSession?: string;
  isSample?: boolean;
  onOpenAsk?: () => void;
}

export function HeaderBar({
  health,
  activeSession,
  isSample = false,
  onOpenAsk,
}: HeaderBarProps) {
  const pathname = usePathname();
  const isOnline = useSyncExternalStore(
    (cb) => {
      window.addEventListener("online", cb);
      window.addEventListener("offline", cb);
      return () => {
        window.removeEventListener("online", cb);
        window.removeEventListener("offline", cb);
      };
    },
    () => navigator.onLine,
    () => true
  );

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-ink/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex flex-wrap items-center gap-3">
          <Link href="/" className="flex items-center gap-2.5 text-text-primary">
            <span className="flex h-8 w-8 items-center justify-center rounded-md border border-sodium/40 bg-sodium/10 text-sodium">
              <Shield className="h-4 w-4" />
            </span>
            <span className="font-heading text-xl font-bold tracking-tight">
              DroneGuard
            </span>
          </Link>

          <nav aria-label="Primary navigation" className="flex items-center gap-1">
            <Link
              href="/"
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                pathname === "/"
                  ? "bg-elevated text-sodium border border-line"
                  : "text-text-muted hover:bg-panel hover:text-text-primary"
              }`}
            >
              <PlusCircle className="h-3.5 w-3.5" />
              New analysis
            </Link>
            <Link
              href="/analyses"
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                pathname === "/analyses"
                  ? "bg-elevated text-sodium border border-line"
                  : "text-text-muted hover:bg-panel hover:text-text-primary"
              }`}
            >
              <History className="h-3.5 w-3.5" />
              History
            </Link>
            <Link
              href="/analyses/video_footage1"
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                activeSession === "video_footage1"
                  ? "bg-elevated text-sodium border border-line"
                  : "text-text-muted hover:bg-panel hover:text-text-primary"
              }`}
            >
              <span className="rounded border border-sodium/40 bg-sodium/10 px-1.5 py-0.2 text-[10px] uppercase tracking-wider text-sodium">
                Sample
              </span>
            </Link>
          </nav>

          {activeSession && (
            <div className="hidden md:flex items-center gap-2 border-l border-line pl-3 text-xs">
              <span className="font-mono font-medium text-text-primary">
                {activeSession}
              </span>
              {isSample && (
                <span className="rounded bg-elevated px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-text-muted">
                  Sample
                </span>
              )}
            </div>
          )}

          {health && (
            <span
              className="hidden lg:inline-flex items-center gap-1.5 rounded-full border border-line bg-panel px-2.5 py-0.5 text-xs text-text-muted"
              title={`Vision backend: ${health.vision_backend} (${health.model_name})`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health.ai_enabled ? "bg-ok" : "bg-medium"
                }`}
              />
              {health.vision_backend === "florence" ? "Florence-2 local" : health.vision_backend}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <ThemeToggle />
          {onOpenAsk && (
            <Button
              variant="secondary"
              size="sm"
              icon={<MessageSquare className="h-3.5 w-3.5" />}
              onClick={onOpenAsk}
            >
              Ask
            </Button>
          )}
        </div>
      </div>
      {!isOnline && (
        <div
          role="status"
          className="border-t border-critical/40 bg-critical/15 px-4 py-1.5 text-center text-xs text-text-primary flex items-center justify-center gap-2"
        >
          <WifiOff className="h-3.5 w-3.5 text-critical" />
          <span>You are offline. Reconnect to load or analyse footage.</span>
        </div>
      )}
    </header>
  );
}
