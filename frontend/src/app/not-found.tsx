import React from "react";
import Link from "next/link";
import { ShieldAlert } from "lucide-react";

export default function NotFoundPage() {
  return (
    <div className="min-h-screen bg-ink text-text-primary flex items-center justify-center p-6">
      <div className="max-w-md w-full rounded-xl border border-line bg-panel p-6 text-center space-y-4">
        <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-full border border-line bg-elevated text-sodium">
          <ShieldAlert className="h-5 w-5" />
        </div>
        <div className="space-y-1">
          <h1 className="font-heading text-2xl font-bold">Page not found</h1>
          <p className="text-xs text-text-muted">
            The requested DroneGuard page does not exist.
          </p>
        </div>
        <div className="flex items-center justify-center gap-2 pt-1">
          <Link
            href="/"
            className="rounded-md bg-sodium px-4 py-2 text-xs font-semibold text-ink hover:brightness-110"
          >
            New analysis
          </Link>
          <Link
            href="/analyses"
            className="rounded-md border border-line bg-elevated px-4 py-2 text-xs font-medium text-text-primary hover:border-sodium"
          >
            History
          </Link>
        </div>
      </div>
    </div>
  );
}
