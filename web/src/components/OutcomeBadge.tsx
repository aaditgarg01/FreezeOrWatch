import { AlertTriangle, CheckCircle2, EyeOff, ShieldBan, Users } from "lucide-react";
import type { GroundTruthAccount } from "@/lib/types";

export function OutcomeBadge({ gt }: { gt: GroundTruthAccount }) {
  if (gt.outcome === "catch") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-300 bg-emerald-50 px-2 py-0.5 text-xs font-semibold text-emerald-900">
        <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
        Caught mule
      </span>
    );
  }
  if (gt.outcome === "miss") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-50 px-2 py-0.5 text-xs font-semibold text-rose-900">
        <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
        Missed mule
      </span>
    );
  }
  if (gt.outcome === "false_freeze") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-50 px-2 py-0.5 text-xs font-semibold text-rose-900">
        <ShieldBan className="h-3.5 w-3.5" aria-hidden="true" />
        False freeze{gt.is_rent_split_target ? " (rent-split)" : ""}
      </span>
    );
  }
  if (gt.is_rent_split_target) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-xs font-medium text-amber-900">
        <Users className="h-3.5 w-3.5" aria-hidden="true" />
        Rent-split target
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs font-medium text-slate-700">
      <AlertTriangle className="h-3.5 w-3.5 opacity-60" aria-hidden="true" />
      Legit (cleared)
    </span>
  );
}
