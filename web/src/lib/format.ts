export const DAY_SEC = 86400;
export const HOUR_SEC = 3600;

export function fmtMoney(value: number, decimals = 0): string {
  const abs = Math.abs(value);
  const formatted = abs.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return value < 0 ? `−$${formatted}` : `$${formatted}`;
}

export function fmtSignedMoney(value: number, decimals = 2): string {
  const abs = Math.abs(value);
  const formatted = abs.toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  if (value > 0) return `+$${formatted}`;
  if (value < 0) return `−$${formatted}`;
  return `$${formatted}`;
}

export function fmtPct(value: number, decimals = 2): string {
  return `${(value * 100).toFixed(decimals)}%`;
}

export function fmtSimTime(tSec: number): string {
  const day = Math.floor(tSec / DAY_SEC);
  const rem = tSec - day * DAY_SEC;
  const hh = Math.floor(rem / HOUR_SEC);
  const mm = Math.floor((rem - hh * HOUR_SEC) / 60);
  return `Day ${day} · ${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
}

export function fmtSimDayShort(tSec: number): string {
  const day = tSec / DAY_SEC;
  return `D${day.toFixed(1)}`;
}

export function fmtScore(p: number | null | undefined, decimals = 3): string {
  if (p == null || Number.isNaN(p)) return "—";
  return p.toFixed(decimals);
}

export function fmtChannel(ch: string): string {
  return ch.replaceAll("_", " ");
}

export function fmtAccountType(at: string): string {
  return at.replaceAll("_", " ");
}
