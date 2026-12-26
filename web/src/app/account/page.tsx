import { Suspense } from "react";
import { AccountView } from "@/components/AccountView";

export default function AccountPage() {
  return (
    <Suspense
      fallback={
        <div className="card flex h-64 items-center justify-center text-sm text-slate-500">
          Loading account inspector…
        </div>
      }
    >
      <AccountView />
    </Suspense>
  );
}
