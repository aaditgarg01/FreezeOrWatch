import type { DemoData, ResultsData } from "./types";

let demoPromise: Promise<DemoData> | null = null;
let resultsPromise: Promise<ResultsData> | null = null;

export function fetchDemoData(): Promise<DemoData> {
  if (!demoPromise) {
    demoPromise = fetch("/data/demo_seed900.json").then((res) => {
      if (!res.ok) throw new Error(`Failed to load demo_seed900.json (${res.status})`);
      return res.json() as Promise<DemoData>;
    });
  }
  return demoPromise;
}

export function fetchResultsData(): Promise<ResultsData> {
  if (!resultsPromise) {
    resultsPromise = fetch("/data/results.json").then((res) => {
      if (!res.ok) throw new Error(`Failed to load results.json (${res.status})`);
      return res.json() as Promise<ResultsData>;
    });
  }
  return resultsPromise;
}
