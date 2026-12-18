// Filter state and what it selects (spec §1.2 F1–F3.1, §4 steps 1–3).
import type { Country, SiteIndex } from './types';

export interface FilterState {
  globalView: boolean;
  /** The visitor's region choice (F2); ignored while globalView is on. */
  regions: string[];
  /** Selected countries, in the order the visitor picked them (F3). */
  selection: string[];
}

/** Live code sorts with Python's default string order (code points), not locale order. */
export function byCodePoint(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function initialFilters(index: SiteIndex): FilterState {
  return { globalView: true, regions: [...index.regions], selection: [] };
}

/** §4.1: every region under Global View, else the visitor's regions. */
export function selectedRegions(index: SiteIndex, f: FilterState): string[] {
  return f.globalView ? [...index.regions] : [...f.regions];
}

/** §4.2: countries in the selected regions; a country with no region is never in view (D2.1). */
export function inView(index: SiteIndex, f: FilterState): Country[] {
  const regions = new Set(selectedRegions(index, f));
  return index.countries.filter((c) => c.region !== null && regions.has(c.region));
}

/** §4.3: F3 options, A→Z. */
export function countryOptions(index: SiteIndex, f: FilterState): string[] {
  return [...new Set(inView(index, f).map((c) => c.name))].sort(byCodePoint);
}

/** F3.1: keep only countries still available, in pick order. */
export function pruneSelection(index: SiteIndex, f: FilterState): string[] {
  const options = new Set(countryOptions(index, f));
  return f.selection.filter((c) => options.has(c));
}

/** Apply a region change (F1 or F2): the selection is pruned and pruned names do not come back. */
export function withRegions(index: SiteIndex, f: FilterState, change: Partial<Pick<FilterState, 'globalView' | 'regions'>>): FilterState {
  const next = { ...f, ...change };
  return { ...next, selection: pruneSelection(index, next) };
}
