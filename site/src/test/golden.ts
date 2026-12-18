// Helpers for the golden-fixture tests (spec §5). The fixtures describe the live app, so the
// front end is checked on the live data: tests/fixtures/index_uncorrected.json, which the export
// writes without data/corrections.csv (and whose freshness `export_site_data.py --check` guards).
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import type { SiteIndex } from '../lib/types';
import { type FilterState, initialFilters, withRegions } from '../lib/filters';

const ROOT = fileURLToPath(new URL('../../../', import.meta.url));

export const TOL = 1e-9;

export interface GoldenState {
  state: {
    id: string;
    description: string;
    global_view: boolean;
    regions_input: string[] | null;
    countries_input: string[];
    show_maturity_areas: boolean;
  };
  score_column: string;
  regions_list: string[];
  selected_regions: string[];
  available_countries: string[];
  selected_countries: string[];
  // Per-chart sections are typed where each chart's test reads them.
  [chart: string]: unknown;
}

function readJson<T>(rel: string): T {
  return JSON.parse(readFileSync(ROOT + rel, 'utf8')) as T;
}

export const liveIndex = (): SiteIndex => readJson<SiteIndex>('tests/fixtures/index_uncorrected.json');
export const siteIndex = (): SiteIndex => readJson<SiteIndex>('site/public/data/index.json');

export function goldenStates(): GoldenState[] {
  return readdirSync(ROOT + 'tests/golden')
    .filter((f) => f.startsWith('state_') && f.endsWith('.json'))
    .sort()
    .map((f) => readJson<GoldenState>('tests/golden/' + f));
}

/** Replays a fixture's filter state the way the visitor (and make_golden --cross-check) does:
 *  countries are picked under Global View first, then the regions change. */
export function replay(index: SiteIndex, g: GoldenState): FilterState {
  let f: FilterState = { ...initialFilters(index), selection: [...g.state.countries_input] };
  if (!g.state.global_view) {
    f = withRegions(index, f, { globalView: false });
    f = withRegions(index, f, { regions: [...(g.state.regions_input ?? [])] });
  }
  return f;
}

/** Deep equality with an absolute float tolerance; null must match null. */
export function close(a: unknown, b: unknown, path = '$'): string | null {
  if (typeof a === 'number' && typeof b === 'number') {
    return Math.abs(a - b) <= TOL ? null : `${path}: ${a} != ${b}`;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return `${path}: length ${a.length} != ${b.length}`;
    for (let i = 0; i < a.length; i++) {
      const d = close(a[i], b[i], `${path}[${i}]`);
      if (d) return d;
    }
    return null;
  }
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const ka = Object.keys(a).sort();
    const kb = Object.keys(b).sort();
    if (ka.join('\u0000') !== kb.join('\u0000')) return `${path}: keys ${ka} != ${kb}`;
    for (const k of ka) {
      const d = close((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], `${path}.${k}`);
      if (d) return d;
    }
    return null;
  }
  return Object.is(a, b) ? null : `${path}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`;
}
