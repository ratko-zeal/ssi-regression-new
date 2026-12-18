import type { SiteIndex } from './types';

/** The site's only data (spec §2.3), served as a static file. */
export async function loadIndex(signal?: AbortSignal): Promise<SiteIndex> {
  const res = await fetch('/data/index.json', { signal });
  if (!res.ok) throw new Error(`index.json: HTTP ${res.status}`);
  const index = (await res.json()) as SiteIndex;
  if (index.schema_version !== 1) throw new Error(`index.json: unknown schema_version ${String(index.schema_version)}`);
  return index;
}
