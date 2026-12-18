// The shape of site/public/data/index.json (spec §2.3). Written by scripts/export_site_data.py.

export type Maturity = 'Mature' | 'Advancing' | 'Nascent';

export interface Country {
  name: string;
  iso3: string | null;
  region: string | null;
  score: number | null;
  maturity: Maturity;
  domain_scores: Record<string, number | null>;
  hg_companies: number | null;
  indicators: Record<string, number | null>;
}

export interface TabDomain {
  name: string;
  indicators: string[];
}

export interface SiteIndex {
  schema_version: 1;
  meta: {
    source_commit: string | null;
    generated_at: string;
    inputs_sha256: Record<string, string>;
    score_column: string;
    hg_column: string | null;
    maturity: { mature_min: number; advancing_above: number };
  };
  regions: string[];
  radar_domains: string[];
  tab_domains: TabDomain[];
  countries: Country[];
}
