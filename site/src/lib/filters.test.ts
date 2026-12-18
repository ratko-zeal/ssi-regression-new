import { describe, expect, it } from 'vitest';
import { countryOptions, initialFilters, pruneSelection, selectedRegions, withRegions } from './filters';
import { goldenStates, liveIndex, replay, siteIndex } from '../test/golden';

const live = liveIndex();
const states = goldenStates();

describe('filters match the golden fixtures (live data)', () => {
  it('has all eight fixture states', () => {
    expect(states.map((g) => g.state.id).sort()).toEqual([
      'global', 'global_3_countries', 'global_6_countries', 'global_max_selection',
      'no_regions', 'region_africa', 'region_africa_3_countries', 'region_change_prunes',
    ]);
  });

  it.each(states.map((g) => [g.state.id, g] as const))('%s', (_id, g) => {
    const f = replay(live, g);
    expect(live.regions).toEqual(g.regions_list);
    expect(selectedRegions(live, f)).toEqual(g.selected_regions);
    expect(countryOptions(live, f)).toEqual(g.available_countries);
    expect(f.selection).toEqual(g.selected_countries);
    expect(pruneSelection(live, f)).toEqual(g.selected_countries);
  });
});

describe('F3.1 pruning', () => {
  it('a pruned country does not come back when its region is re-selected', () => {
    let f = { ...initialFilters(live), selection: ['Kenya', 'Brazil', 'Nigeria'] };
    f = withRegions(live, f, { globalView: false });
    f = withRegions(live, f, { regions: ['Africa'] });
    expect(f.selection).toEqual(['Kenya', 'Nigeria']);
    f = withRegions(live, f, { regions: ['Africa', 'LATAM'] });
    expect(f.selection).toEqual(['Kenya', 'Nigeria']);
  });
});

describe('ruled corrections (PC2, PC3) on the site data', () => {
  const site = siteIndex();
  it('Global View offers every country, the DRC in Africa', () => {
    const f = initialFilters(site);
    expect(countryOptions(site, f)).toHaveLength(site.countries.length);
    const africa = withRegions(site, f, { globalView: false, regions: ['Africa'] });
    expect(countryOptions(site, africa)).toContain('Democratic Republic of the Congo');
  });
});
