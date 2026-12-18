import { useEffect, useState } from 'react';
import { loadIndex } from './lib/data';
import type { SiteIndex } from './lib/types';
import { Sidebar } from './components/Sidebar';

export function App() {
  const [index, setIndex] = useState<SiteIndex | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    loadIndex(ctrl.signal).then(setIndex, (e: unknown) => {
      if (!ctrl.signal.aborted) setError(e instanceof Error ? e.message : String(e));
    });
    return () => ctrl.abort();
  }, []);

  return (
    <div className="layout">
      <Sidebar />
      <main className="main">
        <h1>Ecosystem Maturity Index</h1>
        {error && <div className="alert alert-error">Could not load the data: {error}</div>}
        {!index && !error && <p className="caption">Loading…</p>}
        {index && (
          <>
            <section>
              <h3>Ecosystem Maturity Breakdown</h3>
            </section>
            <hr />
            <section>
              <h3>High Growth Companies vs. Index Score</h3>
            </section>
            <hr />
            <section>
              <h3>Country Comparison Deep-Dive</h3>
              <h5>Domain Profile (Radar)</h5>
              <h5>Indicator Drill-Down</h5>
            </section>
            <section>
              <h3>Global Perspective</h3>
            </section>
            <section>
              <h3>🤖 AI Assistant</h3>
            </section>
          </>
        )}
      </main>
    </div>
  );
}
