// plotly.js ships its partial-bundle entry points without types; @types/plotly.js types the API.
declare module 'plotly.js/lib/core' {
  import Plotly from 'plotly.js';
  const core: typeof Plotly & { register(modules: unknown[]): void };
  export default core;
}
declare module 'plotly.js/lib/*' {
  const traceModule: unknown;
  export default traceModule;
}
