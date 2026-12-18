// A Plotly.js bundle with only the trace types the site draws: bar (C1, C5), pie (C2),
// scatter (C3), scatterpolar (C4), choropleth (C6).
import Plotly from 'plotly.js/lib/core';
import bar from 'plotly.js/lib/bar';
import pie from 'plotly.js/lib/pie';
import scatter from 'plotly.js/lib/scatter';
import scatterpolar from 'plotly.js/lib/scatterpolar';
import choropleth from 'plotly.js/lib/choropleth';

Plotly.register([bar, pie, scatter, scatterpolar, choropleth]);

export default Plotly;
