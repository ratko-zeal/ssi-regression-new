import seedstarsLogo from '../../../streamlit_app/logos/Seedstars - Logo.png';

/** S1 header, S2 "Powered by", S3 ANDE call to action. Filters (F1–F3) arrive with the charts. */
export function Sidebar() {
  return (
    <aside className="sidebar">
      <h2>Filters</h2>
      <hr />
      <h5>Powered by</h5>
      <img className="logo" src={seedstarsLogo} alt="Seedstars" />
      <hr />
      <p>Explore entrepreneurial ecosystems mapping from ANDE</p>
      <a className="link-button" href="https://andeglobal.org/ecosystem-maps/" target="_blank" rel="noopener noreferrer">
        View the Ecosystem Maps
      </a>
    </aside>
  );
}
