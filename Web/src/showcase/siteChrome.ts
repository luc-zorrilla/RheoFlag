import "./siteChrome.css";

export type ShowcaseMode = "forward" | "inverse";

const MODES: Record<ShowcaseMode, { label: string; tagline: string }> = {
  forward: {
    label: "forward showcase",
    tagline: "Viscoelastic filament under imposed flow · presets ready instantly",
  },
  inverse: {
    label: "inverse showcase",
    tagline: "Parameter inference for the viscoelastic filament model · presets ready instantly",
  },
};

const HOME_URL = "https://luc-zorrilla.github.io/";
const WALKTHROUGH_URL = "https://luc-zorrilla.github.io/projects/rheoflag/";

const CONTACT_LINKS = [
  { label: "Email", url: "mailto:luc.zorrilla@epfl.ch", external: false },
  { label: "GitHub", url: "https://github.com/luc-zorrilla", external: true },
  { label: "LinkedIn", url: "https://www.linkedin.com/in/luc-zorrilla/", external: true },
  { label: "ORCID", url: "https://orcid.org/0009-0000-2341-7587", external: true },
] as const;

function modeLink(mode: ShowcaseMode, label: string, current: ShowcaseMode): string {
  const active = mode === current ? ' aria-current="page"' : "";
  return `<a href="../${mode}/"${active}>${label}</a>`;
}

export function renderSiteHeader(mode: ShowcaseMode): string {
  const meta = MODES[mode];
  return `
    <header class="site-header">
      <nav class="rf-shell site-nav" aria-label="Main navigation">
        <a class="site-brand" href="${HOME_URL}" aria-label="Luc Zorrilla — home">
          <span class="rf-dot" aria-hidden="true"></span>
          LZ
        </a>
        <span class="site-brand-divider" aria-hidden="true"></span>
        <div class="site-context">
          <span class="site-product">
            <a class="site-product-link" href="${WALKTHROUGH_URL}" title="Read the RheoFlag walkthrough">
              <span class="site-product-mark" aria-hidden="true">∿</span>
              RheoFlag
            </a>
            <span class="site-mode-tag">${meta.label}</span>
          </span>
          <span class="site-tagline">${meta.tagline}</span>
        </div>
        <ul class="site-links" aria-label="RheoFlag views">
          <li><a href="${WALKTHROUGH_URL}">Walkthrough</a></li>
          <li>${modeLink("forward", "Forward", mode)}</li>
          <li>${modeLink("inverse", "Inverse", mode)}</li>
        </ul>
      </nav>
    </header>
  `;
}

export function renderSiteFooter(mode: ShowcaseMode): string {
  const contact = CONTACT_LINKS.map(
    ({ label, url, external }) =>
      `<a href="${url}"${external ? ' target="_blank" rel="noopener"' : ""}>${label}</a>`,
  ).join("");
  return `
    <footer class="site-footer">
      <div class="rf-shell site-footer-inner">
        <span>Luc Zorrilla · Computational physics, scientific software, data science, and interactive simulation.</span>
        <span class="site-footer-links">
          <a class="site-footer-label" href="${WALKTHROUGH_URL}" title="Read the RheoFlag walkthrough">RheoFlag</a>
          <a href="${WALKTHROUGH_URL}">Walkthrough</a>
          ${modeLink("forward", "Forward", mode)}
          ${modeLink("inverse", "Inverse", mode)}
          <span class="site-footer-label">Contact</span>
          ${contact}
        </span>
      </div>
    </footer>
  `;
}
