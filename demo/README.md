# R-HAPPO interactive research showcase

`index.en.html` (English) and `index.html` (Chinese) are offline, single-file exhibits for **Rooted-Forest
Heterogeneous-Agent Proximal Policy Optimization**, accepted to the AAAI 2027
Main Technical Track. It reuses the algorithm exhibit developed for the
multi-robot research platform, with repository-bound evidence and independent
standalone operation.

## Open and embed

Open either HTML file directly in a current browser. The header's **中文 / English**
selector preserves the selected tab, experiment, graph, update order, selected
agent, sliders and experiment filters; playback pauses during navigation.
Keep both HTML files together to use the language switch. Each individual page
contains all of its own runtime assets and evidence.

No server, API, CDN, external
font, account, or simulator is required. The page contains:

- An interactive nine-agent update graph, legal topological orders, three
  structure presets, node selection and step-by-step playback.
- A finite-action Rao–Blackwellization model with exact expectations and
  variances. Its controls are an explanatory model.
- Ten evidence categories: primary SMAC, matched order, optimizer composition,
  graph shapes, other SMAC, continuous control, E1, GRF, gradient-gap factorials,
  and controlled coparent/graph-error experiments.
- Per-category protocol and source paths, a SHA-256 inventory, and JSON export.

For an HTTP preview, run from the repository root:

```bash
python -m http.server 8000 --directory demo --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/index.en.html` or the Chinese root page. For a static website, deploy the contents of
`demo/` or embed `index.html` with an iframe. For a smaller deployment,
either HTML file alone contains everything required for that language. Website hosting
and parent-platform navigation are maintained by the deployment owner.

## Update the content

Edit `src/index.html`, `src/style.css` and `src/app.js`. The versioned English
catalog is `src/en.json`; it covers static copy, accessible labels, dynamically
rendered results and CSS-generated labels. The builder checks every Chinese
source string and fails when a translation is missing. English display names
for archived data labels are separate from the unchanged source data.
Numerical data is
loaded by `scripts/build_demo.py` from the versioned repository CSV/JSON/YAML
files; historical evidence stays unchanged. Rebuild after any source change:

```bash
python scripts/build_demo.py
python scripts/build_demo.py --check
python -m pytest -q tests/test_demo.py tests/test_demo_i18n.py
node demo/verify.mjs
```

Python uses the core project's dependencies. The zero-dependency JavaScript
checks require Node.js 18+. Generated `index.html` and `evidence.json` are
tracked, together with `index.en.html`, so visitors can use either language without a build step. CI checks
generated-file freshness. `evidence.json` records full precision, grouping,
source selections, derived quantities and a hash of the generator and UI
sources; rebuild it before refreshing the whole-release manifest.

## Evidence definitions

| Category | Displayed metric and population |
| --- | --- |
| Primary | Ten-seed descriptive IQM, bootstrap CI and PoI; original exploratory and separately frozen cohorts retain their labels |
| Order | Five matched seeds; full/random order, full/topological order and restricted/topological order |
| Composition | Five seeds per optimizer pair; clip-HAPPO and official-code A2PO comparisons |
| Shapes | Five seeds each; whole-round factor counts and edge-based depths computed from graph YAML |
| Other SMAC | Per-map endpoint IQM and CI; 10M or 20M protocol shown individually |
| Continuous | Six-seed return IQM; separate Ant importance-factor variance diagnostics and archived/effective environment IDs |
| E1 | Three complete paired seeds (11–13), all three arms; mean of per-seed last-ten-evaluation medians; stage-wise seed medians of actual buffer-mean actor-gradient diagnostics, all 27 actors |
| GRF | Five exploratory seeds; native win rates; maximum of cross-seed means on 48 common steps, plus separately labeled fixed-endpoint arithmetic mean; all three arms retained |
| Gap | Two distinct 24-cell controlled experiments, 128 outer fits per cell; selectable amplitude, exact conditional and observed sample-mean gaps; reused-data covariance remains null |
| Structure | Coparent learning contrasts and new-20-seed graph-error contrasts at both 200K and 1M; exact 64-DAG enumeration reported separately |

The GRF fixed-endpoint mean in this exhibit averages the five per-seed
last-ten-evaluation medians. The manuscript's fixed-endpoint IQM has a separate
estimator. E1 covariance traces concern buffer-mean actor gradients; the Ant
diagnostic concerns importance factors. Controlled experiments use normalized
exact policy returns. Selectors, full precision and source fields are available
in the exported JSON.

## Optional browser acceptance

Install Playwright in a separate development tooling environment. Then run:

```bash
node demo/visual-qa.mjs
node demo/i18n-qa.mjs
```

The script imports `playwright` by default. Optional environment variables:

- `RHAPPO_PLAYWRIGHT_MODULE`: module name or absolute Playwright module path.
- `RHAPPO_BROWSER_EXECUTABLE`: local Chrome/Chromium executable path.
- `RHAPPO_DEMO_QA_DIR`: screenshot and JSON receipt directory; defaults to
  `outputs/demo-qa/` or `outputs/demo-i18n-qa/`, outside the release payload.
- `RHAPPO_DEMO_URL`: HTTP address to check; defaults to the local `file://` page
  for the respective language. Point the i18n check at `index.en.html`.

Acceptance covers widths 1440/1024/768/390/320, all ten result categories,
graph and slider controls, selectable factorial/graph-error conditions, data
export equality, keyboard tab navigation and reduced-motion preference. Review
the generated desktop and mobile screenshots as well as the JSON receipt.
English acceptance also checks visible text, accessibility labels and CSS
generated content for untranslated Chinese, then exercises a state-preserving
English–Chinese–English round trip and malformed-URL fallback. The language
selector intentionally names Chinese as “中文” in both versions.
The page makes no external network requests. A local HTTP server is optional
and should be stopped after testing.

## License

Exhibit code and numerical artifacts use the repository's MIT license.
Manuscript PDFs and authored manuscript figures retain their separately stated
CC BY 4.0 terms; see the repository's third-party notices.
