# Beyond Congress — first web version

Buildless HTML/CSS/JavaScript. No npm packages, external chart libraries, backend, raw speeches or official-test records are included.

Open `dist/index.html` directly in a browser. All local interactions work with `file://`, including JSON file import and CSV/JSON download.
Alternatively, from `Democracy-AI`:

```powershell
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory web/dist
```

Then open `http://127.0.0.1:8765`.

## Deploy on GitHub Pages

The workflow at `../.github/workflows/pages.yml` publishes only `web/dist`.
It follows GitHub's static Pages workflow and runs on changes to the website on `main`, or manually from Actions.
There is no build step and no additional deployment secret is required.

1. On GitHub, open `liustone921/Democracy-AI`, then **Settings > Pages**.
2. Under **Build and deployment > Source**, select **GitHub Actions**.
3. From the `Democracy-AI` directory, commit and push the website and workflow:

   ```powershell
   git add -- web/dist web/README.md web/.gitignore .github/workflows/pages.yml
   git commit -m "Add Beyond Congress website and GitHub Pages deployment"
   git push origin main
   ```

4. Open **Actions > Deploy Beyond Congress to GitHub Pages** and check the deployment succeeds.
5. The expected project URL is `https://liustone921.github.io/Democracy-AI/`. This URL is not evidence of a completed deployment until the workflow succeeds.

With GitHub Free, Pages requires a public repository. Eligible paid plans also support private source repositories.
The current site contains labelled demo data. Imported JSON remains in the visitor's browser memory and is not saved to GitHub.
To publish reviewed data for every visitor, replace the bundled `dist/data.js` and push the change.

The initial dataset is deterministic and synthetic, clearly labelled throughout. The four profile concepts and their scatter positions are also synthetic.
The actual 2008–2019 pipeline exports and a fitted clustering model are not available in this first version.

## Included

- Research question and source-paper link.
- Five-corpus trajectory chart: three metrics, year range, corpus selection, topic selection, accessible table and selection CSV export.
- Ten-topic interactive heatmap linked to the trajectory view.
- Four conceptual emotional profiles with feature inspection.
- Sensitivity controls for chair/formula turns and speeches of at most ten words.
- Study protocol download, aggregate JSON export and validated local JSON import.
- Mobile navigation, keyboard controls, reduced-motion handling and print styles.

## Connecting reviewed data

See `dist/methods.md` for the JSON contract. Import a JSON file through "Load reviewed aggregates", or replace `data.js` with the same structure assigned to `window.BC_DATA`.
Import validates numerical ranges, time window, counts and unique source/year/topic/procedural/length strata. It does not certify scientific validity.
Use exclusive primary-topic strata to avoid double counting. Disclose untagged and excluded records in provenance.
Imported values are held only in browser memory; the conceptual profile map remains labelled as synthetic.

Source assets are `dist/index.html`, `dist/styles.css`, `dist/data.js`, `dist/app.js`, `dist/favicon.svg`, and `dist/methods.md`.
`dist` is deliberately tracked for this buildless site, despite the repository's general Python dist ignore rule.
