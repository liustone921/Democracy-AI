# Beyond Congress — first web version

The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center

The web software and accompanying web documentation are licensed under [MIT](dist/LICENSE.txt).
This licence does not cover competition data, third-party publications/lexicons, `hickathon-eda.html` or the rest of the repository.

Buildless HTML/CSS/JavaScript. No npm packages, external chart libraries, backend, raw speeches or official-test records are included.

Open `dist/index.html` directly in a browser, or use the HTTP preview below. The UI provides synthetic-demo CSV/JSON downloads only; data import is disabled.
Alternatively, from `Democracy-AI`:

```powershell
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory web/dist
```

Then open `http://127.0.0.1:8765`.

## Deploy on GitHub Pages

The workflow at `../.github/workflows/pages.yml` runs `scripts/prepare_public_site.py` before publishing.
The gate checks an explicit eight-file allowlist, the normalised SHA-256 of the reviewed synthetic generator,
the absence of import/upload controls and application networking, and the required licence/attribution.
It packages only the checked assets into a fresh directory outside the checkout. No additional deployment secret is required.

1. On GitHub, open `liustone921/Democracy-AI`, then **Settings > Pages**.
2. Under **Build and deployment > Source**, select **GitHub Actions**.
3. From the `Democracy-AI` directory, commit and push the website and workflow:

   ```powershell
   git add -- web/dist web/scripts web/tests web/publication.json web/README.md web/.gitignore .github/workflows/pages.yml README.md .gitignore
   git commit -m "Restrict public demo to synthetic data and add competition notices"
   git push origin main
   ```

4. Open **Actions > Deploy Beyond Congress to GitHub Pages** and check the deployment succeeds.
5. The expected project URL is `https://liustone921.github.io/Democracy-AI/`. This URL is not evidence of a completed deployment until the workflow succeeds.

With GitHub Free, Pages requires a public repository. Eligible paid plans also support private source repositories.
The current site contains labelled synthetic data. Changing `dist/data.js` blocks publication until its reviewed fingerprint is updated.
Do not substitute real data and merely relabel it as demo. A future real-data publication needs a separate licence/organiser review and a revised release policy.

The initial dataset is deterministic and synthetic, clearly labelled throughout. The four profile concepts and their scatter positions are also synthetic.
The actual 2008–2019 pipeline exports and a fitted clustering model are not available in this first version.

## Included

- Research question and source-paper link.
- Five-corpus trajectory chart: three metrics, year range, corpus selection, topic selection, accessible table and selection CSV export.
- Ten-topic interactive heatmap linked to the trajectory view.
- Four conceptual emotional profiles with feature inspection.
- Sensitivity controls for chair/formula turns and speeches of at most ten words.
- Study protocol and publication-policy downloads; synthetic JSON and CSV export only.
- Mobile navigation, keyboard controls, reduced-motion handling and print styles.

## Competition publication boundary

The supplied rules restrict dataset use and redistribution (article 7 bis), require confidentiality and end-of-contest return/deletion (article 13),
and prohibit named personal judgments based solely on model outputs. Results are experimental and educational.
Real excerpts and aggregate results require permission under the applicable source licences and organiser instructions; aggregation alone is not permission.

`../hickathon-eda.html` is retained unchanged. It is not copied or linked in the Pages artifact. Its existing public repository visibility remains;
this update does not certify permission to publish its real-data figures or remove any historical content.
The local `add_data` branch is not part of this deployment. Do not publish restricted samples from it.

The data-science model must not use pretrained checkpoints (article 7). Any autoencoder or self-supervised representation must be learned from initial weights.
Tool/API tiers, GPU resources, scraping and AutoML restrictions must be checked by the team under article 7 ter.
The web prototype runs no trained model and cannot verify participants' accounts or compute-resource authorisation.

## Local checks

From `Democracy-AI`:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s web/tests -v
.\.venv\Scripts\python.exe -B web/scripts/prepare_public_site.py --check
```

To prepare an artifact, add `--output <new-empty-directory-outside-the-repository>` instead of `--check`.
The gate is a technical safeguard against accidental disclosure, not a legal certification or a substitute for licence review.

Source assets are `dist/index.html`, `dist/styles.css`, `dist/data.js`, `dist/app.js`, `dist/favicon.svg`, `dist/methods.md`, `dist/privacy.md` and `dist/LICENSE.txt`.
`dist` is deliberately tracked for this buildless site, despite the repository's general Python dist ignore rule.
