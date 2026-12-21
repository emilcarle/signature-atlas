# The Signature Atlas

The Signature Atlas turns land-cover classes into signatures in an embedding space instead of areas on a map. Query them for similar pixels, combine them into new land-cover maps, or search for land cover no existing signature captures.

| Term | Definition |
| --- | --- |
| **Embedding space** | Google's AlphaEarth embeddings contain 64-dimensional vectors in a 10 m spatial resolution learned from a year of satellite observations. Pixels with similar land cover have similar vectors. |
| **Signature** | The vector that best separates a pixel or a group of pixels from the rest of the area. A pixel's similarity is its projection onto the signature. |

Live webpage: <https://emilcarle.github.io/signature-atlas/>

[![CI](https://github.com/emilcarle/signature-atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/emilcarle/signature-atlas/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## What it does

- **Similarity search:** click pixels, draw polygons or select signatures to find similar pixels.
- **Threshold slider:** finely control how strict "similar" is to delineate searches.
- **Blend signatures:** mix pixels, polygons and signatures to pinpoint a search.
- **Compose land-cover maps:** activate any set of signatures and assign every pixel its strongest signature.
- **Inspect pixels:** see any pixel's own signature, its similarity score and the signatures it is most closely associated with.
- **Understand quality:** every signature shows its F1 score against its class in the source dataset.
- **Explore relationships:** follow the pixels between map and 3D cloud view, visualizing the relationship between pixels, signatures and the similarity score.

## Why it exists

Land-cover products answer the question "what is here?" in a pre-defined spatial, temporal, and taxonomical scope. They are, by definition, inflexible. Varying spatial and temporal scopes make it difficult to combine products, and fixed taxonomies gate new classes behind training data collection and model training. The Signature Atlas solves both of those issues by describing classes by **what characterizes them** instead of **where they are**. All source datasets are unified in a single 10 m grid, embedding space and annual release, eliminating mismatches between datasets. Flexibility is at the core of the Signature Atlas: land-cover maps can be generated from any set of signatures or custom pixels and polygons, using any similarity threshold.

The availability of global standardized embedding datasets challenges us to reimagine how land-cover classification can be stored, shared and communicated. The Signature Atlas brings the embedding space to the user in an easily queryable form, enabling non-technical users to explore the similarity space that otherwise would only be accessible to remote-sensing specialists.

| Land-Cover Products | The Signature Atlas |
| --- | --- |
| A class is defined by **where it is** | A signature is defined by **what characterizes it** |
| Each product holds one fixed set of classes | Signatures from every source dataset exist together and can be combined freely |
| Most products give each pixel exactly one class | Every pixel has a probability for every signature |
| Class boundaries are fixed | The user sets the boundary on-the-fly |
| Shows the spatial distribution of classes | Shows both the spatial distribution and the relationships between signatures |

## How it works

The repository consists of an offline pipeline and an online system that serves its output. Offline, a DVC pipeline runs locally and produces release files which publish.sh uploads to AWS S3. Online, GitHub Pages hosts the page, CloudFront delivers the release files, the API (FastAPI on AWS Lambda) calculates the scores, and the browser's GPU renders the visuals. GitHub Actions is responsible for testing, a fixture pipeline, and automated deployment.

```mermaid
flowchart LR
    ee["Earth Engine<br/>AlphaEarth embeddings"]
    subgraph offline["Offline pipeline: local, DVC"]
        cfg["Area config"] --> exp["Export<br/>int8 tiles"] --> cb["Codebook<br/>codes per pixel"] --> rel["Release files"]
        lab["Source datasets"] --> labels["Signatures<br/>class means and quality"] --> rel
        cb --> labels
        cb --> ev["Evaluation<br/>metrics files"] --> rel
    end
    drive[("Google Drive<br/>DVC remote")]
    subgraph github["GitHub"]
        repo["Repository"] -- "pull request" --> ci["Actions: CI<br/>checks, tests,<br/>fixture pipeline"]
        repo -- "merge to main" --> cd["Actions: deploy"]
        pages["Pages<br/>web page"]
    end
    subgraph aws["AWS"]
        api["Lambda<br/>FastAPI search API<br/>image in ECR"]
        s3[("S3<br/>release files")] -. "release files" .-> api
        s3 --> cf["CloudFront"]
        api <--> cf
        api -. "invocations" .-> guard["Usage alarm<br/>and kill switch"]
        guard -. "stops" .-> api
    end
    eox["EOX<br/>Sentinel-2 imagery"]
    browser["Browser<br/>deck.gl page"]
    ee --> exp
    offline <-. "dvc push / pull" .-> drive
    rel -- "publish, by hand" --> s3
    cd -- "SAM deploy" --> api
    cd -- "build" --> pages
    cf -- "code tiles, scores" --> browser
    pages --> browser
    eox --> browser
```

### Pipeline

The project runs as a staged DVC pipeline (`export → sampling → training → assignment → labels → evaluation → release`):

0. **Inputs:** A config file, a boundary (GeoJSON) and source datasets (a map plus a YAML file with source, license, attribution and classes).
1. **Export:** Download embeddings from Google Earth Engine as int8 GeoTIFFs in 20 km tiles.
2. **Sampling:** Random pixels held out for evaluation. Every other pixel gets a rarity score from a scan k-means codebook. Training samples are drawn with weight based on rarity.
3. **Training:** A sweep trains 15 two-stage k-means codebooks (5 bit splits × 3 sample weightings) in parallel.
4. **Assignment:** Each pixel is assigned two codes (`codes.tif`) based on the winning codebook.
5. **Labels:** The source datasets are rasterized onto the pixel grid. Each class gets a signature (from its mean), its quality (best F1) and a probability curve.
6. **Evaluation:** Creates evaluation metrics for the best codebook based on the held-out pixels.
7. **Release:** Writes the files the API and page serve.

### Residual Vector Quantization

The raw embeddings are too large to be hostable and instantly queryable at scale, especially within free-tier limits. This project trains a k-means two-stage codebook to describe the embeddings using residual vector quantization. Each pixel's 64 bytes (int8) become 4: two codes and an inverse length. For Upper Bavaria, the API answers a search from 66 MB in memory instead of 11.2 GB, and the whole release takes 692 MB of storage instead of 6.23 GB of GeoTIFFs: a compression of **99.4 %** in memory and **88.9 %** in storage.

| Code | Description | Winning K |
| --- | --- | --- |
| **Stage 1** | spherical k-means groups the pixels into K₁ codes. | 65,535 |
| **Stage 2** | k-means groups the residuals (pixel minus its stage-1 mean) into K₂ codes. | 256 |

A training sweep compares models with different K₁ and K₂ splits and training sample compositions. K₁ and K₂ share the 24 RGB bits of a PNG tile with the inverse length in the alpha byte. A stratified rarity-weighted sample created via an initial codebook scan adjusts the share of rare pixels in the training set.

<!-- markdownlint-disable MD033 -->
<table>
  <thead>
    <tr><th colspan="2">Run</th><th colspan="3">E by rarity weighting α</th></tr>
    <tr><th>Split</th><th>K₁ + K₂</th><th>α = 0</th><th>α = 0.5</th><th>α = 1</th></tr>
  </thead>
  <tbody>
    <tr><td>12 + 12</td><td>8,191</td><td>0.625</td><td>0.603</td><td>0.587</td></tr>
    <tr><td>13 + 11</td><td>10,239</td><td>0.599</td><td>0.576</td><td>0.557</td></tr>
    <tr><td>14 + 10</td><td>17,407</td><td>0.575</td><td>0.549</td><td>0.526</td></tr>
    <tr><td>15 + 9</td><td>33,279</td><td>0.546</td><td>0.519</td><td>0.500</td></tr>
    <tr><td>16 + 8</td><td>65,791</td><td>0.515</td><td>0.488</td><td><b>0.469</b></td></tr>
  </tbody>
</table>
<!-- markdownlint-enable MD033 -->

*E: Relative approximation error. 1 − cosine on held-out pixels divided by the scan codebook's error (lower is better). The winning codebook is highlighted in bold.*

### Signatures

A search ranks pixels by the selection's **signature**, which is calculated with Fisher's linear discriminant:

```math
w = \left(S + \alpha\,\tau\,I\right)^{-1}\left(\mu_{\text{sel}} - \mu_{\text{area}}\right),
\qquad \tau = \frac{\mathrm{tr}(S)}{64},
\qquad \text{score}(x) = \frac{w}{\lVert w \rVert} \cdot \hat{x}
```

*$\mu_{\text{sel}}$: weighted mean of the selection's pixels (approximations)*\
*$\mu_{\text{area}}$, $S$: mean and covariance of the area's pixels*\
*$\alpha$: regularization*\
*$\hat{x}$: a pixel's approximation (stage-1 mean plus stage-2 code, scaled to unit length)*

Fisher's linear discriminant performed better than cosine on 71 of 73 classes. α increases performance of class signatures where the mean averages large samples but decreases performance on smaller samples (custom signatures from clicks and polygons). Class signatures therefore use α = 0.003, while clicks and polygons use α = 3. A mix moves between the two on a log scale with equal weight.

### Serving

An API runs in a container (arm64, 2 GB) on AWS Lambda and serves the calculations to the browser responsible for rendering. Release files are stored and read from AWS S3. Each pixel's codes are stored in a PNG, with its two codes in the RGB bytes and its inverse length in the alpha byte.

When performing a search, the API scores each of the K₁ + K₂ codes. The browser's GPU then turns these into scores for every pixel in view: a pixel's score is the sum of its two codes' scores times its inverse length. A search costs one response of about 140 KB. Moving the slider costs nothing.

The API fits the axes to the pixels in view when requested for a point cloud and returns one 3D position per code. The vertex shader places each pixel from its two codes.

Pixel-level signature probabilities, P(signature | score), are fitted by the pipeline on the held-out pixels by isotonic regression. The API reads a clicked pixel's probabilities from these curves.

| API Endpoint | Returns |
| --- | --- |
| `GET /health` | Status and each area's release |
| `POST /areas/{area}/similar` | Scores and slider thresholds for a selection |
| `POST /areas/{area}/cloud` | 3D positions per code for the pixels in view |
| `GET /areas/{area}/pixel-info` | Each signature's probability for a pixel |

### Operations

The project has a fully integrated CI/CD pipeline run by GitHub Actions. CI runs on every pull request (squash merge required): the Python and TypeScript test suites (pytest, Vitest), ty, ruff and Biome, in addition to a full pipeline run on a small fixture area (the municipality of Schlehdorf, 25 km²) stored in the repository. pytest then checks the fixture's release against its export (approximation error, rank correlation of the search scores). After a merge into `main`, CD rebuilds and redeploys the API with AWS SAM and the GitHub Page if relevant files have changed.

`dvc.lock` records the code, parameters and outputs of every stage so that `dvc repro` only reruns what changed. Tuned variables are stored in `params.yaml`.

A release is immutable and the page pins one release per area. Publishing a new release results in a new path ensuring that cached files are not out of date.

The project is designed to sit comfortably within free-tier hosting limits. Budget alerts and a kill switch ensure that a theoretical spike in usage (or an attack) does not result in high costs.

| Service | Purpose | Free limit / month | Usage |
| --- | --- | --- | --- |
| GitHub Pages | Page | ~100 GB transfer | A few MB |
| S3 | Releases | None (~$0.023 per GB-month) | 0.69 GB, ~$0.016 |
| Lambda | API | 1 M requests, 400,000 GB-s | Far below |
| CloudFront | HTTPS and traffic | 1 TB, 10 M requests | ~74,000 visits in 1 TB |
| ECR | API image | ~$0.10 per GB-month | ~$0.05 |
| Earth Engine | Export | 1,000 EECU-hours (noncommercial) | ~14.5 per Upper Bavaria export |

## Evaluation

The evaluation answers two separate questions: how much fidelity the codebook maintains compared to the raw embeddings, and how well the signature search using the codebook predicts the classes from which the signatures are derived.

| Level | Result |
| --- | --- |
| Codebook fidelity | **93.6 %** of the variance explained, the codebook search reaches **96–98 %** of the raw search's F1 (mean over signatures) |
| Signature accuracy | Median signature **F1 0.51** (LBM-DE 2024 land cover), **0.49** (LBM-DE 2024 CORINE classes), **0.36** (Thünen crop types 2024) |

### Key concepts

| Term | Definition |
| --- | --- |
| **Best F1** | F1 is the harmonic mean of precision (the share of retrieved pixels that belong to the class) and recall (the share of the class's pixels that are retrieved). Best F1 refers to the F1 at the similarity threshold for which the signature performed best. 0–1, higher is better. |
| **C** | Class retrieval ratio. A class signature's best F1 with the codebook search is divided by its best F1 with the raw search and capped at 1. A source dataset's C is the mean over its signatures. 0–1, higher is better. |

### Codebook fidelity

The codebook replaces each pixel's embedding with an approximation built from two codes. Fidelity is checked twice on the 1 M held-out evaluation pixels: how close the approximations are to the embeddings, and whether a search over them finds what a search over the embeddings finds.

**1. How close are the approximations?**

Each evaluation pixel's approximation is compared with its embedding by cosine similarity (1 = identical).

| Pixels by rarity (%) | 0–50 | 50–90 | 90–99 | 99–99.9 | 99.9–100 |
| --- | --- | --- | --- | --- | --- |
| Mean cosine to the embedding | 0.989 | 0.980 | 0.970 | 0.960 | 0.953 |

On average, an approximation has a cosine of **0.983** to its embedding, and the codebook explains **93.6 %** of the embeddings' variance. Mean cosine to the embedding falls with rarity, but even the rarest 0.1 % of pixels keep a cosine of 0.95.

**2. Does the search find the same pixels?**

Each class signature is used for two searches: one over the raw embeddings and one over the codebook. Both searches are scored by their best F1 against the source dataset. C shows how much of the raw search's F1 the codebook search keeps.

| Source dataset | Median best F1: raw / codebook | C [95 % CI] |
| --- | --- | --- |
| LBM-DE 2024 land cover | 0.524 / 0.514 | 0.983 [0.967, 0.994] |
| LBM-DE 2024 CORINE classes | 0.504 / 0.493 | 0.982 [0.975, 0.990] |
| Thünen crop types 2024 | 0.351 / 0.355 | 0.956 [0.930, 0.981] |

The codebook search reaches **96–98 %** of the raw search's F1. 62 of 73 signatures keep at least 95 %. The loss increases on the signatures of rare and mixed classes like Lupin (C = 0.79), Sunflower (0.81), and Fallow land (0.82).

### Signature accuracy

A search using a signature should retrieve the pixels that the source dataset assigns to its class. Accuracy is checked twice on the evaluation pixels using the codebook to answer two questions: how well does a signature find its class and how well does a custom signature find its class.

**1. How well does a signature find its class?**

Each signature is built from the mean of all of the class's pixels (excluding evaluation pixels). The signature is then used to search the evaluation pixels and a precision-recall curve is used to identify the best F1.

| Source dataset | Signatures | Median best F1 | Signatures with F1 ≥ 0.5 | Best | Worst |
| --- | --- | --- | --- | --- | --- |
| LBM-DE 2024 land cover | 24 | 0.514 | 13 | Arable land 0.90 | Fruit and berry plantations 0.11 |
| LBM-DE 2024 CORINE classes | 26 | 0.493 | 13 | Non-irrigated arable land 0.90 | Dump sites 0.06 |
| Thünen crop types 2024 | 23 | 0.355 | 11 | Maize 0.84 | Lupin 0.02 |

Signatures of classes that cover large areas and are physically distinct score high (e.g. arable land, water bodies, grassland and common crops). Rarer classes or classes that blend land use and land cover (e.g. construction sites) score lower. The source datasets have errors of their own so F1 likely underestimates ground-truth accuracy.

**2. How well does a custom signature find its class?**

20 single pixels and 20 polygons of 31 × 31 pixels serve as selections. Each selection's custom signature searches the evaluation pixels. The metrics examine how well the custom search can identify a class from a very narrow set of data (like a single polygon in a maize field).

| Source dataset | Polygon: median best F1 | Pixel: median best F1 |
| --- | --- | --- |
| LBM-DE 2024 land cover | 0.311 | 0.245 |
| LBM-DE 2024 CORINE classes | 0.320 | 0.275 |
| Thünen crop types 2024 | 0.188 | 0.148 |

The median F1 is **0.19–0.32** for a polygon and **0.15–0.28** for a single pixel, against 0.36–0.51 for a class signature. Polygons perform better than pixels because their custom signature carries less noise. The F1 values are expectedly low: single selections carry a lot of noise and information that is not captured by the class as a whole.

## Limitations

- **Approximation error reduces search performance:** every pixel is only an approximation of the raw embeddings with 93.6 % of the overall variance explained.
- **Raw embeddings are not perfect class predictors:** AlphaEarth Embeddings cannot perfectly predict land cover alone and struggle to do so for many rarer land-cover types.
- **Signature F1 is defined by and measured against source datasets that have errors of their own:** for example, LBM-DE has a 1 ha minimum mapping unit and the Thünen crop map is itself a satellite classification with a reported precision of only 0.56 for lupin.
- **Highlights are overstated when zoomed out:** a screen pixel lights up if any tile pixel under it is above a threshold making disproportionately high amounts of tiles light up when viewing coarser tile sets.
- **Problematic quality assessment for new years:** signatures could be applied to later embedding years but measuring their quality would need new source datasets for that year.
- **Scale requires exponentially more infrastructure:** Size requirements grow linearly with area (more tiles) but each extra bit of K₁ doubles code count and training time. Larger K would require more bits in storage which multiplies with the area to calculate storage.

- **Weak signatures are superseded by stronger ones:** pixels are always assigned their strongest signature and when several signatures compete in the same space weaker signatures are rarely assigned. For example, crops under 0.1 % of the area (lupin, sunflower) compete with far more common crops that look alike (soy, potato, peas).
- **Cold start:** after a dormant period a new instance must first import its libraries and load the release files before answering (median 3.6 s, up to 8.5 s). The first start after a deployment takes about 20 s. The intro and the overlays read release files directly, so only the first search waits.

## Future work

- **Explore ways to improve the codebook:** A 17 + 7 bit split (requires more storage), k-means on whitened vectors.
- **Expand the spatial scope:** Create the application for all of Germany (~3.6 billion pixels: ~230 GB of raw int8 embeddings in memory and ~130 GB of GeoTIFFs in storage).
- **Expand the Signature Atlas:** Add signatures from more source datasets.
- **Implement new functionality:** Explore differences in coverage between signatures, create and save custom signatures, and more.

## Tech stack

| Part | Tools |
| --- | --- |
| Data | AlphaEarth embeddings via the Earth Engine Python API, Google Drive export, rasterio, GeoPandas, Shapely |
| Machine learning | FAISS (k-means, HNSW), NumPy, scikit-learn (F1, isotonic regression), pandas and PyArrow (Parquet) |
| Pipeline and MLOps | DVC (pipeline, data versioning, metrics; remote in Google Drive), `params.yaml` for tuned parameters, pydantic-settings for secrets |
| API | FastAPI, Pydantic, geojson-pydantic, obstore (release files from S3 or disk), Uvicorn |
| Frontend | TypeScript, Vite, deck.gl and luma.gl (WebGL2, custom GLSL shaders), web workers, proj4, no UI framework |
| Cloud | AWS Lambda (container image, arm64, Lambda Web Adapter), S3, CloudFront, ECR, CloudWatch, SNS, AWS SAM; GitHub Pages |
| Quality | uv, ruff, ty, pytest, pre-commit, Biome, Vitest (browser mode, Playwright), GitHub Actions |

## Repository

```text
src/earth_similarity_explorer/
  settings.py, shared_settings.json, shared/   constants, settings, what pipeline and API share
  pipeline/          libraries of the pipeline (config, embeddings, k-means, codebook, labels, scoring)
  pipeline/stages/   one module per DVC stage
  api/               the search API (FastAPI) and the point cloud
web/                 the page (TypeScript, Vite, deck.gl)
inputs/              area configs, boundaries, label sets
data/                pipeline outputs, one folder per kind and area (DVC; scores in git)
tests/               pytest suite and the fixture area's export
infrastructure/      AWS SAM templates, deploy, publish and restore scripts
dvc.yaml, params.yaml   pipeline definition and tuned parameters
Dockerfile           the API's container image
```

## How to run it

Locally, anyone can run the checks, the tests and the whole pipeline on the small fixture area. The page itself needs a release of Upper Bavaria (or another region) which requires exporting via Google Earth Engine in addition to a set of source datasets.

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 itself), and for the page Node 24 and Google Chrome (the browser tests run in it).

**Checks, fixture pipeline and tests** (no accounts needed, about two minutes in CI):

```bash
uv sync
uv run ruff check && uv run ruff format --check && uv run ty check
cp -R tests/data/embeddings data/
for stage in sampling training assignment labels evaluation release; do
  EE_PROJECT=unused uv run python -m earth_similarity_explorer.pipeline.stages.$stage schlehdorf
done
uv run pytest
```

The scores land in `data/evaluation/schlehdorf/metrics.json` and the release in `data/release/schlehdorf/`. The training stage needs `EE_PROJECT` set, but none of these stages calls Earth Engine. pytest runs without it, so the Earth Engine tests are skipped.

**Web page checks** (in `web/`):

```bash
npm ci
npm run lint && npm run check && npm test
```

**The page locally** (needs the pinned Upper Bavaria release in `data/release/upper-bavaria/`):

```bash
uv run uvicorn earth_similarity_explorer.api.app:app --reload
cd web && npm run dev
```

Run the two commands in separate terminals. The page opens at <http://localhost:5173> and the API's docs at <http://127.0.0.1:8000/docs>.

**A new area:**

1. Set `EE_PROJECT` in `.env` (see `.env.example`) to a Google Cloud project registered for Earth Engine.
2. Write `inputs/areas/<id>.yaml` with its boundary and label sets, modelled on `inputs/areas/schlehdorf.yaml`, and add the ID to `params.yaml`.
3. Run `uv run dvc repro release@<id>`. It runs the area's stages from the export onwards. The Upper Bavaria export used about 14.5 of the 1,000 EECU-hours a month in Earth Engine's noncommercial tier.
4. To serve it, pin its release in `src/earth_similarity_explorer/shared_settings.json` and set `AREA_ID` in `web/src/settings.ts`.

## Data sources and licenses

The code is released under the [MIT License](LICENSE). The data comes from third parties and keeps their licenses:

| Data | License | Attribution |
| --- | --- | --- |
| AlphaEarth Foundations Satellite Embedding, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 2024, read through Earth Engine | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind. |
| [EOxCloudless](https://cloudless.eox.at) Sentinel-2 cloudless 2024, EOX's tile service | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), [noncommercial use](https://cloudless.eox.at/license-non-commercial) | EOxCloudless <https://cloudless.eox.at> by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2024) |
| OpenStreetMap administrative boundaries, in `inputs/boundaries/` | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) | © OpenStreetMap contributors |
| [LBM-DE 2024](https://gdz.bkg.bund.de/index.php/default/digitale-geodaten/digitale-landschaftsmodelle/digitales-landbedeckungsmodell-deutschland-stand-2024-lbm-de.html) (BKG), as its own classes and as CORINE classes | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | © BKG (2026) CC BY 4.0, Datenquellen: <https://sgx.geodatenzentrum.de/web_public/gdz/datenquellen/datenquellen_lbm-de2024.pdf> |
| [Thünen crop type map 2024](https://doi.org/10.5281/zenodo.17197830), 10 m raster, v302 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Agricultural land use (raster) (2024) (Version v302) © 2025 by Tetteh, G. O., Schwieder, M., Blickensdoerfer, L., Gocht, A., & Erasmi, S., licensed under CC BY 4.0. Funded within the MonViA project. |
