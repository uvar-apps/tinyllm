# Website (`site/`)

The project website, published to <https://uvar-apps.github.io/ugollm/> by `.github/workflows/pages.yml`.
Plain static HTML, CSS and JavaScript: no build step, no generator. The three fonts (Archivo, Martian Mono,
Newsreader) load from Google Fonts; nothing else comes from outside.

| Path | Content |
|---|---|
| `site/index.html` | Home: what ugollm is, figure 1 (draft and verify, animated), key figures, quickstart, the two measurement tables, features, model files, requirements, the documents |
| `site/guide.html` | Install, first start, flags, clients, metrics, llama-swap, other commands |
| `site/performance.html` | Measurements: one request, many at once (figure 2), drafting, long context, kernels |
| `site/404.html` | Not-found page (absolute `/ugollm/` links, `noindex`) |
| `site/sitemap.xml` | Public pages for search engines (add new pages here) |
| `site/assets/` | `site.css` (all styles), `site.js` (theme, copy buttons, figure 1), `favicon.svg` |
| `site/img/og.png` | Social preview card, 1200 × 630, rendered from `tools/site/og-card.html` |

Every number on the site comes from the README, which cites the documents it was measured in. When a
measurement in the README changes, change it here too. The version (`Rev 2.1`, `phase-2.1`, `softwareVersion`)
follows the release: `tests/test_version.py` fails while any page shows another.

## Checks

```bash
uv run pytest tests/test_site.py tests/test_version.py
```

Local links, pictures and anchors, the search tags of every public page, the sitemap and the social card. They run
with the rest of the CPU suite, before any push: nothing is checked on GitHub.

## Publish

The workflow runs only when started by hand. After pushing a change to `site/` on `main`:

```bash
gh workflow run pages.yml --repo uvar-apps/ugollm --ref main
```

Then open <https://uvar-apps.github.io/ugollm/> and check the change is there. One-time setup (done once per
repository): Settings → Pages → Build and deployment → Source: GitHub Actions.

## Preview locally

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Run it from the repository root and open <http://127.0.0.1:8765/site/>. The 404 page's links point at `/ugollm/`,
as published; to see it styled, serve a directory in which `ugollm` is a link to `site`. Browsers cache
`site.css`; reload with the cache disabled after editing it.

`tools/site/shoot.sh URL OUT.png WIDTH HEIGHT [light|dark]` takes a screenshot with headless Firefox in a
throwaway profile, with reduced motion so figure 1 is drawn complete. The height is the window's: pass the page's
full height to get all of it.

## Social card

```bash
tools/site/shoot.sh http://127.0.0.1:8765/tools/site/og-card.html site/img/og.png 1200 630 dark
```

Repository Settings → General → Social preview takes the same picture (upload `site/img/og.png`; there is no API
for it).

## Search engines

Every public page has a canonical link, a description and Open Graph tags; the home page also has a JSON-LD
`SoftwareApplication` block (`softwareVersion` follows the release). Crawlers read `robots.txt` only at the domain
root (`uvar-apps.github.io/robots.txt`), so the sitemap is submitted in Google Search Console instead (URL-prefix
property `https://uvar-apps.github.io/ugollm/`; its HTML verification file goes in `site/`).
