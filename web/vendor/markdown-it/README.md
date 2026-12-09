# markdown-it 15.0.3 (browser ESM, offline)

Vendored, dependency-free browser build of [markdown-it](https://github.com/markdown-it/markdown-it), MIT licensed.
The web client imports it as a native ES module; there is no npm install, bundler, CDN or runtime network request.

| Field | Value |
|---|---|
| Version | 15.0.3 |
| npm tarball | `markdown-it-15.0.3.tgz` |
| Source | `https://registry.npmjs.org/markdown-it/-/markdown-it-15.0.3.tgz` |
| npm integrity | `sha512-+Az7Ojz3iRGu8KYMvJ6xVhvrxP3eE+vEtJX75Ow88XBpcQNV/0lGX5ZynIIBftREo4DC2jsveAMDaeltmm8QvQ==` |
| Upstream dist path | `package/dist/browser/markdown-it.esm.min.mjs` |
| Upstream dist SHA-256 | `d5432491790141da046b1197353705db03264f40b5727f3b4b591f5aba193e30` |
| Shipped file | `markdown-it.esm.min.mjs` |
| Shipped SHA-256 | `40ee4f75f35a4c8d24f1d7a902f4c56a26da8bd9eec5bb02ad4a672d6ba05525` |
| License | MIT (`LICENSE` here; also listed in the repository `NOTICE`) |

The shipped file is the upstream browser ESM distribution with only the trailing
`//# sourceMappingURL=markdown-it.esm.min.mjs.map` line removed. The map is not shipped; the hash above is over the
bytes shipped. `manifest.json` is the machine-readable copy of this table, checked by `tests/js/ask_markdown.test.mjs`.

The default npm entry (`dist/markdown-it.mjs`) is **not** vendored: it imports `mdurl`, `uc.micro`, `linkify-it`,
`punycode.js` and `entities`, so it cannot run offline in this package-manager-free client. The browser ESM build is
self-contained and is also importable by Node for the tests.

Updating the pin: download the exact npm tarball, extract the browser ESM file, remove its source-map comment, update
this table and `manifest.json`, then run the Ask Markdown tests and `scripts/app/build_app_assets.py` checks.
