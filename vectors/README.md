# Vectors

Parity vectors are byte-frozen JSON documents generated from upstream
(Node `JSON.parse`/`JSON.stringify`, and later recorded upstream outputs).
`cargo test` replays them and compares bytes exactly; allowed differences
are the classes declared in `parity.json`.

- Layout: `vectors/<domain>/<topic>.json` (session-style inputs live in a
  same-named directory as `.jsonl` files).
- Each file is an object with `generator` (script path, Node version) and
  `cases` (`name`, `input`, `expected`, optional `classes`).
- Regenerate only when upstream or Node changes: `bun run vectors`. Review
  the diff like any other code change; the Node version is recorded inside
  each file.
- `vectors/**` is ignored by oxfmt; files are edited only by their
  generator.
Generators may import functions the package does not export from the installed artifact's `dist/` via `scripts/parity/pi-internal.js` (vectors must be computed by upstream 1.5.0 code, not the `3rdparty/pi` checkout).

`vectors/session/` comes from one generator, `scripts/parity/generate-session.ts`,
which drives upstream's real `SessionManager` from the npm package named by the
capability's `upstreamPackage` in `parity.json` (`check.ts` requires that package
to be pinned in `package.json` and every vector's `generator.upstream` to name
it): `manager.json` (declarative step scenarios with recorded results, file bytes
and projections), `js-date.json` (V8 `Date.parse`/`toISOString`) and
`interop.json` (pi opening files ovo-session wrote and ovo-session opening files
pi wrote, both after appends by the other side). The generator header lists
how clock, ids and the filesystem are made deterministic. The interop vectors
read committed fixtures under `crates/ovo-session/tests/fixtures/interop/`, so
regenerating after a change to either side is two steps: run the generator,
run `OVO_UPDATE_FIXTURES=1 cargo test -p ovo-session --test it interop`, run
the generator again.
