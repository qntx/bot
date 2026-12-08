// Preloaded (`node --import`) into upstream's `pi` CLI by generate-harness.ts so print-mode runs
// are deterministic: `Date` without arguments and `Date.now()` return the frozen T0 (HARNESS_T0),
// `crypto.randomUUID` counts from 1, and `crypto.getRandomValues` fills zeros (UUIDv7 session ids
// become a function of the frozen clock). A .js shim so `tsc --noEmit` never type-checks it.
import crypto from "node:crypto";
import fs from "node:fs";
import { syncBuiltinESMExports } from "node:module";

const T0 = Number(process.env.HARNESS_T0 ?? Date.UTC(2026, 0, 2, 3, 4, 5, 678));
const RealDate = Date;
class FakeDate extends RealDate {
  /** @param {...unknown} args */
  constructor(...args) {
    if (args.length === 0) {
      super(T0);
    } else {
      super(...args);
    }
  }

  static now() {
    return T0;
  }
}
globalThis.Date = FakeDate;

let counter = 0;
/**
 * @param {number} value
 * @param {number} width
 * @returns {string}
 */
const hex = (value, width) => value.toString(16).padStart(width, "0");
/** @param {unknown} entry A `readdirSync` entry: a name, a Buffer or a Dirent */
const nameOf = (entry) =>
  typeof entry === "object" && entry !== null && "name" in entry
    ? String(entry.name)
    : String(entry);
// With HARNESS_SORTED_READDIR set, directory listings come back sorted by name (UTF-16 order,
// byte order for the ASCII names the scenarios use): resource discovery iterates `readdirSync`
// order, which is file-system dependent (APFS vs ext4), and ovo lists directories sorted.
if (process.env.HARNESS_SORTED_READDIR !== undefined) {
  const { readdirSync } = fs;
  /* oxlint-disable no-unsafe-type-assertion, no-unsafe-return, no-unsafe-call -- readdirSync's overloads cannot be forwarded generically; the listing is only reordered */
  fs.readdirSync = /** @type {typeof fs.readdirSync} */ (
    (/** @type {Parameters<typeof fs.readdirSync>} */ ...args) =>
      readdirSync(...args).toSorted((/** @type {unknown} */ a, /** @type {unknown} */ b) => {
        const left = nameOf(a);
        const right = nameOf(b);
        return left < right ? -1 : left > right ? 1 : 0;
      })
  );
  /* oxlint-enable no-unsafe-type-assertion, no-unsafe-return, no-unsafe-call */
}
crypto.randomUUID = () => {
  counter += 1;
  return `${hex(counter, 8)}-0000-4000-8000-${hex(counter, 12)}`;
};
syncBuiltinESMExports();
/**
 * @template {ArrayBufferView | null} T
 * @param {T} array
 * @returns {T}
 */
globalThis.crypto.getRandomValues = (array) => {
  if (array !== null) {
    new Uint8Array(array.buffer, array.byteOffset, array.byteLength).fill(0);
  }
  return array;
};
