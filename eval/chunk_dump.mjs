// Dump the chunks qmd itself makes for a list of files — the «before» of the chunk audit (eval/chunk_audit.py reads it).
// Read-only: the installed qmd's chunker (dist/store.js: chunkDocument, the constants of the code — 3 600 characters,
// 540 of overlap, the window of 800) runs on the files and nothing is written to any index.
//   node chunk_dump.mjs <list.txt: one absolute path of a .md file per line> <out.json> <qmd package>/dist/store.js
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [list, out, store] = process.argv.slice(2);
if (!store) { console.error("usage: node chunk_dump.mjs <list.txt> <out.json> <qmd package>/dist/store.js"); process.exit(2); }
const qmd = await import(pathToFileURL(store).href);
const files = readFileSync(list, "utf8").split("\n").map((s) => s.trim()).filter(Boolean);
const result = [];
for (const file of files) {
  let content;
  try { content = readFileSync(file, "utf8"); } catch { continue; }
  let chunks;
  try { chunks = qmd.chunkDocument(content); } catch (e) { result.push({ file, error: String(e).slice(0, 120) }); continue; }
  result.push({ file, chunks: chunks.map((c) => ({ pos: c.pos, text: c.text })) });
}
writeFileSync(out, JSON.stringify(result));
console.log(JSON.stringify({ files: result.length, chunks: result.reduce((n, r) => n + (r.chunks ? r.chunks.length : 0), 0) }));
