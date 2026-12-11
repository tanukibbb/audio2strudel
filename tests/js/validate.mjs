// Run a generated Strudel file through the REAL Strudel pattern engine (core + mini-notation).
//   cd tests/js && npm install && node validate.mjs ../../examples/test_song.strudel.js
// Prints how many events each cycle (bar) produces. Exits 1 if the code throws.
import fs from 'node:fs';
import * as core from '@strudel/core';
import { miniAllStrings } from '@strudel/mini';
miniAllStrings();   // parse "..." strings as mini-notation, like the Strudel REPL does

const file = process.argv[2];
let code = fs.readFileSync(file, 'utf8');
core.Pattern.prototype.pianoroll = function () { return this; };   // drawing only exists in the browser
globalThis.setcps = () => {};
const lastLine = code.trim().split('\n').pop();
if (!lastLine.startsWith('stack(')) throw new Error('last line should be stack(...).pianoroll(...)');
code = code.replace(lastLine, 'return ' + lastLine);
const names = Object.keys(core).filter((k) => /^[A-Za-z_$][\w$]*$/.test(k));
const fn = new Function(...names, 'setcps', code);
const pat = fn(...names.map((k) => core[k]), globalThis.setcps);
const bars = Number((code.match(/section: from [\d.]+s, (\d+) bars/) || [])[1] || 4);
let total = 0;
const per = [];
for (let c = 0; c < bars; c++) {
  const haps = pat.queryArc(c, c + 1);
  per.push(haps.length);
  total += haps.length;
  for (const h of haps) {
    const v = h.value;
    if (v.note !== undefined && typeof v.note !== 'number' && typeof v.note !== 'string') throw new Error('bad note ' + JSON.stringify(v));
  }
}
console.log(`OK: ${file}`);
console.log(`events per bar: ${per.join(' ')}  (total ${total})`);
if (total === 0) process.exit(1);
