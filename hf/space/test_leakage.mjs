import assert from "node:assert/strict";
import { analyse, parseCSV, verdict } from "./leakage.js";
const p = parseCSV('a,b,y\n1,"x, y",0\n1,"x, y",1\n2,"he said ""hi""",0\r\n3,z,1\n');
assert.deepEqual(p.header, ["a", "b", "y"]);
assert.equal(p.rows.length, 4);
assert.equal(p.rows[1][1], "x, y");
assert.equal(p.rows[2][1], 'he said "hi"');
const r = analyse(p.header, p.rows, { labelIndex: 2, repeats: 10 });
assert.equal(r.unique, 3); assert.equal(r.duplicateRows, 1); assert.equal(r.conflictingGroups, 1);
// No duplicates -> no leakage
const clean = analyse(["a"], [...Array(100).keys()].map((i) => [String(i)]), { repeats: 10 });
assert.equal(clean.leakMean, 0); assert.equal(verdict(clean)[0], "ok");
// Every row twice -> almost every test row has its copy in training
const dup = analyse(["a"], [...Array(200).keys()].map((i) => [String(i % 100)]), { repeats: 30 });
assert.ok(dup.leakMean > 0.75 && dup.leakMean < 0.85, dup.leakMean);
assert.equal(verdict(dup)[0], "bad");
// Same seed -> same result
assert.deepEqual(analyse(["a"], dup.largest.map(() => ["1"]), { seed: 1 }), analyse(["a"], dup.largest.map(() => ["1"]), { seed: 1 }));
console.log("leakage tests OK");
