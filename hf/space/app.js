import { analyse, parseCSV, verdict } from "./leakage.js";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
let data = null;

function load(text) {
  data = parseCSV(text);
  if (!data.header.length || !data.rows.length) { alert("The file has no rows."); return; }
  const guess = data.header.findIndex((h) => /^(target|label|class|y|outcome|sentiment)$/i.test(h.trim()));
  $("#label").innerHTML = `<option value="-1">(none)</option>` + data.header.map((h, i) => `<option value="${i}" ${i === guess ? "selected" : ""}>${esc(h)}</option>`).join("");
  $("#options").hidden = false;
  run();
}

function run() {
  const r = analyse(data.header, data.rows, { labelIndex: Number($("#label").value), testShare: Number($("#test").value), repeats: Number($("#reps").value) });
  const [kind, text] = verdict(r);
  $("#verdict").className = `verdict ${kind}`;
  $("#verdict").textContent = text;
  const stat = (k, v, label) => `<div class="stat ${k}"><b>${v}</b>${label}</div>`;
  $("#stats").innerHTML =
    stat("", r.rows.toLocaleString(), "rows") +
    stat(r.duplicateRows ? "warn" : "ok", r.unique.toLocaleString(), "unique rows") +
    stat(r.duplicateShare > 0.05 ? "bad" : r.duplicateRows ? "warn" : "ok", `${(100 * r.duplicateShare).toFixed(1)}%`, "rows that repeat an earlier row") +
    stat(kind, `${(100 * r.leakMean).toFixed(1)}% ± ${(100 * r.leakSd).toFixed(1)}`, `test rows already in training (${r.testRows} test rows, ${$("#reps").value} random splits)`) +
    stat(r.conflictingGroups ? "bad" : "ok", r.conflictingGroups, "identical rows with different labels");
  $("#groups").innerHTML = r.largest.length
    ? `<tr><th>Copies</th>${data.header.map((h) => `<th>${esc(h)}</th>`).join("")}</tr>` + r.largest.map((g) => `<tr><td><b>${g.count}</b></td>${g.example.map((x) => `<td>${esc(x)}</td>`).join("")}</tr>`).join("")
    : `<tr><td>No duplicate rows.</td></tr>`;
  $("#out").hidden = false;
}

$("#file").addEventListener("change", async (e) => { const f = e.target.files[0]; if (f) load(await f.text()); });
$("#run").addEventListener("click", run);
$("#demo").addEventListener("click", () => {
  // Small made-up table: 40 distinct rows, each repeated 1-4 times, like a file that was merged several times.
  const lines = ["age,sex,chol,thalach,target"];
  let s = 7; const r = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 40; i++) {
    const row = `${40 + Math.floor(r() * 35)},${r() < .7 ? 1 : 0},${180 + Math.floor(r() * 120)},${110 + Math.floor(r() * 80)},${r() < .5 ? 1 : 0}`;
    const copies = 1 + Math.floor(r() * 4);
    for (let c = 0; c < copies; c++) lines.push(row);
  }
  load(lines.join("\n"));
});
