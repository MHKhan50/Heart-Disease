// Pure functions, shared by the page and the tests.

/** Minimal RFC 4180 CSV parser: quotes, escaped quotes, commas and newlines inside quotes. */
export function parseCSV(text) {
  const rows = [];
  let row = [], field = "", inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQuotes) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; } else inQuotes = false;
      } else field += c;
    } else if (c === '"') inQuotes = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field); field = "";
      if (row.some((x) => x !== "")) rows.push(row);
      row = [];
    } else field += c;
  }
  row.push(field);
  if (row.some((x) => x !== "")) rows.push(row);
  return { header: rows[0] ?? [], rows: rows.slice(1) };
}

/** Seeded random numbers (mulberry32), so results are reproducible. */
export function rng(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function analyse(header, rows, { labelIndex = -1, testShare = 0.2, repeats = 20, seed = 42 } = {}) {
  const keys = rows.map((r) => r.filter((_, j) => j !== labelIndex).map((x) => x.trim()).join("␟"));
  const groups = new Map();
  keys.forEach((k, i) => (groups.get(k) ?? groups.set(k, []).get(k)).push(i));
  const dupGroups = [...groups.values()].filter((g) => g.length > 1);
  const conflicting = labelIndex < 0 ? 0 : dupGroups.filter((g) => new Set(g.map((i) => rows[i][labelIndex].trim())).size > 1).length;
  const n = rows.length, unique = groups.size;
  const nTest = Math.max(1, Math.round(n * testShare));
  const rand = rng(seed);
  const shares = [];
  for (let r = 0; r < repeats; r++) {
    const idx = [...Array(n).keys()];
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const trainKeys = new Set(idx.slice(nTest).map((i) => keys[i]));
    const test = idx.slice(0, nTest);
    shares.push(test.filter((i) => trainKeys.has(keys[i])).length / test.length);
  }
  const mean = shares.reduce((a, b) => a + b, 0) / shares.length;
  const sd = Math.sqrt(shares.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, shares.length - 1));
  return {
    rows: n, columns: header.length, unique, duplicateRows: n - unique, duplicateShare: (n - unique) / Math.max(1, n),
    duplicateGroups: dupGroups.length, conflictingGroups: conflicting, testRows: nTest,
    leakMean: mean, leakSd: sd,
    largest: dupGroups.sort((a, b) => b.length - a.length).slice(0, 10).map((g) => ({ count: g.length, example: rows[g[0]] })),
  };
}

export function verdict(r) {
  if (r.leakMean >= 0.2) return ["bad", `High leakage: about ${(100 * r.leakMean).toFixed(1)}% of test rows already appear in training. Scores from a random split will mostly measure memorisation. Remove duplicates (or split by group) before evaluating.`];
  if (r.leakMean >= 0.02) return ["warn", `Some leakage: about ${(100 * r.leakMean).toFixed(1)}% of test rows already appear in training. Remove duplicates before evaluating.`];
  return ["ok", "No meaningful duplicate leakage found. Check also for leakage by patient, site or time, which this tool cannot see."];
}
