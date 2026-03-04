/**
 * clustering.js
 * -------------
 * Two in-browser clustering algorithms:
 *   - K-Means (k-means++ init, up to maxIter assignment/update cycles)
 *   - Hierarchical / Agglomerative (complete linkage)
 *
 * Both accept standardised data rows and return { assignments, centroids }.
 */

const eucDist = (a, b) => Math.sqrt(a.reduce((s, ai, k) => s + (ai - b[k]) ** 2, 0));
const toMatrix = (data, keys) => data.map(d => keys.map(k => d[k] ?? 0));

// ── K-Means++ initialisation ─────────────────────────────────────────────────
function kppInit(X, k) {
  const centers = [X[Math.floor(Math.random() * X.length)].slice()];
  while (centers.length < k) {
    const d2 = X.map(x => Math.min(...centers.map(c => eucDist(x, c) ** 2)));
    const total = d2.reduce((s, v) => s + v, 0);
    let r = Math.random() * total;
    const idx = d2.findIndex((v, i) => {
      r -= v;
      return r <= 0 || i === d2.length - 1;
    });
    centers.push(X[Math.max(idx, 0)].slice());
  }
  return centers;
}

/**
 * K-Means clustering.
 * @param {object[]} stdData     - Standardised feature rows.
 * @param {string[]} featureKeys
 * @param {number}   k           - Number of clusters.
 * @param {number}   maxIter
 * @returns {{ assignments: number[], centroids: object[] }}
 */
export function runKMeans(stdData, featureKeys, k, maxIter = 300) {
  const X = toMatrix(stdData, featureKeys);
  let centroids = kppInit(X, k);
  let assignments = new Array(X.length).fill(0);

  for (let iter = 0; iter < maxIter; iter++) {
    // eslint-disable-next-line no-loop-func
    const next = X.map(x => {
      let best = 0, bestD = Infinity;
      centroids.forEach((c, i) => {
        const d = eucDist(x, c);
        if (d < bestD) { bestD = d; best = i; }
      });
      return best;
    });

    // eslint-disable-next-line no-loop-func
    if (next.every((a, i) => a === assignments[i])) break;
    assignments = next;

    // eslint-disable-next-line no-loop-func
    centroids = Array.from({ length: k }, (_, ci) => {
      const members = X.filter((_, i) => assignments[i] === ci);
      if (!members.length) return centroids[ci];
      return featureKeys.map((_, j) =>
        members.reduce((s, m) => s + m[j], 0) / members.length
      );
    });
  }

  const centroidObjects = centroids.map((c, ci) => ({
    cluster: ci,
    ...Object.fromEntries(featureKeys.map((key, j) => [key, c[j]])),
  }));

  return { assignments, centroids: centroidObjects };
}

/**
 * Agglomerative (hierarchical) clustering – complete linkage.
 * @param {object[]} stdData
 * @param {string[]} featureKeys
 * @param {number}   k           - Number of clusters to cut to.
 * @returns {{ assignments: number[], centroids: object[] }}
 */
export function runHierarchical(stdData, featureKeys, k) {
  const X = toMatrix(stdData, featureKeys);
  const n = X.length;

  // Each point starts as its own cluster
  let clusters = X.map((_, i) => [i]);

  while (clusters.length > k) {
    let minD = Infinity, ma = 0, mb = 1;

    // Complete-linkage distance = max distance between any pair of members
    for (let a = 0; a < clusters.length; a++) {
      for (let b = a + 1; b < clusters.length; b++) {
        let maxD = 0;
        for (const i of clusters[a]) {
          for (const j of clusters[b]) {
            const d = eucDist(X[i], X[j]);
            if (d > maxD) maxD = d;
          }
        }
        if (maxD < minD) { minD = maxD; ma = a; mb = b; }
      }
    }

    clusters[ma] = [...clusters[ma], ...clusters[mb]];
    clusters.splice(mb, 1);
  }

  const assignments = new Array(n).fill(0);
  clusters.forEach((members, ci) => members.forEach(i => (assignments[i] = ci)));

  const centroidObjects = clusters.map((members, ci) => ({
    cluster: ci,
    ...Object.fromEntries(
      featureKeys.map((key, j) => [
        key,
        members.reduce((s, i) => s + X[i][j], 0) / members.length,
      ])
    ),
  }));

  return { assignments, centroids: centroidObjects };
}
