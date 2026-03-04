/**
 * pca.js
 * ------
 * Z-score standardisation + 2D PCA via power iteration with deflation.
 * Works purely in JavaScript with no external ML dependencies.
 */

/** Z-score standardise each selected feature across all country rows. */
export function standardize(data, featureKeys) {
  const means = {};
  const stds = {};

  for (const key of featureKeys) {
    const vals = data.map(d => d[key]).filter(v => v != null && isFinite(v));
    if (!vals.length) { means[key] = 0; stds[key] = 1; continue; }
    const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
    const std =
      Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length) || 1;
    means[key] = mean;
    stds[key] = std;
  }

  return data.map(d =>
    Object.fromEntries(
      featureKeys.map(k => [
        k,
        d[k] != null && isFinite(d[k]) ? (d[k] - means[k]) / stds[k] : 0,
      ])
    )
  );
}

/** Project standardised data onto the top-2 principal components. */
export function computePCA(stdData, featureKeys) {
  const n = stdData.length;
  const p = featureKeys.length;
  if (n < 2 || p < 2) return stdData.map(() => ({ x: 0, y: 0 }));

  // Build [n × p] matrix
  const X = stdData.map(d => featureKeys.map(k => d[k]));

  // Sample covariance [p × p]
  const cov = Array.from({ length: p }, (_, i) =>
    Array.from({ length: p }, (_, j) => {
      let s = 0;
      for (let r = 0; r < n; r++) s += X[r][i] * X[r][j];
      return s / Math.max(n - 1, 1);
    })
  );

  /** Power iteration – returns the dominant unit eigenvector of `mat`. */
  const topEigenvector = (mat) => {
    let v = Array.from({ length: p }, (_, i) => (i === 0 ? 1 : 0.1 * (i / p)));
    for (let iter = 0; iter < 300; iter++) {
      // eslint-disable-next-line no-loop-func
      const nv = mat.map(row => row.reduce((s, mij, j) => s + mij * v[j], 0));
      const norm = Math.sqrt(nv.reduce((s, x) => s + x * x, 0)) || 1;
      v = nv.map(x => x / norm);
    }
    return v;
  };

  /** Deflate `mat` by removing the contribution of `eigvec`. */
  const deflate = (mat, eigvec) => {
    const lambda = eigvec.reduce(
      (s, vi, i) => s + vi * mat[i].reduce((si, m, j) => si + m * eigvec[j], 0),
      0
    );
    return mat.map((row, i) =>
      row.map((m, j) => m - lambda * eigvec[i] * eigvec[j])
    );
  };

  const ev1 = topEigenvector(cov);
  const ev2 = topEigenvector(deflate(cov, ev1));

  return X.map(row => ({
    x: ev1.reduce((s, v, j) => s + v * row[j], 0),
    y: ev2.reduce((s, v, j) => s + v * row[j], 0),
  }));
}
