/**
 * tsne.js
 * -------
 * Minimal O(n²) t-SNE implementation for small datasets (≤ ~50 points).
 * Based on van der Maaten & Hinton (2008), with k-momentum and adaptive gains.
 *
 * For 30 countries this runs synchronously in < 1 second in a modern browser.
 */

/**
 * @param {object[]} stdData   - Standardised data rows (plain objects keyed by featureKeys)
 * @param {string[]} featureKeys
 * @param {object}   opts
 * @param {number}   opts.perplexity - Recommended: 5–15 for small n. Default 7.
 * @param {number}   opts.nIter      - Gradient descent steps. Default 300.
 * @param {number}   opts.lr         - Learning rate. Default 100.
 * @returns {{ x: number, y: number }[]}
 */
export function computeTSNE(
  stdData,
  featureKeys,
  { perplexity = 7, nIter = 300, lr = 100 } = {}
) {
  const n = stdData.length;
  if (n < 3) return stdData.map(() => ({ x: 0, y: 0 }));

  const X = stdData.map(d => featureKeys.map(k => d[k] ?? 0));

  // ── 1. Pairwise squared Euclidean distances ──────────────────────────────
  const D2 = X.map((xi, i) =>
    X.map((xj, j) =>
      i === j ? 0 : xi.reduce((s, xi_k, k) => s + (xi_k - xj[k]) ** 2, 0)
    )
  );

  // ── 2. Conditional P_{j|i} with perplexity binary search ────────────────
  const P_cond = Array.from({ length: n }, (_, i) => {
    let lo = -Infinity, hi = Infinity, beta = 1.0;
    const logPerp = Math.log(perplexity);

    for (let t = 0; t < 50; t++) {
      // eslint-disable-next-line no-loop-func
      const exps = D2[i].map((d, j) => (i === j ? 0 : Math.exp(-beta * d)));
      const sumE = exps.reduce((s, v) => s + v, 0) || 1e-12;
      const H =
        Math.log(sumE) +
        (beta * D2[i].reduce((s, d, j) => s + exps[j] * d, 0)) / sumE;
      const diff = H - logPerp;
      if (Math.abs(diff) < 1e-5) break;
      if (diff > 0) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; }
      else { hi = beta; beta = lo === -Infinity ? beta / 2 : (beta + lo) / 2; }
    }

    const exps = D2[i].map((d, j) => (i === j ? 0 : Math.exp(-beta * d)));
    const sumE = exps.reduce((s, v) => s + v, 0) || 1e-12;
    return exps.map(v => v / sumE);
  });

  // ── 3. Symmetrised P  ────────────────────────────────────────────────────
  const Psym = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) =>
      Math.max((P_cond[i][j] + P_cond[j][i]) / (2 * n), 1e-12)
    )
  );

  // ── 4. Random low-dimensional initialisation ─────────────────────────────
  let Y = Array.from({ length: n }, () => [
    (Math.random() - 0.5) * 1e-4,
    (Math.random() - 0.5) * 1e-4,
  ]);
  let gains  = Array.from({ length: n }, () => [1, 1]);
  let vel    = Array.from({ length: n }, () => [0, 0]);

  // ── 5. Gradient descent ──────────────────────────────────────────────────
  for (let iter = 0; iter < nIter; iter++) {
    // Student-t kernel numerators
    // eslint-disable-next-line no-loop-func
    const num = Y.map((yi, i) =>
      Y.map((yj, j) =>
        i === j ? 0 : 1 / (1 + (yi[0] - yj[0]) ** 2 + (yi[1] - yj[1]) ** 2)
      )
    );
    const sumQ = Math.max(
      num.reduce((s, row) => s + row.reduce((ss, v) => ss + v, 0), 0),
      1e-12
    );
    const Q = num.map(row => row.map(v => Math.max(v / sumQ, 1e-12)));

    // Gradient ∂C/∂y_i
    const dY = Array.from({ length: n }, () => [0, 0]);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const coeff = 4 * (Psym[i][j] - Q[i][j]) * num[i][j];
        dY[i][0] += coeff * (Y[i][0] - Y[j][0]);
        dY[i][1] += coeff * (Y[i][1] - Y[j][1]);
      }
    }

    const momentum = iter < 150 ? 0.5 : 0.8;
    for (let i = 0; i < n; i++) {
      for (let d = 0; d < 2; d++) {
        const sameSign = Math.sign(dY[i][d]) === Math.sign(vel[i][d]);
        gains[i][d] = Math.max(sameSign ? gains[i][d] * 0.8 : gains[i][d] + 0.2, 0.01);
        vel[i][d] = momentum * vel[i][d] - lr * gains[i][d] * dY[i][d];
        Y[i][d] += vel[i][d];
      }
    }

    // Re-centre embedding
    const my = [
      Y.reduce((s, y) => s + y[0], 0) / n,
      Y.reduce((s, y) => s + y[1], 0) / n,
    ];
    // eslint-disable-next-line no-loop-func
    Y = Y.map(y => [y[0] - my[0], y[1] - my[1]]);
  }

  return Y.map(y => ({ x: y[0], y: y[1] }));
}
