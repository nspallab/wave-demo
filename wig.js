/* WIG forward pass in plain JavaScript, a line-by-line port of Net (graph=True, hazard=False) in Codes/train_v2.py.
   Input histories are rebuilt from the wave intervals exactly as hist() in Codes/build_events_v2.py does.
   Used by index.html and by check/verify.js (Node), which compares it with the PyTorch outputs. */
(function (root) {
  "use strict";
  const H = 32, F = 12, NE = 13, T = 12;
  const sig = (x) => 1 / (1 + Math.exp(-x));

  function Model(D) {
    const W = {};
    for (const k in D.w) W[k] = Float64Array.from(D.w[k]);
    const mu = D.scaler.mu, sd = D.scaler.sd, emu = D.scaler.emu, esd = D.scaler.esd;
    const waves = D.waves, S = D.s;

    // raw node history: 12 rows x 12 features, left-padded with zero rows
    function hist(b, k, tp) {
      const w = waves[b], out = new Float64Array(T * F);
      const lo = Math.max(0, k - T + 1), n = k - lo + 1, t0 = w.tf[0];
      for (let j = lo; j <= k; j++) {
        const r = (T - n + (j - lo)) * F;
        const done = w.tt[j] <= tp ? 1 : 0;
        out[r] = w.xf[j];
        out[r + 1] = j === lo ? 0 : w.tf[j] - w.tf[j - 1];
        out[r + 2] = j === lo ? 0 : w.xf[j] - w.xf[j - 1];
        out[r + 3] = w.vapp[j];
        out[r + 4] = Math.log1p(Math.max(w.tf[j] - t0, 0));
        out[r + 5] = Math.log1p(Math.max(w.gap[j], 0));
        out[r + 6] = w.peak[j];
        out[r + 7] = Math.log1p(w.tt[j] - w.tf[j]) * done;
        out[r + 8] = w.vmin[j] * done;
        out[r + 9] = (w.xf[j] - w.xt[j]) * done;
        out[r + 10] = w.nsub[j] * done;
        out[r + 11] = done;
      }
      return out;
    }

    function scaleRows(x) {          // (x - mu) / sd, padding rows stay zero
      for (let t = 0; t < T; t++) {
        let s = 0;
        for (let f = 0; f < F; f++) s += Math.abs(x[t * F + f]);
        if (s === 0) continue;
        for (let f = 0; f < F; f++) x[t * F + f] = (x[t * F + f] - mu[f]) / sd[f];
      }
      return x;
    }

    function gru(x) {                // torch.nn.GRU, gate order r, z, n
      let h = new Float64Array(H);
      const gi = new Float64Array(3 * H), gh = new Float64Array(3 * H);
      for (let t = 0; t < T; t++) {
        for (let j = 0; j < 3 * H; j++) {
          let a = W.bih[j], c = W.bhh[j];
          for (let f = 0; f < F; f++) a += W.wih[j * F + f] * x[t * F + f];
          for (let m = 0; m < H; m++) c += W.whh[j * H + m] * h[m];
          gi[j] = a; gh[j] = c;
        }
        const hn = new Float64Array(H);
        for (let j = 0; j < H; j++) {
          const r = sig(gi[j] + gh[j]), z = sig(gi[H + j] + gh[H + j]);
          const n = Math.tanh(gi[2 * H + j] + r * gh[2 * H + j]);
          hn[j] = (1 - z) * n + z * h[j];
        }
        h = hn;
      }
      return h;
    }

    const lin = (w, b, x, nOut) => {
      const nIn = x.length, y = new Float64Array(nOut);
      for (let o = 0; o < nOut; o++) {
        let a = b[o];
        for (let i = 0; i < nIn; i++) a += w[o * nIn + i] * x[i];
        y[o] = a;
      }
      return y;
    };
    const cat = (...xs) => { const y = new Float64Array(xs.reduce((n, x) => n + x.length, 0)); let o = 0; for (const x of xs) { y.set(x, o); o += x.length; } return y; };

    // forecast for sample i: probabilities [horizon 30, 60, 120][remain, merge, dissipate] and attention weights
    function predict(i) {
      const tp = S.tp[i];
      const ht = gru(scaleRows(hist(S.b[i], S.k[i], tp)));
      const hs = [], es = [], scores = [];
      for (let j = 0; j < 4; j++) {
        const nb = S.nb[i * 4 + j];
        if (nb < 0) continue;
        const hn = gru(scaleRows(hist(nb, S.nk[i * 4 + j], tp)));
        const e = new Float64Array(NE);
        for (let q = 0; q < NE; q++) e[q] = (S.ed[(i * 4 + j) * NE + q] - emu[q]) / esd[q];
        const u = lin(W.att1w, W.att1b, cat(ht, hn, e), H).map(Math.tanh);
        scores.push(lin(W.att2w, W.att2b, u, 1)[0]); hs.push(hn); es.push(e);
      }
      const agg = new Float64Array(H), att = [];
      if (scores.length) {
        const mx = Math.max(...scores), ex = scores.map((a) => Math.exp(a - mx)), tot = ex.reduce((a, b) => a + b, 0);
        ex.forEach((v, j) => {
          const a = v / tot; att.push(a);
          const m = lin(W.msgw, W.msgb, cat(hs[j], es[j]), H);
          for (let q = 0; q < H; q++) agg[q] += a * Math.max(m[q], 0);
        });
      }
      const u = lin(W.updw, W.updb, cat(ht, agg, [scores.length ? 1 : 0]), H);
      const zv = new Float64Array(H);
      for (let q = 0; q < H; q++) zv[q] = ht[q] + Math.max(u[q], 0);
      const o = lin(W.headw, W.headb, zv, 9), p = [];
      for (let h = 0; h < 3; h++) {
        const v = [o[3 * h], o[3 * h + 1], o[3 * h + 2]], mx = Math.max(...v), ex = v.map((a) => Math.exp(a - mx)), s = ex[0] + ex[1] + ex[2];
        p.push(ex.map((a) => a / s));
      }
      return { p, att };
    }
    return { predict, hist, n: S.tp.length };
  }

  const api = { Model };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.WIG = api;
})(typeof self !== "undefined" ? self : this);
