// llm-study/llm/bpe.py 와 llm-study/llm/model.py 를 브라우저에서 돌리려고 그대로 옮긴 것. data.js 가 먼저 읽혀 있어야 한다.
const Engine = (() => {
  const D = window.DATA, C = D.config;
  const H = C.n_head, E = C.n_embd, HD = E / H, V = C.vocab_size;

  // ---- 토크나이저 (bpe.py) ----
  const PATTERN = /\n| ?[\p{L}\p{N}_]+| ?[^\p{L}\p{N}_\s]+|\s/gu;
  const utf8 = new TextEncoder(), fromUtf8 = new TextDecoder();
  const bytes = [];
  for (let i = 0; i < 256; i++) bytes[i] = [i];
  D.merges.forEach(([a, b], i) => (bytes[256 + i] = bytes[a].concat(bytes[b])));

  const split = (text) => text.match(PATTERN) || [];

  function merge(ids, a, b, idx) {
    const out = [];
    for (let i = 0; i < ids.length; i++) {
      if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(idx); i++; }
      else out.push(ids[i]);
    }
    return out;
  }

  // 조각마다 따로 합친다 (파이썬의 칸막이 -1 과 같은 효과)
  const encodeChunk = (chunk) =>
    D.merges.reduce((ids, [a, b], i) => merge(ids, a, b, 256 + i), Array.from(utf8.encode(chunk)));
  const cache = new Map();
  const encode = (text) => split(text).flatMap((c) => {
    if (!cache.has(c)) cache.set(c, encodeChunk(c));
    return cache.get(c);
  });
  const decode = (ids) => fromUtf8.decode(new Uint8Array(ids.flatMap((i) => bytes[i])));
  // 한글 한 글자의 바이트 일부만 든 조각은 글자로 못 그린다. � 대신 이름을 붙이고, 서로 구별되게 번호를 적는다
  const piece = (id) => decode([id]).replace(/\n/g, "↵").replace(/ /g, "␣").replace(/\ufffd+/g, `‹글자 일부 ${id}›`);

  // ---- 가중치 풀기 (float16 -> float32) ----
  let W = null;
  function load() {
    if (W) return;
    const bin = atob(D.weights);
    const half = new Uint16Array(bin.length / 2);
    for (let i = 0; i < half.length; i++) half[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    const all = new Float32Array(half.length);
    for (let i = 0; i < half.length; i++) {
      const h = half[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      all[i] = e === 0 ? s * f * 2 ** -24 : s * (1 + f / 1024) * 2 ** (e - 15);
    }
    W = {};
    for (const [name, [off, n]] of Object.entries(D.index)) W[name] = all.subarray(off, off + n);
  }

  // ---- 모델 부품 (model.py) ----
  function linear(x, name) {
    const w = W[name + ".weight"], b = W[name + ".bias"], n = b.length, m = x.length;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let s = b[i];
      for (let j = 0, k = i * m; j < m; j++, k++) s += w[k] * x[j];
      out[i] = s;
    }
    return out;
  }
  function rmsnorm(x, name) {
    const w = W[name + ".weight"];
    let ms = 0;
    for (const v of x) ms += v * v;
    const d = Math.sqrt(ms / x.length + 1e-6);
    return x.map((v, i) => (v / d) * w[i]);
  }
  // 갈래 하나(32칸)를 두 칸씩 짝지어 자리(pos)만큼 돌린다
  function rope(v, pos) {
    for (let i = 0; i < HD; i += 2) {
      const ang = pos / 10000 ** (i / HD), c = Math.cos(ang), s = Math.sin(ang);
      const a = v[i], b = v[i + 1];
      v[i] = a * c - b * s;
      v[i + 1] = a * s + b * c;
    }
  }
  function softmax(x, temperature = 1) {
    let max = -Infinity;
    for (const v of x) if (v > max) max = v;
    const out = new Float32Array(x.length);
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += out[i] = Math.exp((x[i] - max) / temperature);
    for (let i = 0; i < x.length; i++) out[i] /= sum;
    return out;
  }

  // 토큰을 하나씩 넣는다. 앞 토큰의 k · v 는 기억해 두고 다시 계산하지 않는다 (결과는 한꺼번에 넣은 것과 같다)
  function session() {
    load();
    const K = Array.from({ length: C.n_layer }, () => []);
    const Vs = Array.from({ length: C.n_layer }, () => []);
    const attention = []; // attention[pos][layer][head] = 앞 자리들을 본 비율
    let pos = 0;
    function push(id) {
      if (pos >= C.block_size) throw new Error("토큰이 " + C.block_size + "개를 넘었다");
      let x = W["wte.weight"].slice(id * E, (id + 1) * E);
      const att = [];
      for (let l = 0; l < C.n_layer; l++) {
        const p = `blocks.${l}.`;
        let n = rmsnorm(x, p + "ln1");
        const q = linear(n, p + "attn.q_proj"), k = linear(n, p + "attn.k_proj"), v = linear(n, p + "attn.v_proj");
        for (let h = 0; h < H; h++) {
          rope(q.subarray(h * HD, (h + 1) * HD), pos);
          rope(k.subarray(h * HD, (h + 1) * HD), pos);
        }
        K[l].push(k); Vs[l].push(v);
        const y = new Float32Array(E);
        att[l] = [];
        for (let h = 0; h < H; h++) {
          const o = h * HD;
          const scores = K[l].map((kk) => {
            let s = 0;
            for (let i = 0; i < HD; i++) s += q[o + i] * kk[o + i];
            return s / Math.sqrt(HD);
          });
          const a = softmax(scores);
          att[l][h] = Array.from(a);
          a.forEach((weight, t) => {
            for (let i = 0; i < HD; i++) y[o + i] += weight * Vs[l][t][o + i];
          });
        }
        const o = linear(y, p + "attn.o_proj");
        x = x.map((val, i) => val + o[i]);
        n = rmsnorm(x, p + "ln2");
        const gate = linear(n, p + "ffn.gate"), up = linear(n, p + "ffn.up");
        const down = linear(gate.map((g, i) => (g / (1 + Math.exp(-g))) * up[i]), p + "ffn.down");
        x = x.map((val, i) => val + down[i]);
      }
      x = rmsnorm(x, "ln_f");
      const wte = W["wte.weight"], bias = W["lm_head.bias"];
      const logits = new Float32Array(V);
      for (let t = 0; t < V; t++) {
        let s = bias[t];
        for (let j = 0; j < E; j++) s += wte[t * E + j] * x[j];
        logits[t] = s;
      }
      attention.push(att);
      pos++;
      return logits;
    }
    return { push, attention, get length() { return pos; } };
  }

  function topk(probs, k) {
    return Array.from(probs, (p, id) => ({ id, p })).sort((a, b) => b.p - a.p).slice(0, k);
  }
  function sample(probs) {
    let r = Math.random();
    for (let i = 0; i < probs.length; i++) if ((r -= probs[i]) <= 0) return i;
    return probs.length - 1;
  }

  // 토큰 번호 하나에 적혀 있는 숫자 줄 (wte 표의 한 줄)
  const embed = (id) => (load(), W["wte.weight"].slice(id * E, (id + 1) * E));

  return { split, merge, encode, decode, piece, bytes, session, softmax, topk, sample, rope, embed };
})();
if (typeof module !== "undefined") module.exports = Engine;
