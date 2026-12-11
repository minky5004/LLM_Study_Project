// 브라우저 계산이 파이썬과 같은지 확인: node docs/llm-study/tools/check.js
const assert = require("assert");
global.window = {};
require("../data.js");
const E = require("../engine.js");
const { check, sample } = window.DATA;

const ids = E.encode(check.prompt);
assert.deepStrictEqual(ids, check.ids, "토큰 번호가 파이썬과 다르다");
assert.strictEqual(E.decode(E.encode(sample)), sample, "encode -> decode 왕복 실패");

const s = E.session();
let logits;
const t0 = Date.now();
for (const id of ids) logits = s.push(id);
const top = E.topk(logits, 5);
assert.deepStrictEqual(top.map((x) => x.id), check.top_ids, "상위 5개 토큰이 다르다");
top.forEach((x, i) => assert(Math.abs(x.p - check.top_logits[i]) < 0.05, `점수 차이: ${x.p} vs ${check.top_logits[i]}`));
console.log("통과", ids.length, "토큰", Date.now() - t0, "ms", top.map((x) => [E.piece(x.id), x.p.toFixed(3)]));
