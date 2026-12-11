// 4~7단계. 모델 · 배치 · 학습 · 글 만들기
(() => {

// 버튼 하나로 단계를 밟는 그림. steps = [[버튼 이름, 할 일], …] — 다 하면 '처음부터'
function stepper(steps) {
  let n = 0;
  const b = button(steps[0][0], () => {
    if (n === steps.length) return go(location.hash);
    steps[n++][1]();
    b.textContent = n < steps.length ? steps[n][0] : "처음부터";
  }, true);
  return b;
}
// 마디들을 하나씩 파랗게 켠다 (버튼을 누른 뒤에만 부른다)
async function light(nodes, ms, onEach) {
  const my = visit;
  for (let i = 0; i < nodes.length; i++) {
    nodes.forEach((x, j) => x.classList.toggle("on", j === i));
    onEach?.(i);
    await sleep(ms);
    if (my !== visit) return false;
  }
  return true;
}
const down = '<div class="arrow">↓</div>';

// ============ 4. 모델 ============
CH[5] = [
{ name: "전체 길",
  head: "번호가 들어가면 '다음 조각 점수' 가 나온다",
  sub: "모델은 번호 목록을 받아서, 다음에 올 수 있는 조각 1,024개 하나하나에 점수를 매깁니다. 안은 몇 가지 부품이 순서대로 놓인 구조입니다.",
  show() {
    stage.innerHTML = `<input id="s" value="사용자: 배고파" maxlength="30" aria-label="모델에 넣을 글"><div class="stack">${[
      node("① 글 → 번호", "토크나이저"), node("② 번호 → 숫자 줄", "임베딩"), node("③ 블록 × 6층", "앞 말 참고 + 각자 생각"),
      node("④ 숫자 크기 정리", "RMSNorm"), node("⑤ 조각마다 점수", "1,024개")].join(down)}</div>`;
    say("'통과시키기'를 눌러 숫자 덩어리의 크기가 어떻게 변하는지 보세요.");
    const b = button("통과시키기", async () => {
      const text = $("#s").value;
      if (!text) return say("먼저 글을 써 주세요.");
      const ids = E.encode(text), T = ids.length;
      const notes = [`번호 ${T}개: ${ids.join(", ")}`, `(${T}, 256) — 숫자 256개짜리 줄이 ${T}개`, `(${T}, 256) — 모양은 그대로, 내용이 점점 바뀜`, `(${T}, 256) — 모양 그대로`, `(${T}, 1024) — 줄마다 후보 1,024개의 점수`];
      b.disabled = true;
      if (await light(stage.querySelectorAll(".node"), 1300, (i) => say(notes[i]))) {
        b.disabled = false;
        say(notes[4] + "\n다음 말은 맨 마지막 줄의 점수로 정합니다.");
      }
    }, true);
  },
  items: [
    ["서류를 여섯 명이 돌려 보기", `<p>글이라는 서류가 들어오면, 먼저 조각마다 숫자 줄을 붙이고, <b>검토자 6명(블록)</b>이 차례로 읽으며 내용을 덧붙입니다. 마지막에 서식을 정리하고 "다음에 올 말 후보" 마다 점수를 적어 냅니다.</p>`],
    ["(5, 256) 같은 괄호는 뭐야", `<p>숫자 덩어리의 크기를 <b>shape</b>(모양)이라고 부릅니다. <code>(5, 256)</code> 은 "숫자 256개짜리 줄이 5개" 라는 뜻입니다. 이런 숫자 덩어리를 <b>텐서</b>(tensor)라고 합니다.</p>
      <p>②~④ 에서 모양이 계속 같다는 것이 중요합니다. 들어온 모양 그대로 나가기 때문에 블록을 몇 층이든 이어 붙일 수 있습니다.</p>`],
    ["처음에는 전부 엉터리", `<p>막 만든 모델의 숫자 500만 개는 전부 무작위입니다. 구조만 있고 아는 것이 없습니다. <a href="#7/0">6장 학습</a>을 거쳐야 "안녕" 다음에 "하" 의 점수가 커집니다.</p>`],
  ],
  sum: "번호 → 숫자 줄 → 블록 6번 → 조각마다 점수",
  code: [["코드 보기 — 위 그림이 그대로 코드", "llm-study/llm/model.py · GPT.forward", [
    ["    def forward(self, idx):", "idx 는 번호 덩어리. 그림의 ① 을 받아 옵니다"],
    ["        tok_emb = self.wte(idx)", "② 번호마다 숫자 줄을 표에서 찾아옵니다"],
    ["        x = tok_emb\n        x = self.drop(x)", "x 라는 이름으로 계속 다듬어 갑니다. drop 은 학습 때만 일부를 지우는 장치"],
    ["        for block in self.blocks:\n            x = block(x)", "③ 블록 6개를 차례로 통과"],
    ["        x = self.ln_f(x)", "④ 숫자 크기 정리"],
    ["        logits = self.lm_head(x)\n        return logits", "⑤ 줄마다 후보 1,024개의 점수를 냅니다. 이 점수를 logits 라고 부릅니다"],
  ]]] },

{ name: "숫자 줄로",
  head: "번호 하나를 숫자 256개로 바꾼다",
  sub: "번호는 그냥 자리표라 뜻이 없습니다. 그래서 번호마다 숫자 256개짜리 줄을 하나씩 갖게 합니다. 이것을 임베딩(embedding)이라고 합니다.",
  show() {
    stage.innerHTML = `<div class="label">아래에서 조각 하나를 골라 보세요</div>`;
    say("내 모델의 실제 숫자를 보여 줍니다.");
    ["사용자", " 사랑", " 친구", " 너무", "?"].forEach((word) => {
      const id = E.encode(word)[0];
      button(E.piece(id), () => {
        const v = E.embed(id), max = Math.max(...v.map(Math.abs));
        const color = (x) => (x > 0 ? `rgba(0,117,222,${x / max})` : `rgba(221,91,0,${-x / max})`);
        stage.innerHTML = `<div class="flow">${chip(E.piece(id), id + "번", "orange")}<span class="arrow">→ 숫자 256개</span></div>
          <div class="strip">${Array.from(v, (x) => `<i style="background:${color(x)}" title="${x.toFixed(3)}"></i>`).join("")}</div>
          <div class="mono">[ ${Array.from(v.slice(0, 6), (x) => x.toFixed(3)).join(", ")}, … ]</div>`;
        say("파랑은 +, 주황은 −. 진할수록 값이 큽니다.\n조각마다 무늬가 다릅니다. 다른 것도 눌러 보세요.");
      });
    });
  },
  items: [
    ["왜 번호 하나로는 안 되나", `<p>번호 하나는 "몇 번째" 밖에 말해 주지 않습니다. 숫자 256개가 있으면 그 말의 여러 성질을 담을 자리가 생깁니다.</p>
      <p>각 칸에 사람이 읽을 수 있는 이름표가 붙어 있는 것은 아닙니다. 다만 학습하다 보면 <b>비슷하게 쓰이는 말은 비슷한 줄</b>을 갖게 됩니다.</p>`],
    ["이 숫자는 누가 정했나", `<p>아무도 정하지 않았습니다. 처음에는 무작위였고, 학습하면서 조금씩 고쳐졌습니다.</p>
      <p>표의 크기는 조각 1,024개 × 숫자 256개 = <b>262,144개</b>입니다. 파이썬으로 치면 "번호를 넣으면 줄 하나가 나오는 큰 리스트" 입니다.</p>`],
    ["순서는 어떻게 알까", `<p>"안 먹고 자" 와 "먹고 안 자" 는 낱말은 같고 순서만 다른데 뜻이 다릅니다. 이 표는 조각마다 같은 줄을 꺼내 줄 뿐이라 순서를 알려 주지 못합니다.처음에는 자리 번호용 표를 하나 더 만들어 더했고, <a href="#11/2">10장</a>에서 RoPE 라는 방법으로 바꿨습니다.</p>`],
  ],
  sum: "임베딩 = 번호를 넣으면 숫자 줄이 나오는 표",
  code: [["코드 보기 — 표 만들기와 꺼내기", "llm-study/llm/model.py · GPT", [
    ["        self.wte = nn.Embedding(config.vocab_size, config.n_embd)", "1,024줄 × 256칸짜리 표를 만듭니다"],
    ["        tok_emb = self.wte(idx)", "번호들을 넣으면 해당하는 줄들이 나옵니다"],
  ]]] },

{ name: "앞 말 참고",
  head: "다음 말을 맞히려면 앞의 말을 봐야 한다",
  sub: "'배' 라는 글자만 보면 과일인지 몸인지 알 수 없습니다. 그래서 모델은 조각마다 앞의 조각들을 몇 % 씩 참고할지 정합니다. 이것이 attention(어텐션, '주목')입니다.",
  show() {
    stage.innerHTML = `<input id="s" value="사용자: 오늘 친구 너무 좋아" maxlength="30" aria-label="모델에 넣을 글">
      <div class="flow" id="pick" hidden><label>몇 번째 층 <select id="l">${[1, 2, 3, 4, 5, 6].map((i) => `<option value="${i - 1}">${i}층</option>`).join("")}</select></label>
      <label>어느 갈래 <select id="h"><option value="-1">8갈래 평균</option>${[1, 2, 3, 4, 5, 6, 7, 8].map((i) => `<option value="${i - 1}">${i}번</option>`).join("")}</select></label></div>
      <div class="chips" id="toks"></div>`;
    say("'모델에 넣기'를 누르세요.");
    let r, sel;
    const draw = () => {
      const l = +$("#l").value, h = +$("#h").value, heads = r.s.attention[sel][l];
      const w = h < 0 ? heads[0].map((_, j) => heads.reduce((a, x) => a + x[j], 0) / heads.length) : heads[h];
      const max = Math.max(...w);
      $("#toks").innerHTML = r.ids.map((id, j) => {
        const seen = j <= sel, a = seen ? w[j] / max : 0;
        return `<button class="chip ${seen ? "" : "dim"}" data-j="${j}" style="background:rgba(0,117,222,${a * 0.85});${a > 0.55 ? "color:#fff;" : ""}${j === sel ? "outline:3px solid #dd5b00;" : ""}">${esc(E.piece(id))}<small style="${a > 0.55 ? "color:#fff" : ""}">${seen ? Math.round(w[j] * 100) + "%" : "못 봄"}</small></button>`;
      }).join("");
      $("#toks").querySelectorAll("button").forEach((b) => (b.onclick = () => { sel = +b.dataset.j; draw(); }));
      say(`주황 테두리 '${E.piece(r.ids[sel])}' 가 앞을 본 비율입니다. 진할수록 많이 봅니다.\n다른 조각을 누르거나, 층과 갈래를 바꿔 보세요.`);
    };
    const b = button("모델에 넣기", async () => {
      const text = $("#s").value, my = visit;
      if (!text) return say("먼저 글을 써 주세요.");
      b.disabled = true;
      say("계산 중…");
      await think();
      if (my !== visit) return;
      r = run(text);
      sel = r.ids.length - 1;
      $("#pick").hidden = false;
      b.disabled = false;
      draw();
    }, true);
    $("#l").onchange = $("#h").onchange = () => r && draw();
    enter($("#s"), () => b.click());
  },
  items: [
    ["질문 · 명찰 · 노트 (Q · K · V)", `<p>참고를 하려고, 조각마다 숫자 줄을 세 개 따로 만듭니다.</p>
      <table><tr><td><b>Q</b> (Query, 질문)</td><td>"나는 지금 이런 정보를 찾고 있어"</td></tr>
      <tr><td><b>K</b> (Key, 명찰)</td><td>"나는 이런 조각이야"</td></tr>
      <tr><td><b>V</b> (Value, 노트)</td><td>"가져갈 내용은 이거야"</td></tr></table>
      <p>내 질문과 상대의 명찰이 잘 맞으면, 그 상대의 노트를 많이 가져옵니다. 실제 계산은 옆의 <a href="#5/3">계산해 보기</a>에서 합니다.</p>`],
    ["뒤는 왜 못 보나", `<p>학습할 때는 정답(다음 글자)이 바로 뒤에 있습니다. 뒤를 볼 수 있으면 맞히는 게 아니라 베끼게 됩니다. 그래서 뒤쪽은 가립니다. 이것을 <b>마스킹</b>이라고 합니다.</p>`],
    ["갈래(head)가 여러 개인 이유", `<p>비율표 하나로는 한 가지 기준으로밖에 못 봅니다. 그래서 숫자 256개를 8갈래(32개씩)로 나눠, 갈래마다 다른 기준으로 참고합니다. 갈래를 바꿔 보면 서로 다른 곳을 보고 있습니다.</p>
      <p>다만 작은 모델이라, 왜 거기를 보는지 사람 눈에 딱 설명되지 않는 경우가 많습니다.</p>`],
  ],
  sum: "attention = 조각마다 앞 조각을 몇 % 씩 볼지 정해서 그만큼 섞기",
  code: [["코드 보기 — 세 줄을 만들고 attention", "llm-study/llm/model.py · CausalSelfAttention.forward", [
    ["        q = self._split_heads(self.q_proj(x))\n        k = self._split_heads(self.k_proj(x))\n        v = self._split_heads(self.v_proj(x))", "같은 x 에서 질문 · 명찰 · 노트를 만들고 8갈래로 나눕니다"],
    ["        q = apply_rope(q, self.rope_cos, self.rope_sin)\n        k = apply_rope(k, self.rope_cos, self.rope_sin)", "질문과 명찰에 '몇 번째 자리인지' 를 새겨 넣습니다 (RoPE, 10장)"],
    ["        y =  F.scaled_dot_product_attention(q, k, v, is_causal=True)", "점수 → % → 섞기를 한 번에 해 주는 PyTorch 함수. is_causal=True 가 '뒤는 가려라'"],
    ["        y = y.transpose(1, 2).contiguous().view(B, T, C)\n        y = self.o_proj(y)\n        return y", "8갈래를 다시 한 줄로 이어 붙이고, 한 번 섞어서 돌려줍니다"],
  ]]] },

{ name: "계산해 보기",
  head: "attention 은 곱하기 · 나누기 · 비율 · 섞기가 전부다",
  sub: "조각 세 개만 놓고 손으로 계산해 봅니다. 마지막 조각 '고파' 가 앞의 말을 어떻게 가져오는지 보세요. (숫자는 이해하기 쉽게 지어낸 것이고, 칸은 2개만 씁니다. 실제 내 모델은 갈래마다 32칸입니다.)",
  show() {
    const names = ["나는", "배가", "고파"], q = [2, 0];
    const k = [[0, 1], [2, 1], [1, 0]], v = [[10, 0], [0, 10], [5, 5]];
    const score = k.map((x) => q[0] * x[0] + q[1] * x[1]);
    const scaled = score.map((x) => x / Math.SQRT2);
    const p = Array.from(E.softmax(scaled));
    const mix = [0, 1].map((d) => v.reduce((a, x, i) => a + p[i] * x[d], 0));
    let shown = 0;
    const draw = () => {
      const col = (step, text) => (shown >= step ? `<td class="${shown === step ? "on" : ""}">${text}</td>` : "<td></td>");
      stage.innerHTML = `<div>'고파' 의 질문 Q = <b>[${q}]</b></div>
        <table class="mx"><tr><th>보는 대상</th><th>명찰 K</th><th>① 점수</th><th>② ÷√2</th><th>③ 비율</th><th>노트 V</th></tr>
        ${names.map((n, i) => `<tr><th>${n}</th><td>[${k[i]}]</td>${col(1, `${q[0]}×${k[i][0]} + ${q[1]}×${k[i][1]} = ${score[i]}`)}${col(2, scaled[i].toFixed(2))}${col(3, pct(p[i]))}<td>[${v[i]}]</td></tr>`).join("")}</table>
        ${shown >= 4 ? `<div class="mono">④ 새 '고파' = ${names.map((n, i) => `${pct(p[i])} × [${v[i]}]`).join("\n           + ")}\n         = [${mix[0].toFixed(1)}, ${mix[1].toFixed(1)}]</div>` : ""}`;
    };
    const next = (text) => () => { shown++; draw(); say(text); };
    stepper([
      ["① 점수 내기", next("질문과 명찰을 칸끼리 곱해서 더합니다. '배가' 의 명찰이 질문과 가장 잘 맞아 점수가 큽니다.")],
      ["② 크기 줄이기", next("점수를 √(칸 수) 로 나눕니다. 실제처럼 칸이 많으면 점수가 아주 커져서,\n안 나누면 1등에게 거의 전부 쏠리기 때문입니다.")],
      ["③ 비율로 바꾸기", next("전부 합해 100% 가 되게 바꿉니다. 이 계산이 softmax 입니다.")],
      ["④ 노트 섞기", next("비율만큼 노트를 섞습니다. '고파' 의 새 숫자는 대부분 '배가' 에서 왔습니다.")],
    ]);
    draw();
    say("버튼을 눌러 한 줄씩 채워 보세요.");
  },
  items: [
    ["① 점수: 칸끼리 곱해서 더하기", `<p>두 줄이 비슷한 방향이면 값이 커지고, 상관없으면 0 에 가깝습니다. 이 계산을 <b>내적</b>(dot product)이라고 합니다.</p><pre>Q [2, 0] 과 K [2, 1]  →  2×2 + 0×1 = 4   (잘 맞음)
Q [2, 0] 과 K [0, 1]  →  2×0 + 0×1 = 0   (상관없음)</pre>`],
    ["② ③ 왜 나누고, 왜 비율로 바꾸나", `<p>칸이 많으면 점수가 아주 커지고, 그러면 비율이 한 곳에 몰려 다른 것을 못 봅니다. 그래서 먼저 줄입니다.</p><p><b>softmax</b> 는 아무 숫자들을 "전부 0 이상이고 합이 100%" 로 바꾸는 함수입니다. 큰 숫자는 더 큰 몫을 가져갑니다.</p>`],
    ["마스킹은 여기서", `<p>뒤에 있는 조각은 ① 점수를 <b>마이너스 무한대</b>로 바꿔 둡니다. 그러면 ③ 에서 정확히 0% 가 되어 아무것도 못 가져옵니다.</p>`],
  ],
  sum: "점수 → 나누기 → 비율 → 그 비율로 섞기. 이 네 줄이 attention 의 전부",
  code: [["코드 보기 — 직접 짠 attention (4단계)", "llm-study/llm/model.py · manual_attention", [
    ["def manual_attention(q, k, v):", "질문 · 명찰 · 노트를 받습니다"],
    ["    T = q.size(-2)", "조각이 몇 개인지"],
    ["    scores = q @ k.transpose(-2, -1)", "① @ 는 행렬 곱. 모든 질문과 모든 명찰의 점수를 한 번에 냅니다"],
    ["    scores = scores / math.sqrt(q.size(-1))", "② √(칸 수) 로 나누기"],
    ["    mask = torch.tril(torch.ones(T, T, device=q.device))\n    scores = scores.masked_fill(mask == 0, float(\"-inf\"))", "뒤쪽 칸을 마이너스 무한대로 덮기. tril 은 왼쪽 아래 삼각형만 남기는 함수"],
    ["    att = F.softmax(scores, dim=-1)", "③ 비율로"],
    ["    return att @ v", "④ 비율대로 노트 섞기"],
  ]]] },

{ name: "각자 생각",
  head: "참고한 다음에는 혼자 생각한다",
  sub: "attention 이 조각끼리 정보를 섞는 시간이라면, FFN(feed-forward network)은 조각 하나하나가 따로 자기 숫자를 가공하는 시간입니다. 숫자를 넓게 펼쳤다가 다시 모읍니다.",
  show() {
    const row = (n, w, label) => `<div class="node" style="width:${w}%"><b>숫자 ${n}개</b><small>${label}</small></div>`;
    stage.innerHTML = `<div class="stack" style="width:min(100%,560px)">${[row(256, 40, "attention 이 끝난 조각 하나"), row(682, 100, "넓게 펼쳐서 여러 조합을 만들어 봄"), row(256, 40, "필요한 것만 남겨 원래 크기로")].join(down)}</div>`;
    say("'통과시키기'를 눌러 보세요.");
    const notes = ["조각 하나의 숫자 256개가 들어옵니다.", "곱하기와 더하기로 682개로 늘립니다.", "다시 256개로 줄여서 내보냅니다.\n다른 조각과는 아무것도 섞지 않았습니다."];
    const b = button("통과시키기", async () => {
      b.disabled = true;
      if (await light(stage.querySelectorAll(".node"), 1200, (i) => say(notes[i]))) b.disabled = false;
    }, true);
  },
  items: [
    ["회의와 숙제", `<p>attention 은 <b>회의</b>입니다. 서로의 말을 듣고 필요한 것을 가져옵니다.</p><p>FFN 은 회의가 끝나고 <b>각자 자리에서 정리하는 시간</b>입니다. 옆 사람은 보지 않습니다.</p>`],
    ["왜 중간에 구부리는 계산을 넣나", `<p>곱하고 더하기만 두 번 하면, 한 번 한 것과 똑같아집니다. (×2 하고 ×3 하는 것은 ×6 한 번과 같으니까요.) 그래서 사이에 값을 구부리는 함수를 끼웁니다.</p>
      <p>처음(4단계)에는 <b>ReLU</b>(음수는 0 으로)를 썼고, 크기는 128 → 512 → 128 이었습니다. 지금 코드는 <a href="#11/3">10장의 SwiGLU</a>입니다.</p>`],
  ],
  sum: "attention 은 조각끼리 섞고, FFN 은 조각 하나 안에서 가공한다",
  code: [["코드 보기 — FFN", "llm-study/llm/model.py · FeedForward", [
    ["        hidden = int(4 * config.n_embd * 2 / 3)", "펼칠 크기. 256 이면 682"],
    ["        self.gate = nn.Linear(config.n_embd, hidden)\n        self.up = nn.Linear(config.n_embd, hidden)", "256 → 682 로 늘리는 층 두 개. nn.Linear 는 '칸마다 가중치를 곱해 더하는' 계산"],
    ["        self.down = nn.Linear(hidden, config.n_embd)", "682 → 256 으로 줄이는 층"],
    ["        x = silu(self.gate(x)) * self.up(x)\n        x = self.down(x)\n        return x", "두 갈래를 곱한 뒤 줄입니다. 곱하는 이유는 10장에서"],
  ]]] },

{ name: "블록 쌓기",
  head: "'참고 + 생각' 한 묶음을 6층으로 쌓는다",
  sub: "attention 과 FFN 을 묶은 것을 블록이라고 합니다. 중요한 규칙이 하나 있습니다. 블록은 원래 숫자를 버리지 않고, 새로 알아낸 것만 덧붙입니다.",
  show() {
    stage.innerHTML = `<div class="big" id="floor">0층 통과</div><div class="stack">${[
      node("크기 정리 → 앞 말 참고", "attention"), node("＋ 원래 숫자에 더하기", "덧붙이기"),
      node("크기 정리 → 각자 생각", "FFN"), node("＋ 원래 숫자에 더하기", "덧붙이기")].join(down)}</div>`;
    let floor = 0;
    say("'한 층 통과'를 눌러 보세요.");
    const b = button("한 층 통과", async () => {
      b.disabled = true;
      if (!(await light(stage.querySelectorAll(".node"), 550))) return;
      $("#floor").textContent = `${++floor}층 통과`;
      stage.querySelectorAll(".node").forEach((x) => x.classList.remove("on"));
      b.disabled = floor === 6;
      say(floor < 6 ? "같은 모양의 블록을 또 지나갑니다. 단, 층마다 가진 숫자는 서로 다릅니다." : "6층을 모두 지났습니다. 이제 점수를 매길 차례입니다.");
    }, true);
    button("처음부터", () => go(location.hash));
  },
  items: [
    ["덧붙이기 (잔차 연결)", `<p>코드로는 <code>x = x + 부품(x)</code> 입니다. 부품은 "고칠 부분" 만 만들면 되고, 원래 정보는 6층을 지나도 그대로 남아 있습니다.</p>
      <p>글을 지우고 새로 쓰는 게 아니라, 여백에 빨간 펜으로 덧붙이는 것과 같습니다.</p>`],
    ["크기 정리는 왜", `<p>계산을 거듭하면 숫자가 점점 커지거나 작아져서 학습이 불안해집니다. 부품에 넣기 전마다 크기를 비슷하게 맞춰 줍니다. (<a href="#11/1">10장 RMSNorm</a>)</p>`],
    ["왜 여러 층인가", `<p>한 층에서 한 번 참고하고 한 번 생각합니다. 층을 쌓으면 "앞에서 알아낸 것을 바탕으로 다시 참고" 할 수 있어 더 복잡한 관계를 봅니다.</p>
      <p>내 모델 숫자의 약 95% 가 이 블록 6개 안에 있습니다.</p>`],
  ],
  sum: "x = x + 참고(x), x = x + 생각(x) — 이것을 6번",
  code: [["코드 보기 — 블록", "llm-study/llm/model.py · Block", [
    ["    def forward(self, x):", "블록에 들어온 숫자 x"],
    ["        x = x + self.drop(self.attn(self.ln1(x)))", "안에서부터 읽습니다: ln1 로 크기 정리 → attention → (학습 때만 일부 지우기) → 원래 x 에 더하기"],
    ["        x = x + self.drop(self.ffn(self.ln2(x)))", "같은 모양으로 FFN"],
    ["        return x", "들어온 것과 같은 모양으로 나갑니다"],
    ["        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])", "(GPT 쪽) 블록을 6개 만들어 리스트에 담습니다"],
  ]]] },

{ name: "점수 내기",
  head: "마지막에 후보 1,024개마다 점수를 매긴다",
  sub: "블록을 다 지난 숫자 256개를 후보 1,024개의 점수로 바꿉니다. 점수를 비율로 바꾸면 '다음에 올 말의 확률' 이 됩니다.",
  show() {
    stage.innerHTML = `<input id="q" value="배고파" maxlength="30" aria-label="말"><div class="label">모델에게는 '사용자: (말) ↵ 봇:' 모양으로 들어갑니다</div><div id="out" class="bars"></div>`;
    say("'점수 매기기'를 눌러 보세요.");
    let logits;
    button("점수 매기기", async () => {
      const my = visit;
      say("계산 중…");
      await think();
      if (my !== visit) return;
      logits = run(promptOf($("#q").value)).logits;
      const top = E.topk(logits, 6), low = Math.min(...top.map((t) => t.p));
      $("#out").innerHTML = top.map((t) => bar(E.piece(t.id), 0.3 + (0.7 * (t.p - low)) / (top[0].p - low || 1), t.p.toFixed(2) + "점", "blue")).join("");
      conv.disabled = false;
      say("1,024개 중 점수가 높은 여섯 개입니다. 점수는 아직 아무 숫자나 될 수 있습니다.");
    }, true);
    const conv = button("확률로 바꾸기", () => {
      $("#out").innerHTML = probBars(E.softmax(logits));
      say("softmax 를 거치면 1,024개를 전부 더해 100% 가 됩니다.\n점수 차이가 조금만 나도 확률 차이는 크게 벌어집니다.");
    });
    conv.disabled = true;
    $("#q").oninput = () => (conv.disabled = true);
  },
  items: [
    ["점수와 확률", `<p>모델이 바로 내놓는 날것의 점수를 <b>logits</b>(로짓)이라고 합니다. 음수도 있고, 합이 100 도 아닙니다. 사람이 보기 좋게 비율로 바꾼 것이 확률입니다.</p>`],
    ["마지막 자리만 쓴다", `<p>모델은 입력의 <b>자리마다</b> 점수를 냅니다. 학습할 때는 전부 채점에 쓰지만, 대답할 때는 맨 마지막 자리 것만 필요합니다. 그 자리가 "다음에 올 말" 이니까요.</p>`],
    ["여기까지가 모델의 일", `<p>모델은 점수를 내는 데서 끝납니다. 그 점수로 말을 <b>고르는</b> 일은 모델 밖의 코드가 합니다. (<a href="#8/0">7장 글 만들기</a>)</p>`],
  ],
  sum: "숫자 256개 → 점수 1,024개 → softmax → 확률",
  code: [["코드 보기 — 출력층", "llm-study/llm/model.py · GPT", [
    ["        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)", "256칸을 1,024칸(후보 수)으로 바꾸는 층"],
    ["        self.lm_head.weight = self.wte.weight", "그 층의 숫자로 입구의 임베딩 표를 그대로 씁니다 (10장 weight tying)"],
    ["        x = self.ln_f(x)\n        logits = self.lm_head(x)", "크기를 정리하고 점수를 냅니다"],
  ]]] },
];

// ============ 5. 배치 만들기 ============
const sample = () => E.encode(D.sample);
const batchCode = [["코드 보기 — 문제 묶음 뽑기", "llm-study/llm/dataset.py · get_batch", [
  ["def get_batch(split):", "split 은 'train'(학습용) 또는 'val'(검증용)"],
  ['    source = train_data if split == "train" else val_data', "어느 글에서 뽑을지 고릅니다. 글은 이미 번호로 바꿔 둔 상태"],
  ["    ix = torch.randint(len(source) - block_size, (batch_size,))", "무작위 시작 위치 32개. 끝에서 128칸은 남겨 둬야 해서 빼 줍니다"],
  ["    x = torch.stack([source[i : i + block_size] for i in ix])", "위치마다 128칸씩 잘라 32줄로 쌓습니다 → (32, 128)"],
  ["    y = torch.stack([source[i + 1: i + block_size + 1] for i in ix])", "같은 위치에서 한 칸 뒤부터 자른 것이 정답"],
  ["    return x, y", "문제와 정답 묶음"],
]]];
CH[6] = [
{ name: "잘라내기",
  head: "긴 글에서 아무 데나 한 토막을 자른다",
  sub: "학습 글은 41만 자인데, 모델은 한 번에 128조각까지만 봅니다. 그래서 글의 아무 위치나 골라 일정한 길이로 잘라서 넣습니다.",
  show() {
    const ids = sample().slice(0, 60), n = 8;
    stage.innerHTML = `<div class="chips">${ids.map((id) => chip(E.piece(id))).join("")}</div><div class="label">학습 글의 맨 앞부분 (실제 데이터)</div><div class="chips" id="cut"></div>`;
    const all = stage.querySelectorAll(".chips")[0].children;
    button("아무 데나 자르기", () => {
      const p = Math.floor(Math.random() * (ids.length - n));
      [...all].forEach((c, i) => c.classList.toggle("orange", i >= p && i < p + n));
      $("#cut").innerHTML = ids.slice(p, p + n).map((id) => chip(E.piece(id), id, "orange")).join("");
      say(`${p + 1}번째부터 ${n}칸을 잘랐습니다. 이 토막을 x 라고 부릅니다.\n(그림은 8칸, 실제로는 128칸)`);
    }, true);
    say("'아무 데나 자르기'를 눌러 보세요.");
  },
  items: [
    ["왜 통째로 안 넣나", `<p>attention 은 조각끼리 전부 비교하기 때문에, 길이가 두 배면 계산이 네 배가 됩니다. 그래서 한 번에 보는 길이(<code>block_size = 128</code>)를 정해 두었습니다.</p>`],
    ["왜 순서대로가 아니라 아무 데나", `<p>두꺼운 문제집을 앞에서부터만 풀지 않고, 아무 쪽이나 펼쳐 푸는 것과 같습니다. 골고루 연습하게 됩니다.</p>`],
  ],
  sum: "긴 글에서 무작위 위치를 골라 128칸씩 자른다",
  code: batchCode },

{ name: "정답은 한 칸 뒤",
  head: "정답지는 같은 글을 한 칸 밀면 나온다",
  sub: "자른 토막 x 의 각 자리에서 '그다음 조각' 이 정답입니다. 그래서 x 를 한 칸 뒤로 밀어 자른 것 y 가 그대로 정답지가 됩니다.",
  show() {
    const ids = sample().slice(0, 9), x = ids.slice(0, 8), y = ids.slice(1, 9);
    let n = -1;
    const draw = () => {
      const row = (label, a, cls) => `<tr><th>${label}</th>${a.map((id, i) => `<td class="${cls(i)}">${esc(E.piece(id))}</td>`).join("")}</tr>`;
      stage.innerHTML = `<table class="mx">${row("x (문제)", x, (i) => (n >= 0 && i <= n ? "on" : ""))}${row("y (정답)", y, (i) => (i === n ? "on" : ""))}</table>
        ${n >= 0 ? `<div class="mono">보여 준 것: ${esc(E.decode(x.slice(0, n + 1)))}\n맞힐 것  : ${esc(E.piece(y[n]))}</div>` : ""}`;
    };
    const b = button("문제 하나 풀기", () => {
      n = (n + 1) % x.length;
      draw();
      say(`문제 ${n + 1}번 — x 를 ${n + 1}칸까지 보고, 바로 아래 y 를 맞힙니다.${n === 7 ? "\n토막 하나에 문제가 8개 들어 있었습니다." : ""}`);
    }, true);
    draw();
    say("y 는 x 를 한 칸 왼쪽으로 당긴 모양입니다. 버튼을 눌러 보세요.");
  },
  items: [
    ["토막 하나 = 문제 128개", `<p>그림은 8칸이라 문제가 8개지만, 실제 토막은 128칸이라 문제가 128개입니다. 모델은 이걸 <b>한 번에 동시에</b> 풉니다.</p>`],
    ["동시에 풀면 커닝이 되지 않나", `<p>그래서 <a href="#5/2">뒤를 가리는 장치</a>(마스킹)가 있습니다. 3번 문제를 풀 때 모델은 3칸까지만 볼 수 있습니다.</p>`],
  ],
  sum: "y 는 x 를 한 칸 민 것. 따로 정답을 만들지 않는다",
  code: batchCode },

{ name: "묶음으로",
  head: "토막 32개를 한꺼번에 푼다",
  sub: "토막을 하나씩 풀지 않고 32개를 묶어서 한 번에 넣습니다. 이 묶음을 배치(batch)라고 합니다.",
  show() {
    stage.innerHTML = `<div class="stack" id="rows" style="gap:3px"></div><div class="big" id="count">문제 0개</div>`;
    const b = button("묶음 만들기", async () => {
      const my = visit;
      b.disabled = true;
      $("#rows").innerHTML = "";
      for (let i = 1; i <= 32; i++) {
        $("#rows").insertAdjacentHTML("beforeend", `<div class="flow" style="gap:6px"><span class="label" style="width:52px">${i}번</span><span style="display:inline-block;width:220px;height:6px;border-radius:3px;background:var(--blue)"></span></div>`);
        $("#count").textContent = `문제 ${fmt(i * 128)}개`;
        await sleep(50);
        if (my !== visit) return;
      }
      b.disabled = false;
      say("32토막 × 128칸 = 문제 4,096개를 한 번에 풉니다.\n이 모양을 (32, 128) 이라고 씁니다.");
    }, true);
    say("'묶음 만들기'를 눌러 보세요. 줄 하나가 토막 하나입니다.");
  },
  items: [
    ["왜 묶나", `<p>두 가지 이유입니다. <b>빠릅니다</b> — GPU 는 많은 계산을 동시에 하는 데 강합니다. <b>안정적입니다</b> — 토막 하나만 보고 고치면 그 토막에만 맞게 휘둘리는데, 32개의 평균을 보면 덜 흔들립니다.</p>`],
    ["크기 이름 두 개", `<table><tr><td><b>B</b> = batch_size</td><td>토막 몇 개 (32)</td></tr><tr><td><b>T</b> = block_size</td><td>토막 하나의 길이 (128)</td></tr></table>
      <p>코드와 문서에서 <code>(B, T)</code> 라고 쓰면 "B줄 × T칸" 이라는 뜻입니다.</p>`],
  ],
  sum: "(32, 128) 묶음 하나에 문제 4,096개",
  code: batchCode },
];

// ============ 6. 학습 ============
const trainCode = [["코드 보기 — 학습 반복문", "llm-study/llm/train.py · train", [
  ["    for step in range(train_config.max_iters):", "5,000번 반복"],
  ['        xb, yb = get_batch("train")\n        xb, yb = xb.to(device), yb.to(device)', "① 문제 묶음을 뽑아 GPU 로 보냅니다"],
  ["        logits = model(xb)", "② 모델이 풉니다 → 자리마다 점수"],
  ["        B, T, V = logits.shape\n        loss = F.cross_entropy(logits.view(B * T, V), yb.view(B * T))", "③ 채점. view 는 모양만 바꿔서 문제 4,096개를 한 줄로 세웁니다. cross_entropy 가 손실을 계산"],
  ["        optimizer.zero_grad()\n        loss.backward()\n        optimizer.step()", "④ 고치기: 지난 기록 지우고 → 어느 쪽으로 고칠지 계산하고 → 고칩니다"],
]]];
CH[7] = [
{ name: "틀린 정도",
  head: "얼마나 틀렸는지를 숫자 하나로 만든다",
  sub: "고치려면 먼저 얼마나 틀렸는지 알아야 합니다. 이 점수를 손실(loss)이라고 합니다. 정답에 준 확률이 낮을수록 손실이 커집니다. 감점이라고 생각하면 됩니다.",
  show() {
    stage.innerHTML = `<div class="sliders"><label>정답에 준 확률 <input type="range" id="p" min="1" max="100" value="10"> <b id="pv"></b></label></div><div class="label">손실 (감점)</div><div class="big" id="loss" aria-live="polite"></div><div class="bars" id="g"></div>`;
    const update = () => {
      const p = $("#p").value / 100, loss = -Math.log(p);
      $("#pv").textContent = $("#p").value + "%";
      $("#loss").textContent = loss.toFixed(2);
      $("#g").innerHTML = bar("감점", loss / 6.93, loss.toFixed(2), "hot");
      say(p >= 0.9 ? "정답을 거의 확신했습니다. 감점이 거의 없습니다." : p >= 0.3 ? "어느 정도 맞혔습니다." : "정답에 확률을 조금밖에 안 줬습니다. 감점이 큽니다.");
    };
    $("#p").oninput = update;
    [["1% (거의 못 맞힘)", 1], ["50%", 50], ["99% (확신)", 99]].forEach(([label, v]) => button(label, () => { $("#p").value = v; update(); }));
    update();
  },
  items: [
    ["계산은 한 줄", `<p>손실 = −ln(정답에 준 확률). <b>ln</b> 은 자연로그라는 함수인데, 지금은 <b>−ln</b> 을 "확률이 100% 면 0, 0 에 가까워질수록 확 커지는 함수" 로 알면 충분합니다.</p>
      <table><tr><th>정답에 준 확률</th><th>손실</th></tr><tr><td>100%</td><td>0</td></tr><tr><td>50%</td><td>0.69</td></tr><tr><td>10%</td><td>2.30</td></tr><tr><td>1%</td><td>4.61</td></tr></table>`],
    ["학습 전의 손실은 6.9", `<p>아무것도 모르는 모델은 후보 1,024개에 똑같이 1/1024 씩 줍니다. 그때 손실이 −ln(1/1024) ≈ <b>6.93</b> 입니다. 학습이 시작되면 여기서부터 내려갑니다.</p>`],
    ["4,096문제의 평균", `<p>한 묶음의 문제 4,096개에서 각각 감점을 내고 평균한 것이 그 묶음의 손실입니다. 숫자 하나라서 "지난번보다 좋아졌나" 를 바로 알 수 있습니다.</p>`],
  ],
  sum: "손실 = 감점. 정답에 높은 확률을 줄수록 작다",
  code: [trainCode[0]] },

{ name: "내 모델 채점",
  head: "내 모델은 정답에 확률을 얼마나 줄까",
  sub: "대화 하나를 넣고, 답의 각 조각에 모델이 확률을 얼마나 줬는지 실제로 채점합니다. 학습 데이터에 있던 대화와 지어낸 대답을 비교해 보세요.",
  show() {
    stage.innerHTML = `<div class="flow"><input id="q" value="배고파" maxlength="20" aria-label="질문" style="width:180px"><input id="a" value="얼른 맛난 음식 드세요." maxlength="30" aria-label="정답으로 칠 대답" style="width:230px"></div><div class="label">왼쪽: 질문 · 오른쪽: 정답으로 칠 대답</div><div class="bars" id="out"></div>`;
    say("'채점하기'를 눌러 보세요.");
    const grade = async () => {
      const my = visit, q = $("#q").value, a = $("#a").value;
      if (!a.trim()) return say("대답 칸을 채워 주세요.");
      say("계산 중…");
      await think();
      if (my !== visit) return;
      const head = E.encode(promptOf(q)), all = E.encode(`${promptOf(q)} ${a}`).slice(0, C.block_size);
      const s = E.session();
      let logits, total = 0, n = 0, rows = "";
      for (let i = 0; i < all.length; i++) {
        if (i >= head.length) {
          const p = E.softmax(logits)[all[i]];
          total -= Math.log(p); n++;
          rows += bar(E.piece(all[i]), p, pct(p), "blue");
        }
        logits = s.push(all[i]);
      }
      $("#out").innerHTML = rows;
      say(`조각 ${n}개의 평균 손실: ${(total / n).toFixed(2)}`);
    };
    button("채점하기", grade, true);
    button("엉뚱한 대답으로 바꿔 보기", () => { $("#a").value = "자동차가 파랗다."; grade(); });
  },
  items: [
    ["무엇을 보면 되나", `<p>막대는 "그 자리에서 정답 조각에 준 확률" 입니다. 대화에서 자주 본 흐름이면 막대가 길고, 엉뚱한 대답이면 거의 보이지 않습니다. 평균 손실도 훨씬 커집니다.</p><p>� 로 보이는 줄은, 한글 한 글자가 여러 조각으로 나뉜 것 중 하나입니다. (<a href="#10/1">9장 바이트</a>)</p>`],
    ["학습은 이 막대를 키우는 일", `<p>학습이란 결국, 교재의 실제 다음 조각에 해당하는 막대가 길어지도록 숫자 500만 개를 조금씩 움직이는 것입니다. 어떻게 움직일지는 옆 섹션에서.</p>`],
  ],
  sum: "교재에 있는 흐름일수록 확률이 높고 손실이 낮다" },

{ name: "숫자 고치기",
  head: "손실이 줄어드는 쪽으로 숫자를 조금 옮긴다",
  sub: "모델 안의 숫자 하나를 다이얼이라고 생각해 보세요. 다이얼을 어느 쪽으로 돌려야 손실이 줄어드는지 알면, 그쪽으로 조금 돌리면 됩니다. 파란 곡선이 손실, 주황 점이 지금 다이얼 위치입니다.",
  show() {
    const loss = (w) => (w - 3) ** 2 / 5 + 0.4, slope = (w) => (2 * (w - 3)) / 5;
    let w = -1, n = 0;
    const draw = () => {
      const X = (v) => 40 + ((v + 3) / 12) * 520, Y = (v) => 210 - (Math.min(v, 8) / 8) * 195;
      const curve = Array.from({ length: 121 }, (_, i) => -3 + i / 10).map((v) => `${X(v)},${Y(loss(v))}`).join(" ");
      const inside = Math.max(-3, Math.min(9, w));
      const tan = [inside - 1.2, inside + 1.2].map((v) => `${X(v)},${Y(loss(inside) + slope(inside) * (v - inside))}`).join(" ");
      stage.innerHTML = `<div class="chart"><svg viewBox="0 0 600 240" width="100%" role="img" aria-label="손실 곡선 위의 점"><polyline fill="none" stroke="#0075de" stroke-width="3" points="${curve}"/><polyline fill="none" stroke="#5d5b54" stroke-dasharray="5" stroke-width="2" points="${tan}"/><circle cx="${X(inside)}" cy="${Y(loss(inside))}" r="9" fill="#dd5b00"/><text x="250" y="235">다이얼의 값 →</text><text x="4" y="16">손실 ↑</text></svg></div><div class="mono">다이얼 ${w.toFixed(2)} · 손실 ${loss(w).toFixed(2)} · 기울기 ${slope(w).toFixed(2)} · ${n}걸음</div>`;
    };
    const move = (rate, text) => () => {
      const before = loss(w);
      w -= rate * slope(w);
      n++;
      draw();
      say(text(loss(w) < before));
    };
    button("한 걸음 고치기", move(1, () => (Math.abs(w - 3) < 0.05 ? "바닥에 거의 도착했습니다. 기울기가 0 에 가까워 더 안 움직입니다." : "기울기의 반대 방향으로 옮겼습니다. 손실이 줄었습니다.")), true);
    button("너무 크게 한 걸음", move(5.6, (better) => (better ? "크게 갔는데 운 좋게 줄었습니다." : "너무 멀리 가서 반대편으로 넘어갔고, 손실이 오히려 커졌습니다.")));
    button("처음부터", () => go(location.hash));
    draw();
    say("점선이 '기울기' 입니다. 점선이 내려가는 쪽으로 가야 합니다.");
  },
  items: [
    ["기울기 = 어느 쪽이 내리막인가", `<p><b>기울기</b>(gradient)는 "이 다이얼을 살짝 올리면 손실이 커지나, 작아지나, 얼마나" 를 나타내는 숫자입니다. 안개 낀 산에서 발밑의 경사만 보고 내려가는 것과 같습니다.</p>`],
    ["다이얼이 500만 개", `<p>그림은 다이얼 하나지만 실제로는 4,997,880개입니다. <code>loss.backward()</code> 한 줄이 <b>모든 다이얼의 기울기를 한 번에</b> 계산해 주고, <code>optimizer.step()</code> 이 전부를 조금씩 돌립니다.</p>`],
    ["보폭 = 학습률", `<p>한 번에 얼마나 크게 옮길지를 <b>학습률</b>(learning rate)이라고 합니다. 너무 크면 바닥을 지나쳐 버리고, 너무 작으면 한참 걸립니다. 내 값은 0.0003 입니다.</p>
      <p>고치는 도구는 <b>AdamW</b> 라는 것을 씁니다. 다이얼마다 보폭을 알아서 조절해 줍니다.</p>`],
  ],
  sum: "backward 로 내리막 방향을 구하고, step 으로 한 걸음 내려간다",
  code: [["코드 보기 — 고치는 세 줄", "llm-study/llm/train.py", [
    ["optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate)", "'고칠 숫자 목록' 과 '보폭' 을 넘겨 고치는 도구를 만들어 둡니다"],
    ["        optimizer.zero_grad()", "지난번에 구한 기울기를 지웁니다. 안 지우면 계속 쌓입니다"],
    ["        loss.backward()", "손실에서 거꾸로 따라가며 모든 숫자의 기울기를 구합니다"],
    ["        optimizer.step()", "기울기를 보고 모든 숫자를 한 걸음 옮깁니다"],
  ]]] },

{ name: "한 바퀴",
  head: "풀고, 채점하고, 고친다. 이걸 5,000번",
  sub: "지금까지 본 것들을 이으면 학습이 됩니다. 한 바퀴는 네 단계이고, 한 바퀴 돌 때마다 모델이 아주 조금 나아집니다.",
  show() {
    stage.innerHTML = `<div class="big" id="turn">0바퀴</div><div class="stack">${[
      node("① 문제 묶음 뽑기", "get_batch"), node("② 모델이 풀기", "model(x)"), node("③ 채점하기", "손실 계산"), node("④ 숫자 고치기", "backward → step")].join(down)}</div>`;
    let turn = 0;
    const notes = ["글에서 아무 데나 32토막을 뽑습니다.", "모델이 자리마다 다음 조각의 점수를 냅니다.", "정답과 비교해 손실을 구합니다.", "손실이 줄어드는 쪽으로 숫자를 조금 옮깁니다."];
    const b = button("한 바퀴 돌리기", async () => {
      b.disabled = true;
      if (!(await light(stage.querySelectorAll(".node"), 900, (i) => say(notes[i])))) return;
      $("#turn").textContent = `${++turn}바퀴`;
      b.disabled = false;
      say("한 바퀴 끝. 실제 학습은 이걸 5,000바퀴 돌립니다.");
    }, true);
    say("'한 바퀴 돌리기'를 눌러 보세요.");
  },
  items: [
    ["시험공부와 똑같다", `<p>문제를 풀고 → 채점하고 → 틀린 이유를 보고 풀이법을 고칩니다. 같은 문제집을 매번 다른 쪽을 펴서 5,000번 하는 셈입니다.</p>`],
    ["얼마나 걸리나", `<p>내 최종 모델은 RTX 3060 으로 5,000바퀴에 약 7분입니다. 처음 연습용 작은 모델은 3,000바퀴에 40초였습니다.</p>`],
    ["다 끝나면 파일로 저장", `<p>학습 결과는 결국 <b>숫자 500만 개</b>입니다. 이걸 파일에 저장해 두면 다음부터는 학습 없이 불러와 쓸 수 있습니다. 이 페이지의 모델도 그 파일에서 가져온 것입니다.</p>`],
  ],
  sum: "문제 뽑기 → 풀기 → 채점 → 고치기, 5,000번",
  code: trainCode },

{ name: "실제 기록",
  head: "내 모델이 실제로 배운 과정",
  sub: "최종 모델을 학습할 때 중간중간 시험을 본 기록입니다. 파란 선은 공부한 글로 본 시험, 주황 선은 처음 보는 글로 본 시험입니다.",
  show() {
    const h = D.logs.tying, last = h[h.length - 1].step;
    const series = [
      { name: "학습용 (공부한 글)", color: "#0075de", points: h.map((d) => [d.step, d.train]) },
      { name: "검증용 (처음 보는 글)", color: "#dd5b00", points: h.map((d) => [d.step, d.val]) },
    ];
    stage.innerHTML = `<div id="g">${chart(series, 0)}</div>`;
    const b = button("학습 과정 재생", async () => {
      const my = visit;
      b.disabled = true;
      for (const d of h) {
        $("#g").innerHTML = chart(series, d.step);
        say(`${fmt(d.step)}번째 · 학습용 ${d.train.toFixed(2)} · 검증용 ${d.val.toFixed(2)}`);
        await sleep(220);
        if (my !== visit) return;
      }
      b.disabled = false;
      const best = h.reduce((a, d) => (d.val < a.val ? d : a));
      say(`${fmt(last)}번째까지 왔습니다. 검증용이 가장 낮았던 곳은 ${fmt(best.step)}번째(${best.val.toFixed(2)})이고,\n그때의 모델을 저장했습니다.`);
    }, true);
    say("'학습 과정 재생'을 눌러 보세요.");
  },
  items: [
    ["선이 두 개인 이유", `<p>공부한 문제만 다시 풀면 점수가 좋게 나오는 게 당연합니다. 그래서 학습에 <b>한 번도 쓰지 않은 글</b>(검증용)로도 시험을 봅니다. 이 점수가 진짜 실력입니다.</p>
      <p>중간부터 주황 선이 다시 올라가는 것은 모델이 교재를 외우기 시작했기 때문입니다. (<a href="#9/2">8장 · 외우기</a>)</p>`],
    ["처음엔 빠르게, 나중엔 천천히", `<p>처음에는 "한글 다음엔 한글이 온다" 같은 쉬운 규칙만 알아도 손실이 뚝 떨어집니다. 남는 것은 점점 어려운 것들이라 갈수록 느려집니다.</p>`],
    ["이 그래프의 숫자", `<p>여기 손실은 <b>조각(토큰) 하나당</b> 값입니다. 다른 장에 나오는 1.66 같은 숫자는 토크나이저가 다른 모델끼리 비교하려고 <b>글자 하나당</b>으로 바꾼 값이라 크기가 다릅니다.</p>`],
  ],
  sum: "검증 손실이 가장 낮았을 때의 모델을 저장한다",
  code: [["코드 보기 — 중간 점검과 저장", "llm-study/llm/train.py · train", [
    ["        if step % train_config.eval_interval == 0:", "300번마다 (% 는 나머지)"],
    ["            losses = estimate_loss()", "학습용과 검증용 손실을 재 봅니다"],
    ['            if losses["val"] < best_val:\n                best_val = losses["val"]\n                save_model()', "검증 손실이 지금까지 중 가장 낮으면 그 모델을 파일로 저장"],
  ]]] },
];

// ============ 7. 글 만들기 ============
const generateCode = [["코드 보기 — 한 조각씩 뽑는 반복", "llm-study/llm/generate.py · generate", [
  ["    for _ in range(max_new_tokens):", "최대 길이만큼 반복. _ 는 '횟수만 필요하다' 는 표시"],
  ["        idx_cond = idx[:, -model_config.block_size:]", "모델이 볼 수 있는 최근 128조각만"],
  ["        logits = model(idx_cond)\n        last = logits[:, -1, :]", "모델에 넣고, 맨 마지막 자리의 점수만 꺼냅니다"],
  ["        last = last / temperature", "온도로 나누기 (11장)"],
  ["        probs = F.softmax(last, dim=-1)", "점수를 확률로"],
  ["        next_idx = torch.multinomial(probs, num_samples=1)", "확률대로 하나 뽑기"],
  ["        idx = torch.cat((idx, next_idx), dim=1)", "뽑은 것을 뒤에 이어 붙이기"],
  ["        if next_idx.item() == stop_idx:\n            break", "줄바꿈이 뽑혔으면 반복 끝"],
]]];
CH[8] = [
{ name: "하나씩 뽑기",
  head: "한 조각 뽑아 붙이고, 다시 묻는다",
  sub: "모델은 '다음 조각의 점수' 만 냅니다. 문장을 통째로 만들어 주지 않습니다. 그래서 하나 뽑아 뒤에 붙이고, 길어진 글을 다시 모델에 넣는 일을 되풀이합니다.",
  show() {
    stage.innerHTML = `<input id="q" value="배고파" maxlength="30" aria-label="말 걸기"><div class="mono" id="text">'시작'을 누르세요</div><div id="prob" class="bars"></div>`;
    say("'시작'을 누른 뒤 '하나 뽑기'를 눌러 보세요.");
    const stop = E.encode("\n")[0];
    let r, logits, out, prompt;
    const enable = (on) => (one.disabled = all.disabled = !on);
    button("시작", async () => {
      const my = visit;
      enable(false);
      say("계산 중…");
      await think();
      if (my !== visit) return;
      prompt = promptOf($("#q").value);
      r = run(prompt);
      logits = r.logits;
      out = [];
      $("#text").textContent = prompt;
      $("#prob").innerHTML = probBars(E.softmax(logits, 0.5));
      enable(true);
      say("'봇:' 다음에 올 조각의 확률입니다. '하나 뽑기'를 누르세요.");
    }, true);
    const step = () => {
      const probs = E.softmax(logits, 0.5), id = E.sample(probs);
      $("#prob").innerHTML = probBars(probs, id);
      if (id === stop) {
        enable(false);
        say("줄바꿈(↵)이 뽑혔습니다. 대답이 끝난 것으로 봅니다.");
        return false;
      }
      out.push(id);
      $("#text").textContent = prompt + E.decode(out);
      if (out.length >= 40 || r.s.length >= C.block_size) {
        enable(false);
        say("정해 둔 최대 길이에 닿아 멈췄습니다.");
        return false;
      }
      logits = r.s.push(id);
      say(`주황 막대 '${E.piece(id)}' 가 뽑혀서 뒤에 붙었습니다.`);
      return true;
    };
    const one = button("하나 뽑기", step);
    const all = button("끝까지 뽑기", async () => {
      const my = visit;
      enable(false);
      while (step()) {
        await sleep(350);
        if (my !== visit) return;
      }
    });
    enable(false);
    $("#q").oninput = () => enable(false);
  },
  items: [
    ["학습 때와 뭐가 다른가", `<table><tr><th></th><th>학습</th><th>글 만들기</th></tr><tr><td>정답</td><td>있음</td><td>없음</td></tr><tr><td>모델의 숫자</td><td>고침</td><td>그대로</td></tr><tr><td>하는 일</td><td>채점하고 고치기</td><td>뽑아서 붙이기</td></tr></table>`],
    ["키보드 추천 단어", `<p>스마트폰에서 추천 단어를 계속 누르면 문장이 만들어지는 것과 똑같습니다. 앞에서 고른 단어에 따라 다음 추천이 달라지듯, 뽑은 조각이 다음 점수에 영향을 줍니다.</p>`],
    ["� 가 보이는 이유", `<p>한글 한 글자가 조각 두세 개로 나뉘어 있을 때가 있습니다. 첫 조각만 뽑힌 순간에는 글자가 아직 완성되지 않아 � 로 보이다가, 나머지가 붙으면 글자가 됩니다. (<a href="#10/1">9장 바이트</a>)</p>`],
  ],
  sum: "대화 = 다음 조각 뽑기의 반복",
  code: generateCode },

{ name: "확률대로 뽑기",
  head: "1등만 고르지 않고 제비뽑기를 한다",
  sub: "항상 1등을 고르면 같은 말에 늘 똑같이 대답합니다. 그래서 확률만큼의 제비를 넣은 통에서 하나를 뽑습니다. 이것을 샘플링(sampling)이라고 합니다.",
  show() {
    stage.innerHTML = `<div class="label">'배고파' 에 대답할 때, 첫 조각 후보</div><div id="out" class="bars"></div>`;
    say("버튼을 눌러 비교해 보세요.");
    let probs;
    const need = () => probs || (probs = E.softmax(run(promptOf("배고파")).logits, 0.5));
    const counts = (pick) => {
      const n = new Map();
      for (let i = 0; i < 100; i++) { const id = pick(); n.set(id, (n.get(id) || 0) + 1); }
      const top = [...n].sort((a, b) => b[1] - a[1]).slice(0, 8);
      $("#out").innerHTML = top.map(([id, c]) => bar(E.piece(id), c / top[0][1], c + "번", "hot")).join("");
      return n.size;
    };
    button("확률 보기", () => { $("#out").innerHTML = probBars(need(), -1, 8); say("파란 막대는 모델이 준 확률입니다."); });
    button("제비뽑기 100번", () => { const p = need(), kinds = counts(() => E.sample(p)); say(`100번 뽑았더니 ${kinds}가지가 나왔습니다.\n확률이 높은 것이 자주 나오지만, 낮은 것도 가끔 나옵니다.`); }, true);
    button("1등만 100번", () => { const top = E.topk(need(), 1)[0].id; counts(() => top); say("100번 모두 같은 조각입니다. 대답이 늘 똑같아집니다."); });
  },
  items: [
    ["확률 30% 라는 뜻", `<p>10번 뽑으면 약 3번 나온다는 뜻입니다. 매번 정확히 3번은 아니고, 많이 뽑을수록 30% 에 가까워집니다.</p>`],
    ["어느 쪽이 좋을까", `<p>1등만 고르면 안정적이지만 재미가 없고, 같은 말을 반복하기 쉽습니다. 제비뽑기는 다양하지만 가끔 이상한 것이 뽑힙니다. 그 사이를 조절하는 손잡이가 <a href="#12/0">11장의 온도</a>입니다.</p>`],
  ],
  sum: "확률대로 뽑기 때문에 같은 말에도 대답이 달라진다",
  code: [["코드 보기 — 뽑는 두 줄", "llm-study/llm/generate.py · generate", [
    ["        probs = F.softmax(last, dim=-1)", "점수를 확률로 바꾸고"],
    ["        next_idx = torch.multinomial(probs, num_samples=1)", "multinomial = 확률대로 제비뽑기. num_samples=1 은 하나만"],
  ]]] },

{ name: "언제 멈추나",
  head: "첫 줄바꿈에서 자른다",
  sub: "모델은 대답이 끝나도 스스로 멈추지 않습니다. 교재처럼 다음 '사용자:' 줄까지 계속 지어냅니다. 그래서 코드가 끝을 정해 줘야 합니다.",
  show() {
    const prompt = promptOf("배고파");
    stage.innerHTML = `<div class="mono" id="text">${esc(prompt)}</div>`;
    say("'멈추지 않고 이어 쓰게 하기'를 눌러 보세요.");
    let full;
    button("멈추지 않고 이어 쓰게 하기", async () => {
      const my = visit;
      cut.disabled = true;
      say("계산 중…");
      await think();
      if (my !== visit) return;
      const r = run(prompt), out = [];
      let logits = r.logits;
      while (out.length < 50 && r.s.length < C.block_size) {
        const id = E.sample(E.softmax(logits, 0.5));
        out.push(id);
        logits = r.s.push(id);
      }
      full = E.decode(out);
      $("#text").innerHTML = esc(prompt) + esc(full).replace(/\n/g, '<span class="hl">↵</span>\n');
      cut.disabled = false;
      say("대답 뒤에 사용자의 말까지 자기가 지어냅니다.\n교재에서 본 모양을 그대로 이어 가는 것입니다.");
    }, true);
    const cut = button("첫 줄바꿈에서 자르기", () => {
      const first = full.split("\n")[0].trim();
      $("#text").innerHTML = `${esc(prompt)} <span class="tk">${esc(first)}</span>`;
      say("초록색 부분만 대답으로 보여 줍니다.\n실제 코드는 줄바꿈이 뽑히는 순간 계산도 멈춥니다.");
    });
    cut.disabled = true;
  },
  items: [
    ["왜 줄바꿈이 끝 표시인가", `<p>교재에서 봇의 대답은 항상 <b>한 줄</b>이었습니다. 그러니 줄바꿈이 나왔다는 것은 대답이 끝났다는 뜻입니다.</p>`],
    ["그 밖의 안전장치", `<ul><li>줄바꿈이 안 나와도 최대 60조각에서 멈춥니다</li><li>모델은 최근 128조각만 볼 수 있어서, 넘으면 앞을 잘라 넣습니다</li></ul>`],
    ["이전 대화는 기억하지 못한다", `<p>말을 걸 때마다 <code>사용자: … 봇:</code> 을 새로 만들어 넣습니다. 그래서 방금 한 대화를 모릅니다.</p>`],
  ],
  sum: "'사용자: 말 ↵ 봇:' 으로 시작시키고, 첫 줄바꿈에서 끊는다",
  code: [["코드 보기 — 말을 받아 대답 한 줄 돌려주기", "llm-study/llm/generate.py · reply", [
    ['    prompt = f"사용자: {text}\\n봇:"', "교재와 같은 모양으로 감쌉니다"],
    ["    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)", "글 → 번호 → 텐서. [ ] 로 한 번 더 감싼 것은 '문장 1개짜리 묶음' 이라는 뜻"],
    ['    out = generate(model, idx, max_new_tokens, stop_idx=encode("\\n")[0], temperature=temperature)', "줄바꿈 번호를 '멈춤 신호' 로 알려 주고 생성"],
    ["    new_text = decode(out[0].tolist())[len(prompt):]", "번호를 글로 되돌리고, 내가 넣은 앞부분은 잘라 냅니다"],
    ['    answer = new_text.split("\\n")[0]\n    return answer.strip()', "첫 줄만 남기고 앞뒤 공백을 지웁니다"],
  ]]] },
];

})();
