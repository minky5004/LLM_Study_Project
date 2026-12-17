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
  sub: "모델에 글을 넣으면, 다음에 올 수 있는 조각 1,024개마다 '이것이 올 것 같다' 는 점수가 나옵니다. 그 사이에 벌어지는 일을 다섯 단계로 봅니다. 여기부터는 11장까지 마친 최종 모델입니다.",
  show() {
    stage.innerHTML = `<input id="s" value="심심해" maxlength="30" aria-label="모델에게 할 말"><div class="label">학습 때와 같은 모양 '사용자: (내 말) ↵ 봇:' 으로 감싸서 넣습니다</div><div class="stack">${[
      node("① 글 → 번호", "토크나이저"), node("② 번호 → 숫자 줄", "조각마다 숫자 256개 (임베딩)"), node("③ 블록 × 6층", "앞 조각 참고하기 + 혼자 정리하기"),
      node("④ 숫자 크기 맞추기", "너무 크거나 작지 않게"), node("⑤ 점수 내기", "다음에 올 후보 1,024개마다")].join(down)}</div>`;
    const lit = (i, text) => { stage.querySelectorAll(".node").forEach((x, j) => x.classList.toggle("on", j === i)); say(text); };
    let T = 0;
    stepper([
      ["① 글 → 번호", () => {
        const input = $("#s");
        input.value ||= "심심해";
        input.disabled = true;
        const ids = E.encode(promptOf(input.value));
        T = ids.length;
        lit(0, `'사용자: ${input.value} ↵ 봇:' 이 조각 ${T}개, 번호 ${T}개가 됩니다.\n${ids.map((id) => `${E.piece(id)}(${id})`).join(" · ")}`);
      }],
      ["② 번호 → 숫자 줄", () => lit(1, `번호 ${T}개가 저마다 숫자 256개짜리 줄로 바뀝니다.\n줄 ${T}개 × 256칸, 이 모양을 (${T}, 256) 이라고 씁니다.`)],
      ["③ 블록 6층 지나기", () => lit(2, `블록을 여섯 번 지나며 숫자의 값이 바뀝니다. 앞의 조각을 참고한 내용이 더해집니다.\n줄의 수와 길이는 (${T}, 256) 그대로입니다.`)],
      ["④ 숫자 크기 맞추기", () => lit(3, `숫자가 너무 크거나 작지 않게 맞춥니다. 모양은 (${T}, 256) 그대로입니다.`)],
      ["⑤ 점수 내기", () => lit(4, `줄마다 후보 1,024개의 점수가 나옵니다. 모양은 (${T}, 1024) 입니다.\n다음에 올 조각은 맨 마지막 조각(':')의 자리에서 나온 점수를 보고 정합니다.`)],
    ]);
    say("버튼을 누를 때마다 한 단계씩, 글이 모델 안에서 무엇으로 바뀌는지 보여 줍니다.");
  },
  items: [
    ["3장의 글자 1,244종은 어디 갔나", `<p>3장에서는 글자 하나가 토큰 하나였습니다. 나중에 <a href="#10/0">9장</a>에서, 자주 붙어 다니는 것을 한 덩어리로 묶는 방식으로 바꿨습니다. 그렇게 만든 조각이 1,024종입니다. <b>조각 하나에 번호 하나</b>라는 점은 똑같으니, 지금은 "글자 대신 조각" 으로만 알면 충분합니다.</p>
      <p>코드에도 <a href="#11/0">10장</a>에서 바꿔 끼운 부품(RMSNorm, RoPE, SwiGLU)이 이미 들어 있습니다. 낯선 이름이 나오면 건너뛰고 10장에서 다시 보면 됩니다.</p>`],
    ["회의로 비유하면", `<p>글의 조각들이 회의에 모였다고 해 봅시다. 조각마다 <b>메모장 한 장</b>을 들고 있습니다. 메모장에는 숫자를 256개 적을 수 있습니다.</p>
      <ol><li>앞에 앉은 조각들의 메모를 보고, 필요한 내용을 내 메모장에 덧붙입니다. (앞 말 참고)</li>
      <li>혼자서 내 메모를 정리합니다. (각자 생각)</li>
      <li>이 두 가지를 여섯 번 되풀이합니다. (블록 쌓기)</li>
      <li>맨 마지막 조각의 메모를 보고, 다음에 올 조각에 점수를 매깁니다. (점수 내기)</li></ol>
      <p>위쪽 탭이 이 순서 그대로입니다. 이 장에서는 이 비유를 끝까지 씁니다.</p>`],
    ["(5, 256) 같은 괄호는 뭐야", `<p>숫자를 표처럼 줄지어 놓은 덩어리를 <b>텐서</b>(tensor)라고 합니다. 줄이 몇 개고 한 줄에 숫자가 몇 개인지를 <b>shape</b>(모양)이라고 부릅니다. <code>(5, 256)</code> 은 "숫자 256개짜리 줄이 5개", 비유로 치면 "메모장 5장" 입니다.</p>
      <p>②~④ 에서 모양이 계속 같다는 것이 중요합니다. 블록에서 나온 것을 그대로 다음 블록에 넣을 수 있어서, 블록을 몇 층이든 이어 붙일 수 있습니다.</p>`],
    ["처음에는 전부 엉터리", `<p>막 만든 모델의 파라미터 500만 개는 전부 무작위입니다. 메모를 주고받는 방법만 있고, 무엇을 적어야 할지는 모르는 상태입니다. <a href="#7/0">6장 학습</a>을 거쳐야 "안녕" 다음에 "하" 의 점수가 커집니다.</p>`],
  ],
  sum: "번호 → 숫자 줄 → 블록 6번 → 조각마다 점수",
  code: [["코드 보기 — 위 그림이 그대로 코드", "llm-study/llm/model.py · GPT.forward", [
    ["    def forward(self, idx):", "idx 는 번호 덩어리. 그림의 ① 을 받아 옵니다"],
    ["        tok_emb = self.wte(idx)", "② 번호마다 숫자 줄을 표에서 찾아옵니다"],
    ["        x = tok_emb\n        x = self.drop(x)", "x 라는 이름으로 계속 다듬어 갑니다. drop 은 학습 때만 일부를 지우는 장치"],
    ["        for block in self.blocks:\n            x = block(x)", "③ 블록 6개를 차례로 통과"],
    ["        x = self.ln_f(x)", "④ 숫자 크기 맞추기 (RMSNorm, 10장)"],
    ["        logits = self.lm_head(x)\n        return logits", "⑤ 줄마다 후보 1,024개의 점수를 냅니다. 이 점수를 logits 라고 부릅니다"],
  ]]] },

{ name: "숫자 줄로",
  head: "번호 하나를 숫자 256개로 바꾼다",
  sub: "553번이라는 번호만 보고는 그것이 '친구' 라는 것도, 어떤 말인지도 알 수 없습니다. 그래서 모델은 조각마다 숫자 256개를 적은 메모를 하나씩 갖고 있다가, 번호가 들어오면 그 메모를 꺼냅니다. 이것을 임베딩(embedding)이라고 합니다.",
  show() {
    stage.innerHTML = `<div class="label">아래에서 조각 하나를 골라 보세요</div>`;
    say("내 모델이 그 조각에 대해 갖고 있는 실제 숫자 256개를 보여 줍니다.");
    ["사용자", " 사랑", " 친구", " 너무", "?"].forEach((word) => {
      const id = E.encode(word)[0];
      button(E.piece(id), () => {
        const v = E.embed(id), max = Math.max(...v.map(Math.abs));
        const color = (x) => (x > 0 ? `rgba(0,117,222,${x / max})` : `rgba(221,91,0,${-x / max})`);
        stage.innerHTML = `<div class="flow">${chip(E.piece(id), id + "번", "orange")}<span class="arrow">→ 숫자 256개</span></div>
          <div class="strip">${Array.from(v, (x) => `<i style="background:${color(x)}" title="${x.toFixed(3)}"></i>`).join("")}</div>
          <div class="mono">[ ${Array.from(v.slice(0, 6), (x) => x.toFixed(3)).join(", ")}, … ]</div>`;
        say("칸 하나가 숫자 하나입니다. 파랑은 +, 주황은 −, 진할수록 0 에서 멉니다.\n조각마다 무늬가 다릅니다. 다른 것도 눌러 비교해 보세요.");
      });
    });
  },
  items: [
    ["왜 번호 하나로는 안 되나", `<p>'␣친구' 는 553번이고, 바로 앞 552번은 '면', 바로 뒤 554번은 '한테' 입니다. 번호는 이웃인데 뜻은 아무 상관이 없습니다.</p>
      <p>숫자가 256개 있으면 사정이 달라집니다. 사람을 이름표 하나가 아니라 키 · 나이 · 몸무게로 적어 두면 누가 누구와 비슷한지 비교할 수 있는 것과 같습니다.</p>`],
    ["정말 비슷한 말끼리 비슷할까", `<p>내 모델에서 '␣친구' 와 가장 비슷한 줄을 가진 조각을 찾아보니 <b>'␣남자', '␣혼자', '␣여자'</b> 였습니다. '␣너무' 와는 '␣자꾸', '␣왜' 가 비슷했습니다. 사람이 알려 준 것이 아니라, 대화를 읽으며 저절로 그렇게 됐습니다.</p>
      <p>다만 256칸의 각 칸에 "나이" 같은 이름표가 붙어 있지는 않습니다. 칸 하나하나가 무슨 뜻인지는 사람도 모릅니다.</p>`],
    ["이 숫자는 누가 정했나", `<p>사람이 정하지 않았습니다. 처음에는 무작위 숫자였고, 학습하는 동안 조금씩 고쳐졌습니다.</p>
      <p>모두 모으면 큰 표 하나입니다. <b>세로가 조각 1,024종, 가로가 숫자 256칸</b>, 합해서 262,144개입니다. 파이썬으로 치면 "번호를 넣으면 숫자 리스트가 나오는 큰 리스트" 입니다.</p>`],
    ["순서는 어떻게 알까", `<p>"안 먹고 자" 와 "먹고 안 자" 는 낱말은 같고 순서만 다른데 뜻이 다릅니다. 그런데 이 표는 조각이 어디에 있든 똑같은 줄을 꺼내 주기 때문에, 몇 번째로 나온 말인지는 알 수 없습니다.</p>
      <p>그래서 순서는 따로 알려 줍니다. 그 방법(RoPE)은 <a href="#11/2">10장</a>에서 봅니다.</p>`],
  ],
  sum: "임베딩 = 번호를 넣으면 숫자 줄이 나오는 표",
  code: [["코드 보기 — 표 만들기와 꺼내기", "llm-study/llm/model.py · GPT", [
    ["        self.wte = nn.Embedding(config.vocab_size, config.n_embd)", "세로 1,024줄(조각 종류) × 가로 256칸(숫자 줄 길이)짜리 표를 만듭니다"],
    ["        tok_emb = self.wte(idx)", "번호들을 넣으면 해당하는 줄들이 나옵니다"],
  ]]] },

{ name: "앞 말 참고",
  head: "다음 말을 맞히려면 앞의 말을 봐야 한다",
  sub: "'배' 한 글자만 보면 먹는 배인지 내 몸의 배인지 알 수 없습니다. 사람은 앞의 말을 보고 압니다. 모델도 조각마다 앞의 조각들을 되돌아보며 '이건 40%, 저건 5%' 처럼 얼마나 참고할지 정합니다. 이것이 attention(어텐션, '주목')입니다.",
  show() {
    stage.innerHTML = `<input id="s" value="사용자: 오늘 친구 너무 좋아" maxlength="30" aria-label="모델에 넣을 글">
      <div class="flow" id="pick" hidden><label>몇 번째 층 <select id="l">${[1, 2, 3, 4, 5, 6].map((i) => `<option value="${i - 1}">${i}층</option>`).join("")}</select></label>
      <label>어느 갈래 <select id="h"><option value="-1">8갈래 평균</option>${[1, 2, 3, 4, 5, 6, 7, 8].map((i) => `<option value="${i - 1}">${i}번</option>`).join("")}</select></label></div>
      <div class="chips" id="toks"></div>`;
    say("'모델에 넣기'를 누르면, 조각마다 앞의 조각들을 얼마나 참고하는지 실제 값을 보여 줍니다.");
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
      say(`주황 테두리 '${E.piece(r.ids[sel])}' 가 자기와 앞의 조각들을 얼마나 참고했는지입니다. 모두 더하면 100% 입니다.\n다른 조각을 누르거나, 층과 갈래를 바꿔 보세요.`);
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
    ["누구를 참고할지 어떻게 정하나 (Q · K · V)", `<p>"나는 배가 고파" 에서 '고파' 차례라고 해 봅시다. 조각들은 저마다 자기 메모로 쪽지를 세 장씩 만들어 둡니다.</p>
      <table><tr><th>쪽지</th><th>하는 일</th><th>말로 하면</th></tr>
      <tr><td><b>Q</b> 질문 (Query)</td><td>내가 찾는 것</td><td>'고파': "무엇이 고프다는 거지?"</td></tr>
      <tr><td><b>K</b> 명찰 (Key)</td><td>남이 나를 찾을 때 보는 것</td><td>'배가': "나는 몸의 한 부분이야"</td></tr>
      <tr><td><b>V</b> 노트 (Value)</td><td>남에게 건네줄 내용</td><td>'배가': "배 이야기를 하는 중"</td></tr></table>
      <p>'고파' 의 질문과 '배가' 의 명찰이 잘 맞으면, '고파' 는 '배가' 의 노트를 많이 가져옵니다. 잘 안 맞는 조각의 노트는 조금만 가져옵니다.</p>
      <p>말로 적은 것은 비유입니다. 실제 쪽지에는 숫자만 있고, 무엇을 적을지도 학습으로 정해집니다. 숫자로 하는 계산은 <a href="#5/3">계산해 보기</a>에서 합니다.</p>`],
    ["뒤는 왜 못 보나", `<p>모델이 푸는 문제는 "다음 조각 맞히기" 입니다. 그런데 학습용 글에는 다음 조각, 즉 정답이 바로 뒤에 적혀 있습니다. 시험지 옆에 답이 적혀 있는 셈이라, 보이면 맞히지 않고 베끼게 됩니다.</p><p>그래서 조각마다 자기 뒤쪽은 종이로 가려 둡니다. 이것을 <b>마스킹</b>(masking, 가리기)이라고 합니다.</p>`],
    ["갈래(head)가 여러 개인 이유", `<p>한 사람이 한 번만 읽으면 한 가지 눈으로밖에 못 봅니다. 그래서 여덟 갈래가 같은 글을 저마다 읽고, 갈래마다 따로 "누구를 얼마나 참고할지" 를 정합니다. 위에서 갈래를 바꿔 보면 서로 다른 곳을 보고 있습니다.</p>
      <p>다만 어떤 갈래가 왜 그 조각을 많이 참고하는지는 사람 눈에 딱 설명되지 않는 경우가 많습니다. 사람이 정해 준 것이 아니라 학습하며 저절로 정해졌기 때문입니다.</p>`],
  ],
  sum: "attention = 조각마다 앞 조각을 몇 % 씩 참고할지 정하고, 그만큼 내용을 가져오기",
  code: [["코드 보기 — 세 줄을 만들고 attention", "llm-study/llm/model.py · CausalSelfAttention.forward", [
    ["        q = self._split_heads(self.q_proj(x))\n        k = self._split_heads(self.k_proj(x))\n        v = self._split_heads(self.v_proj(x))", "조각의 메모 x 로 질문 · 명찰 · 노트를 만들고, 8갈래에 나눠 줍니다"],
    ["        q = apply_rope(q, self.rope_cos, self.rope_sin)\n        k = apply_rope(k, self.rope_cos, self.rope_sin)", "질문과 명찰에 '몇 번째 자리인지' 를 새겨 넣습니다 (RoPE, 10장)"],
    ["        y =  F.scaled_dot_product_attention(q, k, v, is_causal=True)", "점수 → % → 섞기를 한 번에 해 주는 PyTorch 함수. is_causal=True 가 '뒤는 가려라'"],
    ["        y = y.transpose(1, 2).contiguous().view(B, T, C)\n        y = self.o_proj(y)\n        return y", "8갈래를 다시 한 줄로 이어 붙이고, 한 번 섞어서 돌려줍니다"],
  ]]] },

{ name: "계산해 보기",
  head: "attention 은 곱하기 · 나누기 · 비율 · 섞기가 전부다",
  sub: "'나는 배가 고파' 세 조각만 놓고, 마지막 '고파' 가 앞의 말을 얼마나 가져오는지 손으로 계산해 봅니다. 숫자는 쉽게 보려고 지어낸 것이고, 쪽지마다 숫자를 2개씩만 적었습니다. (실제 내 모델은 갈래마다 32개씩 적습니다.)",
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
        ${shown >= 4 ? `<div class="mono">④ '고파' 가 가져온 것 = ${names.map((n, i) => `${pct(p[i])} × [${v[i]}]`).join("\n           + ")}\n         = [${mix[0].toFixed(1)}, ${mix[1].toFixed(1)}]</div>` : ""}`;
    };
    const next = (text) => () => { shown++; draw(); say(text); };
    stepper([
      ["① 점수 내기", next("'고파' 의 질문과 상대의 명찰을 같은 칸끼리 곱해서 더합니다. 잘 맞을수록 점수가 큽니다.\n'배가' 가 4점으로 1등입니다.")],
      ["② 크기 줄이기", next("숫자 칸이 많으면 점수가 아주 커지고, 그러면 1등이 혼자 거의 100% 를 가져가 버립니다.\n그래서 √(칸 수) 로 나눠 미리 줄입니다. 여기서는 칸이 2개라 √2 입니다.")],
      ["③ 비율로 바꾸기", next("점수를 '누구 것을 몇 % 가져올까' 로 바꿉니다. 모두 더하면 100% 입니다.\n이 계산을 softmax(소프트맥스)라고 합니다.")],
      ["④ 노트 섞기", next("비율만큼 노트를 가져와 더합니다. '고파' 가 가져온 내용은 대부분 '배가' 의 노트입니다.\n이제 '고파' 는 배가 고프다는 이야기인 것을 압니다.")],
    ]);
    draw();
    say("버튼을 눌러 한 줄씩 채워 보세요.");
  },
  items: [
    ["① 점수: 칸끼리 곱해서 더하기", `<p>질문에서 큰 칸이 명찰에서도 크면 점수가 커집니다. 엇갈리면 작아집니다. "찾는 것" 과 "가진 것" 이 얼마나 맞는지 재는 셈입니다. 이 계산을 <b>내적</b>(dot product)이라고 합니다.</p><pre>Q [2, 0] 과 K [2, 1]  →  2×2 + 0×1 = 4   (잘 맞음)
Q [2, 0] 과 K [0, 1]  →  2×0 + 0×1 = 0   (상관없음)</pre>`],
    ["② ③ 왜 나누고, 왜 비율로 바꾸나", `<p>점수 4 는 "몇 % 가져와라" 는 뜻이 아닙니다. 가져올 양을 정하려면 합이 100% 인 비율이 필요합니다. <b>softmax</b> 는 아무 숫자들을 넣어도 "전부 0 이상이고 합이 100%" 로 바꿔 주는 함수입니다. 큰 점수일수록 훨씬 큰 몫을 가져갑니다.</p><p>그런데 점수 차이가 너무 크면 1등이 거의 다 가져가서 다른 조각을 참고하지 못합니다. 그래서 바꾸기 전에 먼저 나눠서 줄입니다.</p>`],
    ["마스킹은 여기서", `<p>뒤에 있는 조각을 가리는 일(마스킹)도 이 계산 안에서 합니다. 뒤쪽 조각의 점수를 <b>마이너스 무한대</b>로 바꿔 두면, ③ 에서 정확히 0% 가 되어 아무것도 가져오지 못합니다.</p>`],
  ],
  sum: "점수 → 나누기 → 비율 → 그 비율로 섞기. 이 네 가지가 attention 의 전부",
  code: [["코드 보기 — 직접 짠 attention", "llm-study/llm/model.py · manual_attention", [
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
  sub: "앞 조각들에게서 내용을 가져왔으니, 이제 조각마다 혼자서 자기 메모를 정리할 차례입니다. 이때는 다른 조각을 보지 않고, 자기 숫자 256개만 가지고 계산합니다. 이 일을 하는 부품이 FFN(feed-forward network)입니다.",
  show() {
    const row = (n, w, label) => `<div class="node" style="width:${w}%"><b>숫자 ${n}개</b><small>${label}</small></div>`;
    stage.innerHTML = `<div class="stack" style="width:min(100%,560px)">${[row(256, 40, "조각 하나의 메모"), row(682, 100, "넓게 펼쳐 이리저리 조합해 봄"), row(256, 40, "필요한 것만 추려 원래 크기로")].join(down)}</div>`;
    const lit = (i, text) => { stage.querySelectorAll(".node").forEach((x, j) => x.classList.toggle("on", j === i)); say(text); };
    stepper([
      ["① 숫자 256개 넣기", () => lit(0, "조각 하나의 숫자 256개가 들어옵니다. 이 조각은 앞 단계에서 다른 조각의 내용을 이미 가져왔습니다.")],
      ["② 682개로 늘리기", () => lit(1, "숫자 256개를 파라미터와 곱하고 더해 682개를 만듭니다.\n책상에 재료를 넓게 펼쳐 놓고 이리저리 맞춰 보는 것과 비슷합니다.")],
      ["③ 256개로 줄이기", () => lit(2, "쓸모 있는 것만 추려 다시 256개로 내보냅니다.\n그동안 옆 조각의 숫자는 한 번도 보지 않았습니다.")],
    ]);
    say("버튼을 누를 때마다 한 단계씩 진행합니다.");
  },
  items: [
    ["회의와 숙제", `<p>attention 은 <b>회의</b>입니다. 서로의 메모를 보고 필요한 것을 가져옵니다.</p><p>FFN 은 회의가 끝나고 <b>각자 자리에서 정리하는 시간</b>입니다. "배" 와 "고파" 를 가져왔으면, 그 둘을 합쳐 "배고픈 이야기" 로 정리하는 일이 여기서 일어난다고 생각하면 됩니다.</p>`],
    ["왜 중간에 다른 계산을 하나 끼우나", `<p>×2 를 하고 ×3 을 하는 것은 ×6 을 한 번 하는 것과 같습니다. 이처럼 곱하고 더하기만 해서는, 두 번 계산해도 한 번 한 것과 다를 게 없습니다.</p>
      <p>그래서 두 계산 사이에 <b>"음수면 0 으로 바꾼다"</b> 같은 규칙을 하나 끼웁니다. 이러면 하나로 합쳐지지 않아서, 두 번 계산한 보람이 생기고 더 복잡한 것도 배울 수 있습니다.</p>
      <p>이 규칙의 이름이 <b>ReLU</b>(렐루)이고, 처음 만든 모델에서 썼습니다. 지금은 <a href="#11/3">10장의 SwiGLU</a>로 바꿨습니다.</p>`],
  ],
  sum: "attention 은 앞 조각의 내용을 가져오고, FFN 은 가져온 것을 혼자 정리한다",
  code: [["코드 보기 — FFN", "llm-study/llm/model.py · FeedForward", [
    ["        hidden = int(4 * config.n_embd * 2 / 3)", "펼칠 크기. 256 이면 682"],
    ["        self.gate = nn.Linear(config.n_embd, hidden)\n        self.up = nn.Linear(config.n_embd, hidden)", "숫자 256개를 682개로 늘리는 계산 부품 두 개. nn.Linear 는 '들어온 숫자마다 파라미터를 곱해서 더하는' 부품"],
    ["        self.down = nn.Linear(hidden, config.n_embd)", "숫자 682개를 다시 256개로 줄이는 계산 부품"],
    ["        x = silu(self.gate(x)) * self.up(x)\n        x = self.down(x)\n        return x", "gate 의 결과와 up 의 결과를 같은 칸끼리 곱한 뒤 256개로 줄입니다. 곱하는 이유는 10장에서"],
  ]]] },

{ name: "블록 쌓기",
  head: "'참고 + 생각' 한 묶음을 6층으로 쌓는다",
  sub: "'앞 조각 참고하기(attention) → 혼자 정리하기(FFN)' 를 묶은 것이 블록입니다. 글은 똑같이 생긴 블록 6개를 차례로 지나갑니다. 블록은 원래 메모를 지우지 않고, 새로 알아낸 것을 덧붙이기만 합니다.",
  show() {
    stage.innerHTML = `<div class="big" id="floor">0층 통과</div><div class="stack">${[
      node("크기 맞추기 → 앞 조각 참고하기", "attention"), node("＋ 원래 메모에 덧붙이기", "지우지 않고 더함"),
      node("크기 맞추기 → 혼자 정리하기", "FFN"), node("＋ 원래 메모에 덧붙이기", "지우지 않고 더함")].join(down)}</div>`;
    let floor = 0;
    say("'한 층 통과'를 눌러 보세요.");
    const b = button("한 층 통과", async () => {
      b.disabled = true;
      if (!(await light(stage.querySelectorAll(".node"), 550))) return;
      $("#floor").textContent = `${++floor}층 통과`;
      stage.querySelectorAll(".node").forEach((x) => x.classList.remove("on"));
      b.disabled = floor === 6;
      say(floor < 6 ? "이번 층에서 덧붙인 메모를 들고 다음 층으로 갑니다.\n층마다 하는 일은 같지만, 층이 가진 숫자(파라미터)는 서로 다릅니다." : "6층을 모두 지났습니다. 이제 메모를 보고 다음 조각에 점수를 매길 차례입니다.");
    }, true);
    button("처음부터", () => go(location.hash));
  },
  items: [
    ["왜 지우지 않고 덧붙이나", `<p>글을 지우고 새로 쓰는 게 아니라, 원래 글 옆에 빨간 펜으로 덧붙이는 것과 같습니다. 코드로는 <code>x = x + 부품(x)</code> 입니다. x 가 원래 메모, 부품(x) 가 새로 알아낸 것입니다.</p>
      <p>이렇게 하면 부품은 "덧붙일 내용" 만 만들면 되고, 6층을 지나도 처음 내용이 사라지지 않습니다. 이것을 <b>잔차 연결</b>(residual connection)이라고 합니다.</p>`],
    ["크기는 왜 맞추나", `<p>메모에 계속 더하다 보면 숫자가 점점 커집니다. 어떤 조각의 숫자만 유난히 크면 그 조각이 계산을 휘둘러서 학습이 불안해집니다. 그래서 부품에 넣기 전마다 크기를 비슷하게 맞춰 줍니다. (<a href="#11/1">10장 RMSNorm</a>)</p>`],
    ["왜 여러 층인가", `<p>회의를 한 번만 하면, 서로의 <b>첫 메모</b>만 볼 수 있습니다. 두 번째 회의에서는 남이 <b>정리해 둔 메모</b>를 볼 수 있습니다.</p><p>예를 들어 1층에서 '고파' 가 '배가' 를 참고해 "배고픈 이야기" 라고 덧붙여 두면, 2층에서는 그 뒤의 조각이 그 정리된 메모를 바로 참고할 수 있습니다. 그래서 층이 많을수록 더 복잡한 관계를 볼 수 있습니다. (이해를 돕는 예시입니다.)</p>
      <p>내 모델 파라미터의 약 95% 가 이 블록 6개 안에 있습니다.</p>`],
  ],
  sum: "앞 조각을 참고해 덧붙이고, 혼자 정리해 덧붙인다. 이것을 6번",
  code: [["코드 보기 — 블록", "llm-study/llm/model.py · Block", [
    ["    def forward(self, x):", "블록에 들어온 메모 x"],
    ["        x = x + self.drop(self.attn(self.ln1(x)))", "안쪽 괄호부터 읽습니다: ln1 로 크기 맞추기 → attention → (학습 때만 일부 지우기) → 원래 x 에 더하기"],
    ["        x = x + self.drop(self.ffn(self.ln2(x)))", "같은 모양으로 FFN"],
    ["        return x", "들어온 것과 같은 모양으로 나갑니다"],
    ["        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])", "(GPT 쪽) 블록을 6개 만들어 리스트에 담습니다"],
  ]]] },

{ name: "점수 내기",
  head: "마지막에 후보 1,024개마다 점수를 매긴다",
  sub: "블록을 다 지나면, 마지막 조각의 메모에 다음 말을 맞힐 실마리가 모여 있습니다. 모델은 그 숫자 256개를 보고 후보 1,024개에 하나씩 점수를 매깁니다. 점수를 비율로 바꾸면 '다음에 올 확률' 이 됩니다.",
  show() {
    stage.innerHTML = `<input id="q" value="심심해" maxlength="30" aria-label="말"><div class="label">모델에게는 '사용자: (말) ↵ 봇:' 모양으로 들어갑니다</div><div id="out" class="bars"></div>`;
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
      say("후보 1,024개 중 점수가 높은 여섯 개입니다.\n아직은 그냥 점수라서, 몇 점이 만점인지도 정해져 있지 않습니다.");
    }, true);
    const conv = button("확률로 바꾸기", () => {
      $("#out").innerHTML = probBars(E.softmax(logits));
      say("후보 1,024개의 확률을 모두 더하면 100% 입니다. (attention 에서 쓴 softmax 와 같은 계산)\n점수 차이가 조금만 나도 확률 차이는 크게 벌어집니다.");
    });
    conv.disabled = true;
    $("#q").oninput = () => (conv.disabled = true);
  },
  items: [
    ["점수와 확률", `<p>모델이 바로 내놓는 점수를 <b>logits</b>(로짓)이라고 합니다. 음수도 있고, 다 더해도 100 이 되지 않습니다. "이 조각이 저 조각보다 그럴듯하다" 는 비교만 할 수 있습니다.</p><p>이것을 "몇 % 로 올 것 같다" 로 바꾼 것이 확률입니다. 확률이어야 제비뽑기처럼 하나를 뽑을 수 있습니다.</p>`],
    ["마지막 자리만 쓴다", `<p>모델은 글의 <b>자리마다</b> "여기 다음에는 무엇이 올까" 하고 점수를 냅니다. "사용자: 심심해 ↵ 봇:" 을 넣으면 '사용자' 다음 점수, ':' 다음 점수까지 전부 나옵니다.</p><p>대답할 때 궁금한 것은 글의 맨 끝, '봇:' 다음에 올 말뿐입니다. 그래서 마지막 자리의 점수만 씁니다. 나머지 자리의 점수는 학습할 때 채점에 씁니다.</p>`],
    ["여기까지가 모델의 일", `<p>앞에서 "모델이 다음 조각을 고른다" 고 했지만, 더 정확히는 모델은 <b>점수를 내는 데서 끝납니다</b>. 그 점수를 보고 하나를 뽑는 일은 모델 바깥의 대화 프로그램이 합니다. (<a href="#8/0">7장 글 만들기</a>)</p>`],
  ],
  sum: "숫자 256개 → 점수 1,024개 → softmax → 확률",
  code: [["코드 보기 — 출력층", "llm-study/llm/model.py · GPT", [
    ["        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)", "숫자 256개를 점수 1,024개(후보마다 하나)로 바꾸는 계산 부품"],
    ["        self.lm_head.weight = self.wte.weight", "그 부품의 파라미터로, 입구의 임베딩 표를 그대로 같이 씁니다 (10장 weight tying)"],
    ["        x = self.ln_f(x)\n        logits = self.lm_head(x)", "크기를 맞추고 점수를 냅니다"],
  ]]] },
];

// ============ 5. 배치 만들기 ============
const sample = () => E.encode(D.sample);
const batchCode = [["코드 보기 — 문제 묶음 뽑기", "llm-study/llm/dataset.py · get_batch", [
  ["def get_batch(split):", "split 은 'train'(학습용) 또는 'val'(검증용)"],
  ['    source = train_data if split == "train" else val_data', "어느 글에서 뽑을지 고릅니다. 글은 이미 번호로 바꿔 둔 상태"],
  ["    ix = torch.randint(len(source) - block_size, (batch_size,))", "토막을 자를 시작 위치 32곳을 무작위로 뽑습니다. 글의 끝에 너무 가까우면 128칸을 못 채우니 그만큼 빼 둡니다"],
  ["    x = torch.stack([source[i : i + block_size] for i in ix])", "위치마다 128칸씩 잘라 32줄로 쌓습니다 → (32, 128)"],
  ["    y = torch.stack([source[i + 1: i + block_size + 1] for i in ix])", "같은 위치에서 한 칸 뒤부터 자른 것이 정답"],
  ["    return x, y", "문제와 정답 묶음"],
]]];
CH[6] = [
{ name: "잘라내기",
  head: "긴 글에서 아무 데나 한 토막을 자른다",
  sub: "모델이 풀 문제를 만드는 장입니다. 학습 글은 41만 자나 되는데, 모델은 한 번에 128조각까지만 읽을 수 있습니다. 그래서 학습 프로그램이 글의 아무 위치나 골라 128조각짜리 토막을 잘라 줍니다.",
  show() {
    const ids = sample().slice(0, 60), n = 8;
    stage.innerHTML = `<div class="chips">${ids.map((id) => chip(E.piece(id))).join("")}</div><div class="label">학습 글의 맨 앞부분 (실제 데이터)</div><div class="chips" id="cut"></div>`;
    const all = stage.querySelectorAll(".chips")[0].children;
    button("아무 데나 자르기", () => {
      const p = Math.floor(Math.random() * (ids.length - n));
      [...all].forEach((c, i) => c.classList.toggle("orange", i >= p && i < p + n));
      $("#cut").innerHTML = ids.slice(p, p + n).map((id) => chip(E.piece(id), id, "orange")).join("");
      say(`${p + 1}번째 조각부터 ${n}개를 잘랐습니다. 이 토막이 모델이 풀 문제입니다.\n(그림은 8조각, 실제로는 128조각)`);
    }, true);
    say("'아무 데나 자르기'를 눌러 보세요.");
  },
  items: [
    ["왜 통째로 안 넣나", `<p>모델은 조각끼리 서로 비교하며 읽기 때문에(4장 attention), 글이 두 배로 길어지면 비교할 짝은 네 배가 됩니다. 41만 자를 통째로 넣으면 컴퓨터가 감당하지 못합니다. 그래서 모델이 한 번에 읽는 길이를 128조각(<code>block_size</code>)으로 정해 두었습니다.</p>`],
    ["왜 순서대로가 아니라 아무 데나", `<p>두꺼운 문제집을 앞에서부터만 풀면 앞쪽 내용에만 익숙해집니다. 아무 쪽이나 펼쳐 풀면 골고루 연습하게 됩니다. 그것과 같습니다.</p>`],
  ],
  sum: "긴 글에서 아무 위치나 골라 128조각짜리 토막을 자른다",
  code: batchCode },

{ name: "정답은 한 칸 뒤",
  head: "정답지는 같은 글을 한 칸 밀면 나온다",
  sub: "문제는 '다음에 올 조각 맞히기' 이고, 정답은 이미 글에 적혀 있습니다. 그래서 토막을 자른 자리에서 한 칸 뒤로 옮겨 한 번 더 자르면, 그것이 그대로 정답지가 됩니다. 문제를 x, 정답을 y 라고 부릅니다.",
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
      say(`문제 ${n + 1}번 — 모델은 x 를 ${n + 1}칸까지만 보고, 바로 아래 칸의 y 를 맞혀야 합니다.${n === 7 ? "\n토막 하나에 문제가 8개 들어 있었습니다." : ""}`);
    }, true);
    draw();
    say("위가 문제 x, 아래가 정답 y 입니다. 같은 칸의 위아래를 비교해 보세요.\n아래 칸에는 위 칸의 바로 다음 조각이 들어 있습니다.");
  },
  items: [
    ["토막 하나 = 문제 128개", `<p>그림은 8칸이라 문제가 8개지만, 실제 토막은 128칸이라 문제가 128개입니다. 모델은 1번부터 차례로 풀지 않고, 128개를 <b>동시에</b> 풉니다.</p>`],
    ["동시에 풀면 커닝이 되지 않나", `<p>3번 문제의 정답은 4번째 칸에 그대로 적혀 있습니다. 그래서 <a href="#5/2">뒤를 가리는 장치</a>(마스킹)가 필요합니다. 3번 문제를 풀 때 모델에게는 3번째 칸까지만 보입니다.</p>`],
  ],
  sum: "정답 y 는 문제 x 보다 한 칸 뒤에서 자른 것. 사람이 정답을 만들지 않는다",
  code: batchCode },

{ name: "묶음으로",
  head: "토막 32개를 한꺼번에 푼다",
  sub: "학습 프로그램은 토막을 하나만 자르지 않습니다. 글의 아무 위치 32곳에서 토막을 하나씩 잘라 와, 모델이 한꺼번에 풀게 합니다. 이 묶음을 배치(batch)라고 합니다.",
  show() {
    stage.innerHTML = `<div id="rows" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px 16px;width:min(100%,600px)"></div><div class="big" id="count">문제 0개</div>`;
    const b = button("묶음 만들기", async () => {
      const my = visit;
      b.disabled = true;
      $("#rows").innerHTML = "";
      for (let i = 1; i <= 32; i++) {
        $("#rows").insertAdjacentHTML("beforeend", `<div style="display:flex;align-items:center;gap:8px"><span class="label" style="width:34px">${i}번</span><span style="flex:1;height:6px;border-radius:3px;background:var(--blue)"></span></div>`);
        $("#count").textContent = `문제 ${fmt(i * 128)}개`;
        await sleep(50);
        if (my !== visit) return;
      }
      b.disabled = false;
      say("토막 32개 × 128조각 = 모델이 문제 4,096개를 한꺼번에 풉니다.\n이 모양을 (32, 128) 이라고 씁니다.");
    }, true);
    say("'묶음 만들기'를 눌러 보세요. 파란 막대 하나가 128조각짜리 토막 하나입니다.");
  },
  items: [
    ["글을 32조각으로 나누는 게 아니다", `<p>헷갈리기 쉬운 곳입니다. 41만 자를 32등분하는 것이 아닙니다. 글의 <b>아무 위치 32곳</b>을 짚어, 거기서부터 128조각씩 잘라 오는 것입니다. 그래서 한 번에 쓰는 글은 전체의 아주 일부이고, 다음 번에는 또 다른 32곳을 짚습니다.</p>`],
    ["왜 묶나", `<p><b>빠릅니다.</b> GPU 는 일꾼이 수천 명입니다. 토막을 하나씩 주면 대부분이 놀고 있으니, 한꺼번에 주는 편이 훨씬 빠릅니다.</p>
      <p><b>덜 휘둘립니다.</b> 시험 문제 하나만 보고 공부 방법을 바꾸면 그 문제에만 맞추게 됩니다. 32토막의 결과를 평균 내서 고치면 한쪽으로 치우치지 않습니다.</p>`],
    ["크기 이름 두 개", `<table><tr><td><b>B</b> = batch_size</td><td>토막 몇 개 (32)</td></tr><tr><td><b>T</b> = block_size</td><td>토막 하나의 길이 (128)</td></tr></table>
      <p>코드와 문서에서 <code>(B, T)</code> 라고 쓰면 "토막 B개 × 조각 T개" 라는 뜻입니다.</p>`],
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
  sub: "모델이 문제를 풀면 학습 프로그램이 채점합니다. '맞았다, 틀렸다' 가 아니라 '정답에 확률을 얼마나 줬나' 를 봅니다. 정답에 확률을 조금 줬을수록 감점이 큽니다. 이 감점을 손실(loss)이라고 합니다. 4장의 점수와 달리 낮을수록 좋습니다.",
  show() {
    stage.innerHTML = `<div class="sliders"><label>모델이 정답에 준 확률 <input type="range" id="p" min="1" max="100" value="10"> <b id="pv"></b></label></div><div class="label">손실 (감점)</div><div class="big" id="loss" aria-live="polite"></div><div class="bars" id="g"></div>`;
    const update = () => {
      const p = $("#p").value / 100, loss = -Math.log(p);
      $("#pv").textContent = $("#p").value + "%";
      $("#loss").textContent = loss.toFixed(2);
      $("#g").innerHTML = bar("감점", loss / 6.93, loss.toFixed(2), "hot");
      say(p >= 0.9 ? "모델이 정답을 거의 확신했습니다. 감점이 거의 없습니다." : p >= 0.3 ? "모델이 정답을 어느 정도 짐작했습니다." : "모델이 정답에 확률을 조금밖에 안 줬습니다. 감점이 큽니다.");
    };
    $("#p").oninput = update;
    [["1% (거의 못 맞힘)", 1], ["50%", 50], ["99% (확신)", 99]].forEach(([label, v]) => button(label, () => { $("#p").value = v; update(); }));
    update();
  },
  items: [
    ["예를 들면", `<p>"안녕하" 까지 보여 주고 다음 글자를 맞히게 했습니다. 정답은 "세" 입니다. 모델이 "세" 에 50% 를 줬다면 감점은 0.69, 1% 밖에 안 줬다면 감점은 4.61 입니다.</p>
      <p>1등으로 꼽았는지는 따지지 않습니다. 정답을 얼마나 믿었는지만 봅니다. 그래야 "틀렸지만 거의 맞힐 뻔했다" 와 "전혀 몰랐다" 를 구별해서 고칠 수 있습니다.</p>`],
    ["계산은 한 줄", `<p>손실 = −ln(정답에 준 확률). <b>ln</b> 은 자연로그라는 함수인데, 지금은 <b>−ln</b> 을 "확률이 100% 면 0, 0 에 가까워질수록 확 커지는 함수" 로 알면 충분합니다.</p>
      <table><tr><th>정답에 준 확률</th><th>손실</th></tr><tr><td>100%</td><td>0</td></tr><tr><td>50%</td><td>0.69</td></tr><tr><td>10%</td><td>2.30</td></tr><tr><td>1%</td><td>4.61</td></tr></table>`],
    ["학습 전의 손실은 6.9", `<p>아무것도 모르는 모델은 찍을 수밖에 없어서, 후보 1,024개에 확률을 거의 똑같이 1/1024 씩 줍니다. 그때 손실이 −ln(1/1024) ≈ <b>6.93</b> 입니다. 학습이 시작되면 여기서부터 내려갑니다.</p>`],
    ["4,096문제의 평균", `<p>모델은 한 번에 문제 4,096개를 풉니다(<a href="#6/2">5장</a>). 문제마다 감점을 내고 평균한 것이 그 묶음의 손실입니다. 숫자 하나라서 "지난번보다 좋아졌나" 를 바로 알 수 있습니다.</p>`],
  ],
  sum: "손실 = 감점. 정답에 높은 확률을 줄수록 작다",
  code: [trainCode[0]] },

{ name: "내 모델 채점",
  head: "내 모델은 정답에 확률을 얼마나 줄까",
  sub: "이번에는 진짜 내 모델을 채점합니다. 오른쪽 칸의 대답을 '정답' 이라고 치고, 모델이 그 대답의 조각 하나하나에 확률을 얼마나 줬는지 봅니다. 교재에 있던 대답과 엉뚱한 대답을 비교해 보세요.",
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
      say(`대답의 조각 ${n}개를 채점했습니다. 막대가 길수록 모델이 예상한 조각입니다.\n평균 손실(감점)은 ${(total / n).toFixed(2)} 입니다.`);
    };
    button("채점하기", grade, true);
    button("엉뚱한 대답으로 바꿔 보기", () => { $("#a").value = "자동차가 파랗다."; grade(); });
  },
  items: [
    ["무엇을 보면 되나", `<p>막대 하나는 "앞의 글을 읽은 모델이 이 조각이 올 확률을 몇 % 로 봤나" 입니다. 교재에서 본 것과 비슷한 대답이면 막대가 길고, 엉뚱한 대답이면 거의 보이지 않습니다. 평균 손실도 훨씬 커집니다.</p><p>'글자 일부' 로 보이는 줄은, 한글 한 글자가 여러 조각으로 나뉜 것 중 하나입니다. (<a href="#10/1">9장 바이트</a>)</p>`],
    ["학습은 이 막대를 키우는 일", `<p>교재에 실제로 적힌 조각의 막대가 길어지도록, 모델의 파라미터 500만 개를 조금씩 고치는 것이 학습입니다. 어느 쪽으로 고칠지는 <a href="#7/2">숫자 고치기</a>에서 봅니다.</p>`],
  ],
  sum: "교재에서 본 것과 비슷한 대답일수록 모델이 확률을 높게 주고, 손실이 낮다" },

{ name: "숫자 고치기",
  head: "손실이 줄어드는 쪽으로 파라미터를 조금 바꾼다",
  sub: "모델의 파라미터 하나를 라디오의 다이얼이라고 생각해 보세요. 살짝 돌렸을 때 잡음(손실)이 줄어드는 쪽이 맞는 방향입니다. 학습 프로그램은 다이얼마다 그 방향을 계산해서, 그쪽으로 조금씩 돌립니다.",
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
    button("한 걸음 고치기", move(1, () => (Math.abs(w - 3) < 0.05 ? "바닥에 거의 도착했습니다. 기울기가 0 에 가까워 더 안 움직입니다." : "점선이 내려가는 쪽으로 다이얼을 조금 돌렸습니다. 손실이 줄었습니다.")), true);
    button("너무 크게 한 걸음", move(5.6, (better) => (better ? "크게 갔는데 운 좋게 줄었습니다." : "너무 멀리 가서 반대편으로 넘어갔고, 손실이 오히려 커졌습니다.")));
    button("처음부터", () => go(location.hash));
    draw();
    say("파란 선은 다이얼을 어디에 맞추면 손실이 얼마인지, 주황 점은 지금 위치입니다.\n점을 바닥으로 보내는 것이 목표입니다. 점선(기울기)이 내려가는 쪽으로 가면 됩니다.");
  },
  items: [
    ["기울기 = 어느 쪽이 내리막인가", `<p><b>기울기</b>(gradient)는 "이 다이얼을 살짝 올리면 손실이 얼마나 커지나, 작아지나" 를 나타내는 숫자입니다. 기울기가 + 면 올릴수록 나빠진다는 뜻이니 내리고, − 면 올립니다.</p><p>안개 낀 산에서 바닥이 어디인지 몰라도, 발밑의 경사만 보고 내려갈 수 있는 것과 같습니다.</p>`],
    ["다이얼이 500만 개", `<p>그림은 다이얼 하나지만 내 모델에는 4,997,880개가 있습니다. 하나씩 돌려 보며 확인하면 끝이 없습니다.</p><p>다행히 파이토치(torch)가 대신해 줍니다. <code>loss.backward()</code> 한 줄이 <b>모든 다이얼의 기울기를 한 번에</b> 계산하고, <code>optimizer.step()</code> 이 전부를 조금씩 돌립니다.</p>`],
    ["보폭 = 학습률", `<p>한 번에 얼마나 크게 옮길지를 <b>학습률</b>(learning rate)이라고 합니다. 너무 크면 바닥을 지나쳐 버리고, 너무 작으면 한참 걸립니다. 내 값은 0.0003 입니다.</p>
      <p>실제로 다이얼을 돌리는 도구는 <b>AdamW</b>(아담더블유)입니다. 다이얼마다 보폭을 알아서 조절해 줍니다.</p>`],
  ],
  sum: "손실이 줄어드는 방향을 구하고(backward), 모든 파라미터를 그쪽으로 조금씩 바꾼다(step)",
  code: [["코드 보기 — 고치는 세 줄", "llm-study/llm/train.py", [
    ["optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate)", "'고칠 숫자 목록' 과 '보폭' 을 넘겨 고치는 도구를 만들어 둡니다"],
    ["        optimizer.zero_grad()", "지난번에 구한 기울기를 지웁니다. 안 지우면 계속 쌓입니다"],
    ["        loss.backward()", "손실에서 거꾸로 따라가며 모든 숫자의 기울기를 구합니다"],
    ["        optimizer.step()", "기울기를 보고 모든 숫자를 한 걸음 옮깁니다"],
  ]]] },

{ name: "한 바퀴",
  head: "풀고, 채점하고, 고친다. 이걸 5,000번",
  sub: "지금까지 본 것을 이으면 학습이 됩니다. 학습 프로그램이 문제를 주고, 모델이 풀고, 프로그램이 채점해서 모델의 파라미터를 고칩니다. 한 바퀴 돌 때마다 모델이 아주 조금 나아집니다.",
  show() {
    stage.innerHTML = `<div class="big" id="turn">0바퀴</div><div class="stack">${[
      node("① 문제 묶음 뽑기", "get_batch"), node("② 모델이 풀기", "model(x)"), node("③ 채점하기", "손실 계산"), node("④ 숫자 고치기", "backward → step")].join(down)}</div>`;
    const steps = [
      ["① 문제 묶음 뽑기", "학습 프로그램이 글의 아무 위치 32곳에서 128조각짜리 토막을 잘라 옵니다. 문제 4,096개입니다."],
      ["② 모델이 풀기", "모델이 자리마다 다음에 올 조각의 점수를 냅니다."],
      ["③ 채점하기", "학습 프로그램이 정답과 비교해 손실(감점)을 구합니다."],
      ["④ 파라미터 고치기", "손실이 줄어드는 쪽으로 모델의 파라미터 500만 개를 조금씩 고칩니다."],
    ];
    let turn = 0, i = 0;
    const b = button(steps[0][0], () => {
      stage.querySelectorAll(".node").forEach((x, j) => x.classList.toggle("on", j === i));
      let text = steps[i][1];
      if (++i === steps.length) {
        i = 0;
        $("#turn").textContent = `${++turn}바퀴`;
        text += `\n${turn}바퀴 끝. 실제 학습은 이것을 5,000바퀴 돌립니다. 바퀴마다 다른 토막을 풉니다.`;
      }
      say(text);
      b.textContent = turn && i === 0 ? `다음 바퀴: ${steps[0][0]}` : steps[i][0];
    }, true);
    button("처음부터", () => go(location.hash));
    say("버튼을 누를 때마다 한 단계씩 진행합니다.");
  },
  items: [
    ["시험공부와 똑같다", `<p>문제를 풀고 → 채점하고 → 틀린 만큼 푸는 방법을 고칩니다. 모델에게 푸는 방법은 파라미터 500만 개입니다. 문제집 한 권을 놓고, 매번 아무 쪽이나 펴서 5,000번 하는 셈입니다.</p>`],
    ["얼마나 걸리나", `<p>내 최종 모델은 RTX 3060 으로 5,000바퀴에 약 7분입니다. 처음 연습용 작은 모델은 3,000바퀴에 40초였습니다.</p>`],
    ["다 끝나면 파일로 저장", `<p>학습 결과는 결국 <b>파라미터 500만 개의 값</b>입니다. 이걸 파일에 저장해 두면 다음부터는 학습 없이 불러와 쓸 수 있습니다. 이 페이지의 모델도 그 파일에서 가져온 것입니다.</p>`],
  ],
  sum: "문제 뽑기 → 풀기 → 채점 → 고치기, 5,000번",
  code: trainCode },

{ name: "실제 기록",
  head: "내 모델이 실제로 배운 과정",
  sub: "학습하는 동안 300번 고칠 때마다 모델에게 시험을 보게 했습니다. 파란 선은 공부한 글에서 낸 시험, 주황 선은 한 번도 보여 주지 않은 글에서 낸 시험입니다. 선이 낮을수록 잘 본 것입니다.",
  show() {
    const h = D.logs.tying, last = h[h.length - 1].step;
    const series = [
      { name: "학습용 (공부한 글)", color: "#0075de", points: h.map((d) => [d.step, d.train]) },
      { name: "검증용 (처음 보는 글)", color: "#dd5b00", points: h.map((d) => [d.step, d.val]) },
    ];
    stage.innerHTML = `<div id="g">${chart(series, 0)}</div>`;
    const best = h.reduce((a, d, k) => (d.val < h[a].val ? k : a), 0);
    let i = 0;
    const draw = () => {
      const d = h[i];
      $("#g").innerHTML = chart(series, d.step);
      let text = `${fmt(d.step)}번 고친 뒤의 시험 · 손실은 공부한 글 ${d.train.toFixed(2)}, 처음 보는 글 ${d.val.toFixed(2)}`;
      if (i === 0) text += "\n아직 아무것도 배우지 않아 두 시험 모두 거의 찍는 수준입니다.";
      else if (i < best) text += "\n두 선이 같이 내려갑니다. 모델이 배우는 중입니다.";
      else if (i === best) text += "\n처음 보는 글의 시험을 가장 잘 본 때입니다. 이때의 모델을 저장했고, 이 페이지가 쓰는 모델이 그것입니다.";
      else text += "\n공부한 글은 계속 잘 보는데 처음 보는 글은 다시 못 봅니다. 교재를 외우기 시작했습니다.";
      say(text);
      next.disabled = all.disabled = i === h.length - 1;
      next.textContent = i < h.length - 1 ? `${fmt(h[i + 1].step)}번까지 고치기` : "끝";
    };
    const next = button("", () => { i++; draw(); }, true);
    const all = button("끝까지", () => { i = h.length - 1; draw(); });
    button("처음부터", () => { i = 0; draw(); });
    draw();
  },
  items: [
    ["선이 두 개인 이유", `<p>문제집에서 이미 푼 문제를 다시 내면 잘 푸는 게 당연합니다. 그래서 학습에 <b>한 번도 쓰지 않은 글</b>(검증용)로도 시험을 봅니다. 진짜 실력은 처음 보는 글로 본 시험에서 드러납니다.</p>
      <p>중간부터 주황 선이 다시 올라가는 것은 모델이 교재를 외우기 시작했기 때문입니다. (<a href="#9/2">8장 · 외우기</a>)</p>`],
    ["시험은 어떻게 보나", `<p>시험을 볼 때는 문제 묶음 50개를 풀게 하고 손실을 평균 냅니다. 한 묶음만 풀게 하면 쉬운 문제가 걸렸는지에 따라 결과가 들쭉날쭉하기 때문입니다.</p>
      <p>시험 중에는 채점만 하고 <b>모델의 파라미터는 고치지 않습니다</b>. 고치면 시험 문제로 공부한 셈이 됩니다.</p>`],
    ["처음엔 빠르게, 나중엔 천천히", `<p>처음에는 "한글 다음엔 한글이 온다" 같은 쉬운 규칙만 알아도 손실이 뚝 떨어집니다. 남는 것은 점점 어려운 것들이라 갈수록 느려집니다.</p>`],
    ["이 그래프의 숫자", `<p>여기 손실은 <b>조각 하나를 맞힐 때</b>의 감점입니다. 그런데 글자를 하나씩 읽는 모델과 조각으로 읽는 모델은 한 번에 맞혀야 하는 글의 길이가 달라서, 이 숫자로는 서로 비교할 수 없습니다. 그래서 다른 장에서는 <b>글자 하나당</b> 감점으로 바꿔서 비교합니다. 1.66 같은 숫자가 그것입니다.</p>`],
  ],
  sum: "검증 손실이 가장 낮았을 때의 모델을 저장한다",
  code: [["코드 보기 — 중간 점검과 저장", "llm-study/llm/train.py · train", [
    ["        if step % train_config.eval_interval == 0:", "300으로 나눈 나머지가 0일 때, 즉 300번마다"],
    ["            losses = estimate_loss()", "학습용과 검증용 손실을 재 봅니다"],
    ['            if losses["val"] < best_val:\n                best_val = losses["val"]\n                save_model()', "검증 손실이 지금까지 중 가장 낮으면 그 모델을 파일로 저장"],
  ]]] },
];

// ============ 7. 글 만들기 ============
const generateCode = [["코드 보기 — 한 조각씩 뽑는 반복", "llm-study/llm/generate.py · generate", [
  ["    for _ in range(max_new_tokens):", "최대 길이만큼 반복. _ 는 '횟수만 필요하다' 는 표시"],
  ["        idx_cond = idx[:, -model_config.block_size:]", "모델이 읽을 수 있는 길이만큼, 최근 128조각만 남깁니다"],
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
  sub: "모델은 문장을 통째로 쓰지 못합니다. '다음 조각은 이것 같다' 는 점수만 낼 수 있습니다. 그래서 대화 프로그램이 조각 하나를 뽑아 글 뒤에 붙이고, 길어진 글을 다시 모델에 넣습니다. 이것을 되풀이하면 문장이 됩니다.",
  show() {
    stage.innerHTML = `<input id="q" value="심심해" maxlength="30" aria-label="말 걸기"><div class="mono" id="text">'시작'을 누르세요</div><div id="prob" class="bars"></div>`;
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
      say("모델이 '봇:' 다음에 올 것으로 본 조각들입니다. '하나 뽑기'를 누르세요.");
    }, true);
    const step = () => {
      const probs = E.softmax(logits, 0.5), id = E.sample(probs);
      $("#prob").innerHTML = probBars(probs, id);
      if (id === stop) {
        enable(false);
        say("줄바꿈(↵)이 뽑혔습니다. 대답이 끝났다는 뜻으로 보고 멈춥니다.");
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
      say(`주황 막대 '${E.piece(id)}' 가 뽑혀서 글 뒤에 붙었습니다.\n길어진 글을 다시 모델에 넣었습니다. 한 번 더 뽑아 보세요.`);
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
    ["학습 때와 뭐가 다른가", `<table><tr><th></th><th>학습</th><th>글 만들기</th></tr><tr><td>정답</td><td>있음 (교재에 적혀 있음)</td><td>없음</td></tr><tr><td>모델의 파라미터</td><td>고침</td><td>그대로</td></tr><tr><td>하는 일</td><td>채점하고 고치기</td><td>뽑아서 붙이기</td></tr></table>`],
    ["4장에서 본 확률과 다른 이유", `<p>4장의 '점수 내기' 에서도 '심심해' 를 넣어 봤는데, 1등 '␣친구' 의 확률이 그때는 약 5% 였고 여기서는 약 23% 입니다. 모델이 낸 점수는 똑같습니다.</p>
      <p>여기서는 엉뚱한 말이 덜 나오도록, 1등의 확률은 더 높이고 낮은 순위의 확률은 더 낮춘 다음에 뽑습니다. 얼마나 그렇게 할지 정하는 숫자가 <a href="#12/0">11장의 온도</a>입니다.</p>`],
    ["키보드 추천 단어", `<p>스마트폰에서 추천 단어를 계속 누르면 문장이 만들어지는 것과 똑같습니다. 앞에서 무엇을 골랐느냐에 따라 다음 추천이 달라지듯, 방금 뽑은 조각에 따라 모델이 내는 다음 점수도 달라집니다.</p>`],
    ["'글자 일부' 와 � 가 보이는 이유", `<p>한글 한 글자가 조각 두세 개로 나뉘어 있을 때가 있습니다. 막대에는 이런 조각을 '글자 일부' 라고 적었습니다. 첫 조각만 뽑힌 순간에는 글자가 아직 완성되지 않아 위 글에 � 로 보이다가, 나머지가 붙으면 글자가 됩니다. (<a href="#10/1">9장 바이트</a>)</p>`],
  ],
  sum: "대답 = 조각 하나 뽑아 붙이기의 반복",
  code: generateCode },

{ name: "확률대로 뽑기",
  head: "1등만 고르지 않고 제비뽑기를 한다",
  sub: "대화 프로그램이 늘 1등 조각만 고르면, 같은 말에는 언제나 똑같이 대답합니다. 그래서 제비뽑기를 합니다. 확률이 23% 인 조각은 제비 100장 중 23장에 적어 두고, 눈 감고 한 장을 뽑는 식입니다. 이것을 샘플링(sampling)이라고 합니다.",
  show() {
    stage.innerHTML = `<div class="label">'심심해' 에 대답할 때, 첫 조각 후보</div><div id="out" class="bars"></div>`;
    say("버튼을 눌러 비교해 보세요.");
    let probs;
    const need = () => probs || (probs = E.softmax(run(promptOf("심심해")).logits, 0.5));
    const counts = (pick) => {
      const n = new Map();
      for (let i = 0; i < 100; i++) { const id = pick(); n.set(id, (n.get(id) || 0) + 1); }
      const top = [...n].sort((a, b) => b[1] - a[1]).slice(0, 8);
      $("#out").innerHTML = top.map(([id, c]) => bar(E.piece(id), c / top[0][1], c + "번", "hot")).join("");
      return n.size;
    };
    button("확률 보기", () => { $("#out").innerHTML = probBars(need(), -1, 8); say("조각마다 제비가 100장 중 몇 장 들어 있는지입니다.\n여기 없는 나머지 후보들도 조금씩 들어 있습니다."); });
    button("제비뽑기 100번", () => { const p = need(), kinds = counts(() => E.sample(p)); say(`100번 뽑았더니 ${kinds}가지가 나왔습니다.\n확률이 높은 것이 자주 나오지만, 낮은 것도 가끔 나옵니다.`); }, true);
    button("1등만 100번", () => { const top = E.topk(need(), 1)[0].id; counts(() => top); say("100번 모두 같은 조각입니다. 대답이 늘 똑같아집니다."); });
  },
  items: [
    ["확률 30% 라는 뜻", `<p>10번 뽑으면 3번쯤 나온다는 뜻입니다. 꼭 3번은 아니고 2번이나 5번일 수도 있습니다. 많이 뽑을수록 30% 에 가까워집니다.</p>`],
    ["어느 쪽이 좋을까", `<p>1등만 고르면 안정적이지만 재미가 없고, 같은 말을 반복하기 쉽습니다. 제비뽑기는 다양하지만 가끔 이상한 것이 뽑힙니다. 그 사이를 조절하는 손잡이가 <a href="#12/0">11장의 온도</a>입니다.</p>`],
  ],
  sum: "확률대로 뽑기 때문에 같은 말에도 대답이 달라진다",
  code: [["코드 보기 — 뽑는 두 줄", "llm-study/llm/generate.py · generate", [
    ["        probs = F.softmax(last, dim=-1)", "점수를 확률로 바꾸고"],
    ["        next_idx = torch.multinomial(probs, num_samples=1)", "multinomial = 확률대로 제비뽑기. num_samples=1 은 하나만"],
  ]]] },

{ name: "언제 멈추나",
  head: "첫 줄바꿈에서 자른다",
  sub: "모델은 대답이 끝났다는 것을 모릅니다. 시키는 대로 다음 조각을 계속 낼 뿐이라, 교재에서 본 대로 다음 '사용자:' 줄까지 지어냅니다. 그래서 언제 멈출지는 대화 프로그램이 정해 줘야 합니다.",
  show() {
    const prompt = promptOf("심심해");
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
      say("모델이 대답에서 멈추지 않고, 사용자의 다음 말까지 지어냅니다.\n교재에서는 대답 뒤에 늘 다음 대화가 이어졌기 때문입니다.");
    }, true);
    const cut = button("첫 줄바꿈에서 자르기", () => {
      const first = full.split("\n")[0].trim();
      $("#text").innerHTML = `${esc(prompt)} <span class="tk">${esc(first)}</span>`;
      say("초록색 부분만 대답으로 보여 줍니다.\n실제 대화에서는 줄바꿈이 뽑히는 순간 멈추기 때문에, 뒷부분은 아예 만들지 않습니다.");
    });
    cut.disabled = true;
  },
  items: [
    ["왜 줄바꿈이 끝 표시인가", `<p>교재에서 봇의 대답은 항상 <b>한 줄</b>이었습니다. 그러니 줄바꿈이 나왔다는 것은 대답이 끝났다는 뜻입니다.</p>`],
    ["그 밖의 안전장치", `<ul><li>줄바꿈이 끝내 안 나와도 60조각에서 멈춥니다</li><li>모델은 128조각까지만 읽을 수 있어서, 글이 그보다 길어지면 앞을 잘라 내고 넣습니다</li></ul>`],
    ["이전 대화는 기억하지 못한다", `<p>말을 걸 때마다 대화 프로그램은 <code>사용자: (방금 한 말) 봇:</code> 만 새로 만들어 모델에 넣습니다. 앞서 나눈 대화는 넣지 않습니다. 모델은 넣어 준 글만 읽으니, 방금 전 대화도 모릅니다.</p>`],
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
