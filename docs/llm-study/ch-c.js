// 8 · 10 · 11단계. 진짜 데이터 · 부품 교체 실험 · 온도와 마무리
(() => {

// ============ 8. 진짜 데이터 ============
// 학습 글 앞부분을 [질문, 대답] 쌍으로 (마지막은 중간에서 잘려 있어 뺀다)
const dialogs = D.sample.split("\n\n").slice(0, -1).map((d) => d.split("\n").map((line) => line.replace(/^(사용자|봇): /, "")));
const bubbles = (q, a) => `<div class="bubble me">${esc(q)}</div><div class="bubble bot">${esc(a)}</div>`;

CH[9] = [
{ name: "진짜 대화",
  head: "교재를 사람이 쓴 대화 1만 개로 바꿨다",
  sub: "2장에서 만든 연습용 교재는 질문이 15가지뿐이라, 모델이 통째로 외워 버렸습니다. 외우기만 한 모델은 처음 보는 말에 제대로 대답하지 못합니다. 그래서 인터넷에 공개된 한국어 대화 11,823개로 교재를 바꿨습니다.",
  show() {
    stage.innerHTML = `<div class="chat" id="chat"></div><div class="label">내 학습 글에 실제로 들어 있는 대화</div>`;
    let i = 0;
    const add = () => {
      const chat = $("#chat");
      chat.insertAdjacentHTML("beforeend", bubbles(...dialogs[i++ % dialogs.length]));
      while (chat.children.length > 6) chat.firstElementChild.remove();
    };
    button("대화 하나 더 보기", () => { add(); say("모델은 이런 대화 1만 개로 다음 조각 맞히기를 연습하며 말투를 배웠습니다."); }, true);
    add(); add();
    say("'대화 하나 더 보기'를 눌러 어떤 글을 배웠는지 보세요.");
  },
  items: [
    ["연습용 교재와 비교", `<table><tr><th></th><th>연습용 (2장)</th><th>진짜 대화</th></tr>
      <tr><td>질문 종류</td><td>15가지</td><td>11,662가지</td></tr>
      <tr><td>글자 종류</td><td>69</td><td>1,244</td></tr>
      <tr><td>학습 글 길이</td><td>65,572자</td><td>413,139자</td></tr></table>`],
    ["어디서 왔나", `<p><a href="https://github.com/songys/Chatbot_data" target="_blank" rel="noopener"><code>songys/Chatbot_data</code></a> 라는 공개 데이터(MIT 라이선스)입니다. 질문과 대답이 나란히 적힌 표 파일(CSV, 쉼표로 칸을 나눈 파일)입니다. 이것을 2장과 똑같은 <code>사용자: / 봇:</code> 모양의 글로 바꿨습니다. 모양이 같아서 학습 프로그램은 거의 고치지 않아도 됐습니다.</p>`],
    ["손실이 갑자기 커졌다", `<p>교재를 바꾸자 손실(감점)이 0.19 에서 1.64 로 커졌습니다. 모델이 나빠진 것이 아니라 <b>시험이 어려워진 것</b>입니다.</p><p>연습용 교재에서는 시험에도 이미 외운 질문이 나왔습니다. 그래서 0.19 였습니다. 이번에는 처음 보는 질문으로 시험을 봅니다.</p>`],
  ],
  sum: "교재가 다양해야, 문장을 외우는 대신 말투를 배운다",
  code: [["코드 보기 — 대화를 글로 바꾸기", "llm-study/data/make_dataset.py · write", [
    ['    text = "\\n".join(f"사용자: {q}\\n봇: {a}\\n" for q, a in pairs)', "(질문, 대답) 쌍마다 두 줄짜리 대화를 만들고, 사이에 빈 줄을 끼워 이어 붙입니다"],
  ]]] },

{ name: "나눠 담기",
  head: "시험 문제가 문제집에 있으면 안 된다",
  sub: "모델이 정말 배웠는지 보려면 처음 보는 문제로 시험을 봐야 합니다. 그래서 대화의 10% 를 시험용(검증용)으로 빼 두고, 나머지 90% 로만 공부시킵니다. 그런데 질문은 같고 대답만 다른 대화들이 있어서, 아무렇게나 나누면 시험 문제가 문제집에 섞입니다.",
  show() {
    const all = [
      ["고양이 키우고 싶어", "자신을 먼저 키우세요."], ["고양이 키우고 싶어", "가족들과 상의해보세요."],
      ["고마워.", "감사합니다."], ["몸이 찌뿌둥해", "스트레칭을 해보세요."], ["물이 안나온데", "조금만 참고 기다려 보세요."], ["정말 난감하다", "난처한 일이 있었나봐요."],
    ];
    const side = (title, list, cls) => `<div class="stack" style="width:260px"><b>${title}</b>${list.map((i) => node(all[i][0], all[i][1], i < 2 ? cls : "")).join("")}</div>`;
    const draw = (train, val, cls) => (stage.innerHTML = `<div class="row">${side("학습용 (문제집)", train, cls)}${side("검증용 (시험지)", val, cls)}</div>`);
    stage.innerHTML = `<div class="stack">${all.map(([q, a], i) => node(q, a, i < 2 ? "on" : "")).join("")}</div>`;
    say("파란 두 개는 질문이 같고 대답만 다릅니다. 문제집과 시험지로 어떻게 나눌까요?");
    button("대화 단위로 나누기", () => { draw([0, 2, 4, 5], [1, 3], "warn"); say("같은 질문이 문제집에도 있고 시험지에도 있습니다.\n모델이 공부할 때 본 문제가 시험에 나오니, 실제 실력보다 시험을 잘 본 것처럼 보입니다."); });
    button("질문 단위로 나누기", () => { draw([2, 3, 4, 5], [0, 1], "good"); say("같은 질문은 묶어서 한쪽에만 넣었습니다.\n시험지에는 모델이 공부할 때 못 본 질문만 있습니다."); }, true);
  },
  items: [
    ["검증 손실이라는 말", `<p>시험지에서 나온 감점을 <b>검증 손실</b>이라고 합니다. 이 페이지에서 모델끼리 실력을 비교할 때는 늘 이 숫자를 씁니다. 낮을수록 처음 보는 글을 잘 맞힌다는 뜻입니다.</p>`],
    ["나눈 결과", `<table><tr><th></th><th>대화 수</th><th>글자 수</th></tr><tr><td>학습용 (train.txt)</td><td>10,637</td><td>413,139</td></tr><tr><td>검증용 (val.txt)</td><td>1,186</td><td>46,705</td></tr></table>
      <p>질문 11,662가지 중 10%인 1,166가지를 시험용으로 뺐습니다.</p>`],
    ["실제로 겪은 일", `<p>처음에는 대화 단위로 나눴더니, 양쪽에 겹치는 질문이 <b>32개</b> 있었습니다. 질문 단위로 나누자 <b>0개</b>가 됐습니다. 이렇게 시험 문제가 공부할 글에 섞여 들어가는 것을 <b>데이터 누수</b>(data leakage)라고 합니다.</p>`],
  ],
  sum: "같은 질문은 한 묶음으로, 묶음째 한쪽에만 보낸다",
  code: [["코드 보기 — 질문으로 묶어서 나누기", "llm-study/data/make_dataset.py · split_by_question", [
    ["    groups = {}\n    for q, a in pairs:\n        groups.setdefault(q, []).append((q, a))", "같은 질문의 대화를 한 묶음으로 모읍니다. setdefault 는 '그 질문 칸이 없으면 빈 리스트를 만들고, 있으면 그걸 돌려줘'"],
    ["    questions = list(groups)\n    random.seed(0)\n    random.shuffle(questions)", "질문 목록을 섞습니다. 시드가 0 이라 몇 번을 돌려도 같은 순서"],
    ["    n_val = len(questions) // 10\n    val_questions = questions[:n_val]\n    train_questions = questions[n_val:]", "앞의 10% 질문은 시험용, 나머지는 학습용. // 는 몫만 남기는 나눗셈"],
  ]]] },

{ name: "외우기",
  head: "공부한 문제만 잘 풀기 시작하는 순간이 있다",
  sub: "같은 교재로 너무 오래 공부시키면, 모델이 말투를 배우는 대신 교재를 통째로 외우기 시작합니다. 이것을 과적합(overfitting)이라고 합니다. 그래프에서는 문제집 감점(파랑)은 계속 줄어드는데 시험 감점(주황)이 다시 늘어나는 모양으로 보입니다.",
  show() {
    const h = D.logs.swiglu;
    const series = [
      { name: "학습용 (공부한 글)", color: "#0075de", points: h.slice(1).map((d) => [d.step, d.train]) },
      { name: "검증용 (처음 보는 글)", color: "#dd5b00", points: h.slice(1).map((d) => [d.step, d.val]) },
    ];
    const best = h.reduce((a, d, i) => (d.val < h[a].val ? i : a), 0);
    stage.innerHTML = `<div id="g" class="chart"></div><div class="sliders"><label>어디까지 공부했나 <input type="range" id="k" min="2" max="${h.length - 1}" value="3"> <b id="kv"></b></label></div>`;
    const update = () => {
      const i = +$("#k").value, d = h[i];
      $("#g").innerHTML = chart(series, d.step);
      $("#kv").textContent = fmt(d.step) + "번";
      say(`학습용 ${d.train.toFixed(2)} · 검증용 ${d.val.toFixed(2)}\n` + (i < best ? "두 선이 같이 내려갑니다. 모델이 아직 배우는 중입니다." : i === best ? "처음 보는 글을 가장 잘 맞히는 때입니다. 이때의 모델을 저장합니다." : "공부한 글은 점점 더 잘 맞히는데, 처음 보는 글은 점점 못 맞힙니다. 외우고 있습니다."));
    };
    $("#k").oninput = update;
    button("가장 좋았던 곳 보기", () => { $("#k").value = best; update(); }, true);
    button("끝까지 공부시키기", () => { $("#k").value = h.length - 1; update(); });
    update();
  },
  items: [
    ["시험공부로 치면", `<p>문제집의 "3번 답은 ②" 를 통째로 외운 학생은 문제집을 다시 풀면 100점이지만, 숫자만 바꾼 시험에서는 틀립니다. 외우기만 한 모델도 그렇습니다.</p>`],
    ["덜 배움과 외움 구분하기", `<table><tr><th></th><th>학습용 손실</th><th>검증용 손실</th><th>할 일</th></tr>
      <tr><td>덜 배움</td><td>내려가는 중</td><td>내려가는 중</td><td>더 공부시키기</td></tr>
      <tr><td>외움</td><td>내려감</td><td><b>올라감</b></td><td>학습을 멈추거나, 외우기를 막는 장치 달기</td></tr></table>`],
    ["그래서 가장 좋았을 때를 저장", `<p>마지막 모델이 아니라, 검증 손실이 가장 낮았던 순간의 모델을 파일로 남깁니다.</p>`],
    ["이 그래프는", `<p>10장에서 부품을 바꾸던 중간 모델(SwiGLU 까지 바꾼 것)의 실제 학습 기록입니다. 외우는 모습이 가장 또렷해서 골랐습니다. 손실은 조각 하나를 맞힐 때의 감점이고, 차이가 잘 보이도록 학습 전의 첫 점(6.4)은 뺐습니다.</p>
      <p>외우기를 막는 장치(옆의 <a href="#9/3">지우개</a>)를 켠 모델인데도 결국 외웠습니다. 지우개는 외우는 것을 늦춰 줄 뿐 없애지는 못합니다. 그래서 가장 좋았을 때를 저장해 두는 것이 중요합니다.</p>`],
  ],
  sum: "검증 손실이 올라가기 시작하면 외우는 중이다",
  code: [["코드 보기 — 가장 좋았을 때만 저장", "llm-study/llm/train.py · train", [
    ['            if losses["val"] < best_val:\n                best_val = losses["val"]\n                save_model()', "이번 검증 손실이 지금까지의 최저 기록보다 낮을 때만 파일을 덮어씁니다"],
  ]]] },

{ name: "지우개",
  head: "일부러 숫자를 지워서 외우기를 막는다",
  sub: "교재를 외우는 것을 늦추는 장치가 dropout(드롭아웃)입니다. 모델이 문제를 풀 때마다, 학습 프로그램이 모델 안에서 계산 중인 숫자의 20% 를 무작위로 골라 0 으로 지웁니다. 어느 숫자가 사라질지 매번 달라서, 몇몇 숫자에만 기대어 외울 수 없게 됩니다.",
  show() {
    stage.innerHTML = `<div class="label" id="mode">칸 하나 = 모델 안에서 계산 중인 숫자 하나</div>${cells(160, () => "on")}`;
    const set = (drop) => {
      let n = 0;
      stage.querySelectorAll(".cells i").forEach((c) => {
        const off = drop && Math.random() < C.dropout;
        n += off;
        c.className = off ? "off" : "on";
      });
      return n;
    };
    button("학습 한 번 하기", () => { const n = set(true); $("#mode").textContent = "학습 중"; say(`모델이 160개 중 ${n}개가 지워진 채로 문제를 풉니다. (평균 20%)\n다시 누르면 다른 자리가 지워집니다.`); }, true);
    button("대화하기", () => { set(false); $("#mode").textContent = "대화 중"; say("대화할 때는 하나도 지우지 않습니다. 연습은 일부러 어렵게 하고, 실전에서는 실력을 다 씁니다."); });
    say("'학습 한 번 하기'를 여러 번 눌러 보세요.");
  },
  items: [
    ["조별 과제 비유", `<p>발표 날마다 누가 결석할지 모른다면, 한 사람에게만 다 맡길 수 없습니다. 모두가 내용을 알아 둬야 합니다. 계산 중인 숫자도 어느 것이 지워질지 모르니, 모델은 몇 개에만 기대지 않고 여러 숫자를 골고루 쓰도록 배웁니다.</p>`],
    ["세 모델을 비교했다", `<table><tr><th>모델</th><th>검증 손실</th><th>무슨 일이 있었나</th></tr>
      <tr><td>4층 · 128칸</td><td>1.88</td><td>학습이 끝날 때까지 손실이 내려가는 중이었음 → 덜 배움</td></tr>
      <tr><td>6층 · 256칸, 지우개 없음</td><td>1.72 → 2.19</td><td>1.72까지 내려갔다가 2.19로 다시 올라감 → 외움</td></tr>
      <tr><td>6층 · 256칸, 지우개 20%</td><td><b>1.64</b></td><td>거의 안 올라감 → 이 모델로 정함</td></tr></table>
      <p>글자를 하나씩 읽던 때의 기록이고, 모델마다 <b>한 번씩만</b> 학습한 결과입니다. 같은 모델을 세 번 학습해 평균을 내면 1.6566 입니다. 다른 장의 비교 표에는 이 평균을 씁니다.</p>`],
    ["왜 큰 모델에 필요했나", `<p>모델이 크면 외울 수 있는 양도 많습니다. 대화가 1만 개뿐인데 모델만 키우면 교재를 더 빨리 외울 뿐입니다. 그래서 모델을 키우면서 외우기를 막는 장치를 같이 달았습니다.</p>`],
  ],
  sum: "학습할 때만, 계산 중인 숫자의 20% 를 지운다. 대화할 때는 하나도 지우지 않는다",
  code: [["코드 보기 — dropout 부품", "llm-study/llm/model.py · Block", [
    ["        self.drop = nn.Dropout(config.dropout)", "설정한 비율(0.2)만큼 지우는 부품. model.eval()(모델을 시험 · 대화용으로 바꾸는 명령)을 부르면 알아서 꺼집니다"],
    ["        x = x + self.drop(self.attn(self.ln1(x)))", "attention 의 결과에 지우개를 한 번 댄 뒤 더합니다"],
  ]]] },
];

// ============ 10. 부품 교체 실험 ============
// [이름, 평균 검증 손실(글자당), 파라미터 수, 세 번의 범위, 직전 대비]
const RESULTS = [
  ["출발", 1.7074, "5,297,152", "1.6984 ~ 1.7134", "기준"],
  ["+ RMSNorm", 1.7119, "5,293,824", "1.7105 ~ 1.7128", "+0.26% (차이 없음)"],
  ["+ RoPE", 1.7028, "5,261,056", "1.6947 ~ 1.7075", "−0.53%"],
  ["+ SwiGLU", 1.687, "5,260,024", "1.6817 ~ 1.6921", "−0.93%"],
  ["+ SDPA", 1.687, "5,260,024", "1.6817 ~ 1.6921", "0% (속도만)"],
  ["+ weight tying", 1.6583, "4,997,880", "1.6575 ~ 1.6589", "−1.70%"],
];
const slider = (label, id, min, max, step, value) => `<label>${label} <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"> <b></b></label>`;

CH[11] = [
{ name: "실험 결과",
  head: "부품을 하나씩 갈아 끼우며 쟀다",
  sub: "9장까지의 모델은 2019년에 나온 GPT-2 의 설계를 따라 만든 것입니다. 그 뒤로 더 나은 부품이 많이 나왔습니다. 그래서 부품을 하나씩 요즘 것으로 갈아 끼우고, 그때마다 모델을 새로 학습시켜 시험을 보게 했습니다.",
  show() {
    const notes = [
      "RMSNorm (숫자 크기를 맞추는 부품): 시험 결과는 차이가 없었습니다.\n계산이 더 단순해서 RMSNorm 을 쓰기로 했습니다.",
      "RoPE (조각의 순서를 알려 주는 부품): 처음으로 확실히 좋아졌습니다.",
      "SwiGLU (혼자 정리하는 부품에 문을 단 것): 더 좋아졌습니다.",
      "SDPA (attention 을 빠르게 계산하는 함수): 손실은 똑같고 속도만 빨라졌습니다.\n같은 계산을 빨리 하는 것이니 똑같아야 정상입니다.",
      "weight tying (입구와 출구의 표를 하나로 합친 것): 파라미터를 줄였는데 가장 크게 좋아졌습니다.\n처음보다 2.9% 좋아졌습니다.",
    ];
    stage.innerHTML = `<div class="bars" id="res"></div><div class="label">처음 보는 글로 시험 본 감점(검증 손실) — 막대가 짧을수록 좋음. 차이가 보이게 1.60 부터 그림</div>`;
    let n = 1;
    const draw = () => ($("#res").innerHTML = RESULTS.slice(0, n).map((r, i) => bar(r[0], (r[1] - 1.6) / 0.12, r[1].toFixed(4), i === n - 1 ? "hot" : "blue")).join(""));
    const label = () => (n < RESULTS.length ? `${RESULTS[n][0].slice(2)} 끼우기` : "처음부터");
    const b = button(label(), () => {
      if (n === RESULTS.length) return go(location.hash);
      n++;
      draw();
      say(notes[n - 2]);
      b.textContent = label();
    }, true);
    draw();
    say("부품을 하나씩 끼워 보세요. 앞에서 바꾼 부품은 그대로 둔 채 다음 부품을 바꿉니다.");
  },
  items: [
    ["부품이 하는 일", `<table><tr><th>부품</th><th>하는 일</th><th>자세히</th></tr>
      <tr><td>RMSNorm</td><td>조각의 숫자가 너무 크거나 작아지지 않게 맞춘다</td><td><a href="#11/1">보기</a></td></tr>
      <tr><td>RoPE</td><td>조각이 몇 번째 자리에 있는지 알려 준다</td><td><a href="#11/2">보기</a></td></tr>
      <tr><td>SwiGLU</td><td>조각이 혼자 정리할 때, 필요한 내용만 내보낸다</td><td><a href="#11/3">보기</a></td></tr>
      <tr><td>SDPA</td><td>attention 을 똑같은 결과로 더 빨리 계산한다</td><td><a href="#11/4">보기</a></td></tr>
      <tr><td>weight tying</td><td>입구와 출구가 표 하나를 같이 쓴다</td><td><a href="#11/5">보기</a></td></tr></table>
      <p>앞의 넷은 Llama 같은 요즘 모델이 쓰는 부품입니다. 마지막 것은 GPT-2 에도 있었는데 내 처음 모델에서 빠뜨린 것입니다.</p>`],
    ["왜 한 번에 하나씩", `<p>다섯 개를 한꺼번에 바꾸면, 좋아져도 어느 부품 덕인지 알 수 없습니다. 하나는 좋아지게 하고 하나는 나빠지게 해서, 겉으로는 변화가 없어 보일 수도 있습니다.</p>`],
    ["왜 세 번씩", `<p>학습에는 운이 섞입니다. 어느 토막을 먼저 풀었는지에 따라서도 결과가 조금 달라집니다. 같은 모델인데도 무작위의 출발값(<b>시드</b>)이 다르면 손실이 1% 안팎까지 차이 났습니다.</p>
      <p>그래서 부품을 바꿀 때마다 시드 1 · 2 · 3 으로 세 번 학습해 평균을 비교했습니다. 세 번의 결과가 이전 모델의 결과와 겹치면 "운일 수 있다" 고 보고 "차이 없음" 으로 적었습니다.</p>`],
    ["숫자 전체", `<table><tr><th>모델</th><th>파라미터</th><th>평균 손실</th><th>세 번의 범위</th><th>직전보다</th></tr>
      ${RESULTS.map((r) => `<tr><td>${r[0]}</td><td>${r[2]}</td><td>${r[1].toFixed(4)}</td><td>${r[3]}</td><td>${r[4]}</td></tr>`).join("")}</table>`],
    ["솔직한 결론", `<p>손실은 2.9% 내려갔지만, 대화를 해 보면 질문에 잘 안 맞는 대답은 여전했습니다. 부품을 바꾸면 모델이 <b>같은 교재를 조금 더 잘 배울</b> 뿐입니다. 대답을 정말 좋게 하려면 교재(대화 1만 개)가 더 많아야 하고 모델도 더 커야 합니다.</p>`],
  ],
  sum: "한 번에 하나씩 바꾸고, 세 번씩 학습한다. 운으로 생길 수 있는 차이보다 커야 진짜 효과다" },

{ name: "크기 맞추기 · RMSNorm",
  head: "숫자의 크기를 1 근처로 맞춘다",
  sub: "조각의 메모(숫자 256개)는 층을 지날 때마다 계속 더해지고 곱해져서, 숫자가 너무 커지거나 작아질 수 있습니다. 그러면 학습이 불안해집니다. 그래서 부품에 넣기 전마다, 조각의 숫자 256개가 대체로 얼마나 큰지 잰 다음, 256개를 모두 그 값으로 나눕니다.",
  show() {
    stage.innerHTML = `<div class="flow">${[8, -6, 2, 4].map((v) => `<input type="number" value="${v}" aria-label="숫자" style="width:100px">`).join("")}</div><div class="arrow">↓ 크기 맞추기</div><div class="chips" id="out"></div><div class="mono" id="how"></div>`;
    const inputs = stage.querySelectorAll("input");
    const calc = () => {
      const x = [...inputs].map((i) => +i.value);
      const mean = x.reduce((a, v) => a + v * v, 0) / x.length, size = Math.sqrt(mean + 1e-6);
      $("#out").innerHTML = x.map((v) => chip((v / size).toFixed(2), "", "green")).join("");
      $("#how").textContent = `① 숫자를 각각 제곱해서 평균 냄 : ${mean.toFixed(1)}\n② 루트를 씌움 → 이 줄의 크기 : ${size.toFixed(2)}\n③ 모든 숫자를 ${size.toFixed(2)} 로 나눔`;
    };
    inputs.forEach((i) => (i.oninput = calc));
    button("숫자를 100배로 키우기", () => {
      inputs.forEach((i) => (i.value = +i.value * 100));
      calc();
      say("넣은 숫자는 100배가 됐는데 나온 숫자는 그대로입니다.\n'어느 칸이 어느 칸보다 몇 배 큰가' 만 남기고, 전체 크기는 지웁니다.");
    }, true);
    button("처음 숫자로", () => go(location.hash));
    calc();
    say("조각 하나의 숫자가 네 개뿐이라고 해 봅시다. 위 칸의 숫자를 바꿔 보세요.");
  },
  items: [
    ["음량 자동 조절", `<p>영상마다 소리 크기가 들쭉날쭉할 때, 재생기가 알아서 비슷한 크기로 맞춰 주면 듣기 편합니다. 말의 내용은 그대로이고 크기만 바뀝니다. 조각의 숫자에 그 일을 해 주는 부품입니다.</p>`],
    ["원래 것(LayerNorm)에서 바뀐 점", `<p>원래 쓰던 LayerNorm 은 두 가지 일을 했습니다. ① 평균을 빼서 숫자들의 가운데를 0 으로 옮기고 ② 크기를 맞췄습니다. <b>RMSNorm</b> 은 ②만 합니다. 할 일이 줄어 계산이 간단해지고, 파라미터도 3,328개 줄었습니다.</p>
      <p>RMS 는 root mean square 의 줄임말로, 위 그림의 ① ② "제곱해서 평균 낸 뒤 루트" 라는 뜻입니다.</p>`],
    ["결과", `<p>손실이 1.7074 에서 1.7119 가 됐습니다(+0.26%). 같은 모델을 다시 학습하기만 해도 이만큼은 달라지므로 <b>차이 없음</b>입니다. 성적이 같다면 더 단순한 쪽이 낫고, 요즘 모델도 RMSNorm 을 써서 그대로 두었습니다.</p>`],
  ],
  sum: "조각의 숫자 256개가 대체로 얼마나 큰지 재서, 256개를 모두 그 값으로 나눈다",
  code: [["코드 보기 — RMSNorm", "llm-study/llm/model.py · RMSNorm", [
    ["        ms = x.pow(2).mean(dim=-1, keepdim=True)", "① 제곱해서 평균. dim=-1 은 '줄 방향으로', keepdim 은 나중에 나눌 수 있게 모양을 유지"],
    ["        x = x / torch.sqrt(ms + self.eps)", "② ③ 루트를 씌워 나눕니다. eps 는 0 으로 나누는 것을 막는 아주 작은 수"],
    ["        return x * self.weight", "마지막에 칸마다 숫자를 하나씩 곱합니다. 이 숫자는 학습으로 정해져서, 모델이 중요한 칸을 다시 키울 수 있습니다"],
  ]]] },

{ name: "순서 알려 주기 · RoPE",
  head: "순서를 '회전' 으로 알려 준다",
  sub: "'안 먹고 자' 와 '먹고 안 자' 는 낱말이 같고 순서만 다릅니다. 그런데 attention 은 앞 조각이 몇 칸 앞에 있는지 모릅니다. RoPE 는 조각의 숫자를 둘씩 묶어 화살표로 보고, 자리 번호만큼 시계바늘처럼 돌려 둡니다. 그러면 두 화살표가 벌어진 정도가 곧 거리입니다.",
  show() {
    const STEP = 0.4; // 그림에서 한 자리마다 도는 각도(라디안)
    stage.innerHTML = `<div class="sliders">${slider("'안' 의 자리", "a", 0, 8, 1, 0)}${slider("'자' 의 자리", "b", 0, 8, 1, 2)}</div><div id="pic"></div>`;
    const A = $("#a"), B = $("#b");
    const update = () => {
      const a = +A.value, b = +B.value;
      A.nextElementSibling.textContent = a + 1 + "번째";
      B.nextElementSibling.textContent = b + 1 + "번째";
      const arrow = (p, color) => `<line x2="${55 * Math.cos(p * STEP)}" y2="${-55 * Math.sin(p * STEP)}" stroke="${color}" stroke-width="5" stroke-linecap="round" opacity=".85"/>`;
      $("#pic").innerHTML = `<svg viewBox="-70 -70 140 140" width="220" role="img" aria-label="자리만큼 돌아간 화살표 두 개"><circle r="55" fill="none" stroke="#c8c4be"/>${arrow(a, "#0075de")}${arrow(b, "#dd5b00")}</svg><div class="label"><b style="color:#0075de">● 안</b> &nbsp; <b style="color:#dd5b00">● 자</b></div>`;
      say(`'안' 은 ${a + 1}번째, '자' 는 ${b + 1}번째 조각입니다. 뒤에 있을수록 화살표를 더 돌립니다.\n${Math.abs(b - a)}칸 떨어져 있어서 두 화살표가 ${Math.round((Math.abs(b - a) * STEP * 180) / Math.PI)}도 벌어졌습니다.`);
    };
    A.oninput = B.oninput = update;
    button("둘 다 같이 뒤로 밀기", () => {
      const a = +A.value, b = +B.value, low = Math.min(a, b);
      const shift = Math.max(a, b) < 8 ? 1 : -low;
      A.value = a + shift;
      B.value = b + shift;
      update();
      say(`둘 다 한 칸씩 움직여 같이 돌았지만, 벌어진 각도는 그대로입니다. (거리 ${Math.abs(b - a)}칸)\n문장의 앞에 있든 뒤에 있든, 같은 거리면 똑같이 벌어집니다.`);
    }, true);
    update();
  },
  items: [
    ["숫자가 왜 화살표야", `<p>숫자 두 개 [3, 4] 는 "오른쪽으로 3, 위로 4" 라고 읽으면 종이 위의 화살표 하나가 됩니다. 그래서 조각의 숫자를 둘씩 짝지으면 화살표 여러 개로 볼 수 있습니다.</p>
      <p>화살표를 돌리면 방향만 바뀌고 길이는 그대로입니다. 조각이 갖고 있던 내용을 망가뜨리지 않으면서 자리 표시를 얹을 수 있습니다.</p>`],
    ["왜 돌리면 거리를 알 수 있나", `<p>1번째 자리는 그대로 두고, 2번째는 한 눈금, 3번째는 두 눈금 돌립니다. 그러면 두 조각의 화살표가 벌어진 각도는 <b>몇 칸 떨어져 있나</b>에 따라 정해집니다.</p>
      <p>attention 의 점수는 질문과 명찰이 "얼마나 같은 방향인가" 로 정해집니다(<a href="#5/3">4장 계산</a>). 둘을 돌려 두었으니, 점수에 거리가 저절로 섞여 들어갑니다.</p>`],
    ["실제로는 화살표가 여러 개", `<p>갈래마다 조각의 질문과 명찰을 숫자 32개로 적는데(4장), 이 32개를 둘씩 짝지어 화살표 16개로 봅니다. 16개가 도는 속도는 서로 다릅니다. 시계의 초침과 시침처럼, 빨리 도는 것은 가까운 거리를 가려내고 천천히 도는 것은 먼 거리를 가려냅니다. </p><p>그림은 쉽게 보려고 단순하게 그렸습니다. 두 화살표가 처음에 같은 방향이었다고 치고, 도는 각도도 보기 좋게 정했습니다. 실제로는 처음 방향이 조각마다 다르고, 거기에 자리만큼의 회전이 더해집니다.</p>`],
    ["결과", `<p>원래는 "1번째 자리", "2번째 자리" 마다 숫자 줄을 적어 둔 표(숫자 32,768개)를 따로 만들어, 조각의 메모에 더했습니다. 이제 그 표가 필요 없습니다. 손실은 0.53% 줄었고, 배우는 속도도 빨라졌습니다. 300번 고친 뒤 본 시험의 손실이 3.29 에서 3.02 로 내려갔습니다.</p>`],
  ],
  sum: "자리 번호만큼 화살표를 돌려 두면, attention 점수에 '몇 칸 떨어졌나' 가 담긴다",
  code: [["코드 보기 — 두 칸씩 돌리기", "llm-study/llm/model.py · apply_rope", [
    ["    a = t[..., 0::2]\n    b = t[..., 1::2]", "짝의 첫째 칸들과 둘째 칸들을 따로 꺼냅니다. 0::2 는 '0번부터 두 칸 간격'"],
    ["    new_a = a * cos - b * sin\n    new_b = a * sin + b * cos", "화살표 (a, b) 를 정해진 각도만큼 돌리는 수학 공식"],
    ["    return torch.stack([new_a, new_b], dim=-1).flatten(-2)", "다시 원래 순서대로 끼워 넣습니다"],
  ]]] },

{ name: "문 달기 · SwiGLU",
  head: "'내용' 을 '문' 으로 여닫는다",
  sub: "4장에서 조각이 혼자 메모를 정리하는 부품(FFN)은 숫자 256개를 더 많이 늘렸다가 다시 256개로 줄입니다. 이때 늘린 숫자마다 문을 하나씩 달아, 필요한 것은 내보내고 필요 없는 것은 막게 했습니다. 문을 얼마나 열지도 모델이 정합니다.",
  show() {
    stage.innerHTML = `<div class="sliders">${slider("문 (얼마나 열까)", "g", -5, 5, 0.5, 2)}${slider("내용", "u", -5, 5, 0.5, 3)}</div><div class="flow" id="pic"></div>`;
    const G = $("#g"), U = $("#u");
    const update = () => {
      const g = +G.value, u = +U.value, s = g / (1 + Math.exp(-g));
      G.nextElementSibling.textContent = g;
      U.nextElementSibling.textContent = u;
      $("#pic").innerHTML = `${node("문 " + g, "SiLU 를 지나면 " + s.toFixed(2), "on")}<span class="arrow">×</span>${node("내용 " + u, "그대로", "on")}<span class="arrow">=</span>${node((s * u).toFixed(2), "내보내는 값", "good")}`;
      say(g <= -3 ? "문이 거의 닫혔습니다. 내용이 무엇이든 0 에 가깝게 나갑니다." : g >= 1 ? "문이 열려 있어 내용이 크게 나갑니다. 문을 더 열수록 더 크게 나갑니다." : "문이 거의 닫혀 있어 내용이 조금만 나갑니다.");
    };
    G.oninput = U.oninput = update;
    button("문 닫기", () => { G.value = -5; update(); });
    button("문 열기", () => { G.value = 3; update(); }, true);
    update();
  },
  items: [
    ["원래 것(ReLU)과 다른 점", `<p><b>ReLU</b> 는 "음수면 막고, 양수면 그대로 내보낸다" 는 고정된 규칙이었습니다. SwiGLU 는 문을 여는 정도를 조각의 내용을 보고 계산합니다. 그 계산에 쓰는 파라미터를 학습으로 맞추기 때문에, 언제 열고 언제 닫을지를 모델이 배웁니다.</p>`],
    ["SiLU 가 뭐야", `<p>문의 숫자를 "얼마나 열렸나" 로 바꾸는 함수입니다. 0 보다 한참 작은 수는 거의 0(닫힘), 큰 양수는 거의 그대로(열림) 내보냅니다. ReLU 처럼 0 에서 딱 꺾이지 않고 부드럽게 휘어 있습니다.</p>`],
    ["공정한 비교", `<p>문을 달면 문에 쓸 파라미터가 더 필요해서 모델이 커집니다. 그러면 좋아져도 "모델이 커져서" 인지 "문을 달아서" 인지 알 수 없습니다. 그래서 늘리는 개수를 1,024개에서 <b>682개</b>로 줄여, 모델 전체의 파라미터 수를 거의 같게 맞췄습니다. 그래도 손실이 0.93% 줄었으니 <b>문을 단 덕</b>입니다.</p>`],
  ],
  sum: "내용 × 문. 무엇을 내보내고 무엇을 막을지도 학습한다",
  code: [["코드 보기 — SwiGLU", "llm-study/llm/model.py · FeedForward", [
    ["        hidden = int(4 * config.n_embd * 2 / 3)", "늘리는 개수 682"],
    ["        self.gate = nn.Linear(config.n_embd, hidden)\n        self.up = nn.Linear(config.n_embd, hidden)", "문을 만드는 계산 부품과 내용을 만드는 계산 부품"],
    ["        x = silu(self.gate(x)) * self.up(x)", "문(SiLU 를 씌운 것) × 내용"],
    ["        x = self.down(x)", "다시 256칸으로"],
  ]]] },

{ name: "더 빠르게 · SDPA",
  head: "같은 계산을 더 빠르게",
  sub: "4장에서는 원리를 알려고 attention 의 네 단계(점수 → 나누기 → 비율 → 섞기)를 직접 짰습니다. PyTorch(파이토치, torch)에는 이 네 단계를 한 번에 해 주는 함수가 이미 들어 있습니다. 그것으로 바꿨습니다. 결과는 같고 속도만 달라집니다.",
  show() {
    stage.innerHTML = `<div class="bars">${bar("직접 짠 코드", 0, "", "blue")}${bar("PyTorch 내장", 0, "", "green")}</div><div class="label">attention 계산 시간 — 실제로는 1ms(1,000분의 1초) 단위라, 1,000배 느리게 보여 줍니다</div>`;
    const rows = stage.querySelectorAll(".bar");
    say("'경주 시키기'를 눌러 보세요.");
    const b = button("경주 시키기", async () => {
      const my = visit;
      b.disabled = true;
      say("두 쪽이 같은 계산을 합니다…");
      [2.21, 1.18].forEach((ms, k) => {
        const fill = rows[k].querySelector("i"), value = rows[k].lastElementChild;
        value.textContent = "";
        fill.style.transition = "none";
        fill.style.width = "0";
        fill.offsetWidth; // 0 으로 줄인 것을 먼저 반영
        fill.style.transition = `width ${ms}s linear`;
        fill.style.width = "100%";
        setTimeout(() => (value.textContent = ms + "ms"), ms * 1000);
      });
      await sleep(2400);
      if (my !== visit) return;
      b.disabled = false;
      say("답은 똑같고, 파이토치에 들어 있는 함수가 약 두 배 빠릅니다.");
    }, true);
  },
  items: [
    ["SDPA 가 뭐야", `<p>Scaled Dot Product Attention 의 줄임말입니다. <a href="#5/3">4장 계산해 보기</a>에서 한 줄씩 눌러 본 점수 → 나누기 → 비율 → 섞기를, 함수 하나가 한 번에 해 줍니다.</p>`],
    ["왜 빠른가", `<p>직접 짠 코드는 조각끼리의 점수를 전부 적은 큰 표를 만들어 저장해 둡니다. 파이토치 함수는 그 표를 통째로 저장하지 않고 조금씩 나눠 계산합니다. 저장하고 꺼내는 시간이 줄고, 그래픽카드 메모리도 28% 덜 씁니다.</p>`],
    ["얼마나 좋아졌나", `<table><tr><th></th><th>전</th><th>후</th></tr><tr><td>attention 시간</td><td>2.21ms</td><td>1.18ms</td></tr><tr><td>학습 전체 시간</td><td>312.9초</td><td>286.4초</td></tr><tr><td>검증 손실</td><td>1.6870</td><td>1.6870</td></tr></table>
      <p>손실이 소수점 넷째 자리까지 같습니다. 속도만 바꾸고 결과는 건드리지 않았다는 증거입니다.</p>`],
  ],
  sum: "같은 계산을 더 빨리 해 주는 함수로 바꿨다. 결과는 같고 시간이 줄었다",
  code: [["코드 보기 — 네 단계가 한 줄로", "llm-study/llm/model.py · CausalSelfAttention.forward", [
    ["        y =  F.scaled_dot_product_attention(q, k, v, is_causal=True)", "is_causal=True 가 '뒤는 보지 마' 라는 뜻. 직접 짠 코드의 마스크 두 줄이 이것 하나로 끝납니다"],
  ]]] },

{ name: "표 합치기 · weight tying",
  head: "표 하나를 입구와 출구에서 같이 쓴다",
  sub: "모델에는 모양이 똑같은 표가 두 개 있었습니다. 입구의 표는 조각 번호를 숫자 줄로 바꾸고(4장 임베딩), 출구의 표는 6층을 다 지난 숫자 줄을 보고 조각마다 점수를 매깁니다. 둘을 따로 배우게 하는 대신, 표 하나를 같이 쓰게 했습니다.",
  show() {
    const draw = (tied) => (stage.innerHTML = `<div class="stack">${[
      node(tied ? "표 A (같은 표)" : "표 A", "입구: 번호 → 숫자 줄 · 262,144개", tied ? "good" : "on"),
      node("블록 6층"),
      node(tied ? "표 A (같은 표)" : "표 B", tied ? "출구: 숫자 줄 → 점수 · 새 숫자 0개" : "출구: 숫자 줄 → 점수 · 262,144개", tied ? "good" : "warn"),
    ].join('<div class="arrow">↓</div>')}</div><div class="big">${tied ? "4,997,880" : "5,260,024"}개</div><div class="label">모델 전체의 파라미터 수</div>`);
    button("표를 하나로 합치기", () => { draw(true); say("파라미터 262,144개(약 5%)가 사라졌습니다. 그런데 시험 성적은 오히려 좋아졌습니다."); }, true);
    button("따로 두기", () => { draw(false); say("표가 두 개일 때입니다. 모델이 같은 조각에 대한 숫자를 입구와 출구에서 따로따로 배웁니다."); });
    draw(false);
    say("'표를 하나로 합치기'를 눌러 보세요.");
  },
  items: [
    ["왜 같은 표를 써도 되나", `<p>입구에서는 "'친구' 는 어떤 숫자 줄이지?" 하고 표를 찾습니다. 출구에서는 거꾸로 "블록을 다 지난 이 숫자 줄은 누구의 줄과 닮았지?" 하고 찾습니다. '친구' 의 줄과 많이 닮았으면 '친구' 에 높은 점수를 줍니다.</p>
      <p>둘 다 "조각마다 숫자 줄 하나" 가 적힌 표면 됩니다. 사전 한 권을 앞에서도 찾고 뒤에서도 찾는 셈이라, 두 권을 둘 필요가 없습니다.</p>
      <p>새로운 방법은 아닙니다. GPT-2 도 이렇게 하는데 내 처음 모델에는 빠져 있었습니다. (큰 모델 중에는 묶지 않는 것도 있습니다.)</p>`],
    ["조심했던 것", `<p>학습 전에는 표를 무작위 숫자로 채워 둡니다. 그 숫자가 크면 출구에서 나오는 점수도 터무니없이 커집니다. 실제로 그대로 합쳤더니, 아무것도 모를 때 6.9 여야 할 손실이 <b>242.7</b> 이 나왔습니다.</p><p>그래서 처음에 채우는 숫자를 0 에 가깝게(0.02 정도) 아주 작게 바꿨습니다.</p>`],
    ["결과", `<p>손실이 1.6870 에서 1.6583 이 됐습니다(−1.70%). 다섯 번의 교체 중 가장 크게 좋아졌습니다.</p>
      <p>표의 처음 숫자 크기도 같이 바꿨기 때문에, 정확히는 "표 묶기 + 작게 시작하기" 두 가지를 합친 효과입니다.</p>`],
  ],
  sum: "입구와 출구가 표 하나를 같이 쓴다. 모델은 작아지고 성적은 좋아졌다",
  code: [["코드 보기 — 묶는 한 줄", "llm-study/llm/model.py · GPT", [
    ["        self.lm_head.weight = self.wte.weight", "출구가 쓰는 표의 자리에 입구 표를 연결합니다. 복사가 아니라 같은 것 하나"],
    ["        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)", "표의 처음 값을 0 근처의 작은 무작위 숫자로"],
  ]]] },
];

// ============ 11. 온도와 마무리 ============
CH[12] = [
{ name: "온도 돌리기",
  head: "1등이 아닌 조각도 얼마나 자주 뽑을지 정하는 숫자",
  sub: "모델이 조각마다 점수를 내면, 대화 프로그램은 그 점수를 확률로 바꿔 하나를 뽑습니다. 바꾸기 전에 점수를 어떤 숫자로 나누는데, 그 숫자가 온도(temperature)입니다. 온도가 낮으면 1등만 뽑히다시피 하고, 높으면 낮은 순위도 자주 뽑힙니다.",
  show() {
    stage.innerHTML = `<div class="sliders">${slider("온도", "t", 0.1, 2, 0.1, 1)}</div><div class="label">'심심해' 에 대답할 때, 첫 조각 후보</div><div id="prob" class="bars"></div>`;
    const T = $("#t");
    let logits;
    const update = () => {
      const t = +T.value;
      T.nextElementSibling.textContent = t.toFixed(1);
      logits ||= run(promptOf("심심해")).logits;
      $("#prob").innerHTML = probBars(E.softmax(logits, t));
      say(t < 0.4 ? "거의 1등만 뽑힙니다. 대답이 늘 비슷해집니다." : t <= 0.8 ? "1등 쪽이 잘 뽑히지만 다른 것도 뽑힙니다. 내 모델과 대화할 때는 0.5 를 씁니다." : t <= 1.2 ? "모델이 낸 점수를 거의 그대로 씁니다. 확률이 여러 후보에 퍼져 있습니다." : "거의 아무거나 뽑힙니다. 말이 안 되는 대답이 늘어납니다.");
    };
    T.oninput = update;
    [0.2, 0.5, 1, 2].forEach((t) => button(`온도 ${t}`, () => { T.value = t; update(); }, t === 0.5));
    say("계산 중…");
    const my = visit;
    think().then(() => my === visit && update());
  },
  items: [
    ["후보 둘로 계산해 보기", `<p>모델이 후보 둘에 4점과 2점을 줬다고 해 봅시다. 온도로 나누고 나서 확률로 바꿉니다.</p><table><tr><th>온도</th><th>나눈 점수</th><th>확률</th></tr><tr><td>0.5</td><td>8 대 4</td><td>98% 대 2%</td></tr><tr><td>1</td><td>4 대 2</td><td>88% 대 12%</td></tr><tr><td>2</td><td>2 대 1</td><td>73% 대 27%</td></tr></table><p>누가 1등인지는 바뀌지 않습니다. 작은 숫자로 나누면 점수 차이가 벌어지고, 큰 숫자로 나누면 좁혀질 뿐입니다.</p>`],
    ["모델은 그대로", `<p>온도는 모델이 점수를 낸 <b>다음</b>에, 대화 프로그램이 뽑는 방법만 바꿉니다. 모델의 파라미터는 하나도 변하지 않으니 다시 학습할 필요가 없습니다.</p>`],
  ],
  sum: "온도가 낮으면 1등 위주라 대답이 비슷비슷하고, 높으면 다양하지만 말이 안 되는 대답이 섞인다",
  code: [["코드 보기 — 나누기 한 번", "llm-study/llm/generate.py · generate", [
    ["        last = last / temperature", "점수를 온도로 나눕니다. 0.5 로 나누면 점수 차이가 두 배로 벌어집니다"],
    ["        probs = F.softmax(last, dim=-1)", "그다음에 확률로"],
  ]]] },

{ name: "대답 비교",
  head: "같은 말에 다섯 번 대답시켜 보기",
  sub: "같은 말을 다섯 번씩 걸어 봅니다. 온도가 낮으면 대답이 서로 비슷하고, 높으면 제각각이면서 이상한 말이 섞입니다.",
  show() {
    stage.innerHTML = `<input id="q" value="심심해" maxlength="30" aria-label="할 말"><div class="chat" id="chat"></div>`;
    say("버튼을 하나씩 눌러 비교해 보세요.");
    const buttons = [["낮게 5번 (0.2)", 0.2], ["내 설정 5번 (0.5)", 0.5], ["높게 5번 (1.5)", 1.5]].map(([label, t]) => button(label, async () => {
      const my = visit, q = $("#q").value.trim();
      if (!q) return say("먼저 할 말을 써 주세요.");
      buttons.forEach((b) => (b.disabled = true));
      $("#chat").innerHTML = `<div class="bubble me">${esc(q)}</div>`;
      say("계산 중…");
      const seen = new Set();
      for (let i = 0; i < 5; i++) {
        await think();
        if (my !== visit) return;
        const a = answer(q, t);
        seen.add(a);
        $("#chat").insertAdjacentHTML("beforeend", `<div class="bubble bot">${esc(a)}</div>`);
      }
      buttons.forEach((b) => (b.disabled = false));
      say(`온도 ${t}: 다섯 번 중 서로 다른 대답 ${seen.size}가지`);
    }, t === 0.5));
  },
  items: [
    ["0.5 로 정한 이유", `<p>온도마다 모델에게 45번씩 대답하게 하고, 대답을 세어 봤습니다.</p><table><tr><th>온도</th><th>서로 다른 대답</th><th>교재에 없는 낱말이 든 대답</th></tr><tr><td>0.3</td><td>44 / 45</td><td>2 / 45</td></tr><tr><td><b>0.5</b></td><td>45 / 45</td><td>3 / 45</td></tr><tr><td>1.0</td><td>45 / 45</td><td>23 / 45</td></tr></table><p>"교재에 없는 낱말" 은 모델이 조각을 이어 붙이다가 지어낸 말로 보고 셌습니다. 온도 1.0 에서는 실제로 "꼬렸나봐요", "잡어나세요" 같은 말이 나왔습니다. 0.5 에서는 그런 말이 거의 없으면서 대답도 서로 겹치지 않았습니다.</p>`],
    ["손실로는 못 고른다", `<p>손실은 모델이 정답에 준 확률로 계산합니다. 하나를 뽑는 일과는 상관이 없어서, 온도를 바꿔도 손실은 그대로입니다. 그래서 대답을 직접 뽑아 보고 정했습니다.</p>`],
  ],
  sum: "내 모델의 대화 온도는 0.5",
  code: [["코드 보기 — 대화할 때 0.5", "llm-study/llm/generate.py · chat", [
    ['        print("봇:", reply(model, text, temperature=0.5))', "사용자의 말을 받아 온도 0.5 로 대답을 만들어 출력합니다"],
  ]]] },

{ name: "내 BPE 점검",
  head: "내가 짠 토크나이저는 제대로 만든 걸까",
  sub: "9장의 토크나이저(BPE)는 원리를 알려고 직접 짠 것입니다. 제대로 짰는지 확인하려고, 널리 쓰이는 라이브러리(tokenizers)에도 같은 글을 주고 조각 1,024종을 만들게 해서 결과를 비교했습니다.",
  show() {
    stage.innerHTML = `<table class="mx"><tr><th></th><th>내가 짠 것</th><th>라이브러리</th></tr><tr><th>글자 하나당 조각 수</th><td id="a1">?</td><td id="b1">?</td></tr><tr><th>고른 조각이 같은가</th><td colspan="2" id="c">?</td></tr><tr><th>만드는 데 걸린 시간</th><td id="a2">?</td><td id="b2">?</td></tr></table>`;
    const fill = (values, text) => () => {
      for (const [id, v] of Object.entries(values)) { $("#" + id).textContent = v; $("#" + id).className = "on"; }
      say(text);
    };
    button("압축 실력 비교", fill({ a1: "0.7434", b1: "0.7434" }, "글자 100개가 조각 약 74개로 줄어든다는 뜻입니다. 둘이 똑같습니다."), true);
    button("고른 조각 비교", fill({ c: "1,024개 중 1,022개가 같음" }, "어떤 조각을 만들지 고른 결과도 거의 같습니다."));
    button("걸린 시간 비교", fill({ a2: "113.1초", b2: "0.40초" }, "시간은 약 280배 차이가 납니다."));
    say("버튼을 눌러 한 줄씩 확인해 보세요.");
  },
  items: [
    ["무엇을 확인한 건가", `<p>많은 사람이 쓰는 라이브러리는 맞는 답이라고 볼 수 있습니다. 내 결과가 그것과 거의 같으니, <b>BPE 를 제대로 짰다</b>는 뜻입니다.</p>`],
    ["왜 시간은 이렇게 다른가", `<p>내 코드는 한 번 합칠 때마다 글 전체를 처음부터 다시 셉니다. 라이브러리는 같은 낱말을 한 번만 세고, 합친 뒤에는 바뀐 곳만 다시 셉니다. 게다가 파이썬보다 훨씬 빠른 언어(Rust)로 만들어져 있습니다.</p>`],
    ["그럼 왜 직접 짰나", `<p>원리를 이해하려고요. 실제 서비스를 만든다면 라이브러리를 쓰는 것이 맞습니다.</p>`],
  ],
  sum: "느리지만 결과는 같다 — 원리를 제대로 구현했다" },

{ name: "돌아보기",
  head: "처음부터 끝까지, 내가 만든 것",
  sub: "토크나이저, 모델, 학습 코드, 대화 코드를 전부 직접 만들었습니다. 마지막으로 시험 질문을 던져 보세요.",
  show() {
    const exam = [["배고파", "교재에 있던 말", "맛있게 드세요."], ["안녕하세요", "교재에 있던 말", "잘 지내고 있는 거예요."], ["날씨 좋아", "처음 보는 말", "친구들이 좋아할 거예요."], ["면허 따는 중", "처음 보는 말", "아무래도 그렇게 만들어요."]];
    stage.innerHTML = `<table class="mx"><tr><th>질문</th><th>종류</th><th>README 에 적은 대답</th><th>지금 대답</th></tr>${exam.map(([q, kind, a]) => `<tr><th>${q}</th><td>${kind}</td><td>${a}</td><td class="now">—</td></tr>`).join("")}</table>`;
    say("'지금 다시 물어보기'를 눌러 보세요. 뽑기라서 적어 둔 것과 다를 수 있습니다.");
    const b = button("지금 다시 물어보기", async () => {
      const my = visit, cellsNow = stage.querySelectorAll(".now");
      b.disabled = true;
      for (let i = 0; i < exam.length; i++) {
        cellsNow[i].textContent = "계산 중…";
        await think();
        if (my !== visit) return;
        cellsNow[i].textContent = answer(exam[i][0], 0.5);
        cellsNow[i].classList.add("on");
      }
      b.disabled = false;
      say("그럴듯한 것도, 엉뚱한 것도 있습니다. 이것이 파라미터 500만 개짜리 모델의 실력입니다.");
    }, true);
  },
  items: [
    ["최종 모델", `<table><tr><td>토크나이저</td><td>BPE 1,024</td></tr><tr><td>크기</td><td>6층 · 숫자 256개 · 8갈래</td></tr><tr><td>부품</td><td>RMSNorm · RoPE · SwiGLU · SDPA · weight tying</td></tr><tr><td>파라미터</td><td>4,997,880</td></tr><tr><td>학습</td><td>5,000번 · 약 7분</td></tr><tr><td>검증 손실</td><td>1.6583 (글자당 · 시드 셋 평균)</td></tr></table>`],
    ["한계", `<p>질문에 딱 맞는 대답은 드물고, 방금 한 대화를 기억하지 못합니다. 코드가 틀려서라기보다, <b>교재가 적고</b>(대화 1만 개) <b>모델이 작아서</b>(파라미터 500만 개) 생기는 한계입니다.</p>`],
    ["전체를 한 문장으로", `<p>글을 조각 번호로 바꾸고, 앞 조각을 참고해 다음 조각의 점수를 내는 모델을 만들어, 틀린 만큼 고치기를 5,000번 한 뒤, 한 조각씩 뽑아 대답하게 했습니다.</p><p><a href="#0/0">전체 지도로 돌아가기</a></p>`],
  ],
  sum: "작지만 처음부터 끝까지 직접 만든 언어 모델" },
];

})();
