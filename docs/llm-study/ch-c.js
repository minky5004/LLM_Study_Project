// 8 · 10 · 11단계. 진짜 데이터 · 부품 교체 실험 · 온도와 마무리
(() => {

// ============ 8. 진짜 데이터 ============
// 학습 글 앞부분을 [질문, 대답] 쌍으로 (마지막은 중간에서 잘려 있어 뺀다)
const dialogs = D.sample.split("\n\n").slice(0, -1).map((d) => d.split("\n").map((line) => line.replace(/^(사용자|봇): /, "")));
const bubbles = (q, a) => `<div class="bubble me">${esc(q)}</div><div class="bubble bot">${esc(a)}</div>`;

CH[9] = [
{ name: "진짜 대화",
  head: "교재를 사람이 쓴 대화 1만 개로 바꿨다",
  sub: "연습용 교재는 질문이 15가지뿐이라 모델이 통째로 외워 버렸습니다. 그래서 인터넷에 공개된 한국어 대화 모음 11,823쌍으로 바꿨습니다.",
  show() {
    stage.innerHTML = `<div class="chat" id="chat"></div><div class="label">내 학습 글에 실제로 들어 있는 대화</div>`;
    let i = 0;
    const add = () => {
      const chat = $("#chat");
      chat.insertAdjacentHTML("beforeend", bubbles(...dialogs[i++ % dialogs.length]));
      while (chat.children.length > 6) chat.firstElementChild.remove();
    };
    button("대화 하나 더 보기", () => { add(); say("모델은 이런 대화를 1만 개 읽고 말투를 배웠습니다."); }, true);
    add(); add();
    say("'대화 하나 더 보기'를 눌러 어떤 글을 배웠는지 보세요.");
  },
  items: [
    ["연습용 교재와 비교", `<table><tr><th></th><th>연습용 (2장)</th><th>진짜 대화</th></tr>
      <tr><td>질문 종류</td><td>15가지</td><td>11,662가지</td></tr>
      <tr><td>글자 종류</td><td>69</td><td>1,244</td></tr>
      <tr><td>학습 글 길이</td><td>65,572자</td><td>413,139자</td></tr></table>`],
    ["어디서 왔나", `<p><a href="https://github.com/songys/Chatbot_data" target="_blank" rel="noopener"><code>songys/Chatbot_data</code></a> 라는 공개 데이터(MIT 라이선스)입니다. 쉼표로 칸을 나눈 표 파일(CSV)을 받아서, 2장과 똑같은 <code>사용자: / 봇:</code> 모양의 글로 바꿨습니다. 모양이 같아서 학습 코드는 거의 고치지 않아도 됐습니다.</p>`],
    ["점수가 갑자기 나빠 보인다", `<p>손실이 0.19 에서 1.64 로 커졌습니다. 나빠진 게 아니라 <b>시험이 진짜가 된 것</b>입니다. 연습용 교재의 0.19 는 이미 외운 문제를 다시 푼 점수였고, 이번에는 처음 보는 질문으로 시험을 봅니다.</p>`],
  ],
  sum: "교재가 다양해야, 문장을 외우는 대신 말투를 배운다",
  code: [["코드 보기 — 대화를 글로 바꾸기", "llm-study/data/make_dataset.py · write", [
    ['    text = "\\n".join(f"사용자: {q}\\n봇: {a}\\n" for q, a in pairs)', "(질문, 대답) 쌍마다 두 줄짜리 대화를 만들고, 사이에 빈 줄을 끼워 이어 붙입니다"],
  ]]] },

{ name: "나눠 담기",
  head: "시험 문제가 문제집에 있으면 안 된다",
  sub: "대화의 90% 는 공부용(학습용), 10% 는 시험용(검증용)으로 나눕니다. 그런데 같은 질문에 대답이 두 개인 경우가 있어서, 아무렇게나 나누면 시험 문제가 새어 나갑니다.",
  show() {
    const all = [
      ["고양이 키우고 싶어", "자신을 먼저 키우세요."], ["고양이 키우고 싶어", "가족들과 상의해보세요."],
      ["고마워.", "감사합니다."], ["몸이 찌뿌둥해", "스트레칭을 해보세요."], ["물이 안나온데", "조금만 참고 기다려 보세요."], ["정말 난감하다", "난처한 일이 있었나봐요."],
    ];
    const side = (title, list, cls) => `<div class="stack" style="width:260px"><b>${title}</b>${list.map((i) => node(all[i][0], all[i][1], i < 2 ? cls : "")).join("")}</div>`;
    const draw = (train, val, cls) => (stage.innerHTML = `<div class="row">${side("학습용 (문제집)", train, cls)}${side("검증용 (시험지)", val, cls)}</div>`);
    stage.innerHTML = `<div class="stack">${all.map(([q, a], i) => node(q, a, i < 2 ? "on" : "")).join("")}</div>`;
    say("파란 두 개는 질문이 같고 대답만 다릅니다. 이걸 어떻게 나눌까요?");
    button("대화 단위로 나누기", () => { draw([0, 2, 4, 5], [1, 3], "warn"); say("같은 질문이 양쪽에 갈라졌습니다.\n시험에 이미 본 문제가 나오니 점수가 실력보다 좋게 나옵니다."); });
    button("질문 단위로 나누기", () => { draw([2, 3, 4, 5], [0, 1], "good"); say("같은 질문은 묶어서 한쪽으로만 보냈습니다.\n시험지에는 공부할 때 못 본 질문만 있습니다."); }, true);
  },
  items: [
    ["왜 시험지를 따로 두나", `<p>모델이 정말 배웠는지, 그냥 외웠는지 알려면 <b>한 번도 안 본 글</b>로 시험해야 합니다. 이 시험지에서 나온 손실이 검증 손실입니다.</p>`],
    ["나눈 결과", `<table><tr><th></th><th>대화 수</th><th>글자 수</th></tr><tr><td>학습용 (train.txt)</td><td>10,637</td><td>413,139</td></tr><tr><td>검증용 (val.txt)</td><td>1,186</td><td>46,705</td></tr></table>
      <p>질문 11,662가지 중 10%인 1,166가지를 시험용으로 뺐습니다.</p>`],
    ["실제로 겪은 일", `<p>처음에는 양쪽에 겹치는 질문이 <b>32개</b> 있었고, 질문 단위로 나누자 <b>0개</b>가 됐습니다. 이렇게 시험 문제가 학습 쪽에 섞이는 것을 <b>데이터 누수</b>라고 합니다.</p>`],
  ],
  sum: "같은 질문은 한 묶음으로, 묶음째 한쪽에만 보낸다",
  code: [["코드 보기 — 질문으로 묶어서 나누기", "llm-study/data/make_dataset.py · split_by_question", [
    ["    groups = {}\n    for q, a in pairs:\n        groups.setdefault(q, []).append((q, a))", "같은 질문의 대화를 한 묶음으로 모읍니다. setdefault 는 '그 질문 칸이 없으면 빈 리스트를 만들고, 있으면 그걸 돌려줘'"],
    ["    questions = list(groups)\n    random.seed(0)\n    random.shuffle(questions)", "질문 목록을 섞습니다. 시드가 0 이라 몇 번을 돌려도 같은 순서"],
    ["    n_val = len(questions) // 10\n    val_questions = questions[:n_val]\n    train_questions = questions[n_val:]", "앞의 10% 질문은 시험용, 나머지는 학습용. // 는 몫만 남기는 나눗셈"],
  ]]] },

{ name: "외우기",
  head: "공부한 문제만 잘 풀기 시작하는 순간이 있다",
  sub: "모델이 이해하는 대신 교재를 통째로 외우는 것을 과적합(overfitting)이라고 합니다. 그래프에서는 파란 선은 계속 내려가는데 주황 선이 다시 올라가는 모양으로 보입니다.",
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
      say(`학습용 ${d.train.toFixed(2)} · 검증용 ${d.val.toFixed(2)}\n` + (i < best ? "두 선이 같이 내려갑니다. 아직 배우는 중입니다." : i === best ? "검증용이 가장 낮은 곳입니다. 이때의 모델을 저장합니다." : "학습용은 계속 좋아지는데 검증용은 나빠집니다. 외우고 있습니다."));
    };
    $("#k").oninput = update;
    button("가장 좋았던 곳 보기", () => { $("#k").value = best; update(); }, true);
    button("끝까지 공부시키기", () => { $("#k").value = h.length - 1; update(); });
    update();
  },
  items: [
    ["시험공부로 치면", `<p>문제집의 "3번 답은 ②" 를 통째로 외운 학생은 문제집은 100점이지만, 숫자만 바꾼 시험에서는 틀립니다.</p>`],
    ["덜 배움과 외움 구분하기", `<table><tr><th></th><th>학습용 손실</th><th>검증용 손실</th><th>할 일</th></tr>
      <tr><td>덜 배움</td><td>내려가는 중</td><td>내려가는 중</td><td>더 공부시키기</td></tr>
      <tr><td>외움</td><td>내려감</td><td><b>올라감</b></td><td>멈추거나 막기</td></tr></table>`],
    ["그래서 가장 좋았을 때를 저장", `<p>마지막 모델이 아니라, 검증 손실이 가장 낮았던 순간의 모델을 파일로 남깁니다.</p>`],
    ["이 그래프는", `<p>10장에서 부품을 SwiGLU 까지 바꾼 모델의 실제 학습 기록입니다. 외우는 모습이 가장 또렷해서 골랐습니다. 손실은 조각(토큰) 하나당 값이고, 차이가 잘 보이게 첫 점(0번째, 6.4)은 뺐습니다.</p>
      <p>옆의 <a href="#9/3">지우개</a>를 20% 켠 모델인데도 외웁니다. 토크나이저를 BPE 로 바꾼 뒤에는 외우기가 더 일찍 시작됐습니다. 지우개는 외우기를 늦춰 줄 뿐 없애지는 못해서, 가장 좋았을 때를 저장하는 것이 중요합니다.</p>`],
  ],
  sum: "검증 손실이 올라가기 시작하면 외우는 중이다",
  code: [["코드 보기 — 가장 좋았을 때만 저장", "llm-study/llm/train.py · train", [
    ['            if losses["val"] < best_val:\n                best_val = losses["val"]\n                save_model()', "이번 시험 점수가 지금까지의 최고 기록보다 좋을 때만 파일을 덮어씁니다"],
  ]]] },

{ name: "지우개",
  head: "일부러 숫자를 지워서 외우기를 막는다",
  sub: "dropout(드롭아웃)은 학습하는 동안 숫자의 일부를 무작위로 0 으로 만드는 장치입니다. 어느 것이 사라질지 매번 달라서, 모델이 몇몇 숫자에만 기대어 외울 수 없게 됩니다.",
  show() {
    stage.innerHTML = `<div class="label" id="mode">칸 하나 = 모델 안의 숫자 하나</div>${cells(160, () => "on")}`;
    const set = (drop) => {
      let n = 0;
      stage.querySelectorAll(".cells i").forEach((c) => {
        const off = drop && Math.random() < C.dropout;
        n += off;
        c.className = off ? "off" : "on";
      });
      return n;
    };
    button("학습 한 번 하기", () => { const n = set(true); $("#mode").textContent = "학습 중"; say(`160개 중 ${n}개를 지운 채로 문제를 풉니다. (평균 20%)\n다시 누르면 다른 자리가 지워집니다.`); }, true);
    button("대화하기", () => { set(false); $("#mode").textContent = "대화 중"; say("대화할 때는 하나도 지우지 않고 전부 씁니다."); });
    say("'학습 한 번 하기'를 여러 번 눌러 보세요.");
  },
  items: [
    ["조별 과제 비유", `<p>발표 때마다 누가 빠질지 모른다면, 한 사람에게만 맡길 수 없어서 모두가 내용을 알아야 합니다. 숫자도 마찬가지로 골고루 일하게 됩니다.</p>`],
    ["세 번의 실험", `<table><tr><th>모델</th><th>검증 손실</th><th>무슨 일이 있었나</th></tr>
      <tr><td>4층 · 128칸</td><td>1.88</td><td>끝까지 내려가는 중 → 덜 배움</td></tr>
      <tr><td>6층 · 256칸, 지우개 없음</td><td>1.72 → 2.19</td><td>바닥을 찍고 다시 올라감 → 외움</td></tr>
      <tr><td>6층 · 256칸, 지우개 20%</td><td><b>1.64</b></td><td>거의 안 올라감 → 채택</td></tr></table>
      <p>(글자 단위 모델이던 8단계의 기록입니다.)</p>`],
    ["왜 큰 모델에 필요했나", `<p>대화가 1만 개뿐인데 모델만 키우면, 더 빨리 외울 뿐입니다. 그래서 키우되 외우기를 막는 장치를 같이 달았습니다.</p>`],
  ],
  sum: "학습할 때만 20% 를 지운다. 대화할 때는 전부 쓴다",
  code: [["코드 보기 — dropout 부품", "llm-study/llm/model.py · Block", [
    ["        self.drop = nn.Dropout(config.dropout)", "config 의 비율(0.2)만큼 지우는 부품. model.eval() 로 바꾸면 알아서 꺼집니다"],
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
  sub: "여기까지의 모델은 2019년 GPT-2 를 따라 만든 것입니다. 요즘 모델(Llama 등)이 쓰는 부품 넷과 weight tying 을 하나씩 넣으면서, 넣을 때마다 성적을 비교했습니다.",
  show() {
    const notes = [
      "RMSNorm: 점수는 흔들림 범위 안이라 차이 없음. 더 가벼워서 유지했습니다.",
      "RoPE: 처음으로 확실히 좋아졌습니다.",
      "SwiGLU: 더 좋아졌습니다.",
      "SDPA: 점수는 똑같고 속도만 빨라졌습니다. 계산이 같으니 같아야 정상입니다.",
      "weight tying: 숫자를 줄였는데 가장 크게 좋아졌습니다. 출발보다 2.9% 개선.",
    ];
    stage.innerHTML = `<div class="bars" id="res"></div><div class="label">검증 손실 — 막대가 짧을수록 좋음 (차이가 보이게 1.60 부터 그림)</div>`;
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
    say("부품을 하나씩 끼워 보세요. 앞에서 바꾼 것은 그대로 두고 쌓아 갑니다.");
  },
  items: [
    ["왜 한 번에 하나씩", `<p>다섯 개를 한꺼번에 바꾸면, 좋아져도 어느 부품 덕인지 알 수 없습니다. 하나가 해롭고 다른 하나가 이로워서 상쇄될 수도 있고요.</p>`],
    ["왜 세 번씩", `<p>학습에는 운이 섞입니다. 같은 설정도 무작위의 출발값(<b>시드</b>)이 다르면 점수가 1% 안팎까지 달라집니다.그래서 시드 1 · 2 · 3 으로 세 번 학습해 평균을 비교했고, 두 모델의 범위가 겹치면 "차이 없음" 으로 봤습니다.</p>`],
    ["숫자 전체", `<table><tr><th>모델</th><th>파라미터</th><th>평균 손실</th><th>세 번의 범위</th><th>직전보다</th></tr>
      ${RESULTS.map((r) => `<tr><td>${r[0]}</td><td>${r[2]}</td><td>${r[1].toFixed(4)}</td><td>${r[3]}</td><td>${r[4]}</td></tr>`).join("")}</table>`],
    ["솔직한 결론", `<p>손실은 2.9% 내려갔지만, 대답이 질문에 잘 안 맞는 것은 여전했습니다. 부품은 <b>같은 데이터를 조금 더 잘 맞히게</b> 해 줄 뿐이고, 대답의 질을 막고 있는 것은 데이터의 양(대화 1만 개)과 모델의 크기입니다.</p>`],
  ],
  sum: "한 번에 하나, 세 번씩. 운의 흔들림보다 큰 차이만 진짜 효과" },

{ name: "RMSNorm",
  head: "숫자의 크기를 1 근처로 맞춘다",
  sub: "층을 지날 때마다 곱셈이 쌓여서 숫자가 너무 커지거나 작아집니다. 그러면 학습이 불안해집니다. 그래서 부품에 넣기 전마다 크기를 맞춰 줍니다.",
  show() {
    stage.innerHTML = `<div class="flow">${[8, -6, 2, 4].map((v) => `<input type="number" value="${v}" aria-label="숫자" style="width:100px">`).join("")}</div><div class="arrow">↓ 크기 맞추기</div><div class="chips" id="out"></div><div class="mono" id="how"></div>`;
    const inputs = stage.querySelectorAll("input");
    const calc = () => {
      const x = [...inputs].map((i) => +i.value);
      const mean = x.reduce((a, v) => a + v * v, 0) / x.length, size = Math.sqrt(mean + 1e-6);
      $("#out").innerHTML = x.map((v) => chip((v / size).toFixed(2), "", "green")).join("");
      $("#how").textContent = `① 각각 제곱해서 평균 : ${mean.toFixed(1)}\n② 루트 → 이 줄의 크기 : ${size.toFixed(2)}\n③ 모든 숫자를 ${size.toFixed(2)} 로 나눔`;
    };
    inputs.forEach((i) => (i.oninput = calc));
    button("숫자를 100배로 키우기", () => {
      inputs.forEach((i) => (i.value = +i.value * 100));
      calc();
      say("넣은 숫자는 100배가 됐는데 나온 숫자는 그대로입니다.\n크기는 지우고 서로의 비율만 남깁니다.");
    }, true);
    button("처음 숫자로", () => go(location.hash));
    calc();
    say("위 칸의 숫자를 바꿔 보세요.");
  },
  items: [
    ["음량 자동 조절", `<p>어떤 영상은 소리가 크고 어떤 영상은 작을 때, 자동으로 비슷한 크기로 맞춰 주면 듣기 편합니다. 숫자에 그 일을 해 주는 부품입니다.</p>`],
    ["원래 것(LayerNorm)에서 바뀐 점", `<p>원래는 ① 평균을 빼서 가운데로 옮기고 ② 크기를 맞췄습니다. <b>RMSNorm</b> 은 ②만 합니다. 계산이 줄고, 학습할 숫자도 3,328개 줄었습니다.</p>
      <p>RMS 는 root mean square, "제곱해서 평균 낸 뒤 루트" 라는 뜻입니다.</p>`],
    ["결과", `<p>1.7074 → 1.7119 (+0.26%). 세 번의 흔들림 범위 안이라 <b>차이 없음</b>입니다. 더 단순하고 요즘 모델이 쓰는 방식이라 유지했습니다.</p>`],
  ],
  sum: "줄의 크기를 재서 그 값으로 나눈다",
  code: [["코드 보기 — RMSNorm", "llm-study/llm/model.py · RMSNorm", [
    ["        ms = x.pow(2).mean(dim=-1, keepdim=True)", "① 제곱해서 평균. dim=-1 은 '줄 방향으로', keepdim 은 나중에 나눌 수 있게 모양을 유지"],
    ["        x = x / torch.sqrt(ms + self.eps)", "② ③ 루트를 씌워 나눕니다. eps 는 0 으로 나누는 것을 막는 아주 작은 수"],
    ["        return x * self.weight", "칸마다 학습되는 숫자를 곱해, 필요한 크기는 모델이 스스로 정하게 합니다"],
  ]]] },

{ name: "RoPE",
  head: "순서를 '회전' 으로 알려 준다",
  sub: "조각의 순서를 알려 주지 않으면 '안 먹고 자' 와 '먹고 안 자' 를 가리기 어렵습니다. RoPE 는 조각의 숫자를 자리 번호만큼 빙글 돌려서 순서를 알려 줍니다.",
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
      say(`떨어진 거리 ${Math.abs(b - a)}칸 → 두 화살표 사이 각도 ${Math.round((Math.abs(b - a) * STEP * 180) / Math.PI)}도`);
    };
    A.oninput = B.oninput = update;
    button("둘 다 같이 뒤로 밀기", () => {
      const a = +A.value, b = +B.value, low = Math.min(a, b);
      const shift = Math.max(a, b) < 8 ? 1 : -low;
      A.value = a + shift;
      B.value = b + shift;
      update();
      say(`둘 다 같이 돌았지만 사이 각도는 그대로입니다. (거리 ${Math.abs(b - a)}칸)\n문장 어디에 있든, 같은 거리는 똑같아 보입니다.`);
    }, true);
    update();
  },
  items: [
    ["왜 돌리면 거리를 알 수 있나", `<p>두 화살표를 각자 자리만큼 돌리면, 사이 각도에는 <b>몇 칸 떨어졌는지</b>만 남습니다. attention 의 점수는 "두 화살표가 얼마나 같은 방향인가" 라서, 점수가 저절로 거리를 알게 됩니다.</p>`],
    ["실제로는 화살표가 여러 개", `<p>갈래 하나의 숫자 32개를 둘씩 짝지어 화살표 16개로 봅니다. 짝마다 도는 속도가 달라서, 빠른 것은 가까운 거리를, 느린 것은 먼 거리를 구분합니다. (그림의 각도는 보기 쉽게 정한 값입니다.)</p>`],
    ["결과", `<p>원래는 "몇 번째 자리" 용 숫자표(32,768개)를 따로 두고 더했는데, 그 표가 필요 없어졌습니다. 손실은 −0.53%. 배우는 속도도 빨라졌습니다(300번째 시험 3.29 → 3.02).</p>`],
  ],
  sum: "자리만큼 돌린다 → 점수에 '거리' 가 담긴다",
  code: [["코드 보기 — 두 칸씩 돌리기", "llm-study/llm/model.py · apply_rope", [
    ["    a = t[..., 0::2]\n    b = t[..., 1::2]", "짝의 첫째 칸들과 둘째 칸들을 따로 꺼냅니다. 0::2 는 '0번부터 두 칸 간격'"],
    ["    new_a = a * cos - b * sin\n    new_b = a * sin + b * cos", "화살표 (a, b) 를 정해진 각도만큼 돌리는 수학 공식"],
    ["    return torch.stack([new_a, new_b], dim=-1).flatten(-2)", "다시 원래 순서대로 끼워 넣습니다"],
  ]]] },

{ name: "SwiGLU",
  head: "'내용' 을 '문' 으로 여닫는다",
  sub: "4장의 '각자 생각' 부품(FFN)을 바꿨습니다. 숫자 줄을 두 개 만들어, 하나는 내용을 담고 다른 하나는 그 내용을 얼마나 내보낼지 정하는 문이 됩니다. 둘을 곱합니다.",
  show() {
    stage.innerHTML = `<div class="sliders">${slider("문 (얼마나 열까)", "g", -5, 5, 0.5, 2)}${slider("내용", "u", -5, 5, 0.5, 3)}</div><div class="flow" id="pic"></div>`;
    const G = $("#g"), U = $("#u");
    const update = () => {
      const g = +G.value, u = +U.value, s = g / (1 + Math.exp(-g));
      G.nextElementSibling.textContent = g;
      U.nextElementSibling.textContent = u;
      $("#pic").innerHTML = `${node("문 " + g, "SiLU 를 지나면 " + s.toFixed(2), "on")}<span class="arrow">×</span>${node("내용 " + u, "그대로", "on")}<span class="arrow">=</span>${node((s * u).toFixed(2), "내보내는 값", "good")}`;
      say(g <= -3 ? "문이 거의 닫혔습니다. 내용이 무엇이든 0 에 가깝게 나갑니다." : g >= 1 ? "문이 열려 있어 내용이 크게 통과합니다." : "문이 조금만 열려 있습니다.");
    };
    G.oninput = U.oninput = update;
    button("문 닫기", () => { G.value = -5; update(); });
    button("문 열기", () => { G.value = 3; update(); }, true);
    update();
  },
  items: [
    ["원래 것(ReLU)과 다른 점", `<p><b>ReLU</b> 는 "음수면 0, 양수면 그대로" 인 단순한 스위치였습니다. SwiGLU 는 문도 학습하기 때문에, 상황에 따라 얼마나 통과시킬지를 모델이 스스로 배웁니다.</p>`],
    ["SiLU 가 뭐야", `<p>문에 씌우는 함수입니다. ReLU 를 부드럽게 구부린 모양으로, 큰 음수는 거의 0, 큰 양수는 거의 그대로 내보냅니다.</p>`],
    ["공정한 비교", `<p>숫자 줄이 하나 늘어서 그대로 두면 모델이 커집니다. 그래서 펼치는 크기를 1,024(4배)에서 <b>682</b>(8/3배)로 줄여 숫자 개수를 거의 같게 맞췄습니다. 그래도 −0.93% 좋아졌으니, 커진 덕이 아니라 <b>구조 덕</b>입니다.</p>`],
  ],
  sum: "내용 × 문. 문을 얼마나 열지도 학습한다",
  code: [["코드 보기 — SwiGLU", "llm-study/llm/model.py · FeedForward", [
    ["        hidden = int(4 * config.n_embd * 2 / 3)", "펼치는 크기 682"],
    ["        self.gate = nn.Linear(config.n_embd, hidden)\n        self.up = nn.Linear(config.n_embd, hidden)", "문을 만드는 층과 내용을 만드는 층"],
    ["        x = silu(self.gate(x)) * self.up(x)", "문(SiLU 를 씌운 것) × 내용"],
    ["        x = self.down(x)", "다시 256칸으로"],
  ]]] },

{ name: "SDPA",
  head: "같은 계산을 더 빠르게",
  sub: "4장에서 직접 짠 attention 네 단계를, PyTorch 에 이미 들어 있는 함수 하나로 바꿨습니다. 계산 내용은 같고 속도만 달라집니다.",
  show() {
    stage.innerHTML = `<div class="bars">${bar("직접 짠 코드", 0, "", "blue")}${bar("PyTorch 내장", 0, "", "green")}</div><div class="label">attention 계산 시간 — 실제(밀리초)를 1,000배 느리게 보여 줍니다</div>`;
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
      say("계산 결과는 똑같고, 내장 함수가 약 두 배 빠릅니다.");
    }, true);
  },
  items: [
    ["SDPA 가 뭐야", `<p>Scaled Dot Product Attention 의 줄임말. <a href="#5/3">4장 계산해 보기</a>의 점수 → 나누기 → 비율 → 섞기를 한 번에 해 주는 함수입니다.</p>`],
    ["왜 빠른가", `<p>중간에 생기는 큰 점수표를 통째로 저장하지 않고 조각씩 계산합니다. 그래픽카드 메모리도 28% 덜 씁니다.</p>`],
    ["얼마나 좋아졌나", `<table><tr><th></th><th>전</th><th>후</th></tr><tr><td>attention 시간</td><td>2.21ms</td><td>1.18ms</td></tr><tr><td>학습 전체 시간</td><td>312.9초</td><td>286.4초</td></tr><tr><td>검증 손실</td><td>1.6870</td><td>1.6870</td></tr></table>
      <p>손실이 끝자리까지 같다는 것이, 계산을 바꾸지 않았다는 확인입니다.</p>`],
  ],
  sum: "같은 계산이니 결과는 같아야 하고, 얻는 것은 속도",
  code: [["코드 보기 — 네 단계가 한 줄로", "llm-study/llm/model.py · CausalSelfAttention.forward", [
    ["        y =  F.scaled_dot_product_attention(q, k, v, is_causal=True)", "is_causal=True 가 '뒤는 보지 마' 라는 뜻. 직접 짠 코드의 마스크 두 줄이 이것 하나로 끝납니다"],
  ]]] },

{ name: "weight tying",
  head: "표 하나를 입구와 출구에서 같이 쓴다",
  sub: "모델에는 모양이 똑같은 표가 두 개 있었습니다. 입구의 '번호 → 숫자 줄' 표와 출구의 '숫자 줄 → 번호 점수' 표입니다. 이 둘을 하나로 합쳤습니다.",
  show() {
    const draw = (tied) => (stage.innerHTML = `<div class="stack">${[
      node(tied ? "표 A (같은 표)" : "표 A", "입구: 번호 → 숫자 줄 · 262,144개", tied ? "good" : "on"),
      node("블록 6층"),
      node(tied ? "표 A (같은 표)" : "표 B", tied ? "출구: 숫자 줄 → 점수 · 새 숫자 0개" : "출구: 숫자 줄 → 점수 · 262,144개", tied ? "good" : "warn"),
    ].join('<div class="arrow">↓</div>')}</div><div class="big">${tied ? "4,997,880" : "5,260,024"}개</div><div class="label">모델 전체의 숫자 개수</div>`);
    button("표를 하나로 합치기", () => { draw(true); say("262,144개(약 5%)가 사라졌습니다. 그런데 성적은 오히려 좋아졌습니다."); }, true);
    button("따로 두기", () => { draw(false); say("표가 두 개일 때입니다."); });
    draw(false);
    say("'표를 하나로 합치기'를 눌러 보세요.");
  },
  items: [
    ["왜 같은 표를 써도 되나", `<p>입구는 "이 조각은 어떤 숫자 줄이지?" 를 묻고, 출구는 "이 숫자 줄은 어느 조각과 닮았지?" 를 묻습니다. 영한사전 하나를 양쪽 방향으로 찾아보는 것과 비슷합니다.</p>
      <p>새로운 방법은 아닙니다. GPT-2 도 이렇게 하는데 내 처음 모델에는 빠져 있었습니다. (큰 모델 중에는 묶지 않는 것도 있습니다.)</p>`],
    ["조심했던 것", `<p>합치려면 표의 처음 숫자를 아주 작게(0.02 크기) 시작해야 했습니다. 그대로 두면 학습 전 손실이 정상값 6.9 가 아니라 <b>242.7</b> 로 폭발했습니다.</p>`],
    ["결과", `<p>1.6870 → 1.6583 (−1.70%). 다섯 번의 교체 중 가장 크게 좋아졌습니다.</p>
      <p>표의 처음 숫자 크기도 같이 바꿨기 때문에, 정확히는 "표 묶기 + 작게 시작하기" 두 가지를 합친 효과입니다.</p>`],
  ],
  sum: "모양이 같은 표 두 개를 하나로 — 더 작고 더 좋아졌다",
  code: [["코드 보기 — 묶는 한 줄", "llm-study/llm/model.py · GPT", [
    ["        self.lm_head.weight = self.wte.weight", "출구 층의 표 자리에 입구 표를 연결합니다. 복사가 아니라 같은 것 하나"],
    ["        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)", "표의 처음 값을 0 근처의 작은 무작위 숫자로"],
  ]]] },
];

// ============ 11. 온도와 마무리 ============
CH[12] = [
{ name: "온도 돌리기",
  head: "얼마나 과감하게 뽑을지 정하는 숫자",
  sub: "온도(temperature)는 점수를 확률로 바꾸기 전에 점수를 나누는 숫자입니다. 낮으면 1등에 확률이 몰리고, 높으면 여러 후보에 골고루 퍼집니다.",
  show() {
    stage.innerHTML = `<div class="sliders">${slider("온도", "t", 0.1, 2, 0.1, 1)}</div><div class="label">'배고파' 에 대답할 때, 첫 조각 후보</div><div id="prob" class="bars"></div>`;
    const T = $("#t");
    let logits;
    const update = () => {
      const t = +T.value;
      T.nextElementSibling.textContent = t.toFixed(1);
      logits ||= run(promptOf("배고파")).logits;
      $("#prob").innerHTML = probBars(E.softmax(logits, t));
      say(t < 0.4 ? "거의 1등만 뽑힙니다. 대답이 늘 비슷해집니다." : t <= 0.8 ? "1등 쪽에 힘을 주되 다른 것도 뽑힙니다. 내 모델은 0.5 를 씁니다." : t <= 1.2 ? "모델이 낸 점수 거의 그대로입니다. 후보가 넓게 퍼져 있습니다." : "거의 아무거나 뽑힙니다. 말이 안 되는 대답이 늘어납니다.");
    };
    T.oninput = update;
    [0.2, 0.5, 1, 2].forEach((t) => button(`온도 ${t}`, () => { T.value = t; update(); }, t === 0.5));
    say("계산 중…");
    const my = visit;
    think().then(() => my === visit && update());
  },
  items: [
    ["후보 둘로 계산해 보기", `<p>점수가 4점, 2점인 후보 둘이 있다면:</p><table><tr><th>온도</th><th>나눈 점수</th><th>확률</th></tr><tr><td>0.5</td><td>8 대 4</td><td>98% 대 2%</td></tr><tr><td>1</td><td>4 대 2</td><td>88% 대 12%</td></tr><tr><td>2</td><td>2 대 1</td><td>73% 대 27%</td></tr></table><p>순위는 그대로이고, 격차만 벌어지거나 좁혀집니다.</p>`],
    ["모델은 그대로", `<p>온도는 대답할 때 뽑는 방법만 바꿉니다. 다시 학습할 필요가 없고, 모델의 숫자는 하나도 변하지 않습니다.</p>`],
  ],
  sum: "낮은 온도 = 안전하지만 뻔함, 높은 온도 = 다양하지만 이상함",
  code: [["코드 보기 — 나누기 한 번", "llm-study/llm/generate.py · generate", [
    ["        last = last / temperature", "점수를 온도로 나눕니다. 0.5 로 나누면 점수 차이가 두 배로 벌어집니다"],
    ["        probs = F.softmax(last, dim=-1)", "그다음에 확률로"],
  ]]] },

{ name: "대답 비교",
  head: "같은 말에 다섯 번 대답시켜 보기",
  sub: "온도를 바꿔 가며 같은 말을 다섯 번씩 물어보면 차이가 눈에 보입니다.",
  show() {
    stage.innerHTML = `<input id="q" value="배고파" maxlength="30" aria-label="할 말"><div class="chat" id="chat"></div>`;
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
    ["0.5 로 정한 이유", `<p>시험 질문들을 온도마다 45번씩 대답시켜 세어 봤습니다.</p><table><tr><th>온도</th><th>서로 다른 대답</th><th>교재에 없는 낱말이 든 대답</th></tr><tr><td>0.3</td><td>44 / 45</td><td>2 / 45</td></tr><tr><td><b>0.5</b></td><td>45 / 45</td><td>3 / 45</td></tr><tr><td>1.0</td><td>45 / 45</td><td>23 / 45</td></tr></table><p>0.5 는 지어낸 말이 거의 없으면서 대답이 겹치지 않았습니다.</p>`],
    ["손실로는 못 고른다", `<p>손실은 뽑기 <b>전</b>의 확률로 계산해서 온도와 상관이 없습니다. 그래서 직접 대답을 뽑아 세어 보고 정했습니다.</p>`],
  ],
  sum: "내 모델의 대화 온도는 0.5",
  code: [["코드 보기 — 대화할 때 0.5", "llm-study/llm/generate.py · chat", [
    ['        print("봇:", reply(model, text, temperature=0.5))', "사용자의 말을 받아 온도 0.5 로 대답을 만들어 출력합니다"],
  ]]] },

{ name: "내 BPE 점검",
  head: "내가 짠 토크나이저는 제대로 만든 걸까",
  sub: "9장의 BPE 를 직접 짰습니다. 같은 글, 같은 크기(1,024)로 널리 쓰이는 라이브러리(tokenizers)에게도 만들게 해서 결과를 비교했습니다.",
  show() {
    stage.innerHTML = `<table class="mx"><tr><th></th><th>내가 짠 것</th><th>라이브러리</th></tr><tr><th>글자 하나당 토큰 수</th><td id="a1">?</td><td id="b1">?</td></tr><tr><th>고른 조각이 같은가</th><td colspan="2" id="c">?</td></tr><tr><th>만드는 데 걸린 시간</th><td id="a2">?</td><td id="b2">?</td></tr></table>`;
    const fill = (values, text) => () => {
      for (const [id, v] of Object.entries(values)) { $("#" + id).textContent = v; $("#" + id).className = "on"; }
      say(text);
    };
    button("압축 실력 비교", fill({ a1: "0.7434", b1: "0.7434" }, "같은 글을 똑같은 개수의 토큰으로 줄였습니다."), true);
    button("고른 조각 비교", fill({ c: "1,024개 중 1,022개가 같음" }, "만들어 낸 조각 목록도 거의 같습니다."));
    button("걸린 시간 비교", fill({ a2: "113.1초", b2: "0.40초" }, "시간은 약 280배 차이가 납니다."));
    say("버튼을 눌러 한 줄씩 확인해 보세요.");
  },
  items: [
    ["무엇을 확인한 건가", `<p>널리 쓰이는 라이브러리와 결과가 거의 같다는 것은, <b>알고리즘을 맞게 구현했다</b>는 뜻입니다.</p>`],
    ["왜 시간은 이렇게 다른가", `<p>라이브러리는 같은 낱말을 한 번만 세고, 합친 뒤에는 바뀐 곳만 다시 셉니다. 게다가 파이썬보다 훨씬 빠른 언어(Rust)로 만들어져 있습니다.</p>`],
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
      say("그럴듯한 것도, 엉뚱한 것도 있습니다. 이것이 500만 개짜리 모델의 실력입니다.");
    }, true);
  },
  items: [
    ["최종 모델", `<table><tr><td>토크나이저</td><td>BPE 1,024</td></tr><tr><td>크기</td><td>6층 · 숫자 256개 · 8갈래</td></tr><tr><td>부품</td><td>RMSNorm · RoPE · SwiGLU · SDPA · weight tying</td></tr><tr><td>파라미터</td><td>4,997,880</td></tr><tr><td>학습</td><td>5,000번 · 약 7분</td></tr><tr><td>검증 손실</td><td>1.6583 (글자당 · 시드 셋 평균)</td></tr></table>`],
    ["한계", `<p>질문에 딱 맞는 대답은 드물고, 방금 한 대화를 기억하지 못합니다. 코드보다는 <b>데이터의 양</b>(대화 1만 개)과 <b>모델의 크기</b>(500만)가 만드는 한계입니다.</p>`],
    ["전체를 한 문장으로", `<p>글을 조각 번호로 바꾸고, 앞 조각을 참고해 다음 조각의 점수를 내는 모델을 만들어, 틀린 만큼 고치기를 5,000번 한 뒤, 한 조각씩 뽑아 대답하게 했습니다.</p><p><a href="#0/0">전체 지도로 돌아가기</a></p>`],
  ],
  sum: "작지만 처음부터 끝까지 직접 만든 언어 모델" },
];

})();
