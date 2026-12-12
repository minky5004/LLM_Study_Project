// 전체 지도 + 0~3단계. index.html 의 부품(stage · say · button · node · chip …)을 그대로 쓴다.
(() => {

// [낱말, 영어, 뜻, 내 모델에서는, 자세히 보는 곳, 그곳의 이름]
const WORDS = [
  ["모델", "model", "글을 읽고, 다음에 올 수 있는 조각마다 점수를 내는 계산 프로그램입니다.", "파라미터 약 500만 개로 된 프로그램", "#5/0", "4장"],
  ["조각 (토큰)", "token", "모델이 글을 읽고 쓰는 한 단위입니다. 글자 하나일 때도 있고 짧은 말일 때도 있습니다.", "'사용자' 는 조각 1개, '심심해' 는 조각 3개", "#10/0", "9장"],
  ["토크나이저", "tokenizer", "글을 조각 번호로 바꾸고, 번호를 다시 글로 되돌리는 번역기입니다.", "조각 1,024종의 번호표를 씀", "#4/0", "3장"],
  ["하이퍼파라미터", "hyperparameter", "모델을 얼마나 크게 만들지, 어떻게 가르칠지 사람이 미리 정하는 숫자입니다.", "층 수 6 · 보는 길이 128 등", "#2/0", "1장"],
  ["파라미터", "parameter", "모델 안에 들어 있고, 학습하면서 값이 맞춰지는 숫자입니다. 사람이 정하지 않습니다.", "4,997,880개", "#2/1", "1장"],
  ["임베딩", "embedding", "조각 하나를 숫자 여러 개로 적은 것입니다. 모델은 이 숫자로 조각을 다룹니다.", "조각마다 숫자 256개", "#5/1", "4장"],
  ["어텐션", "attention", "조각이 앞의 조각들을 얼마나 참고할지 정하고, 그만큼 내용을 가져오는 계산입니다.", "8갈래가 저마다 따로 참고", "#5/2", "4장"],
  ["블록", "block", "'앞 조각 참고하기 → 혼자 정리하기' 를 묶은 것입니다. 이것을 여러 층 쌓습니다.", "6층", "#5/5", "4장"],
  ["학습", "training", "모델에게 문제를 풀게 하고, 채점하고, 모델의 파라미터를 조금 고치는 일을 되풀이하는 것입니다.", "5,000번 · 약 7분", "#7/3", "6장"],
  ["배치", "batch", "모델이 한꺼번에 푸는 문제 묶음입니다.", "128조각짜리 토막 32개", "#6/2", "5장"],
  ["손실", "loss", "모델이 받은 감점입니다. 정답에 확률을 적게 줬을수록 크고, 낮을수록 좋습니다.", "아무것도 모를 때 약 6.9에서 출발", "#7/0", "6장"],
  ["검증", "validation", "학습에 쓰지 않은 글로 시험을 보는 것입니다. 외운 것인지 배운 것인지 가려 줍니다.", "대화 1,186개를 시험용으로 따로 둠", "#9/1", "8장"],
  ["과적합", "overfitting", "모델이 교재를 통째로 외운 상태입니다. 교재 문제는 잘 푸는데 처음 보는 문제는 점점 못 풉니다.", "검증 손실이 다시 올라가기 전의 모델을 저장", "#9/2", "8장"],
  ["온도", "temperature", "확률 1등이 아닌 조각도 얼마나 자주 뽑히게 할지 정하는 숫자입니다. 높을수록 뜻밖의 말이 나옵니다.", "0.5", "#12/0", "11장"],
];

// ============ 전체 지도 ============
CH[0] = [
{ name: "말 걸어 보기",
  head: "내가 만든 것은 '다음 말 맞히기' 기계다",
  sub: "아래에 말을 걸면, 이 브라우저 안에서 내가 학습시킨 모델이 직접 계산해서 대답합니다. 인터넷도, 다른 AI 도 쓰지 않습니다.",
  show() {
    stage.innerHTML = `<div class="chat" id="chat"><div class="bubble bot">짧게 말을 걸어 보세요.</div></div><input id="q" value="심심해" maxlength="30" aria-label="모델에게 할 말">`;
    say("'말 걸기'를 눌러 보세요. 처음 한 번은 모델을 불러오느라 몇 초 걸립니다.");
    const b = button("말 걸기", send, true);
    async function send() {
      const q = $("#q").value.trim();
      if (b.disabled) return;
      if (!q) return say("먼저 할 말을 써 주세요.");
      const my = visit, chat = $("#chat");
      b.disabled = true;
      chat.insertAdjacentHTML("beforeend", `<div class="bubble me">${esc(q)}</div><div class="bubble bot">계산 중…</div>`);
      while (chat.children.length > 5) chat.firstElementChild.remove();
      await think();
      if (my !== visit) return;
      chat.lastElementChild.textContent = answer(q, 0.5);
      b.disabled = false;
      say("같은 말을 다시 걸면 대답이 달라질 수 있습니다. 말을 뽑을 때 운이 섞이기 때문입니다.");
    }
    enter($("#q"), send);
  },
  items: [
    ["모델이 뭐야", `<p>글을 숫자로 받아서, 곱하고 더한 뒤, 다음에 올 말을 알려 주는 <b>계산 프로그램</b>입니다. 넣으면 답이 나온다는 점은 파이썬 함수와 같습니다.</p>
      <p>다른 점은 규칙을 사람이 <code>if</code> 로 적지 않았다는 것입니다. 모델 안에는 숫자가 약 500만 개 들어 있고, 그 숫자들이 답을 정합니다. 숫자의 값은 글을 많이 보여 주면서 조금씩 맞췄습니다. 이 과정을 <b>학습</b>이라고 합니다.</p>`],
    ["모델이 하는 일은 딱 하나", `<p>지금까지의 글을 읽고 <b>바로 다음에 올 조각 하나</b>를 맞히는 것. 그게 전부입니다. 조각은 글자 하나나 짧은 말입니다.</p>
      <p>하나를 맞히면 그것을 뒤에 붙이고, 또 다음 것을 맞힙니다. 이걸 되풀이하면 문장이 됩니다. 스마트폰 키보드의 추천 단어를 계속 누르는 것과 비슷합니다.</p>
      <p>이런 모델을 <b>언어 모델</b>이라고 하고, 그중 아주 큰 것을 LLM 이라고 부릅니다. 내 것은 원리는 같고 크기가 작습니다.</p>`],
    ["왜 엉뚱한 대답을 할까", `<p>아주 작은 모델이기 때문입니다.</p>
      <table><tr><td>파라미터 (학습하면서 값이 맞춰지는 숫자)</td><td>4,997,880개 · 약 500만</td></tr>
      <tr><td>배운 글</td><td>한국어 일상 대화 약 1만 개</td></tr>
      <tr><td>학습에 걸린 시간</td><td>그래픽카드 한 장으로 약 7분</td></tr></table>
      <p>GPT-3 의 파라미터는 1,750억 개로, 내 모델의 약 3만 5천 배입니다. 그래서 내 모델은 뜻을 안다기보다 <b>대화의 말투를 흉내 내는</b> 수준입니다.</p>`],
    ["이런 말을 걸어 보세요", `<table><tr><th>말</th><th>어떤 말인가</th></tr>
      <tr><td>심심해 · 배고파 · 안녕하세요</td><td>학습 데이터에 있던 질문 — 비교적 그럴듯하게 답합니다</td></tr>
      <tr><td>날씨 좋아 · 면허 따는 중</td><td>학습 때 못 본 말 — 어떻게 답하는지 보세요</td></tr></table>`],
  ],
  sum: "LLM = 다음 조각 맞히기를 되풀이하는 기계" },

{ name: "안에서 일어나는 일",
  head: "글이 들어가서 답이 나오기까지",
  sub: "'심심해' 라고 말했을 때 안에서 벌어지는 일을 다섯 단계로 따라갑니다. 화면의 숫자는 전부 내 모델이 지금 계산한 값입니다.",
  show() {
    stage.innerHTML = `<div class="trace" id="trace"></div>`;
    const prompt = promptOf("심심해");
    let n = 0, r, probs, picked;
    const add = (title, body) => $("#trace").insertAdjacentHTML("beforeend", `<div class="step"><b>${title}</b>${body}</div>`);
    const steps = [
      ["① 대화 모양으로 감싸기", () => {
        add("① 글", `<div class="mono">${esc(prompt)}</div>`);
        say("'심심해' 를 학습 때와 똑같은 대화 모양으로 감쌉니다.\n모델은 '봇:' 다음에 올 말을 맞히게 됩니다.");
      }],
      ["② 번호로 바꾸기", () => {
        const ids = E.encode(prompt);
        add("② 번호 (토큰)", `<div class="chips">${ids.map((i) => chip(E.piece(i), i)).join("")}</div>`);
        say(`글이 번호 ${ids.length}개가 됐습니다. 모델에게 들어가는 것은 글자가 아니라 이 번호들입니다.\n(␣ = 띄어쓰기 · ↵ = 줄바꿈)`);
      }],
      ["③ 모델에 넣기", () => {
        r = run(prompt);
        probs = E.softmax(r.logits, 0.5);
        add("③ 다음에 올 조각 후보", probBars(probs));
        say("모델은 후보 1,024개 전부에 점수를 매깁니다. 위의 것은 확률이 높은 여섯 개입니다.\n'글자 일부' 는 한글 한 글자를 다 못 채운 조각입니다. 뒤에 다른 조각이 붙어야 글자가 됩니다.");
      }],
      ["④ 하나 뽑기", () => {
        picked = E.sample(probs);
        add("④ 뽑힌 조각", `<div class="chips">${chip(E.piece(picked), picked, "orange")}</div>`);
        say("확률만큼 제비를 넣은 통에서 하나를 뽑는 셈입니다.\n그래서 1등이 아닌 것이 뽑힐 수도 있습니다.");
      }],
      ["⑤ 붙이고 끝까지 반복", () => {
        const stop = E.encode("\n")[0];
        const text = picked === stop ? "" : finish(r, r.s.push(picked), 0.5, [picked]);
        add("⑤ 완성", `<div class="mono">${esc(prompt + " " + text)}</div>`);
        say("뽑은 조각을 뒤에 붙이고 ③ ④ 를 되풀이했습니다.\n줄바꿈이 뽑히면 대답이 끝난 것으로 봅니다.");
      }],
    ];
    const b = button(steps[0][0], async () => {
      if (n === steps.length) return go(location.hash);
      const my = visit;
      b.disabled = true;
      if (n === 2) say("계산 중…");
      await think();
      if (my !== visit) return;
      steps[n++][1]();
      b.textContent = n < steps.length ? steps[n][0] : "처음부터";
      b.disabled = false;
    }, true);
    say("버튼을 눌러 한 단계씩 따라가 보세요.");
  },
  items: [
    ["각 단계는 몇 장에서 배우나", `<table><tr><th>단계</th><th>자세히 보는 곳</th></tr>
      <tr><td>① 대화 모양</td><td><a href="#9/0">8장 진짜 데이터</a></td></tr>
      <tr><td>② 글 → 번호</td><td><a href="#4/0">3장 글자 토크나이저</a> · <a href="#10/0">9장 BPE</a></td></tr>
      <tr><td>③ 점수 매기기</td><td><a href="#5/0">4장 모델</a> (구조) · <a href="#7/0">6장 학습</a> (어떻게 똑똑해졌나)</td></tr>
      <tr><td>④ ⑤ 뽑고 반복</td><td><a href="#8/0">7장 글 만들기</a> · <a href="#12/0">11장 온도</a></td></tr></table>`],
    ["학습과 대화는 다른 일", `<p><b>학습</b>: 정답이 있는 글을 보여 주고, 틀린 만큼 모델 안의 숫자(파라미터)를 고칩니다. 한 번 해 두면 파일로 저장됩니다.</p>
      <p><b>대화</b>: 숫자는 그대로 두고 계산만 합니다. 위에서 본 것이 이쪽입니다. 대화를 아무리 해도 모델은 새로 배우지 않습니다.</p>`],
  ],
  sum: "글 → 번호 → 점수 → 하나 뽑기 → 뒤에 붙이고 반복" },

{ name: "공부한 순서",
  head: "0장부터 11장까지, 이 순서로 만들었다",
  sub: "카드를 누르면 그 챕터로 갑니다. 순서대로 볼 필요는 없고, 궁금한 것부터 보면 됩니다.",
  show() {
    const cards = [
      [1, "초기 세팅", "코드를 돌릴 환경 만들기", ""], [2, "설정값", "모델 크기를 정하는 숫자", ""],
      [3, "토이 데이터셋", "연습용 글 만들기", ""], [4, "글자 토크나이저", "글을 번호로 바꾸기", ""],
      [5, "모델", "번호를 받아 다음 조각 점수 내기", "green"], [6, "배치 만들기", "글을 잘라 문제 묶음으로", "green"],
      [7, "학습", "틀린 만큼 숫자 고치기", "green"], [8, "글 만들기", "한 조각씩 이어 붙이기", "green"],
      [9, "진짜 데이터", "대화 1만 개로 바꾸기", "orange"], [10, "BPE 토크나이저", "자주 쓰는 말은 한 조각으로", "orange"],
      [11, "부품 교체 실험", "요즘 부품으로 갈아끼우기", "orange"], [12, "온도와 마무리", "1등이 아닌 것도 뽑을까", "orange"],
    ];
    stage.innerHTML = `<div class="map">${cards.map(([i, t, d, cls]) => `<a href="#${i}/0" class="${cls}"><small>${i - 1}장</small><b>${t}</b><span>${d}</span></a>`).join("")}</div>`;
    say("파랑 = 재료 준비 · 초록 = 모델을 만들고 가르치기 · 주황 = 더 좋게 고치기");
  },
  items: [
    ["크게 세 덩어리", `<ul><li><b>재료 준비 (0~3장)</b> — 실행 환경, 설정값, 배울 글, 글을 번호로 바꾸는 번역기</li>
      <li><b>모델을 만들고 가르치기 (4~7장)</b> — 모델 조립, 문제 만들기, 학습, 학습한 모델로 글 만들기. <b>여기까지 하면 처음으로 대답하는 모델이 됩니다</b></li>
      <li><b>더 좋게 고치기 (8~11장)</b> — 진짜 대화 데이터, 더 나은 번역기, 새 부품, 뽑기 조절</li></ul>`],
    ["고쳐서 얼마나 달라졌나", `<table><tr><th></th><th>8장 모델 (글자를 하나씩 읽음)</th><th>최종 모델 (조각으로 읽음)</th></tr>
      <tr><td>파라미터 수</td><td>5,410,012</td><td>4,997,880</td></tr>
      <tr><td>검증 손실 (처음 보는 글에서 틀린 정도 · 낮을수록 좋음)</td><td>1.6566</td><td>1.6583</td></tr>
      <tr><td>처음 보는 글자</td><td>에러</td><td>받아들임</td></tr></table>
      <p>손실은 거의 같은데 파라미터 수는 약 8% 줄었고, 모르는 글자 때문에 멈추는 일이 없어졌습니다.</p>`],
  ],
  sum: "재료 준비 → 모델 → 학습 → 대화 → 개선" },

{ name: "낱말 풀이",
  head: "막히는 말이 나오면 여기서 찾는다",
  sub: "이 페이지에 자주 나오는 낱말입니다. 처음부터 외울 필요는 없습니다. 읽다가 막힐 때 돌아와서 눌러 보세요.",
  show() {
    stage.innerHTML = `<div class="label">궁금한 낱말을 눌러 보세요</div>`;
    WORDS.forEach(([word, english, meaning, mine, link, place]) => button(word, (e) => {
      stage.innerHTML = `<div><div class="big">${word}</div><div class="label">${english}</div></div>${node("내 모델에서는", mine, "on")}<a href="${link}">${place}에서 자세히 보기</a>`;
      $("#actions").querySelectorAll("button").forEach((x) => x.classList.toggle("main", x === e.target));
      say(meaning);
    }));
    say("뜻 한 줄과, 내 모델에서는 어떤 것인지 보여 줍니다.");
  },
  items: [
    ["한눈에 보기", `<table><tr><th>낱말</th><th>뜻</th></tr>${WORDS.map(([word, english, meaning]) => `<tr><td><b>${word}</b><br>${english}</td><td>${meaning}</td></tr>`).join("")}</table>`],
  ],
  sum: "낱말이 막히면 여기서 뜻을 보고, 링크로 자세한 장에 간다" },
];

// ============ 0. 초기 세팅 ============
CH[1] = [
{ name: "왜 따로 깔아?",
  head: "프로젝트마다 부엌을 따로 둔다",
  sub: "파이썬은 남이 만든 코드 묶음(라이브러리)을 설치해서 씁니다. 그런데 프로젝트마다 필요한 버전이 달라서, 한 곳에 깔면 서로 부딪힙니다.",
  show() {
    const draw = (a, b, c) => (stage.innerHTML = `<div class="row">${a}${b}</div>${c}`);
    draw(node("프로젝트 A", "torch 2.14 가 필요"), node("프로젝트 B", "torch 2.0 이 필요"), node("컴퓨터의 라이브러리 창고", "아직 비어 있음"));
    say("두 프로젝트가 torch(모델 계산을 맡는 라이브러리)의 서로 다른 버전을 원합니다.");
    button("창고 하나에 같이 깔기", () => {
      draw(node("프로젝트 A", "2.14 를 찾는데 2.0 뿐 → 고장", "warn"), node("프로젝트 B", "2.0 → 정상", "good"), node("컴퓨터의 라이브러리 창고", "torch 2.14 를 2.0 이 덮어씀", "warn"));
      say("창고에는 한 버전만 들어갑니다. B 를 깔았더니 A 가 망가졌습니다.");
    });
    button("프로젝트마다 창고 만들기", () => {
      draw(node("프로젝트 A", ".venv 안에 torch 2.14", "good"), node("프로젝트 B", ".venv 안에 torch 2.0", "good"), node("컴퓨터의 라이브러리 창고", "건드리지 않음", "dim"));
      say("프로젝트마다 자기 전용 창고(.venv 라는 폴더)를 쓰니 부딪힐 일이 없습니다.");
    }, true);
  },
  items: [
    ["가상환경(.venv)이 뭐야", `<p>프로젝트 폴더 안에 만드는 <b>전용 파이썬 + 전용 라이브러리 창고</b>입니다. 폴더 이름이 <code>.venv</code> 입니다.</p>
      <p>집마다 부엌이 따로 있으면, 옆집이 소금을 설탕으로 바꿔 놔도 우리 집 요리는 그대로인 것과 같습니다.</p>`],
    ["지워도 되고, git 에 안 올린다", `<p>.venv 는 용량이 큽니다. 하지만 필요한 것을 적은 목록만 있으면 언제든 똑같이 다시 만들 수 있습니다. 그래서 창고는 빼고 목록만 git(코드 기록을 보관하는 도구)에 올립니다.</p>`],
  ],
  sum: "가상환경 = 프로젝트 전용 창고. 프로젝트끼리 버전이 안 섞인다" },

{ name: "설치 과정",
  head: "장보기 메모 → 장보기 → 창고와 영수증 → 요리",
  sub: "uv 라는 프로그램이 설치를 대신해 줍니다. 사람은 필요한 것을 파일에 적고, 터미널(명령을 글자로 치는 창)에 명령 한 줄만 치면 됩니다.",
  show() {
    const steps = [
      ["메모 적기", "pyproject.toml", "장보기 메모", "'Python 3.13, numpy, torch(GPU 판)이 필요하다' 고 사람이 적습니다."],
      ["uv sync 치기", "uv sync", "장보기", "uv 가 메모를 읽고 필요한 것을 내려받습니다."],
      ["창고 열어 보기", ".venv + uv.lock", "창고와 영수증", "라이브러리는 .venv 폴더에 깔리고, 정확한 버전 번호가 uv.lock 에 기록됩니다."],
      ["uv run 으로 실행", "uv run python …", "요리", "이 프로젝트의 창고를 써서 파이썬 코드를 돌립니다."],
    ];
    let n = 0;
    stage.innerHTML = `<div class="stack">${steps.map((s) => node(s[1], s[2], "dim")).join('<div class="arrow">↓</div>')}</div>`;
    const nodes = stage.querySelectorAll(".node");
    const b = button(steps[0][0], () => {
      if (n === steps.length) return go(location.hash);
      nodes.forEach((x) => x.classList.remove("on"));
      nodes[n].classList.remove("dim");
      nodes[n].classList.add("on");
      say(steps[n][3]);
      b.textContent = ++n < steps.length ? steps[n][0] : "처음부터";
    }, true);
    say("버튼을 눌러 순서대로 설치해 보세요.");
  },
  items: [
    ["두 파일의 차이", `<table><tr><th></th><th>pyproject.toml</th><th>uv.lock</th></tr>
      <tr><td>누가 쓰나</td><td>사람</td><td>uv 가 자동으로</td></tr>
      <tr><td>적는 내용</td><td>"torch 2.14 이상" (범위)</td><td>"torch 2.14.0+cu130" (정확한 버전)</td></tr></table>
      <p>이 둘이 있어서 다른 PC 에서도 <code>uv sync</code> 한 줄이면 똑같은 환경이 만들어집니다.</p>`],
    ["내 PC 에 실제로 깔린 것", `<table><tr><td>uv</td><td>0.12.19</td></tr><tr><td>Python</td><td>3.13.15</td></tr><tr><td>torch (딥러닝 라이브러리)</td><td>2.14.0+cu130</td></tr><tr><td>numpy (숫자 배열 계산)</td><td>2.5.3</td></tr><tr><td>그래픽카드</td><td>RTX 3060 12GB</td></tr></table>`],
    ["기억할 명령은 둘", `<p><code>uv sync</code> — 목록대로 환경을 준비합니다.</p><p><code>uv run python …</code> — 그 환경으로 코드를 실행합니다.</p>`],
  ],
  sum: "목록(pyproject.toml) → 설치(uv sync) → 전용 폴더(.venv)에서 실행(uv run)",
  code: [["코드 보기 — 필요한 것을 적은 목록", "pyproject.toml", [
    ['requires-python = ">=3.13,<3.14"', "파이썬은 3.13 대 버전만 씁니다. torch 가 새 파이썬을 늦게 지원하는 일이 있어서 막아 뒀습니다"],
    ['dependencies = [\n    "numpy>=2.5.3",\n    "torch>=2.14",\n]', "이 프로젝트가 쓰는 라이브러리. >= 는 '이 버전 이상' 이라는 뜻"],
  ]]] },

{ name: "GPU 판 깔기",
  head: "그냥 설치하면 그래픽카드를 못 쓴다",
  sub: "모델을 학습시키려면 곱셈을 어마어마하게 많이 해야 해서 그래픽카드(GPU)에 맡깁니다. 그런데 윈도우에서 torch 를 그냥 설치하면, GPU 를 쓸 줄 모르는 torch 가 깔립니다. 에러도 나지 않습니다.",
  show() {
    stage.innerHTML = `<div id="ver">${node("torch 가 아직 없음", "어떤 판을 깔까?")}</div><div class="label" id="who">동시에 곱셈하는 일꾼 (그림은 비유)</div>${cells(192, () => "off")}`;
    const set = (card, lit, label, text) => {
      $("#ver").innerHTML = card;
      $("#who").textContent = label;
      stage.querySelectorAll(".cells i").forEach((c, i) => (c.className = i < lit ? "on" : "off"));
      say(text);
    };
    button("그냥 설치하기", () => set(node("torch (CPU 전용판)", "에러 없이 설치됨", "warn"), 6, "CPU — 일꾼 몇 명이 차례로", "설치는 잘 된 것처럼 보이지만, 학습이 훨씬 느립니다.\n에러가 안 나서 눈치채기 어려운 함정입니다."));
    button("GPU 판 받는 곳 지정하기", () => set(node("torch 2.14.0+cu130", "torch.cuda.is_available() → True", "good"), 192, "GPU — 일꾼 수천 명이 동시에", "+cu130 은 'NVIDIA 그래픽카드를 쓰는 판' 이라는 표시입니다."), true);
    say("두 방법을 차례로 눌러 비교해 보세요.");
  },
  items: [
    ["CPU 와 GPU", `<p><b>CPU</b> 는 어려운 일도 척척 하는 똑똑한 일꾼 몇 명입니다. <b>GPU</b> 는 단순한 곱셈만 하지만 수천 명이 동시에 일합니다. (RTX 3060 에는 3,584개의 계산 장치가 있습니다.)</p>
      <p>모델이 하는 계산은 거의 전부 "숫자 표끼리 곱하기" 입니다. 쉬운 곱셈이 아주 많은 일이라, 일꾼이 많은 GPU 가 훨씬 빠릅니다.</p>`],
    ["CUDA 가 뭐야", `<p>NVIDIA 그래픽카드에게 게임이 아닌 일반 계산을 시키는 기술입니다. torch 의 판 이름 뒤에 <code>+cu130</code> 이 붙어 있으면 CUDA 13.0 용, <code>+cpu</code> 면 GPU 를 못 쓰는 판입니다.</p>`],
    ["확인은 한 줄", `<pre>torch.cuda.is_available()   →  True 면 성공</pre>
      <p>내 코드는 GPU 가 있으면 GPU 로, 없으면 CPU 로 알아서 돌도록 짰습니다.</p>`],
  ],
  sum: "에러가 안 나는 함정이라, GPU 판이 맞는지 직접 확인해야 한다",
  code: [["코드 보기 — torch 만 다른 곳에서 받기", "pyproject.toml", [
    ['[tool.uv.sources]\ntorch = { index = "pytorch-cu130" }', "torch 만큼은 'pytorch-cu130' 이라는 이름의 저장소에서 받으라는 지정"],
    ['[[tool.uv.index]]\nname = "pytorch-cu130"\nurl = "https://download.pytorch.org/whl/cu130"\nexplicit = true', "그 저장소의 주소. explicit = true 는 '콕 집어 말한 것(torch)만 여기서 받아라'"],
  ]]] },
];

// ============ 1. 설정값 ============
CH[2] = [
{ name: "손잡이 여섯 개",
  head: "모델의 크기를 정하는 숫자들",
  sub: "모델은 지금까지의 글을 읽고 다음에 올 조각 하나를 고르는 프로그램입니다. 조각(토큰)은 글자 하나나 짧은 말입니다. 이런 모델을 얼마나 크게 만들지 사람이 미리 정하는 숫자를 하이퍼파라미터(hyperparameter)라고 부릅니다.",
  show() {
    const words = [], talk = E.encode(promptOf("심심해"));
    for (let i = 270; i < 1024 && words.length < 16; i += 11) if (!E.piece(i).includes("글자 일부")) words.push(chip(E.piece(i), i));
    // 조각마다 실제 숫자 줄을 한 줄씩 (256칸은 다 못 보여 주니 앞의 셋과 맨 끝만)
    const numberRows = () => [...new Set(talk)].slice(0, 4).map((id) => {
      const v = E.embed(id), num = (i) => `<td>${v[i].toFixed(2)}</td>`;
      return `<tr><th>${esc(E.piece(id))}</th>${num(0)}${num(1)}${num(2)}<td>…</td>${num(255)}</tr>`;
    }).join("");
    const knobs = [
      ["토큰 종류", "vocab_size", "1,024", `<div class="chips">${words.join("")}</div><div class="label">… 모델이 가진 조각 목록. 모두 1,024개</div>`, "모델이 가진 낱말 카드가 몇 종류인지입니다.\n내가 쓴 글은 이 카드들로 바뀌어 모델에 들어가고, 모델도 대답할 때 이 카드 중에서만 한 장씩 고릅니다."],
      ["보는 길이", "block_size", "128", `${cells(130, (i) => (i === 0 ? "off" : i === 129 ? "hit" : "on"))}<div class="label">회색 = 못 읽는 조각 · 파랑 = 모델이 읽는 128조각 · 주황 = 지금 고를 다음 조각</div>`, "모델이 다음 조각을 고를 때, 바로 앞의 글을 몇 조각까지 읽는지입니다.\n글이 129조각이 되면 맨 앞 1조각은 모델에 들어가지 않습니다. 모델에게는 처음부터 없던 글과 같습니다."],
      ["숫자 줄 길이", "n_embd", "256", `<table class="mx"><tr><th>조각</th><th>1번째 칸</th><th>2번째 칸</th><th>3번째 칸</th><th>…</th><th>256번째 칸</th></tr>${numberRows()}</table><div class="label">가로 한 줄 = 조각 하나 · 내 모델에 실제로 들어 있는 숫자 (소수 둘째 자리까지)</div>`, "조각 하나를 숫자 256개로 나타낸다는 뜻입니다. '사용자' 도 256개, ':' 도 256개입니다.\n조각이 길든 짧든 칸 수는 같고, 칸에 적힌 숫자만 조각마다 다릅니다."],
      ["갈래 수", "n_head", "8", `${cells(256, (i) => (Math.floor(i / 32) % 2 ? "on" : "hit"))}<div class="label">조각 하나의 새 숫자 줄 256칸 · 같은 색으로 이어진 32칸을 갈래 하나가 채움</div>`, "모델은 다음 조각을 고르기 전에 앞의 조각들을 되돌아봅니다. 그 일을 8갈래가 저마다 따로 합니다.\n같은 글을 여덟 사람이 읽으며 저마다 다른 곳에 밑줄을 긋는 것과 비슷합니다. 갈래마다 결과를 숫자 32개로 적고, 여덟 개를 이어 붙이면 다시 256개가 됩니다."],
      ["층 수", "n_layer", "6", `<div class="flow">${chip("지금까지의 글")}<span class="arrow">→</span>${[1, 2, 3, 4, 5, 6].map((i) => chip(`${i}층`, "블록", "blue")).join("")}<span class="arrow">→</span>${chip("다음 조각", "", "orange")}</div>`, "모델이 답을 고르기 전에 글을 몇 번 거듭 살피는지입니다. 한 번 살피는 계산 묶음을 블록이라고 부릅니다.\n1층이 정리한 결과를 2층이 받아 다시 살피고, 6층까지 간 뒤에 다음 조각을 고릅니다."],
      ["지우는 비율", "dropout", "0.2", `${cells(160, (i) => ((i * 7) % 5 === 0 ? "off" : "on"))}<div class="label">회색 = 이번에 0 으로 지워진 숫자 · 지울 자리는 매번 새로 뽑음</div>`, "모델을 가르치는 동안, 모델 안에서 계산 중인 숫자의 20% 쯤을 학습 프로그램이 무작위로 0 으로 만듭니다.\n몇몇 숫자에만 기대어 답을 통째로 외우지 못하게 하려는 것입니다. 대화할 때는 지우지 않습니다. (8장)"],
    ];
    stage.innerHTML = `<div class="label">모델이 받는 글 — 이것을 읽고 '봇:' 다음에 올 조각을 고릅니다</div><div class="chips">${talk.map((i) => chip(E.piece(i))).join("")}${chip("?", "", "orange")}</div>`;
    knobs.forEach(([label, key, value, picture, text]) => button(label, (e) => {
      stage.innerHTML = `<div><div class="big">${value}</div><div class="label">${label} · <code>${key}</code></div></div>${picture}`;
      $("#actions").querySelectorAll("button").forEach((x) => x.classList.toggle("main", x === e.target));
      say(text);
    }));
    say("버튼을 눌러, 모델이 이 일을 할 때 각 숫자가 무엇을 정하는지 보세요.");
  },
  items: [
    ["먼저, 여섯 숫자가 쓰이는 순서", `<p>내가 "심심해" 라고 말을 걸면 이런 일이 벌어집니다. 굵은 글씨가 이 장의 설정값입니다.</p>
      <ol><li>대화 프로그램이 글을 조각으로 나눕니다. 조각은 정해진 <b>1,024종류</b> 중 하나입니다. "사용자: 심심해 ↵ 봇:" 은 조각 8개가 됩니다.</li>
      <li>글이 길면 뒤에서부터 <b>128조각</b>까지만 모델에 넣습니다. 지금은 8조각이라 전부 들어갑니다.</li>
      <li>모델이 조각 하나하나를 <b>숫자 256개</b>로 바꿉니다. 8조각이면 256개짜리 줄이 8개입니다.</li>
      <li>조각마다 앞의 조각들을 되돌아봅니다. <b>8갈래</b>가 저마다 따로 되돌아본 다음, 알아낸 것을 합칩니다. 그러고 나서 조각마다 혼자 정리합니다.</li>
      <li>바로 위의 "되돌아보고 정리하기" 한 묶음이 한 층입니다. 이것을 <b>6층</b>, 곧 여섯 번 되풀이합니다.</li>
      <li>맨 마지막 조각(여기서는 ":")의 숫자 256개를 보고, 1,024종류의 조각마다 "다음에 올 것 같은 정도" 를 점수로 매깁니다. 대화 프로그램이 이 점수를 보고 다음 조각을 고릅니다.</li></ol>
      <p>여섯 번째 설정값인 <b>지우는 비율 0.2</b> 는 모델을 가르칠 때만 쓰여서 여기에는 나오지 않습니다.</p>`],
    ["토큰 종류 1,024 — 조각이 몇 가지인가", `<p><b>정확한 뜻:</b> 모델이 아는 조각은 모두 1,024가지입니다. 0번부터 1,023번까지 번호가 붙어 있습니다. '사용자' 는 270번, ':' 는 58번입니다.</p>
      <p><b>헷갈리지 않기:</b> 글에 들어 있는 조각의 <b>개수</b>가 아니라 <b>종류</b>입니다. 한글 자판의 글쇠 수가 정해져 있어도 글은 얼마든지 길게 쓸 수 있는 것과 같습니다.</p>
      <p><b>줄이면</b> 긴 조각이 적어져서 같은 글도 더 잘게 나뉩니다. <b>늘리면</b> 글이 적은 조각으로 끝나지만, 교재에 몇 번 안 나오는 조각이 생겨서 모델이 그 조각을 제대로 배우지 못합니다.</p>`],
    ["보는 길이 128 — 한 번에 몇 조각을 읽나", `<p><b>정확한 뜻:</b> 모델이 다음 조각 하나를 고를 때 읽는 앞 글의 최대 길이입니다. 단위는 글자가 아니라 조각입니다. 내 대화 데이터로 재 보면 128조각은 <b>한글로 약 170자</b>입니다.</p>
      <p><b>헷갈리지 않기:</b> 모델이 쓸 수 있는 대답의 길이가 아닙니다. 조각을 하나 고를 때마다 "가장 최근 128조각" 을 다시 읽습니다.</p>
      <p><b>줄이면</b> 조금 전에 한 말도 못 읽습니다. <b>늘리면</b> 더 앞의 말까지 읽지만 느려집니다. 조각끼리 서로 비교하며 읽기 때문에, 길이가 두 배면 비교할 짝은 네 배가 됩니다.</p>`],
    ["숫자 줄 길이 256 — 조각 하나를 숫자 몇 개로 나타내나", `<p><b>정확한 뜻:</b> '사용자' 라는 조각 하나를 모델 안에서는 숫자 256개로 나타냅니다. 다른 조각도 전부 256개씩입니다. 위의 <b>숫자 줄 길이</b> 버튼을 누르면 실제 숫자가 나옵니다.</p>
      <p><b>왜 여러 개인가:</b> 친구를 소개할 때 "27번" 이라고만 하면 어떤 사람인지 모릅니다. 키 · 나이 · 좋아하는 음식처럼 여러 칸을 적어야 누구와 비슷하고 다른지 알 수 있습니다. 조각을 소개하는 칸이 256개인 셈입니다. 다만 모델의 칸에는 "키" 같은 이름표가 없습니다. 칸마다 무슨 뜻인지는 사람도 모르고, 안에 적힌 숫자는 모델이 학습하면서 저절로 정해집니다.</p>
      <p><b>헷갈리지 않기:</b> 256글자도, 256조각도 아닙니다. 글이 8조각이면 숫자는 8 × 256 = 2,048개입니다. <b>조각이 늘면 줄이 늘고, 한 줄의 길이는 늘 256</b>입니다. 6층을 지나는 동안 숫자의 값은 바뀌어도 칸 수는 그대로입니다.</p>
      <p><b>줄이면</b> 조각을 대강만 적을 수 있습니다. <b>늘리면</b> 자세히 적을 수 있지만 모델이 커지고 느려집니다. 256은 내가 고른 값이고, 꼭 256이어야 하는 것은 아닙니다.</p>`],
    ["갈래 수 8 — 앞 글을 몇 갈래가 따로 살피나", `<p><b>정확한 뜻:</b> 조각이 앞의 조각들을 되돌아보는 일을 8갈래가 동시에 합니다. 갈래마다 "누구를 얼마나 참고할지" 를 따로 정하고, 알아낸 것을 숫자 32개로 적습니다. 8 × 32 = 256 이라, 이어 붙이면 다시 한 줄이 됩니다.</p>
      <p><b>헷갈리지 않기:</b> 글을 여덟 토막으로 나눠 한 토막씩 읽는 것이 아닙니다. 여덟 갈래가 모두 <b>똑같은 앞의 글</b>을 처음부터 끝까지 봅니다. 어디를 눈여겨볼지는 사람이 정하지 않고, 모델이 학습하면서 저절로 정해집니다. 실제 모습은 <a href="#5/2">4장</a>에서 눌러 볼 수 있습니다.</p>
      <p><b>줄이면</b> 글을 살피는 눈이 적어집니다. <b>늘리면</b> 눈은 많아지지만 갈래 하나가 적을 수 있는 칸이 줄어듭니다. 16갈래면 16칸씩입니다.</p>`],
    ["층 수 6 — 몇 번 거듭 살피나", `<p><b>정확한 뜻:</b> "앞의 조각을 되돌아보고, 혼자 정리하기" 가 한 층입니다. 이것을 6번 합니다. 1층에서 나온 숫자 줄이 2층으로 들어가고, 2층에서 나온 줄이 3층으로 들어갑니다.</p>
      <p><b>헷갈리지 않기:</b> 같은 계산을 여섯 번 하는 것이 아닙니다. 하는 일의 순서는 같지만, 층마다 파라미터가 따로 있어서 저마다 다르게 살핍니다.</p>
      <p><b>줄이면</b> 빠르지만 얕게 살핍니다. <b>늘리면</b> 앞 층이 정리한 것을 바탕으로 더 복잡한 관계까지 볼 수 있지만, 그만큼 커지고 느려집니다.</p>`],
    ["지우는 비율 0.2 — 가르칠 때 얼마나 방해하나", `<p><b>정확한 뜻:</b> 0.2 는 20% 입니다. 모델이 문제를 풀 때마다, 학습 프로그램이 계산 중인 숫자 다섯 개 중 하나꼴로 골라 0 으로 바꿉니다.</p>
      <p><b>헷갈리지 않기:</b> 교재의 글을 지우는 것도, 모델이 배운 숫자를 지우는 것도 아닙니다. 그 문제를 푸는 동안 <b>계산 중간에 나온 숫자</b>만 잠깐 지웁니다. 다음 문제에서는 다른 자리를 지웁니다.</p>
      <p><b>줄이면</b> 교재를 통째로 외우기 쉽습니다. <b>너무 늘리면</b> 방해가 심해서 잘 배우지 못합니다. 자세한 이야기는 <a href="#9/3">8장</a>에 있습니다.</p>`],
    ["왜 한 파일에 모으나", `<p>같은 숫자(예: 보는 길이 128)를 여러 파일에 따로 적어 두면, 한 곳만 바꿨을 때 나머지가 어긋나 에러가 납니다.</p>
      <p>그래서 <code>config.py</code> 한 파일에 모으고, 다른 파일은 꺼내 쓰기만 합니다. 가전제품의 설정 메뉴와 같습니다.</p>`],
    ["처음 값과 최종 값", `<p>파일에 적힌 기본값은 연습할 때의 작은 모델이고, 최종 학습 때는 <code>train.py</code> 가 더 큰 값으로 덮어씁니다.</p>
      <table><tr><th>이름</th><th>파일의 기본값</th><th>최종 모델</th></tr>
      <tr><td>vocab_size</td><td>69</td><td>1,024</td></tr><tr><td>block_size</td><td>128</td><td>128</td></tr>
      <tr><td>n_embd</td><td>128</td><td>256</td></tr><tr><td>n_head</td><td>4</td><td>8</td></tr>
      <tr><td>n_layer</td><td>4</td><td>6</td></tr><tr><td>dropout</td><td>0.1</td><td>0.2</td></tr></table>`],
    ["학습 방법을 정하는 숫자도 따로 있다", `<p><code>TrainConfig</code> 라는 두 번째 상자입니다. 뜻은 <a href="#7/0">6장 학습</a>에서 그림으로 봅니다.</p>
      <table><tr><td>batch_size = 32</td><td>모델이 한꺼번에 푸는 글 토막의 수</td></tr>
      <tr><td>learning_rate = 0.0003</td><td>파라미터를 한 번 고칠 때 값을 얼마나 크게 바꾸나</td></tr>
      <tr><td>max_iters = 5000</td><td>문제 풀기 → 고치기를 몇 번 되풀이하나 (파일 기본값은 3000, train.py 가 5000 으로 바꿈)</td></tr>
      <tr><td>eval_interval = 300</td><td>300번 고칠 때마다 모델에게 시험을 보게 함</td></tr>
      <tr><td>eval_iters = 50</td><td>시험 한 번에 문제 묶음 50개를 풀게 해서 평균을 냄</td></tr></table>`],
  ],
  sum: "설정값은 한 파일에 모은다. 실험할 때는 그 값만 바꾼다",
  code: [
    ["코드 보기 — 모델 크기 상자", "llm-study/llm/config.py · ModelConfig", [
      ["@dataclass()", "값만 담는 클래스를 짧게 쓰게 해 주는 장식. __init__ 을 대신 만들어 줍니다"],
      ["class ModelConfig:", "모델 크기를 담는 상자"],
      ["    vocab_size: int = 69", "이름: 타입 = 기본값. 69 는 처음 연습 데이터의 글자 종류 수"],
      ["    block_size: int = 128", "모델이 다음 조각을 고를 때 읽는 앞 조각의 최대 개수"],
      ["    n_embd: int = 128", "조각 하나를 나타내는 숫자 개수"],
      ["    n_head: int = 4", "앞 조각을 몇 갈래가 저마다 따로 되돌아볼지"],
      ["    n_layer: int = 4", "글을 몇 번 거듭 살필지 (블록을 쌓는 층 수)"],
      ["    dropout: float = 0.1", "학습하는 동안 계산 중인 숫자를 0 으로 지우는 비율"],
      ["    def __post_init__(self):", "상자를 만든 직후에 자동으로 불리는 함수"],
      ['        assert self.n_embd % self.n_head == 0, "n_embd 는 n_head 로 나누어 떨어져야 한다"', "assert 는 조건이 거짓이면 그 자리에서 멈춥니다. 갈래로 똑같이 못 나누면 바로 알려 줍니다"],
    ]],
    ["코드 보기 — 최종 학습에 쓴 값", "llm-study/llm/train.py", [
      ["model_config = ModelConfig(vocab_size=vocab_size, n_layer=6, n_embd=256, n_head=8, dropout=0.2)", "기본값 중 바꿀 것만 적습니다. 안 적은 block_size 는 128 그대로"],
      ["train_config = TrainConfig(max_iters=5000)", "학습 횟수만 5000 으로"],
    ]],
  ] },

{ name: "크기 바꿔 보기",
  head: "손잡이를 돌리면 모델이 얼마나 커질까",
  sub: "파라미터(parameter)는 모델 안에서 학습으로 값이 맞춰지는 숫자들입니다. 개수가 많을수록 큰 모델입니다. 막대를 움직여 보세요.",
  show() {
    const row = (label, id, min, max, step, value) => `<label>${label} <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"> <b></b></label>`;
    stage.innerHTML = `<div class="sliders">${row("층 수 (n_layer)", "layer", 1, 12, 1, 6)}${row("숫자 줄 길이 (n_embd)", "embd", 64, 512, 16, 256)}${row("갈래 수 (n_head)", "heads", 1, 16, 1, 8)}</div><div class="big" id="total" aria-live="polite"></div><div id="compare" class="bars"></div>`;
    const update = () => {
      stage.querySelectorAll("input").forEach((i) => (i.nextElementSibling.textContent = i.value));
      const L = +$("#layer").value, n = +$("#embd").value, h = +$("#heads").value;
      if (n % h) {
        $("#total").innerHTML = `<span class="err">AssertionError</span>`;
        $("#compare").innerHTML = "";
        return say(`${n} ÷ ${h} = ${(n / h).toFixed(2)}… 갈래마다 적을 칸을 똑같이 나눠 줄 수 없습니다.\n그래서 설정 파일의 assert(조건이 틀리면 멈추는 파이썬 문법)가 프로그램을 멈춥니다.`);
      }
      const hidden = Math.floor((4 * n * 2) / 3);
      const one = 2 * n + 4 * (n * n + n) + 2 * (n * hidden + hidden) + hidden * n + n;
      const total = C.vocab_size * n + L * one + n + C.vocab_size;
      const max = Math.max(total, 4997880);
      $("#total").textContent = fmt(total) + "개";
      $("#compare").innerHTML = bar("지금 설정", total / max, fmt(total / 1e4) + "만", "hot") + bar("내 최종 모델", 4997880 / max, "500만", "blue");
      say(`조각 하나를 숫자 ${n}개로 나타내고, 앞의 글을 ${h}갈래가 저마다 따로 살핍니다.\n갈래 하나가 적는 숫자는 ${n} ÷ ${h} = ${n / h}개입니다.`);
    };
    stage.querySelectorAll("input").forEach((i) => (i.oninput = update));
    button("내 설정으로 되돌리기", () => { $("#layer").value = 6; $("#embd").value = 256; $("#heads").value = 8; update(); });
    button("갈래를 3개로 해 보기", () => { $("#embd").value = 256; $("#heads").value = 3; update(); });
    update();
  },
  items: [
    ["'모델 안의 숫자' 는 두 가지다", `<p>이 페이지에 "숫자" 라는 말이 자주 나오는데, 서로 다른 두 가지입니다.</p>
      <table><tr><th></th><th>파라미터</th><th>계산 중인 숫자</th></tr>
      <tr><td>무엇인가</td><td>모델이 학습으로 얻은 값. 파일에 저장됨</td><td>글을 넣었을 때 그 글을 계산하며 잠깐 생기는 값</td></tr>
      <tr><td>몇 개인가</td><td>늘 4,997,880개</td><td>글이 길수록 많아짐</td></tr>
      <tr><td>언제 바뀌나</td><td>학습할 때만</td><td>넣는 글이 바뀔 때마다</td></tr></table>
      <p>계산기로 치면 파라미터는 계산기 안에 새겨진 공식이고, 계산 중인 숫자는 화면에 잠깐 떴다가 사라지는 중간 결과입니다. 아래의 "500만 개" 는 파라미터를 말합니다.</p>`],
    ["500만 개는 어디에 있나", `<table><tr><td>조각 번호 → 숫자 줄 표 (1,024 × 256)</td><td>262,144</td></tr>
      <tr><td>블록 6층 (한 층에 789,076)</td><td>4,734,456</td></tr>
      <tr><td>나머지</td><td>1,280</td></tr>
      <tr><td><b>합</b></td><td><b>4,997,880</b></td></tr></table>
      <p>대부분이 블록 안에 있습니다. 블록이 무엇인지는 <a href="#5/0">4장</a>에서 봅니다.</p>`],
    ["무엇이 크기를 많이 키우나", `<p><b>층 수</b>를 두 배로 하면 약 두 배가 됩니다.</p><p><b>숫자 줄 길이</b>를 두 배로 하면 거의 <b>네 배</b>가 됩니다. 블록 안에는 숫자를 담은 표가 여러 개 있는데, 그 표 대부분의 가로와 세로가 같이 늘어나기 때문입니다.</p><p><b>갈래 수</b>는 바꿔도 개수가 그대로입니다. 256칸을 몇 갈래에 나눠 주느냐만 달라지기 때문입니다.</p>`],
    ["크면 무조건 좋을까", `<p>아닙니다. 데이터가 적은데 모델만 크면, 이해하는 대신 통째로 외워 버립니다. <a href="#9/2">8장</a>에서 실제로 겪었습니다.</p>`],
  ],
  sum: "층 수를 2배로 하면 파라미터도 약 2배, 숫자 줄 길이를 2배로 하면 약 4배가 된다" },
];

// ============ 2. 토이 데이터셋 ============
const TOPICS = [
  ["인사", ["안녕", "안녕하세요", "반가워"], ["안녕하세요", "반가워요", "어서 와요"]],
  ["이름", ["이름이 뭐야", "너는 누구야", "누구세요"], ["나는 작은 모델이에요", "나는 물고기예요", "이름은 아직 없어요"]],
  ["날씨", ["오늘 날씨 어때", "날씨 어때", "비 와"], ["맑아요", "조금 흐려요", "비가 와요"]],
  ["배고픔", ["뭐 먹었어", "배고파", "밥 먹었어"], ["물풀을 먹었어요", "아직 안 먹었어요", "맛있게 먹었어요"]],
  ["잠", ["잘 자", "졸려", "이제 자자"], ["잘 자요", "좋은 꿈 꿔요", "내일 봐요"]],
];
CH[3] = [
{ name: "대화 찍어내기",
  head: "첫 교재는 파이썬으로 찍어냈다",
  sub: "모델은 글을 많이 읽으며 '이 말 다음에는 이 말이 온다' 를 배웁니다. 그 배울 글(교재)을 처음에는 파이썬 코드로 만들었습니다. 짧은 대화 3,000개짜리 연습용 교재입니다.",
  show() {
    stage.innerHTML = `<div class="row"><div id="t">${node("?", "① 주제 뽑기", "dim")}</div><div id="q">${node("?", "② 질문 뽑기", "dim")}</div><div id="a">${node("?", "③ 답 뽑기", "dim")}</div></div><div class="mono" id="file">(아직 빈 파일)</div>`;
    const made = [];
    const any = (a) => a[Math.floor(Math.random() * a.length)];
    const b = button("대화 하나 만들기", async () => {
      const my = visit;
      b.disabled = true;
      const topic = any(TOPICS);
      let q, a;
      for (const [id, label, list, done] of [["t", "① 주제 뽑기", TOPICS.map((x) => x[0]), () => topic[0]], ["q", "② 질문 뽑기", topic[1], () => (q = any(topic[1]))], ["a", "③ 답 뽑기", topic[2], () => (a = any(topic[2]))]]) {
        for (let i = 0; i < 6; i++) {
          $("#" + id).innerHTML = node(any(list), label, "on");
          await sleep(70);
          if (my !== visit) return;
        }
        $("#" + id).innerHTML = node(done(), label, "good");
      }
      made.push(`사용자: ${q}\n봇: ${a}\n`);
      $("#file").textContent = made.slice(-3).join("\n");
      say(`'${topic[0]}' 주제 안에서만 질문과 답을 골랐습니다. 지금까지 ${made.length}개.\n이것을 3,000번 하면 교재가 됩니다.`);
      b.disabled = false;
    }, true);
    say("'대화 하나 만들기'를 눌러 보세요.");
  },
  items: [
    ["왜 직접 만들었나", `<p>처음 목표는 똑똑한 모델이 아니었습니다. <b>내가 짠 프로그램이 에러 없이 돌고, 모델이 정말 배우기는 하는지</b> 확인하는 것이었습니다.</p>
      <p>교재와 모델이 작으면 학습이 1분 안에 끝나서(내 PC 에서 40초) 여러 번 시험해 볼 수 있습니다. 이렇게 일부러 작게 만든 연습용 데이터를 "토이(toy, 장난감) 데이터" 라고 부릅니다.</p>`],
    ["왜 같은 주제끼리만 짝지었나", `<p>아무거나 짝지으면 "배고파 → 비가 와요" 같은 대화가 나옵니다. 질문과 답이 서로 상관없으면, 모델이 아무리 읽어도 배울 규칙이 없습니다.</p>
      <p>주제는 인사 · 이름 · 날씨 · 배고픔 · 잠, 다섯 개였습니다.</p>`],
    ["시드를 고정한 이유", `<p>컴퓨터의 무작위는 사실 <b>출발값</b> 하나에서 계산해 낸 것입니다. 출발값이 같으면 언제나 같은 순서로 뽑힙니다. 이 출발값을 <b>시드</b>(seed)라고 합니다.</p>
      <p>시드를 0 으로 고정해 두었기 때문에, 몇 번을 돌려도 똑같은 교재가 나옵니다. 그래야 나중에 모델의 실력이 달라졌을 때 "교재가 달라서는 아니다" 라고 말할 수 있습니다.</p>`],
    ["지금은 안 쓴다", `<p>이 방식은 대화가 몇 종류 안 돼서 모델이 금방 외워 버렸습니다. <a href="#9/0">8장</a>에서 진짜 대화 데이터로 바꿨습니다.</p>`],
  ],
  sum: "주제 뽑기 → 그 안에서 질문과 답 뽑기, 이것을 3,000번",
  code: [["코드 보기 — 2단계 당시의 생성 코드", "llm-study/data/make_dataset.py · 2단계 당시 코드", [
    ["def make_dialog() -> str:", "대화 하나를 글로 만드는 함수"],
    ["    questions, answers = random.choice(TOPICS)", "주제 하나를 무작위로 뽑고, 그 질문 목록과 답 목록을 나눠 받습니다"],
    ["    q = random.choice(questions)\n    a = random.choice(answers)", "그 주제 안에서 질문 하나, 답 하나"],
    ['    return f"사용자: {q}\\n봇: {a}\\n"', "두 줄짜리 대화 모양으로 끼워 넣습니다. \\n 은 줄바꿈"],
    ["    random.seed(0)", "여기부터는 main 함수. 무작위의 출발값 고정"],
    ["    dialogs = [make_dialog() for _ in range(NUM_DIALOGS)]", "make_dialog 를 3000번 불러 리스트로 모읍니다"],
    ['    text = "\\n".join(dialogs)', "사이에 빈 줄을 끼워 긴 글 하나로 이어 붙입니다"],
  ]]] },

{ name: "문제와 정답",
  head: "글 하나에 문제와 정답이 다 들어 있다",
  sub: "모델은 '여기까지 읽고, 다음 글자를 맞혀 봐' 라는 문제를 풀며 배웁니다. 사람이 정답지를 따로 만들 필요는 없습니다. 글에 적힌 바로 다음 글자가 정답이기 때문입니다.",
  show() {
    stage.innerHTML = `<input id="s" value="안녕하세요" maxlength="12" aria-label="문장"><div class="trace" id="pairs"></div>`;
    let n = 1;
    const reset = () => { n = 1; $("#pairs").innerHTML = ""; b.disabled = false; say("'문제 만들기'를 눌러 보세요."); };
    const b = button("문제 만들기", () => {
      const c = [...$("#s").value];
      if (c.length < 2) return say("두 글자 이상 써 주세요.");
      const look = (x) => (x === " " ? "␣" : x);
      $("#pairs").insertAdjacentHTML("beforeend", `<div class="step"><div class="chips">${c.slice(0, n).map((x) => chip(look(x), "", "blue")).join("")}<span class="arrow">다음은?</span>${chip(look(c[n]), "정답", "orange")}</div></div>`);
      n++;
      if (n >= c.length) { b.disabled = true; say(`글자 ${c.length}개에서 문제 ${c.length - 1}개가 나왔습니다.`); }
      else say("모델에게 파란 글자까지만 보여 주고, 주황 글자를 맞히게 합니다.\n다시 누르면 한 글자 더 보여 줍니다.");
    }, true);
    button("처음부터", reset);
    $("#s").oninput = reset;
    say("'문제 만들기'를 눌러 보세요.");
  },
  items: [
    ["공짜로 생기는 문제집", `<p>글 413,139자(진짜 데이터의 학습용 글)가 있으면, 거의 그 수만큼 문제가 저절로 생깁니다. 사람이 정답을 하나하나 적어 줄 필요가 없습니다.</p>`],
    ["그런데 이게 어떻게 대화가 되지?", `<p>교재가 전부 <code>사용자: 질문 / 봇: 답</code> 모양이라서입니다. 모델은 "봇:" 다음에 올 글자를 맞히는 연습을 수없이 했습니다. 그래서 내 말 뒤에 "봇:" 을 붙여 주면, 이어질 글자를 맞힌 것이 대답처럼 보입니다.</p>`],
  ],
  sum: "긴 글 하나 = 문제와 정답이 같이 든 데이터" },
];

// ============ 3. 글자 토크나이저 ============
const look = (x) => (x === " " ? "␣" : x === "\n" ? "↵" : x);
CH[4] = [
{ name: "번호표 만들기",
  head: "모델은 숫자만 읽는다. 글자에 번호를 붙이자",
  sub: "모델은 곱하기와 더하기만 할 줄 알아서, 글자를 그대로 넣을 수 없습니다. 그래서 글자마다 번호를 붙인 표를 먼저 만듭니다. 이 표로 글을 번호로 바꿔 주는 프로그램이 토크나이저(tokenizer)입니다.",
  show() {
    stage.innerHTML = `<input id="s" value="안녕 반가워 안녕" maxlength="30" aria-label="번호표를 만들 글"><div class="chips" id="out"></div>`;
    let n = 0;
    const labels = ["① 글자 모으기", "② 중복 빼고 정렬하기", "③ 번호 붙이기", "처음부터"];
    const reset = () => { n = 0; $("#out").innerHTML = ""; b.textContent = labels[0]; say("버튼을 눌러 번호표를 만들어 보세요."); };
    const b = button(labels[0], () => {
      if (n === 3) return reset();
      const all = [...$("#s").value];
      if (!all.length) return say("먼저 글을 써 주세요.");
      const unique = [...new Set(all)].sort();
      if (n === 0) { $("#out").innerHTML = all.map((c) => chip(look(c))).join(""); say(`글에 나온 글자 ${all.length}개를 전부 늘어놓았습니다. 같은 글자가 여러 번 보입니다.`); }
      if (n === 1) { $("#out").innerHTML = unique.map((c) => chip(look(c), "", "blue")).join(""); say(`중복을 빼면 ${unique.length}종류입니다. 순서는 가나다순으로 고정합니다.`); }
      if (n === 2) { $("#out").innerHTML = unique.map((c, i) => chip(look(c), i, "green")).join(""); say(`0번부터 번호를 붙였습니다. 번호표 완성입니다.\n1장의 설정값 "토큰 종류(vocab_size)" 에 들어가는 숫자가 이 표의 크기, ${unique.length} 입니다.`); }
      b.textContent = labels[++n];
    }, true);
    $("#s").oninput = reset;
    reset();
  },
  items: [
    ["새 말 세 개", `<table><tr><td><b>토큰</b> (token)</td><td>모델이 글을 읽고 쓰는 한 단위. 이 장에서는 글자 하나가 토큰 하나입니다. (9장부터는 짧은 말도 한 토큰이 되어 '조각' 이라고 부릅니다)</td></tr>
      <tr><td><b>vocab</b> (어휘집)</td><td>번호를 붙인 토큰 전체 목록</td></tr>
      <tr><td><b>vocab_size</b></td><td>그 목록의 길이. 모델이 다음 글자를 맞힐 때 고를 수 있는 후보의 수이기도 합니다</td></tr></table>`],
    ["왜 꼭 정렬하나", `<p>파이썬의 <code>set</code> 은 중복은 없애 주지만 순서를 보장하지 않습니다. 순서가 실행할 때마다 바뀌면, 어제 "안 = 752번" 으로 배운 모델이 오늘은 752번을 다른 글자로 읽게 됩니다.</p>`],
    ["내 데이터는 몇 종류였나", `<p>연습용(토이) 글은 <b>69종</b>, 진짜 대화 데이터는 <b>1,244종</b>이었습니다. 맨 앞은 줄바꿈 · 공백 · 기호 · 숫자이고, 한글은 가나다순입니다.</p>`],
  ],
  sum: "글자를 모아 중복을 빼고(set), 순서를 정하고(sorted), 0번부터 번호를 붙인다(enumerate)",
  code: [["코드 보기 — 번호표 두 장", "llm-study/llm/char_tokenizer.py", [
    ["chars = sorted(set(train_text + val_text))", "글에서 글자를 중복 없이 모아(set) 정렬한(sorted) 리스트"],
    ["vocab_size = len(chars)", "글자 종류의 수. 내 데이터에서는 1244"],
    ["stoi = {ch: i for i, ch in enumerate(chars)}", "글자 → 번호 사전. enumerate 는 (0, 첫 글자), (1, 둘째 글자) … 를 하나씩 꺼내 줍니다"],
    ["itos = {i: ch for i, ch in enumerate(chars)}", "번호 → 글자 사전. 위와 방향만 반대"],
  ]]] },

{ name: "글 ↔ 번호",
  head: "번호로 갔다가, 다시 글로 돌아오기",
  sub: "내가 쓴 글은 번호로 바꿔 모델에 넣고, 모델이 낸 번호는 글로 되돌려 화면에 보여 줍니다. 글 → 번호가 encode(인코드), 번호 → 글이 decode(디코드)입니다. 아래는 글자 1,244종이 든 실제 번호표를 씁니다.",
  show() {
    const list = [...D.chars], stoi = new Map(list.map((c, i) => [c, i]));
    stage.innerHTML = `<input id="s" value="배고파 밥 줘" maxlength="24" aria-label="바꿀 글"><div class="chips" id="ids"></div><div class="big" id="back"></div>`;
    let ids = null;
    const encode = () => {
      const c = [...$("#s").value];
      $("#back").textContent = "";
      dec.disabled = true;
      if (!c.length) return say("먼저 글을 써 주세요.");
      $("#ids").innerHTML = c.map((x) => chip(look(x), stoi.has(x) ? stoi.get(x) : "없음", stoi.has(x) ? "blue" : "orange")).join("");
      const bad = c.find((x) => !stoi.has(x));
      if (bad) { ids = null; return say(`'${bad}' 는 번호표에 없는 글자입니다.\n파이썬이 KeyError(사전에 없는 것을 찾았다는 에러)를 내고 프로그램이 멈춥니다.`); }
      ids = c.map((x) => stoi.get(x));
      dec.disabled = false;
      say(`encode: 글자 ${c.length}개 → 번호 ${ids.length}개. 이제 '글로 되돌리기'를 눌러 보세요.`);
    };
    button("번호로 바꾸기", encode, true);
    const dec = button("글로 되돌리기", () => {
      $("#ids").innerHTML = ids.map((i) => chip(i, look(list[i]), "green")).join("");
      $("#back").textContent = ids.map((i) => list[i]).join("");
      say("decode: 번호를 표에서 찾아 이어 붙이면 처음 글이 그대로 나옵니다.");
    });
    dec.disabled = true;
    $("#s").oninput = () => { dec.disabled = true; };
    enter($("#s"), encode);
    say("'번호로 바꾸기'를 눌러 보세요. 그다음 hello 도 넣어 보세요.");
  },
  items: [
    ["왕복하면 제자리", `<p><code>decode(encode(글)) == 글</code> 이면 번역기가 제대로 만들어진 것입니다. 연습용 교재 65,572자 전체를 번호로 바꿨다가 되돌려서, 한 글자도 안 틀리는 것을 확인했습니다.</p>`],
    ["번호에는 뜻이 없다", `<p>번호는 그냥 가나다순 자리표입니다. 학번이 이웃이라고 성격이 비슷하지 않은 것처럼, 번호가 이웃이라고 뜻이 비슷하지 않습니다. 어떤 글자가 어떻게 쓰이는지는 모델이 학습하면서 따로 배웁니다. (<a href="#5/1">4장 · 숫자 줄로</a>)</p>`],
    ["한계: 모르는 글자는 못 읽는다", `<p>학습 글에 한 번도 안 나온 글자(<code>h</code>, 😀 …)는 번호가 없어서 모델에 넣을 수가 없습니다. 이 문제를 <a href="#10/0">9장 BPE</a>가 해결합니다.</p>`],
  ],
  sum: "같은 글자는 언제나 같은 번호. 번호 자체에는 뜻이 없다",
  code: [["코드 보기 — encode 와 decode", "llm-study/llm/char_tokenizer.py", [
    ["def encode(s):", "글 s 를 받아 번호 리스트를 돌려주는 함수"],
    ["    return [stoi[c] for c in s]", "글자를 하나씩 꺼내 번호로 바꿔 모읍니다 (for 문을 한 줄로 쓴 것)"],
    ["def decode(ids):", "번호 리스트를 받아 글을 돌려주는 함수"],
    ["    chars_back = [itos[i] for i in ids]", "번호를 하나씩 글자로 바꿉니다"],
    ['    return "".join(chars_back)', "글자들을 사이에 아무것도 끼우지 않고 이어 붙입니다"],
  ]]] },
];

})();
