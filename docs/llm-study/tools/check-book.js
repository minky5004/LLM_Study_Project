// index.html 의 모든 섹션이 채워졌는지, '코드 보기' 줄이 실제 소스에 그대로 있는지 확인
// 실행: node docs/llm-study/tools/check-book.js
const fs = require("fs"), vm = require("vm"), path = require("path"), cp = require("child_process");
const here = path.join(__dirname, ".."), root = path.join(here, "..", "..");
const read = (f) => fs.readFileSync(path.join(here, f), "utf8");

const html = read("index.html");
const ctx = { CH: {}, D: { sample: "사용자: a\n봇: b\n\n" }, B: () => "", T: () => "", H: () => "" };
vm.createContext(ctx);
vm.runInContext(html.slice(html.indexOf("const docs"), html.indexOf("// ---- 챕터 목록")) + "\n;this.docs = docs;", ctx);
for (const f of ["ch-a.js", "ch-b.js", "ch-c.js"]) vm.runInContext(read(f), ctx, { filename: f });

const sections = [...Object.values(ctx.CH).flat(), ...ctx.docs];
const bad = [];
for (const s of sections)
  for (const key of ["head", "sub", "items", "sum"]) if (!s[key] || !s[key].length) bad.push(`${s.name || s.head}: ${key} 없음`);

const norm = (l) => l.replace(/\s+#.*$/, "").trimEnd();
let count = 0;
for (const s of sections)
  for (const [, file, lines] of s.code || []) {
    const name = file.split(" · ")[0];
    const src = file.includes("2단계 당시")
      ? cp.execSync(`git show 80ab967:${name.replace(/^llm-study\//, "")}`, { cwd: root, encoding: "utf8" })
      : fs.readFileSync(path.join(root, name), "utf8");
    const have = new Set(src.split(/\r?\n/).map(norm));
    for (const [code] of lines)
      for (const line of code.split("\n")) {
        count++;
        if (!have.has(norm(line))) bad.push(`${name}: ${JSON.stringify(line)}`);
      }
  }

console.log(`챕터 ${Object.keys(ctx.CH).length + 1}개 · 섹션 ${Object.values(ctx.CH).flat().length + ctx.docs.length}개 · 코드 줄 ${count}개`);
if (bad.length) { console.log(bad.join("\n")); process.exit(1); }
console.log("통과");
