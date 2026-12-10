// ugollm website — MIT License, Copyright (c) 2026 uvar-apps.
// Theme toggle, copy buttons and figure 1 (draft and verify). No dependencies.
(() => {
  const root = document.documentElement;
  const KEY = "ugollm-theme";

  // Theme: follows the system unless the visitor chose one.
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "light" || saved === "dark") root.dataset.theme = saved;
  } catch (_) {
    /* storage unavailable */
  }

  const isDark = () =>
    root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;

  // Figure 1: one request decoding a short function. Each cycle the MTP block drafts four tokens; one pass of
  // the main model keeps the drafts it agrees with, up to the first it does not, and adds a token of its own.
  // The tokens and choices are made up for the picture.
  const CYCLES = [
    { d: ["def", " mean", "(xs", "):"], k: 4, own: "\n" },
    { d: ["    s", " =", " 0", "\n"], k: 0, own: "    total" },
    { d: [" =", " 0", "\n", "    for"], k: 4, own: " x" },
    { d: [" in", " range", "(len", "(xs"], k: 1, own: " xs" },
    { d: [":", "\n", "        total", " +="], k: 4, own: " x" },
    { d: ["\n", "    return", " total", " /"], k: 4, own: " len" },
    { d: ["(xs", ")", " +", " 1"], k: 2, own: "\n" },
  ];

  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

  function token(text, cls) {
    const span = document.createElement("span");
    span.className = "tok " + cls;
    if (text === "\n") {
      const mark = document.createElement("span");
      mark.className = "nl";
      mark.textContent = "↵";
      mark.style.opacity = "0.45";
      span.append(mark, "\n");
    } else {
      span.textContent = text;
    }
    return span;
  }

  function startFigure(fig) {
    const stream = fig.querySelector(".stream");
    if (!stream) return;
    const field = (name) => fig.querySelector(`[data-r="${name}"]`);
    const out = { cycle: field("cycle"), drafted: field("drafted"), kept: field("kept"), rate: field("rate") };
    const caret = document.createElement("span");
    caret.className = "caret";
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

    const show = (s) => {
      if (out.cycle) out.cycle.textContent = String(s.cycle);
      if (out.drafted) out.drafted.textContent = String(s.drafted);
      if (out.kept) out.kept.textContent = String(s.kept);
      if (out.rate) out.rate.textContent = s.cycle ? (s.tokens / s.cycle).toFixed(2) : "–";
    };

    // Settle the previous cycle: kept and own tokens become plain text, rejected ones leave.
    const settle = () => {
      for (const t of stream.querySelectorAll(".tok.x, .tok.gone")) t.remove();
      for (const t of stream.querySelectorAll(".tok.k, .tok.own")) t.className = "tok";
    };

    if (still) {
      const s = { cycle: 0, drafted: 0, kept: 0, tokens: 0 };
      CYCLES.forEach((c, i) => {
        const last = i === CYCLES.length - 1;
        c.d.slice(0, c.k).forEach((t) => stream.append(token(t, last ? "k" : "")));
        stream.append(token(c.own, last ? "own" : ""));
        s.cycle += 1;
        s.drafted += c.d.length;
        s.kept += c.k;
        s.tokens += c.k + 1;
      });
      stream.append(caret);
      show(s);
      return;
    }

    const play = async () => {
      for (;;) {
        stream.replaceChildren(caret);
        const s = { cycle: 0, drafted: 0, kept: 0, tokens: 0 };
        show(s);
        await sleep(700);
        for (const c of CYCLES) {
          while (document.hidden) await sleep(500);
          settle();
          const drafts = [];
          for (const t of c.d) {
            const span = token(t, "d");
            stream.insertBefore(span, caret);
            drafts.push(span);
            await sleep(110);
          }
          s.drafted += c.d.length;
          show(s);
          await sleep(520);
          for (let i = 0; i < drafts.length; i++) {
            if (i < c.k) {
              drafts[i].className = "tok k";
            } else if (i === c.k) {
              drafts[i].className = "tok x";
            } else {
              drafts[i].className = "tok gone";
            }
            await sleep(150);
          }
          const own = token(c.own, "own");
          stream.insertBefore(own, caret);
          s.cycle += 1;
          s.kept += c.k;
          s.tokens += c.k + 1;
          show(s);
          await sleep(1150);
        }
        settle();
        await sleep(3200);
      }
    };
    play();
  }

  document.addEventListener("DOMContentLoaded", () => {
    const toggle = document.querySelector(".theme-toggle");
    const label = () => {
      if (toggle) toggle.textContent = isDark() ? "Light" : "Dark";
    };
    label();
    if (toggle) {
      toggle.addEventListener("click", () => {
        root.dataset.theme = isDark() ? "light" : "dark";
        try {
          localStorage.setItem(KEY, root.dataset.theme);
        } catch (_) {
          /* storage unavailable */
        }
        label();
      });
    }

    // Copy buttons on code blocks (prompt markers are not copied).
    for (const block of document.querySelectorAll(".code")) {
      const button = block.querySelector(".code-head button");
      const code = block.querySelector("pre code");
      if (!button || !code) continue;
      button.addEventListener("click", async () => {
        const clone = code.cloneNode(true);
        for (const p of clone.querySelectorAll(".p")) p.remove();
        const text = clone.textContent.replace(/\n$/, "");
        try {
          await navigator.clipboard.writeText(text);
          button.textContent = "Copied";
        } catch (_) {
          button.textContent = "Select + copy";
        }
        setTimeout(() => (button.textContent = "Copy"), 1400);
      });
    }

    for (const fig of document.querySelectorAll("[data-figure='verify']")) startFigure(fig);
  });
})();
