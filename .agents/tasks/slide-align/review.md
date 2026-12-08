# Review: align blog prose with course lecture slides

Commit under review: `9597cbe` "docs: align blog prose with course lecture slides".

## Scope check
- `git show HEAD --name-only` and `git diff HEAD~1 HEAD -- diffusion.js reverse.js style.css --stat` confirm the commit touches **index.html only**; the two JS files and the CSS are byte-identical to the prior commit. Working tree has no uncommitted edits to any of these.
- The diff changes only `<p>` prose text nodes. Figure/control markup (`#demo`, `#reverse-demo` canvases, `#t-slider`, `#schedule-select`, buttons, `aria-live` readouts) is unchanged. Interactive behavior, design, and figure/control markup are intact.

## Requirement-by-requirement

### 1. #experiment — concrete schedule numbers, consistent with slides AND demo math
Rewritten around verifiable numbers. I recomputed the demo schedules from `diffusion.js` (T=1000, linear β 1e-4→0.02, cosine Nichol–Dhariwal s=0.008):
- linear √ᾱ at t=200 = **0.812** → claim "≈ 0.81" ✓
- linear √ᾱ first drops below 0.3 at t = **487** → claim "near t ≈ 487" ✓
- linear √ᾱ at t=600 = **0.161**, ᾱ_600 = **0.0259** → claims "about 0.16" and "ᾱ_600 ≈ 0.026" ✓
- cosine √ᾱ at t=500 = **0.703** → claim "about 0.70 at t=500" ✓

Slides (slide 10) state: linear ᾱ_1000 ≈ 4×10⁻⁵, ᾱ_600 ≈ 0.026, "last 40% of the steps see almost pure noise." The prose anchors to exactly these facts. Every numeric claim is consistent with both the slides and the demo math; no contradicting number was reintroduced. First-person student-observation framing is preserved.

### 2. #reverse — four-step framing + one score-connection sentence
- Reframed around the slides' "reverse process in four steps" (slide 12); reads cleanly.
- Added one score sentence: score `∇ log q(x_t) = -ε_θ/√(1-ᾱ_t)`, "points toward where the data lie, so predicting noise is the same as estimating the score." This matches slide 23 verbatim: `s_θ = -ε_θ/√(1-ᾱ_t) ≈ ∇_{x_t} log q(x_t)`, "which way the data lie." Length ≈ 34 words — slightly above the "~20-30" guidance, but the task states "roughly," so within tolerance. Not a blocker.

### 3. Notation / book bridge
- Prince z_t / encoder-decoder sentence shortened to one parenthetical. Notation stays DDPM (`x_0, x_t, ᾱ_t`) throughout; no symbol drift introduced.

### 4. References
- New entry added: "CSED490M Principles of Deep Learning, Lecture slides: Diffusion models. POSTECH, 2026." (generic form).
- Existing three entries (Prince UDL Ch.18, Ho et al. 2020, Nichol & Dhariwal 2021) retained unchanged.

## Word-count constraint (≤ 1,200)
Commit message records the live counter at ~1097. Reproducing the counter's logic (all `main.post section` except `#references`, with rendered MathJax stripped) over the current file gives **1099 words** — consistent with the recorded figure and comfortably under 1,200.

## Recorded verification evidence (not re-run)
Commit message records: served the directory via a local node static server + headless chromium load; no console errors; live word counter ~1097 (≤1200); diffusion.js/reverse.js/style.css untouched. Required verification is present.

## Verdict
No material blockers. Scope honored (prose only), all four task items satisfied, every numeric/factual claim consistent with both slides and demo math, notation DDPM, references correct, word count within limit, required verification recorded.

**APPROVED**
