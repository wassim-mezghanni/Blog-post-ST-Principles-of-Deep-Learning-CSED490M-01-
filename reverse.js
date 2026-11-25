/* ============================================================
   Reverse-process (denoising / generative) interactive demo.
   Pure canvas, no ML backend. 2D toy data (two moons).

   Starts from pure Gaussian noise x_T and runs DDPM ancestral
   sampling backwards to x_0 so the point cloud collapses onto
   the toy-data manifold.

   The "denoiser" is an ANALYTIC STAND-IN, not a trained network:
   we use the exact score of the two-moons dataset smeared by the
   forward kernel. For a finite dataset {x_i}, the noised marginal
   is a Gaussian mixture
       q(x_t) = (1/N) sum_i N(x_t; sqrt(abar_t) x_i, (1-abar_t) I),
   whose score has a closed form. A perfectly trained network would
   approximate this; here we compute it directly.
   ============================================================ */

(function () {
  "use strict";

  const canvas = document.getElementById("reverse-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const W = canvas.width;
  const H = canvas.height;

  const N_POINTS = 300;          // generated samples travelling back
  const N_DATA = 400;            // ground-truth target points (drawn faintly)

  // ---- Gaussian (Box–Muller) ----
  function gaussian() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // ---- Two-moons dataset in data space (roughly [-2,3] x [-1,2]) ----
  function makeMoons(n) {
    const pts = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      const upper = i < n / 2;
      const t = Math.random() * Math.PI;
      let x, y;
      if (upper) {
        x = Math.cos(t);
        y = Math.sin(t);
      } else {
        x = 1 - Math.cos(t);
        y = 0.5 - Math.sin(t);
      }
      // small Gaussian jitter so the manifold has thickness
      pts[i * 2] = x + 0.06 * gaussian();
      pts[i * 2 + 1] = y + 0.06 * gaussian();
    }
    return pts;
  }
  const data = makeMoons(N_DATA);

  // ---- Data <-> canvas mapping ----
  const DX_MIN = -1.8, DX_MAX = 2.8;     // data x range shown
  const DY_MIN = -1.6, DY_MAX = 1.8;     // data y range shown (y up)
  function toCanvasX(dx) { return ((dx - DX_MIN) / (DX_MAX - DX_MIN)) * W; }
  function toCanvasY(dy) { return H - ((dy - DY_MIN) / (DY_MAX - DY_MIN)) * H; }

  // ---- Noise schedule: cosine abar over T steps (recomputed on T change) ----
  let T = 40;
  let abar;                      // Float64Array length T+1
  function buildSchedule(steps) {
    T = steps;
    const s = 0.008;
    const f = (t) => Math.pow(Math.cos(((t / T + s) / (1 + s)) * Math.PI / 2), 2);
    const f0 = f(0);
    abar = new Float64Array(T + 1);
    for (let t = 0; t <= T; t++) abar[t] = f(t) / f0;
  }

  // ---- Analytic denoiser: score of the noised empirical distribution ----
  // Returns predicted noise eps_hat for one point (px,py) at step t.
  function predictNoise(px, py, t) {
    const a = abar[t];
    const sA = Math.sqrt(a);
    const varT = Math.max(1 - a, 1e-6);
    // weights proportional to N(x_t; sqrt(abar) x_i, varT I)
    // work with log-weights for stability, use max-subtraction
    let maxLog = -Infinity;
    const logw = reusableLogw;
    for (let i = 0; i < N_DATA; i++) {
      const mx = sA * data[i * 2];
      const my = sA * data[i * 2 + 1];
      const dx = px - mx, dy = py - my;
      const l = -(dx * dx + dy * dy) / (2 * varT);
      logw[i] = l;
      if (l > maxLog) maxLog = l;
    }
    let sum = 0;
    for (let i = 0; i < N_DATA; i++) {
      const w = Math.exp(logw[i] - maxLog);
      logw[i] = w;
      sum += w;
    }
    // score = sum_i w_i * (mean_i - x_t) / varT ; eps_hat = -sqrt(varT) * score
    let sx = 0, sy = 0;
    for (let i = 0; i < N_DATA; i++) {
      const w = logw[i] / sum;
      const mx = sA * data[i * 2];
      const my = sA * data[i * 2 + 1];
      sx += w * (mx - px);
      sy += w * (my - py);
    }
    const scoreX = sx / varT;
    const scoreY = sy / varT;
    const sVar = Math.sqrt(varT);
    return [-sVar * scoreX, -sVar * scoreY];
  }
  const reusableLogw = new Float64Array(N_DATA);

  // ---- Trajectory: precompute x_t for every point at every step ----
  // traj[t] holds a Float64Array of length N_POINTS*2 (point positions at step t).
  let traj;                      // traj[0] = x_0 (data), traj[T] = pure noise
  let noiseSeed;                 // the pure-noise start (x_T), kept for reset

  function sampleNoise() {
    noiseSeed = new Float64Array(N_POINTS * 2);
    for (let i = 0; i < N_POINTS * 2; i++) noiseSeed[i] = gaussian();
  }

  function computeTrajectory() {
    traj = new Array(T + 1);
    let x = Float64Array.from(noiseSeed);   // x_T ~ N(0,I)
    traj[T] = Float64Array.from(x);
    // DDPM ancestral step from t -> t-1
    for (let t = T; t >= 1; t--) {
      const at = abar[t];
      const atm1 = abar[t - 1];
      const alpha = at / atm1;               // = 1 - beta_t
      const beta = 1 - alpha;
      const sqrtAlpha = Math.sqrt(alpha);
      const sqrt1mAt = Math.sqrt(Math.max(1 - at, 1e-12));
      const sigma = Math.sqrt(beta * (1 - atm1) / Math.max(1 - at, 1e-12));
      const next = new Float64Array(N_POINTS * 2);
      for (let i = 0; i < N_POINTS; i++) {
        const px = x[i * 2], py = x[i * 2 + 1];
        const [ex, ey] = predictNoise(px, py, t);
        // mean of q(x_{t-1} | x_t, eps_hat)
        const mx = (px - (beta / sqrt1mAt) * ex) / sqrtAlpha;
        const my = (py - (beta / sqrt1mAt) * ey) / sqrtAlpha;
        if (t > 1) {
          next[i * 2] = mx + sigma * gaussian();
          next[i * 2 + 1] = my + sigma * gaussian();
        } else {
          next[i * 2] = mx;        // last step: no added noise
          next[i * 2 + 1] = my;
        }
      }
      x = next;
      traj[t - 1] = Float64Array.from(x);
    }
  }

  // ---- Rendering ----
  function cssColor(varName) {
    return getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  }

  function render(step) {
    ctx.clearRect(0, 0, W, H);

    // faint ground-truth target points
    ctx.fillStyle = cssColor("--muted") || "#9ca3af";
    ctx.globalAlpha = 0.28;
    for (let i = 0; i < N_DATA; i++) {
      const cx = toCanvasX(data[i * 2]);
      const cy = toCanvasY(data[i * 2 + 1]);
      ctx.beginPath();
      ctx.arc(cx, cy, 1.6, 0, Math.PI * 2);
      ctx.fill();
    }

    // generated points at this step
    const pts = traj[step];
    ctx.globalAlpha = 0.85;
    ctx.fillStyle = cssColor("--accent") || "#4f46e5";
    for (let i = 0; i < N_POINTS; i++) {
      const cx = toCanvasX(pts[i * 2]);
      const cy = toCanvasY(pts[i * 2 + 1]);
      ctx.beginPath();
      ctx.arc(cx, cy, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    updateReadout(step);
  }

  // ---- Readouts + accessibility ----
  function setText(id, s) {
    const el = document.getElementById(id);
    if (el) el.textContent = s;
  }

  function updateReadout(step) {
    const a = abar[step];
    setText("rev-step-label", "step " + step + " / " + T);
    setText("rev-abar", a.toFixed(3));
    const pct = Math.round((1 - a) * 100);
    const phase = step === 0
      ? "fully denoised onto the two-moons shape"
      : step >= T
        ? "pure Gaussian noise"
        : "about " + pct + " percent noise";
    canvas.setAttribute(
      "aria-label",
      "A cloud of 2D points at reverse step " + step + " of " + T +
        ", " + phase + "; the faint grey points are the two-moons target distribution."
    );
  }

  // ---- Controls ----
  const slider = document.getElementById("rev-slider");
  const playBtn = document.getElementById("rev-play-btn");
  const resetBtn = document.getElementById("rev-reset-btn");
  const stepsSelect = document.getElementById("rev-steps-select");

  const reducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function syncSliderStyle() {
    if (!slider) return;
    slider.style.setProperty("--control-value", slider.value);
    slider.style.setProperty("--attr-min", slider.min || 0);
    slider.style.setProperty("--attr-max", slider.max || T);
  }

  function setSliderToStep(step) {
    if (!slider) return;
    // slider counts "progress from noise to data" = T - step, so dragging
    // right moves forward in the generation (noise -> data).
    slider.value = String(T - step);
    syncSliderStyle();
  }

  function currentStepFromSlider() {
    return T - (+slider.value);
  }

  // ---- Play / pause animation (slider goes T-step: noise -> data) ----
  let playing = false;
  let rafId = null;

  function setPlayLabel() {
    if (playBtn) playBtn.textContent = playing ? "Pause" : "Play";
  }

  function stopPlaying() {
    playing = false;
    if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
    setPlayLabel();
  }

  function startPlaying() {
    // if at the end (fully denoised), restart from noise
    if (currentStepFromSlider() <= 0) {
      setSliderToStep(T);
      render(T);
    }
    playing = true;
    setPlayLabel();
    let last = performance.now();
    const stepsPerSecond = 12;
    function frame(now) {
      if (!playing) return;
      const dt = (now - last) / 1000;
      last = now;
      let progress = +slider.value + stepsPerSecond * dt;  // advance noise->data
      if (progress >= T) {
        progress = T;
        slider.value = String(progress);
        syncSliderStyle();
        render(currentStepFromSlider());
        stopPlaying();
        return;
      }
      slider.value = String(progress);
      syncSliderStyle();
      render(currentStepFromSlider());
      rafId = requestAnimationFrame(frame);
    }
    rafId = requestAnimationFrame(frame);
  }

  function rebuild(resetNoise) {
    const steps = stepsSelect ? +stepsSelect.value : 40;
    buildSchedule(steps);
    if (resetNoise || !noiseSeed) sampleNoise();
    computeTrajectory();
    if (slider) {
      slider.max = String(T);
      setSliderToStep(T);          // start on pure noise
    }
    render(T);
  }

  if (slider) {
    slider.addEventListener("input", () => {
      stopPlaying();
      syncSliderStyle();
      render(currentStepFromSlider());
    });
  }
  if (playBtn) {
    // reduced motion: no auto-animation; jump straight to the result instead.
    if (reducedMotion) {
      playBtn.textContent = "Show result";
      playBtn.addEventListener("click", () => {
        setSliderToStep(0);
        render(0);
      });
    } else {
      playBtn.addEventListener("click", () => {
        if (playing) stopPlaying();
        else startPlaying();
      });
    }
  }
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      stopPlaying();
      rebuild(true);
    });
  }
  if (stepsSelect) {
    stepsSelect.addEventListener("change", () => {
      stopPlaying();
      rebuild(false);              // keep same noise seed, recompute path
    });
  }

  // initial build + draw
  rebuild(true);
})();
