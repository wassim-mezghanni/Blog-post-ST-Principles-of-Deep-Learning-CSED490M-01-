# Two-moons reverse-process verification

## Summary and verdict

**Verdict: incorrect as an interactive, with mathematically sound score code and a sampling caveat.**

The central mathematical caption is substantially accurate if “toy data” means the **fixed, displayed 400-point empirical dataset**: `predictNoise` computes the exact score of the equally weighted empirical distribution after convolution with the stated Gaussian forward kernel. The reverse-step formulas are the standard DDPM epsilon-parameterized ancestral mean and posterior variance for adjacent steps of the schedule, and the terminal step correctly omits added noise.

The interactive itself does not currently work when Play advances or when the range input lands on a fractional value. The slider has `step="0.1"`, while `render(step)` uses `traj[step]` even though `traj` only has integer indices. Headless Chrome produced an uncaught `TypeError` in `render` on the first fractional animation frame. Playback remains labeled “Pause” but stops changing. This blocks normal Play/Pause, most scrubbing, completion, and replay.

There are also two important caveats to the sampling story:

1. An exact marginal score does not make the discrete Gaussian DDPM transition the exact reverse conditional for a finite Gaussian mixture. The implemented transition has the exact score-derived conditional mean, but the true reverse conditional is generally a mixture, not the single Gaussian with fixed DDPM posterior variance used here.
2. The cosine endpoint gives `beta_T === 1` in JavaScript. That creates a singular final forward step and cancellation in the first reverse mean. Standard cosine DDPM schedules clip beta below one. The current implementation stayed finite in the independent trials and still produced visually close endpoints, but this endpoint is numerically and conceptually weaker than the caption suggests.

The endpoint calculations support the narrower illustrative claim that more steps produce points closer to the displayed moons. Across five seeded independent replications, mean generated-to-target nearest-neighbor distance decreased from **0.0326 (10 steps)** to **0.0207 (40)** to **0.0143 (100)**. This is useful demonstration evidence, not proof of exact model sampling.

## Scope and test conditions

- Repository: `/Users/wassim/Desktop/1 POSTECH/ST Principles of Deep Learning (CSED490M-01)/Blog-post-ST-Principles-of-Deep-Learning-CSED490M-01-`
- Branch/revision inspected: `main`, commit `5b1ed18fadd4f8470c7ba54558d27d9dd846a9ec`
- Working tree was already ahead of `origin/main` by four commits and had unrelated untracked artifacts. None were changed.
- I used the already-running static server at `http://127.0.0.1:8001/`; I did not start or restart a server.
- Browser checks used installed headless Google Chrome with Chrome DevTools Protocol, normal motion and emulated `prefers-reduced-motion: reduce`.
- Numerical checks independently reproduced the algorithm with a seeded PRNG for five seeds per step count. They did not call private functions from `reverse.js`.

## Mathematical evidence

### 1. The score implementation

Relevant code: `reverse.js`, `makeMoons`, `buildSchedule`, and `predictNoise`.

Let the fixed points generated once by `makeMoons` be \(x_i\), \(i=1,\ldots,N\), with \(N=400\). For `a = abar[t]`, the forward kernel represented by the code is

\[
q(x_t\mid x_i)=\mathcal N\!\left(x_t;\sqrt{a}\,x_i,(1-a)I\right).
\]

With equal empirical weights, the noised marginal is

\[
q_t(x)=\frac1N\sum_{i=1}^N \mathcal N\!\left(x;\mu_i,vI\right),
\qquad \mu_i=\sqrt{a}\,x_i,\quad v=1-a.
\]

Its responsibilities are

\[
r_i(x)=\frac{\exp(-\|x-\mu_i\|^2/(2v))}
{\sum_j\exp(-\|x-\mu_j\|^2/(2v))},
\]

and direct differentiation gives

\[
\nabla_x\log q_t(x)=\sum_i r_i(x)\frac{\mu_i-x}{v}.
\]

`predictNoise` implements exactly this expression:

- `sA = Math.sqrt(a)` scales every empirical component mean by \(\sqrt{\bar\alpha_t}\).
- `varT = 1 - a` supplies the isotropic variance.
- `l = -(dx*dx + dy*dy)/(2*varT)` computes log weights. The equal factor `1/N` and common Gaussian normalization cancel from the responsibilities, so omitting them is correct.
- Subtracting `maxLog` before exponentiation is the standard log-sum-exp stabilization. At least one exponent equals one, so `sum` cannot underflow to zero for finite inputs.
- `sx/varT` and `sy/varT` are the exact mixture score components.
- Returning `-sqrt(varT) * score` correctly converts the marginal score to the conditional mean noise prediction, \(\hat\epsilon(x_t,t)=-\sqrt{1-\bar\alpha_t}\,\nabla\log q_t(x_t)\).

The implementation uses `Math.max(1 - a, 1e-6)`. That would alter the exact formula at or extremely near `t=0`, where the empirical distribution consists of point masses and has no ordinary density score. `computeTrajectory` only calls `predictNoise` for `t >= 1`, and the smallest positive-step variance is greater than `1e-6` for all offered schedules, so the clamp does not change any current sampled step. Endpoint `t=0` is rendered but never scored.

**Conclusion on the caption:** “the exact score” is mathematically accurate for the finite, equally weighted, jittered empirical point cloud used by the demo at every scored timestep. It is not the analytic score of the underlying continuous two-moons generator. The caption should say “exact score of the displayed finite empirical toy distribution” to remove that ambiguity.

### 2. Schedule and reverse transition

Relevant code: `reverse.js`, `buildSchedule` and `computeTrajectory`.

For each selected `T`, `buildSchedule` constructs

\[
\bar\alpha_t=\frac{\cos^2\!\left(\frac{t/T+s}{1+s}\frac\pi2\right)}
{\cos^2\!\left(\frac{s}{1+s}\frac\pi2\right)},\qquad s=0.008.
\]

`computeTrajectory` then defines the adjacent-step coefficients

\[
\alpha_t=\frac{\bar\alpha_t}{\bar\alpha_{t-1}},\qquad
\beta_t=1-\alpha_t,
\]

and uses

\[
\mu_t(x_t)=\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon(x_t,t)\right),
\]

\[
\tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}.
\]

These match the standard DDPM epsilon-parameterized ancestral mean and posterior variance. `sigma` is `sqrt(tilde beta)`. The loop runs `t = T` down through `1`, writes `traj[t - 1]`, and therefore has the correct order and indexing for integer trajectory states. Noise is added only when `t > 1`; the `t=1 -> 0` transition is deterministic because \(\tilde\beta_1=0\). This terminal handling is correct.

The 10/40/100 selector does **not** skip or subsample a fixed 100-step chain. It rebuilds a new cosine schedule with the chosen `T` and then takes every adjacent step of that new schedule. The UI prose should call these “10-, 40-, and 100-step cosine discretizations,” rather than imply timestep skipping from one common trained schedule.

#### Exact-score versus exact reverse-kernel caveat

For this finite mixture, score information yields the exact conditional mean used above (equivalently, it supplies the Tweedie posterior mean). It does not make

\[
p(x_{t-1}\mid x_t)=\mathcal N(\mu_t(x_t),\tilde\beta_t I)
\]

identical to the true reverse conditional. Conditioned on an empirical component or on \(x_0\), the posterior has variance \(\tilde\beta_t I\); after marginalizing unknown components, the true conditional is a mixture and contains additional between-component uncertainty. Thus this is correctly described as a **DDPM analytic stand-in using the exact score**, but not as an exact sampler from the finite empirical distribution.

#### Cosine endpoint issue

Independent coefficient inspection produced:

| Steps | `abar[T]` | final `alpha` | JS final `beta` | final posterior variance |
|---:|---:|---:|---:|---:|
| 10 | 3.750e-33 | 1.557e-31 | 1 | 0.975908 |
| 40 | 3.750e-33 | 2.472e-30 | 1 | 0.998483 |
| 100 | 3.750e-33 | 1.544e-29 | 1 | 0.999757 |

Because subtracting the tiny final alpha from one rounds to exactly one, the last forward transition completely destroys information in floating-point arithmetic. In the first reverse mean, `px - beta * eps` subtracts nearly equal values before division by `sqrt(alpha)`. All independent samples remained finite, but this is avoidable cancellation. It is most consequential for 10 steps, where `abar[9]` is still about 0.024 before the singular last jump.

## Endpoint and sampling evidence

Relevant code: `reverse.js`, `sampleNoise`, `makeMoons`, and `computeTrajectory`.

`sampleNoise` fills both coordinates of all 300 starting samples with Box–Muller standard normals. Since the cosine formula gives `abar[T] ≈ 3.75e-33`, treating this as the terminal forward marginal \(N(0,I)\) is numerically honest. Across the five seeded replications used for each schedule, the common terminal sample had aggregate coordinate means `(-0.0117, -0.0183)` and variances `(1.0152, 1.0152)`, consistent with 1,500 draws from a standard bivariate Gaussian.

Endpoint quality was measured against each run’s fixed 400-point displayed target. Distances are in the same data coordinates used by `toCanvasX`/`toCanvasY`.

| Steps | Generated → target mean NN | Generated → target p95 NN | Target → generated mean NN | Target → generated p95 NN | Finite |
|---:|---:|---:|---:|---:|:---:|
| 10 | 0.03261 | 0.07561 | 0.04354 | 0.10139 | yes |
| 40 | 0.02071 | 0.04181 | 0.03177 | 0.07712 | yes |
| 100 | 0.01431 | 0.03249 | 0.02565 | 0.07312 | yes |

The two directions matter: generated-to-target detects off-manifold stragglers, while target-to-generated gives a basic coverage check against collapse. Both improve monotonically with more steps in these trials. The target spans roughly 4.6 by 3.4 displayed data units, so these distances are visually small. The evidence supports “fewer steps leave stragglers; more steps land cleaner” for this implementation and these trials.

It does not establish exact distributional sampling. Nearest-neighbor distance favors samples that lie near any empirical point and does not compare mixture weights exactly. The fixed-variance Gaussian reverse approximation and singular schedule endpoint remain. The demo should be presented as an illustration of score-guided ancestral denoising.

## Browser and integration evidence

Relevant files: `index.html`, reverse-demo figure and controls; `reverse.js`, `render`, `currentStepFromSlider`, `startPlaying`, and event listeners; `style.css`, playground, range-input, focus, responsive, and reduced-motion blocks; `diffusion.js`, `render` and control listeners.

### Initial state

At normal-motion load, Chrome reported:

- reverse label: `step 40 / 40`
- `abar`: `0.000`
- Play button: `Play`
- slider value: `0`
- canvas label: “A cloud of 2D points at reverse step 40 of 40, pure Gaussian noise…”
- forward label: `t = 0`

This is internally consistent. Selecting 10, 40, and 100 rebuilt the trajectory, updated the slider maximum to the selected count, reset the visual state to `step T / T`, and displayed terminal `abar = 0.000`. Resample changed the reverse canvas pixels and returned to the terminal-noise state.

### Critical playback and scrubbing failure

`index.html` declares:

```html
<input type="range" id="rev-slider" ... step="0.1" />
```

`startPlaying` advances it by a fractional amount and calls `render(currentStepFromSlider())`. `currentStepFromSlider` returns `T - (+slider.value)` without rounding. `render` then executes `const pts = traj[step]`. Only `traj[0]` through `traj[T]` at integer keys exist.

In headless Chrome, Play changed the button to `Pause`; once progress became fractional, Chrome emitted:

```text
Uncaught TypeError: Cannot read properties of undefined (reading '0')
    at render (http://127.0.0.1:8001/reverse.js:186:31)
    at frame (http://127.0.0.1:8001/reverse.js:287:7)
```

The animation callback terminated before scheduling its next frame or resetting `playing`, leaving a false “Pause” state. A fractional manual scrub reaches the same path. Integer endpoint scrubbing happened to work: setting the slider to its maximum rendered `step 0 / 40`, `abar = 1.000`, and the denoised canvas label. This does not make the range control generally usable.

Because of this exception, normal completion and replay could not be verified successfully. They are broken through the intended Play path. The only other browser console error was a harmless `404` for `/favicon.ico`.

### Reduced motion

With `prefers-reduced-motion: reduce`, the control loaded as `Show result`. Clicking it immediately moved from `step 40 / 40` to `step 0 / 40`, and the state remained there after 300 ms. This JS behavior is appropriate and avoids the broken fractional animation path.

`style.css` also globally forces every animation and transition to `0.01ms` under reduced motion. That broad rule is not needed for this canvas playback and can make unrelated future motion more abrupt. The current JS-specific reduced-motion branch is the better pattern.

### Accessibility and controls

Positive findings:

- Play and Resample are native `button` elements.
- Progress is a native range input and Steps is a native select.
- Both reverse form controls have explicit `label for` associations.
- Focus-visible outlines are supplied for buttons and the range input.
- The canvas has `role="img"` and a state-dependent `aria-label`.
- The readout uses `aria-live="polite"`.
- The Play/Pause control changes its visible and accessible text instead of adding a redundant `aria-pressed` state.

Defects/caveats:

- During successful playback, `updateReadout` would update the polite live region at animation frequency (nominally 12 times per second). This is likely to spam or continuously replace screen-reader announcements. Announcements should be throttled to meaningful integer-step changes and preferably not announce every autoplay frame.
- The canvas is a complex visualization. Its changing one-sentence label and surrounding prose communicate the broad state, but there is no textual summary of the endpoint metric or distribution. This is a minor accessibility limitation rather than the cause of the current failure.
- The native slider’s exposed value is progress from 0 to T, while the visible label reports reverse step T to 0. Supplying an integer `aria-valuetext`, for example “reverse step 31 of 40,” would make that mapping clearer.

### Existing forward demo

The forward demo remained functional during the same browser session:

- Initial render showed `t = 0`.
- Scrubbing to linear timestep 600 updated the label to `t = 600`, `sqrt(abar) = 0.161`, and the canvas alternative to about 97% noise.
- Resample changed the forward canvas pixels.
- The native schedule selector and its listener remain present; no forward-demo exception was observed.

The reverse exception is isolated to `reverse.js`; it did not prevent the already initialized forward demo from responding.

## Findings by severity

### High: Play and fractional scrubbing crash

**Evidence:** uncaught `TypeError` at `reverse.js` `render`, reached from `startPlaying`’s `frame`; caused by fractional `traj` lookup.

**Impact:** the centerpiece does not perform its advertised watchable reverse process. Play/Pause, normal scrubbing, completion, and replay are unreliable or broken.

**Required fix:** make rendering map progress to a valid trajectory state. The smallest safe correction is to clamp and round the reverse step before indexing and before readout updates. A smoother option is to interpolate point coordinates between neighboring integer trajectory arrays while reporting a well-defined integer timestep. Whichever behavior is chosen, use the same normalized step in `render`, `updateReadout`, and the canvas label. Add browser tests for fractional slider values, full playback completion, and replay from the endpoint.

### Medium: singular cosine endpoint (`beta_T = 1`)

**Evidence:** `buildSchedule` evaluates cosine at its zero endpoint; all offered schedules produce `abar[T] ≈ 3.75e-33`, and `1 - abar[T]/abar[T-1]` rounds to exactly one.

**Impact:** the final forward step destroys all information, and the first reverse mean suffers cancellation. This weakens the claim that the code is a clean DDPM implementation, especially at 10 steps.

**Required fix:** construct per-step betas from the cosine cumulative schedule and clip each beta to a conventional upper bound such as `0.999`, then recompute cumulative `abar` from those clipped alphas. Keep the score and reverse coefficients based on that same resulting schedule. Re-run endpoint metrics after the change.

### Medium: the reverse transition is illustrative, not an exact reverse sampler

**Evidence:** the empirical noised distribution is a Gaussian mixture, while each implemented reverse step samples one Gaussian with fixed variance `tilde beta`.

**Impact:** readers may infer that inserting the exact score makes the entire discrete reverse chain exact. It does not.

**Required prose fix:** state that the demo uses the exact empirical score inside a standard Gaussian DDPM ancestral update, so it is an analytic illustration rather than a trained network or an exact finite-mixture reverse sampler.

### Low: “exact score of the toy data” is underspecified

**Evidence:** `makeMoons` randomly creates 400 jittered points once; `predictNoise` scores the equally weighted empirical mixture over those points.

**Recommended fix:** change the caption to “the exact score of the displayed finite empirical toy distribution after Gaussian noising.”

### Low: autoplay live-region updates would be too frequent

**Evidence:** every `render` updates `rev-abar` inside `aria-live="polite"`; playback targets 12 renders per second.

**Recommended fix:** debounce announcements or separate the visual readout from a throttled screen-reader status. Continue updating the canvas visually each frame.

### Low: broad reduced-motion CSS override

**Evidence:** `style.css` sets all animation and transition durations to `0.01ms` under reduced motion.

**Recommended fix:** keep the correct JS “Show result” behavior and scope CSS reduced-motion handling only to actual spatial motion. Do not globally accelerate all transitions.

### Informational: missing favicon

**Evidence:** browser console logged a 404 for `/favicon.ico`.

**Recommended fix:** optional; add a favicon or an explicit data-URL icon if a clean console is desired.

## Conclusions and precise recommendations

The score derivation and implementation are the strongest part of the demo. They correctly include \(\sqrt{\bar\alpha_t}\) scaling, variance \(1-\bar\alpha_t\), equal empirical mixture responsibilities, max-subtraction stabilization, and the score-to-noise conversion. The DDPM mean, posterior variance, descending order, and no-noise final step are also algebraically correct for adjacent steps of each separately built schedule.

The requested visualization is nevertheless **not correct in its current runtime state** because its primary interaction throws on fractional steps. Fix that before retaining any prose that says “Press play.” Afterward:

1. Clip the cosine betas below one and use the resulting cumulative schedule consistently.
2. Clarify that 10/40/100 rebuild the discretization rather than skip a common chain.
3. Qualify the caption as an exact **empirical marginal score** used in an approximate Gaussian DDPM reverse chain.
4. Add an automated headless-browser check covering initial render, a fractional scrub, Play → Pause, completion, replay, all step selectors, resample, reduced motion, and zero uncaught exceptions.
5. Preserve the current forward demo behavior and rerun its slider, schedule, and resample checks after the reverse fix.

With those changes, the feature can honestly claim to illustrate noise denoising onto two moons with an analytic exact-score stand-in. It should not claim rigorous exact sampling from the two-moons distribution.

### Modern Web Guidance

- **`accessibility`**: I used the guide to assess native labels, live-region frequency, focus behavior, and the canvas description; the most relevant rule was “Debounce frequently-changing regions.”
- **`motion`**: I used the guide to assess Play/Pause and reduced-motion behavior; the implementation correctly provides a stop control and a static reduced-motion result, while the global CSS override conflicts with “handle reduced motion on a case-by-case basis.”
