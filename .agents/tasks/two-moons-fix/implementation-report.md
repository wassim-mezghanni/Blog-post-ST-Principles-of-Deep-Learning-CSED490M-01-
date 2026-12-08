# Two-moons reverse-process fix: implementation report

## Source changes

- `reverse.js`: builds clipped cosine betas (`beta <= 0.999`), derives per-step alphas, and recomputes cumulative alpha-bar from those alphas. The exact empirical score and DDPM reverse coefficients now consume that same cumulative schedule.
- `reverse.js`: normalizes slider progress once, interpolates generated coordinates between adjacent integer trajectory states, derives integer readouts and accessibility text from that state, and uses the normalized completion flag for playback/replay.
- `index.html`: qualifies the analytic illustration, explains that 10/40/100 are separate cosine discretizations, adds integer `aria-valuetext`, and separates smooth visual readouts from a throttled live status.
- `style.css`: adds a visually-hidden utility for the status and removes the global reduced-motion duration override. The existing JavaScript `Show result` path remains unchanged in behavior.
- Existing forward visualization behavior and controls were preserved.

## Mathematical and code review

The clipped schedule is constructed as follows. First, the code evaluates the target cosine cumulative curve. For each adjacent pair it computes `beta[t] = min(1 - cosineAbar[t] / cosineAbar[t - 1], 0.999)`, sets `alpha[t] = 1 - beta[t]`, and then computes `abar[t] = abar[t - 1] * alpha[t]`. Consequently, `beta_T` is 0.999 rather than 1 and every stored alpha is positive.

`predictNoise` uses that recomputed `abar[t]` for component means `sqrt(abar[t]) * x_i`, variance `1 - abar[t]`, mixture responsibilities, and the conversion from exact empirical marginal score to epsilon prediction. `computeTrajectory` uses the matching stored `alpha[t]`, `beta[t]`, and `abar[t]` in the standard epsilon-parameterized DDPM mean

`(x_t - beta_t * epsilon_hat / sqrt(1 - abar_t)) / sqrt(alpha_t)`

and posterior variance

`beta_t * (1 - abar_{t-1}) / (1 - abar_t)`.

The `t=1 -> 0` update remains deterministic. The smallest positive-step variance for the offered schedules stays above the score function's `1e-6` guard, so the guard does not change any scored state. An independent seeded reproduction used the same equations without calling page-private functions. Review found no HIGH, MEDIUM, or other correctness findings.

## Reproducible endpoint checks

Procedure: a standalone Node script independently generated 400 jittered two-moons target points and 300 Gaussian starting points with a seeded Mulberry32 PRNG plus Box-Muller normals. It reproduced the clipped schedule, exact empirical score, and Gaussian DDPM update for seeds `11, 22, 33, 44, 55`. Metrics below are averages across those five trials. Distances are measured in data coordinates. `p95` is averaged from each trial's 95th percentile.

| Steps | Generated -> target mean NN | Generated -> target p95 NN | Target -> generated mean NN | Target -> generated p95 NN | Max beta | Final alpha-bar | All coordinates finite |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 10 | 0.03965 | 0.13905 | 0.04560 | 0.10980 | 0.999000 | 2.40917241e-5 | yes |
| 40 | 0.02120 | 0.04303 | 0.03252 | 0.08059 | 0.999000 | 1.51721273e-6 | yes |
| 100 | 0.01403 | 0.03269 | 0.02736 | 0.08251 | 0.999000 | 2.42857228e-7 | yes |

The generated-to-target mean improves monotonically as the discretization is refined. All intermediate and endpoint coordinates were checked with `Number.isFinite`; all passed.

## Browser/headless validation

Procedure: served the repository using `python3 -m http.server 8765 --bind 127.0.0.1`, launched installed Google Chrome in `--headless=new` mode with a temporary profile and DevTools Protocol port, and drove the page through a dependency-free Node CDP harness. A second page target emulated `prefers-reduced-motion: reduce` before navigation.

Passed scenarios:

- initial reverse render and 40/40 accessibility state;
- fractional scrub to progress 7.3, producing integer readout and `aria-valuetext` of `reverse step 33 of 40` without an exception;
- integer noise and denoised endpoints;
- Play, Pause with stable progress, Resume, full completion, and replay from completion;
- each 10/40/100 selector, including slider maximum, readout, and `aria-valuetext` updates;
- reverse Resample changed canvas pixels;
- reduced-motion control showed `Show result` and jumped to reverse step 0 of 40;
- live-region MutationObserver recorded 4 updates over full 40-step playback rather than animation-frame updates;
- forward slider at timestep 600, forward cosine schedule selector, and forward Resample all worked;
- uncaught JavaScript exceptions: **0** in normal motion and **0** in reduced motion.

## Other validation

- `node --check reverse.js && node --check diffusion.js`: passed.
- Strict prose counter over `p`, `h1`, `h2`, and `figcaption` text outside `#references`, including formula tokens: **1,173 words**, within the 1,200-word limit.
- `git diff --check`: passed.
- Final source diff review: no HIGH, MEDIUM, or correctness findings.

### Modern Web Guidance

- **`slider`**: I retained the native range control and synchronized the changing integer reverse-step description through `aria-valuetext`, avoiding a custom slider implementation ("If the value requires a formatted label or unit, expose it in ordinary DOM content and update `aria-valuetext` when changed.").
- **`accessibility`**: I separated the smooth visual readout from a dedicated polite status and limited announcements to changed integer states at most once per second during playback, preventing animation-frame speech spam ("Debounce frequently-changing regions.").
- **`motion`**: I removed the global duration override and kept the existing JavaScript static-result path for reduced motion, avoiding abrupt site-wide transitions ("DO NOT globally apply `animation-duration: 0.01ms;` as it can cause certain animations to become _more_ jarring.").
