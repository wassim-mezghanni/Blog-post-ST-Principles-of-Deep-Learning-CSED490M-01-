# Stable reverse-process two-moons playback with clipped cosine schedules

The change fixes fractional playback by interpolating coordinates between adjacent trajectory states from one normalized progress state. It derives each cosine discretization from clipped per-step betas and uses the resulting schedule consistently in the score and DDPM update. The public wording now limits the demo to an analytic empirical-score illustration, and assistive announcements are separated from smooth visual updates. The recorded validation covers the requested reverse and forward interactions, finite endpoint checks, reduced motion, accessibility state, and the word limit.

Watch for: No HIGH or MEDIUM behavioral, accessibility, or content concerns remain in the committed diff.

**Verdict**: APPROVED

## High-level view

One normalized state clamps reverse progress, identifies adjacent trajectory states, supplies a smooth interpolation weight, derives the integer assistive step, and determines completion. This removes fractional trajectory lookups and aligns playback, scrubbing, completion, and replay.

Each 10-, 40-, or 100-step option constructs its own cosine schedule. Beta is capped at 0.999, alpha-bar is recomputed from the clipped alphas, and the exact empirical score and Gaussian DDPM coefficients consume that same schedule.

Visual readouts remain outside a live region. The slider and canvas receive integer reverse-step descriptions, while a polite status announces endpoints immediately and limits autoplay announcements to once per second. Reduced-motion users retain `Show result`, and the site-wide CSS duration override is gone.

The caption limits the claim to the exact score of the displayed finite empirical dataset inside a Gaussian DDPM update. Nearby prose identifies the three options as separate discretizations. The implementation report records 1,173 words and includes the required `slider`, `accessibility`, and `motion` guidance disclosure; the public blog does not.

<details>
<summary>Issues (0)</summary>

No actionable findings.

</details>

<details>
<summary>Details</summary>

## Fractional progress is one coherent render state

`normalizedState` clamps progress, maps it to reverse time, and derives floor and ceiling indices plus an interpolation weight. Rendering blends corresponding coordinates from valid trajectory arrays, so animation frames and `step="0.1"` manual values cannot repeat the former undefined `traj[step]` access.

The same state supplies the rounded label, `aria-valuetext`, canvas description, interpolated alpha-bar, noise percentage, and completion flag. Replay resets progress before restarting; pause and resume retain fractional progress. The recorded browser run covers fractional scrub, endpoints, Play/Pause/Resume, completion, replay, selectors, resampling, and zero uncaught exceptions.

## Clipped cosine coefficients stay internally consistent

`buildSchedule` computes adjacent cosine betas, caps each at 0.999, derives alpha, and accumulates the alpha-bar schedule used by the demo. `predictNoise` consumes that alpha-bar for the empirical Gaussian mixture, and `computeTrajectory` consumes the matching alpha, beta, and alpha-bar in the reverse mean and posterior variance.

The independent validation record reproduces the equations for five deterministic seeds at each step count. It reports maximum beta 0.999, finite coordinates throughout, and generated-to-target mean nearest-neighbor distances of 0.03965, 0.02120, and 0.01403 for 10, 40, and 100 steps. The metric improves as the discretization is refined without supporting an exact-sampling claim.

## Assistive updates are decoupled from animation frames

The labeled native range input exposes an integer `aria-valuetext`, and the `role="img"` canvas receives the matching step and state description. Native buttons and the select remain intact. Existing `:focus-visible` rules cover the custom-styled buttons and range control.

The smooth alpha-bar readout no longer owns `aria-live`. A hidden atomic polite status changes only when the integer announcement key changes and an endpoint is reached or one second has elapsed. The recorded 40-step playback produced four live-region mutations.

The reduced-motion branch still labels the control `Show result` and jumps to the denoised endpoint. Removing the global `0.01ms` override avoids altering unrelated transitions; the canvas behavior is controlled in JavaScript.

## Public claims match the implemented illustration

The caption says the demo uses the exact score of the displayed finite empirical dataset inside a Gaussian DDPM update and denies trained-network and exact-sampler interpretations. The figure prose says that 10, 40, and 100 build separate cosine discretizations instead of skipping through a shared schedule.

The surrounding prose was shortened to accommodate these qualifications within the strict budget while preserving notation and both interactive explanations. The implementation report records 1,173 words outside references. `diffusion.js` is unchanged, and the recorded browser run confirms the forward slider, schedule selector, and resample control still work.

</details>

<details>
<summary>File map</summary>

- `reverse.js`: clipped cosine schedules, fractional trajectory interpolation, and separated visual and assistive updates.
- `index.html`: precise sampling claims, separate-discretization wording, and slider/status accessibility markup.
- `style.css`: visually hidden status utility and removal of the broad reduced-motion override.

Full diff: `git diff 5b1ed18fadd4f8470c7ba54558d27d9dd846a9ec..main -- index.html reverse.js style.css`

</details>
