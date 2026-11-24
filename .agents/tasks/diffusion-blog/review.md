# Review — diffusion-models blog post

Verdict: **APPROVED**

Scope reviewed: `git diff 7e30a52..HEAD` (commits `08ea047` prose + `2bd4e4e` B1 fix). Only `index.html` changed (117 insertions, 24 deletions); `diffusion.js` and `style.css` untouched, so no unrequested behavior was introduced.

## Requirement checks

1. **No `.draft` placeholders remain.** `grep -n "draft\|TODO" index.html` returns nothing. All five sections (hook, forward, reverse, experiment, takeaway) and the references list carry finished content.

2. **Word limit ≤ 1,200 (five sections, excl. references).** Commit records 1026 prose words. Rough token count including rendered LaTeX, headings, caption and control labels totals 1110 (hook 125, forward 360, reverse 292, experiment 254, takeaway 79). The prose-only figure is lower, so the 1026 claim is plausible and the limit holds. Per-section targets are met.

3. **Conceptual accuracy vs. Prince Ch.18 reference.**
   - Encoder/decoder framing matches the book: forward = encoder/diffusion process, fixed/no parameters; decoder = learned reverse (ref lines 711–731, 1042–1056).
   - Per-step forward formula `x_t = sqrt(1-β_t) x_{t-1} + sqrt(β_t) ε_t` matches eq 18.1.
   - Diffusion kernel `x_t = sqrt(ᾱ_t) x_0 + sqrt(1-ᾱ_t) ε`, `ᾱ_t = ∏(1-β_s)` matches eq 18.7.
   - Decoder `P(x_{t-1}|x_t) = Norm[f_t[x_t, φ_t], σ_t² I]` matches eq 18.16.
   - No invented equations; β_t ∈ [0,1] schedule stated correctly.
   - The "network predicts the noise ε" claim is the standard DDPM reparameterization and is hedged as "equivalent to estimating the mean of the reverse step," consistent with eq 18.16/18.28. The supplied reference excerpt truncates at eq 18.28 (before §18.5), but the statement is accurate and attributed to the DDPM framing; not a misstatement of the book.

4. **Notation reconciled consistently.** The post commits to DDPM symbols (`x_0, x_t, ᾱ_t`) throughout prose, on-page formulas, and JS readouts (`sqrt-abar`, `sqrt-1mabar` show sqrt(ᾱ_t), sqrt(1-ᾱ_t)). One mapping sentence ties them to Prince's `q(z_t|x) = Norm[sqrt(α_t) x, (1-α_t)I]`, correctly noting his cumulative-product `α_t` = our `ᾱ_t` and his `z_t` = our `x_t`. The book's eq 18.7/18.8 do define `α_t` as the cumulative product, so the mapping is correct. No inconsistency among prose, formulas, and readouts.

5. **Own-observation tied to real interactive behavior.** Verified against `diffusion.js`:
   - Ringed pattern: `makeBaseImage` builds concentric rings. ✓
   - Linear/cosine schedules: both precomputed (`linearAbar` β 1e-4..0.02, `cosineAbar` Nichol–Dhariwal s=0.008). ✓
   - Timestep slider drives `render`; coefficient readouts are live. ✓
   - "Resample noise" button (`reset-btn`) resamples the fixed noise field. ✓
   - B1 numeric claims re-checked with the actual schedule math: linear sqrt(ᾱ_t)=0.81 at t=200 (a fifth), first <0.3 at t=487 (~halfway); cosine sqrt(ᾱ_t)=0.70 at t=500. The section's "below ~0.3 near the halfway mark" and "still near 0.8 a fifth of the way" statements match. ✓

6. **Title / author / references.** Title is a specific question ("Why does destroying an image teach a model to create one?"). `Your Name` / `Student ID` placeholders retained. References list complete with Prince UDL Ch.18, Ho et al. 2020 DDPM, and Nichol & Dhariwal 2021 cosine schedule. ✓

7. **Committed to `main`.** HEAD is on `main`; working tree has no uncommitted production changes (only untracked `.agents/` and `udl-ch18-reference.txt`).

## Non-blocking note (not a finding)
The prose carries a few mild stylistic tells — one hypophora ("Why does a denoiser generate?") and two comma-tail cadences ("Same start, same finish, very different path"; "Same endpoints, but..."). These do not affect correctness or meaning and are below the threshold for a blocker; left to the author's discretion.

## Verification evidence
Recorded in commit messages (local python3 http.server serve → all assets 200, no `.draft`, headless Chrome render, readout init 1.000). Not re-run per instructions. Spot-checks performed: schedule numerics (node), word count, grep for placeholders/refs, diff stat.
