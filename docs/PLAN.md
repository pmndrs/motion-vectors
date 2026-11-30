# Motion vectors — spec and plan

**Status (2026-11-19): 0.1.0, the alpha, is on npm (published by hand,
`latest`), and the repo is public. Phase 2 (three node) done; D1 passed; the contract's `.z`/`.w` settled;
pixi-3d adapter built (experimental, [PIXI.md](PIXI.md)); Phase 3 done: cut
detection on the GPU keyed on depth consistency, motion from depth for three,
warping error (MOTION.md §9); Phase 4 done: the upscaler dry run and the
Babylon audit (MOTION.md §10, §11). Later releases go through the Release
workflow with trusted publishing, once the maintainer adds the package's
trusted publisher (gate P). Supported: three `>=0.186.0`. Next is Phase 5:
the upstream issues are ready to file.** Phases 0
and 1 ran incubating in [pmndrs/upscaler](https://github.com/pmndrs/upscaler);
this repo took them over with their history and builds on three **r187**. The
node meets every §4 oracle case (MOTION.md §8). It is published as
`@pmndrs/motion-vectors` (gate P). The evidence this plan builds on
is the motion lab, [MOTION.md](MOTION.md).

## 1. Why a shared package, in its own repo

Several of our tools reproject history through motion vectors: the upscaler, the
denoiser (`pmndrs/denoiser`), and the GI and reflection work. three's `velocity`
node, the usual source, is wrong in measurable ways (MOTION.md §2–§3):

- Vertex deformation (`positionNode`, morph targets, `displacementMap`) is
  compared against the *undeformed* geometry. A static deformed mesh reports
  motion on every frame, and an animated one (an ocean, a ripple) reports its
  total offset instead of its per-frame movement.
- The previous camera rolls once per animation-loop tick, not once per render.
- `setProjectionMatrix()` is baked in when each material's shader builds, so
  materials built before TAA or the upscaler is switched on carry jitter.

Why its own repo rather than a package inside the upscaler (decided 2026-11-14):

- **One motion source per renderer.** If each tool fixed this on its own, an app
  using two of them would get two nodes fighting over the same `velocity` render
  output, two camera histories and two projection matrices. Only one package that
  every tool takes as a peer dependency guarantees one source.
- **Dependency direction.** Motion is a lower layer the other tools share. They
  must not import it from the upscaler, one of its consumers.
- **Its own release cadence.** three will change slowly; our fix ships on its own schedule.
- **Clean partial retirement.** If three fixes its velocity node, the three node
  retires and the rest stays (§3.5). A separate repo makes that a small change
  rather than surgery on another project.

It stays separate from the downsampler too (§3.6): merging would tie their
releases together and make retiring the motion part awkward. They compose
through dependencies instead.

## 2. Goals and non-goals

**Goals**

- A written **motion contract** every tool and adapter agrees on (§3.1).
- A **three velocity node** that is correct for every case three gets wrong, at
  no measurable extra cost.
- **Engine-free products** on a bare `GPUDevice`: motion from depth, cut
  detection, and the warping-error metric.
- One package with a subpath per engine: raw WebGPU and three first, then Babylon and pixi.
- A **GPU acceptance harness** (the motion lab) that turns every claim into a number.

**Non-goals**

- Frame generation. It needs swapchain pacing browsers don't expose.
- Replacing an engine's velocity where the audit shows it's correct.
- Optical flow before gate **D3** (§6). It stays an experiment until a scene
  shows motion vectors can't do the job.

## 3. Spec

### 3.1 Motion contract

The maintained draft is [`CONTRACT.md`](../CONTRACT.md) (Phase 1), which adds the frame semantics and the oracle conformance bars. The
table below is its summary.

| Property | Contract |
|---|---|
| Value | NDC delta, **current − previous**, y up (three's `velocity` convention). A consumer converts to UV with `motionScale` (three: `(0.5, −0.5)`), and `prevUV = uv − motion · scale`. |
| Jitter | **Jitter-free.** Both endpoints use the unjittered projection. |
| Format | `rgba16float` at render resolution. `.xy` carries motion, `.z` a flag, `.w` the previous linear depth (see below). |
| Meaning | For each pixel: where the surface point under it was on screen last frame. Not "where the pixel's colour came from" (that's shading motion, out of contract). |
| Unknown | A point with no previous position (it was behind the previous camera, not drawn last frame, or history was reset) reports **0** and flag 4 in `.z`. |
| Per engine | Engines whose native convention differs (Babylon: linear `0.5·(prev − cur)`, Y-flipped render targets) are documented with their `motionScale`. The source today is the upscaler's [engine-contract.md](https://github.com/pmndrs/upscaler/blob/main/docs/engine-contract.md); its motion part moves into CONTRACT.md. |

`.z` and `.w` (settled 2026-11-17, CONTRACT.md): `.z` is an exact small
integer, `MotionFlag`: 0 no surface (the cleared target), 1 exact, 2 camera
motion only (motion from depth, untracked pixi meshes), 3 rigid fallback
(R8), 4 no previous position. `.w` is the previous linear depth: view-space
distance along the previous camera's axis, in world units, 0 when not
available. It lets a consumer with a depth history test disocclusion at
`previousUV` without guessing, including motion along the view axis.

### 3.2 Three velocity node

Requirements. Each one maps to a measured failure (MOTION.md) and a lab test (§4).

| ID | Requirement | Mechanism |
|---|---|---|
| R1 | Camera history is per **frame**, not per animation-loop tick. | The node owns the previous view-projection. It advances on an explicit `beginFrame()` (the Upscaler already has one) and falls back to `renderId` bookkeeping when nothing drives it. |
| R2 | The projection is **always unjittered**, without the build-time trap. | One stable `Matrix4` per renderer, set before any material builds. Callers write into it and never swap it. |
| R3 | Skinning, `InstancedMesh` and `BatchedMesh` stay exact. | Reuse three's `positionPrevious`. three fills it whenever the MRT has an output **named `velocity`**, so our node must take that slot name. |
| R4 | Object history is per frame, not per draw. | A previous model matrix keyed on our frame counter. A second draw in the same frame (shadow pass, second view) must not overwrite it. |
| R5 | Morph targets are exact. | Keep last frame's morph influences per mesh and compute the previous morphed position. |
| R6 | `positionNode` is exact when the displacement depends only on uniforms (time, offsets, wave parameters). | Re-evaluate the `positionNode` graph with `positionLocal` → previous position and each uniform → last frame's value. three applies `positionNode` **last** (after morph, skinning, `displacementMap`, batching and instancing), so the previous position fed in is exactly the result of R3–R5. **D1 passed (2026-11-14):** built as specified, exact on every lab case (MOTION.md §8). |
| R7 | Deformation the node can't see (texture- or storage-driven `positionNode`, compute-written positions) gets an author hook. | An opt-in previous-position node per material, so the author supplies last frame's value. |
| R8 | Anything still unknown is flagged, not guessed silently. | Rigid fallback (deformed position for both frames, which removes false motion but misses deformation motion), marked in `.z` and in a debug view. |
| R9 | `displacementMap` is handled like R6, with the map treated as a uniform input. | Same mechanism. A static map is exact; an animated map texture falls under R7. |
| R10 | One instance per renderer, even if two tools resolve different copies of the package. | A registry keyed on the renderer under a global `Symbol.for(...)`, so duplicate installs still share one node. The package is a **peer dependency** of its consumers. |
| R11 | Cost: no more than three's `velocity` + 5 % on the scene render, measured. | Bench A/B (§4). |
| R12 | Each fix can defer to three once upstream handles that case. | Per-case feature detection (or a pinned three range per fix), so the node shrinks as three improves (§3.5). |

### 3.3 Engine-free products (`/webgpu`)

| Product | Spec |
|---|---|
| Motion from depth | Depth + jittered inverse view-projection + current/previous unjittered view-projection → the §3.1 contract. Exact for static geometry, zero for object motion (flagged). Works for every engine that has depth, in a depth format or a one-channel float colour texture. Built: `MotionFromDepth` (`cameraMotion.ts`), ~23 µs at 1280×720; three apps feed it through `MotionFromDepthPass` (`/three`). |
| Cut detection | **Changed in Phase 1:** keyed on the depth-consistency share (surface pixels where no motion candidate lands on a matching previous depth; background excluded), **entirely on the GPU** (no readback), writing a 1×1 flag a consumer reads in the same frame to reset its history. On the 14-event cut timeline (MOTION.md §7, "side by side") it gets 13 right at 0.2: cuts read 0.30–1.0, every look-alike (fade, flash, light steps, pans, whip pan, occluder sweep) at most 0.16; its one miss is a cut whose history stays valid. The luma histogram (EMD) gets 8 and is the fallback for depth-less inputs only: it misses in-scene cuts (0.34–0.36) and fires on flashes and light steps (4.2–14.2). Built (2026-11-17): `CutDetector` (`cutDetection.ts`), one compute pass and a 1×1 `rgba16float` flag, counts identical to the audit's on every lab frame, ~30 µs at 1280×720 (MOTION.md §9). The histogram is `lumaHistogram.ts` with a CPU comparison. |
| Warping error | A reference-free temporal-stability metric with an occlusion mask, as a measurement export for benches. Not a runtime feature. Built (2026-11-18): `WarpingError` (`warpingError.ts`), one field, its own previous image and depth, the mask keyed on the field's `.w`; agrees with the audit's camera candidate on every lab frame (MOTION.md §9). The lab's multi-candidate audit stays `motionResidual.ts`. `resample: 'catmull-rom'` (2026-11-20) takes most of the bilinear warp's sharpness bias out of cross-output comparisons (MOTION.md §9, "Resampling bias"). |
| Motion audit | Score candidate motion fields against the image (zero / engine / depth-derived / future flow). The lab's oracle; also usable by consumers to validate an engine. Built; the oracle is public as `MotionOracle` (`/three`) since 2026-11-30. |

### 3.4 Package shape (modelled on the downsampler)

One package, not the upscaler's workspace of private packages bundled into one
build. The downsampler's shape is the template:

| Entry | Holds |
|---|---|
| `@pmndrs/motion-vectors` | Backend-neutral core: the contract types, planning, CPU reference implementations (oracles) |
| `@pmndrs/motion-vectors/webgpu` | The §3.3 products on a bare `GPUDevice` |
| `@pmndrs/motion-vectors/three` | The §3.2 node and a three texture allocator |
| `@pmndrs/motion-vectors/babylon`, `/pixi` | Later (§6, Phase 5) |

- No runtime dependencies except `@pmndrs/downsampler` (§3.6), added in the
  change that first imports it, and `@webgpu/types` (types only: the `/webgpu`
  and `/three` declarations name `GPUDevice` and `GPUTexture`, and a consumer
  must not need to install them; `verify:pack` typechecks a fresh consumer per
  subpath). `three` (and later `@babylonjs/core`, `pixi.js`)
  are optional peers.
- CI runs GPU tests on SwiftShader against CPU oracles, as the downsampler's does,
  next to the GPU-free unit tests. The real-GPU CDP harness (the lab) stays the
  acceptance oracle.
- Small shared glue (the GPU texture behind a three texture, the texture
  allocator) is **copied**, not shared, alongside the upscaler and downsampler
  copies. Revisit only if the copies start to drift.

### 3.5 Partial retirement

The three node exists because three is wrong today (§1). As upstream fixes land,
each R-requirement defers to three (R12) and the node shrinks. The engine-free
products, the audit and the contract stay useful either way. "Archived" therefore
most likely means the `/three` node retires while the package stays.

### 3.6 Relationship to the downsampler

Motion needs image reductions and pyramids: the cut-detection histogram now, and
a luma pyramid if optical flow lands (D3). That's the downsampler's job, so motion
depends on it rather than writing its own reductions: `@pmndrs/downsampler` as an
ordinary dependency (decided 2026-11-19; it is on npm, and `three` is an
optional peer there too). Nothing imports it yet: the cut detector's reduction
is two counters. The first product that needs a pyramid or a histogram (D3's
flow pyramids) adds it.

### 3.7 Adapters

| Adapter | First version |
|---|---|
| `/three` | The §3.2 node; `MotionFromDepthPass` (motion from depth + cut detection from a three depth texture and camera); helpers to allocate published textures as three textures. |
| `/webgpu` | No engine: motion from depth plus the contract; the app supplies matrices. |
| `/babylon` | Babylon has its own velocity; audited 2026-11-19 (MOTION.md §11): exact on camera and rigid motion and never reports deformation as motion. It misses deformation motion and, under bone textures (the WebGPU default), skinning. Its object history is per engine frame and goes stale on a mesh not drawn last frame. A first adapter would add those, not camera or rigid motion. |
| `/pixi` | 2D usually has no depth, so the first version is app-supplied motion in the contract format. Optical flow is the long-term answer (D3). |

## 4. Acceptance harness

The motion lab (`lab/`, driven by `scripts/measure-motion.mjs`) is the oracle. Every requirement passes only on a measured number.

Built in Phase 1, each with a **hand-written oracle velocity** (the correct
previous position written analytically for that scene) scored as endpoint error
in render pixels (MOTION.md §7):

- **Animated wave** (`sin(kx + t)`): the node's motion matches the oracle and beats zero motion.
- **A→B move through `positionNode`, then a hold at B**: the per-frame step while moving, 0 while holding.
- **Morph weight ramp, then a hold**: matches the oracle; 0 while holding.
- **Several renders in one animation-loop tick**: matches a one-render-per-tick run (`ticks`).
- **Turning jitter on after warm-up**: no motion on a still scene (`jitter`).
- **Water**: an animated wave plane with a sun glint and a scrolling normal map. This splits geometric motion from shading motion, and it is the scene for D3.
- **A Q19-style camera track** (dolly, orbit, slide, scene receding) in the lab's
  own scene, replacing today's reuse of the upscaler's bench scenes.

Pass bars (Phase 1, three r186.1): the oracle and three's velocity agree to
0.000 px on every camera-track segment and on every rigid object, which validates
the oracle. Our node must hold that (≤ 0.01 px mean) on the same cases and bring
every case where three fails (MOTION.md §7: 3–64+ px) to the same bar. Phase 0's
warp-residual bars (Q19 0.0040 / rigid box 0.0004) are superseded.

Cut detection: the `cuts` timeline has two in-scene cuts, a cut back after a pan,
a fade, a one-frame flash and a fast pan; a detector must fire on exactly the
three cut frames there and on none of the camera track's.

## 5. Code layout

```
src/index.ts          @pmndrs/motion-vectors        contract constants, CPU reference math
src/webgpu/           @pmndrs/motion-vectors/webgpu MotionAnalyzer + WGSL passes, texture allocator
src/three/            @pmndrs/motion-vectors/three  MotionVectors (the velocity node), MotionOracle, texture glue
lab/                  the acceptance harness: own scenes instrumented with MotionOracle (Vite, :5611)
scripts/              measure-motion.mjs (CDP driver, --check), verify-pack.mjs, lib/ (copied CDP helpers)
test/                 GPU-free unit tests (vitest)
CONTRACT.md           the motion contract (ships in the tarball)
docs/                 MOTION.md (findings), PLAN.md (this plan)
```

- npm, `tsc` to `dist/` (ESM, `.js` specifiers), no runtime dependencies;
  `three` an optional peer (≥ 0.186.0 since Phase 2), pinned to 0.187.0 for development.
- CI: typecheck → unit tests → build → `verify:pack`, then the lab's
  conformance check (`oracle`, `cases`, `jitter`) on SwiftShader at 640×360
  (about 5 min). Real-GPU runs stay local (`npm run measure`).
- The upscaler keeps its consumer side (`bench/motion-upscaler.html`,
  `scripts/measure-motion-upscaler.mjs`: warping error on upscaled output, cut
  resets) on a frozen copy of `src/` until 0.x is on npm, then takes the package
  as a dev dependency, and as a peer only once it ships a feature that uses it.

## 6. Plan and gates

### Phase 0: lab (done, 2026-11-13)
Motion from depth, the audit, warping error and CPU cut detection built and
GPU-verified. Findings are in MOTION.md. Committed `f2e6b0b`.

### Phase 1: get ready to leave (done, 2026-11-14)
- Copied the allocator type; added the eslint rule from §5.
- Gave the lab its own scenes (deformers, move-then-hold cases, water, a courtyard
  track and a cut timeline) with per-object oracles and an exact endpoint-error
  pass (`motionCompare.ts`), and moved it into `packages/motion/lab`.
- Wrote the contract draft: `packages/motion/CONTRACT.md`.
- Named it: `pmndrs/motion-vectors`.

**Exit (met):** the lab runs every §4 case on its own scenes with three's
numbers next to each oracle (MOTION.md §7); nothing under `packages/motion`
imports the upscaler. Finding that changes the spec: cut detection keys on
depth consistency, not the histogram (§3.3).

### Phase E: extraction (done, 2026-11-15)
1. ✅ Scaffolded like the downsampler (§3.4, §5): one package, subpath exports,
   optional peer, CI with a SwiftShader conformance run.
2. ✅ Moved `packages/motion`, MOTION.md and this plan **with history**: the three
   upscaler commits that touched them, replayed with `format-patch`/`am` limited
   to those paths (original authors and dates kept).
3. ✅ Moved to three r187 and re-ran every experiment on a real GPU (MOTION.md §7):
   Phase 1's numbers reproduce, except the two r187 fixed or changed.
4. ✅ First push and a green CI run (every PR since #1 runs CI green).
5. ✅ In the upscaler: dropped the lab, scripts and contract from `packages/motion`,
   kept `src/` frozen for its bench probe until 0.x is on npm
   ([pmndrs/upscaler#108](https://github.com/pmndrs/upscaler/pull/108)). The motion
   part of its `engine-contract.md` moves into CONTRACT.md then.

**Exit (met):** this repo's CI is green and the lab reproduces Phase 1's numbers
(Metal and SwiftShader); upscaler CI is green on the trimmed copy (#108 merged).

### ⛳ D1: is automatic `positionNode` previous feasible? (new repo, start of Phase 2)
A time-boxed spike (about two days) on R6: clone a `positionNode` graph with
uniforms and `positionLocal` substituted, on r187.
- **Feasible:** build R6 as specified.
- **Partial** (works for some graph shapes): R6 for those, R7 hook for the rest, documented.
- **Infeasible:** R7 hook plus the R8 flag. Animated displacement becomes opt-in.

**Result (2026-11-14): feasible.** The graph is rebuilt in a parentless node
cache while a scoped `Node.prototype.build` hook swaps `positionLocal` and every
uniform for last frame's values; Fn bodies re-run, so their globals swap too.
0.000 px on every lab `positionNode` case (MOTION.md §8). Limits: `toVar()`
outside a Fn, per-frame textures and storage (R7/R8).

### Phase 2: three velocity node (done, 2026-11-19)
- `/three`: R1–R12 (`MotionVectors`), each exact in the lab (MOTION.md §8,
  "Phase 2 exit"). Finished 2026-11-19:
  - **R3:** skinning, instancing and batching lab cases (`rigs` scene).
  - **R1 for skinning:** the node keeps its own frame-keyed bones. three's
    roll once per display refresh.
  - **R7:** the author hook, `MotionVectors.setPreviousPosition`.
  - **R8:** textures, buffers and storage in a `positionNode` are flagged 3
    instead of breaking the material's build.
  - **R9:** animated `displacementScale`/`displacementBias` (it used the
    current scale for both frames).
  - **R12:** the `upstream.ts` table, with node deferral and the `upstream`
    check.
  - **R11:** +2.1 % to +4.9 % on the lab scenes (median of 12 interleaved
    repetitions).
- **three range:** r186.1 and r187 pass every bar. r185.1 fails R3 (three's
  own instancing and batching history), so the peer range is `>=0.186.0`.
- ✅ Reserved channels settled (2026-11-17): every producer (node, motion from
  depth, pixi) writes `.z` and `.w`, and the lab and the pixi check bar both
  against the oracle (CONTRACT.md "Conformance").
- `/pixi` (experimental, added 2026-11-15): camera motion plus object motion for
  tracked meshes as a pixi-3d scene output, exact on rigid motion within one
  f16 step (`npm run check:pixi`, [PIXI.md](PIXI.md)). Skinning and morph report
  rigid motion until pixi-3d keeps previous bones and weights (PIXI.md, ask 2).

**Exit (met 2026-11-19):** every §4 case meets its oracle; the carried-over pass bars hold; the R11 cost is measured.

### Phase 3: core products (done, 2026-11-18; size: M)
- ~~Cut detection on the GPU with the 1×1 flag.~~ Done (MOTION.md §9): no
  false positives, every cut whose history is gone fires, 29.8 µs median. The
  reduction is two counters, so it doesn't need the downsampler (§3.6).
- ~~Motion from depth packaged as a drop-in velocity source.~~ Done:
  `MotionFromDepth` (22.5 µs median), and `MotionFromDepthPass` feeds it and
  the cut detector from a three depth texture and camera (MOTION.md §9). The
  lab runs the helper, so every lab run checks it against the audit.
- ~~Warping error exported as a measurement tool.~~ Done (2026-11-18,
  MOTION.md §9): `WarpingError`. With no ground truth it ranks the exact node
  below camera motion and three's velocity on every scene where geometry
  carries the image.

**Exit:** cut cases pass with zero false positives; every cost measured.
Passed 2026-11-18: cuts since 2026-11-17 (CI's `cuts` shard), warping error
and its cost measured on 2026-11-18.

**Order (decided 2026-11-19):** every phase finishes and 0.1.0 (the alpha) is
on npm before anything is posted upstream. Integrating it into other projects
(the upscaler, the denoiser) is their work, on their schedules, not this
plan's; their branches can serve as dev benches, as the upscaler's did.

### Phase 4: pre-release checks (size: S)
- ✅ A consumer dry run in the upscaler bench, from a packed tarball
  (2026-11-18, MOTION.md §10, pmndrs/upscaler#110 as a dev bench): the node
  renders correctly on three r186.1, and the cut detector fires on Q10's cut
  with 0 false positives in 1,237 frames. Warping error is judged through the
  node, because camera motion as the judge rewarded the output built from it.
  That branch is the upscaler's to keep or drop.
- ✅ The audit on Babylon's velocity with the deformers scene (2026-11-19,
  MOTION.md §11, `npm run audit:babylon`, CI's `babylon` job on SwiftShader).
  On Babylon.js 9.31.0, camera and rigid motion are exact at any number of
  renders, and deformation is never reported as motion. Deformation motion
  reads zero (0.16 / 0.09 px missed on the slow cases). Skinning under
  Babylon's default bone texture reads zero bone motion; with bone uniforms
  it is exact. Object history rolls per engine frame (1.21 px at two renders)
  and goes stale on a mesh's first frame after not being drawn (63 px after
  30 hidden frames). Drafts in [upstream/babylon.md](upstream/babylon.md);
  nothing posted.
- ✅ Upstream issues drafted (#17/#18,
  [upstream/three.md](upstream/three.md), tracked in
  [upstream/README.md](upstream/README.md)). Filed in Phase 5.

**Exit:** Babylon findings recorded. Met 2026-11-19.

### ✅ P: publish 0.1.0, the alpha (published 2026-11-19)

Publish when all of these hold (checked 2026-11-19):
1. ✅ Phase 2, 3 and 4 exits passed.
2. ✅ The contract (§3.1, including `.zw`) hasn't changed since the upscaler dry
   run (Phase 4): since `bf3594c` only CONTRACT.md's per-engine notes changed
   (the three node's flags, the Babylon audit), not the texel.
3. ✅ Costs measured for the node, cut detection, motion from depth and warping
   error (MOTION.md §8, §9).
4. ✅ Upstream checked: anything three already fixed defers to three (R12).
   r187 is still three's latest release, and the `upstream` experiment
   measures its table.
5. Release setup: ✅ `private` off and version 0.1.0 (CHANGELOG.md); ✅ a
   publish workflow (`.github/workflows/release.yml`, manual dispatch, dry run
   by default, provenance); ✅ the repository is public (npm refuses
   provenance from a private one); ✅ 0.1.0 published by hand from the
   terminal on 2026-11-19 (`npm publish --access public` on a clean main,
   after the checks), which created the package. Left for the maintainer,
   before the next release: trusted publishing for every later release, no
   tokens (decided 2026-11-19): an `npm` environment and the package's
   trusted publisher on npmjs.com (release.yml's header). npm expires a new
   trusted publisher that hasn't published within 2 days, so add it shortly
   before that release.

Exit met 2026-11-19: 0.1.0 is on npm under `latest`, built from main at
`27d3477`.

### Phase 5: after 0.1.0
- Consumers (the upscaler, the denoiser) adopt it from npm as a **peer
  dependency** (R10), in their own repos and on their own schedules. Not this
  plan's work.
- **File the upstream issues** ([upstream/README.md](upstream/README.md)),
  linking this repo as the repro.
- Babylon, pixi and raw-WebGPU adapters past their first versions (§3.7).
- Retire node pieces as three fixes land upstream; keep the audit as the regression test.
- ⛳ **D3: optical flow go/no-go.** On the water scene, a block-matching flow
  candidate (FidelityFX Optical Flow port, with a workgroup-memory fallback for
  its 32/64-lane wave intrinsics, and pyramids from the downsampler) must cut
  "unexplained" on glints and scrolling detail without raising "beaten" where
  geometric motion is right. Go → a flow product in `/webgpu`, aimed at pixi,
  splats and video. No-go → recorded and closed.

## 7. Risks

| Risk | Mitigation |
|---|---|
| R6 graph substitution isn't possible in TSL | D1 decides early; R7 + R8 cover it. |
| Reusing `positionPrevious` ties us to three internals | It's a public TSL export, unlike the backend accessors we already depend on. Pin a three range and re-verify on each bump. |
| Two installed copies of the package | Peer dependency plus a `Symbol.for` registry per renderer (R10). |
| The contract changes after consumers adopt it | Gate P criterion 2; `.zw` reserved from the start and settled before any consumer integrates (2026-11-17). |
| Extracting early, before the node exists, means building it without the upscaler's bench next to it | Phase 1 moves every scene the lab needs; the upscaler is a dev dependency of the new repo for output-quality runs. |
| Glue copies drift between repos | Kept tiny; revisit a shared package only on observed drift (§3.4). |

## 8. Decision log

| Date | Decision | Status |
|---|---|---|
| 2026-11-13 | Measure before building: motion lab built, findings in MOTION.md | Done |
| 2026-11-14 | Own velocity node instead of patching three; upstream fixes in parallel | Agreed |
| 2026-11-14 | Own repo, separate from the upscaler and the downsampler; extract right after Phase 1 | Agreed |
| 2026-11-14 | Package shape follows the downsampler: one package, subpath per engine, optional peers | Agreed |
| 2026-11-14 | Name: repo `pmndrs/motion-vectors`, package `@pmndrs/motion-vectors`; repo created under `pmndrs`, private until 0.x | Done |
| 2026-11-14 | Phase 1 done: lab self-contained under `packages/motion`, exact oracle, contract draft | Done |
| 2026-11-14 | Extracted to pmndrs/motion-vectors with history; three r187 is the development baseline | Done (push pending) |
| 2026-11-14 | Cut detection keys on depth consistency; the histogram is the depth-less fallback | Agreed 2026-11-17 (measured, MOTION.md §7) |
| 2026-11-15 | Cut detectors A/B'd on 14 events: depth share (surface only, background excluded) 13/14 at 0.2, histogram 8/14 | Agreed 2026-11-17: depth consistency is the default |
| 2026-11-15 | pixi-3d adapter on the public API (material field per tracked mesh); engine-side asks drafted in PIXI.md | Built, experimental; asks filed upstream as pixijs/3d#50–54 |
| 2026-11-17 | Cut detection ships as `CutDetector`: GPU-only, 1×1 flag, own two-counter reduction (no downsampler) | Done (MOTION.md §9) |
| 2026-11-17 | three apps get motion from depth and cuts through one `/three` class, `MotionFromDepthPass`; the lab runs it and every run bars it against the audit | Done (MOTION.md §9) |
| 2026-11-19 | Phase 2 done; peer range `three >= 0.186.0` (r185's own instancing and batching history is wrong, and the node defers both to three) | Done (MOTION.md §8) |
| 2026-11-19 | Every phase done and 0.1.0 on npm before any upstream post (Phase 5). Integrating it into the upscaler or the denoiser is theirs to do, not this plan's; their branches may serve as dev benches | Agreed |
| 2026-11-19 | `@pmndrs/downsampler` is a dependency (not vendored) for reductions and pyramids, added when a product first imports it | Agreed |
| 2026-11-18 | Upscaler bench dry run from a tarball (pmndrs/upscaler#110, a dev bench); warping error is judged through the most correct motion, never through what a compared output was built from | Done (MOTION.md §10) |
| 2026-11-18 | Warping error ships as `WarpingError` (one field, contract `.w` mask, own history); the lab bars it against the audit and checks it ranks motion fields like the oracle | Done (MOTION.md §9) |
| 2026-11-30 | The oracle ships as `MotionOracle` (`/three`) with `UPSTREAM` / `threeHandles`, so consumers run the audit on their own three scenes (pmndrs/gi#100); deformations stay the author's `previousLocal`, no scene helpers | Done (README) |
| 2026-11-20 | `WarpingError` gets a `resample` option: `'bilinear'` stays the default, `'catmull-rom'` (16 loads, 2×2 dering) for outputs of different sharpness; Lanczos-2 measured and dropped | Done (MOTION.md §9) |
| 2026-11-30 | Motion from depth also reads depth from a one-channel float colour texture (`r32float`, `r16float`), bit for bit the same as from a depth format; no copy pass (pmndrs/gi's ask) | Done (MOTION.md §9) |
| 2026-11-17 | `.z` = `MotionFlag` (0 no surface, 1 exact, 2 camera only, 3 rigid, 4 no previous); `.w` = previous view-space linear depth, 0 when not available | Done (CONTRACT.md) |
| 2026-11-14 | D1: `positionNode` previous is feasible (graph rebuilt with substituted leaves) | Done (MOTION.md §8) |
| 2026-11-19 | Phase 4 done: Babylon audited on the deformers objects plus skinning, history and visibility cases; findings in MOTION.md §11, drafts in upstream/babylon.md | Done |
| 2026-11-19 | Release setup: version 0.1.0, `private` off, a manual Release workflow modelled on the downsampler's (dry run by default, provenance, trusted publishing only: no npm tokens) | Done; publishing is the maintainer's |
| 2026-11-19 | P: publish 0.1.0 (alpha), by hand from the terminal; later releases through the Release workflow with trusted publishing | Done (`latest`, from `27d3477`) |
| — | D3: optical flow | Pending (Phase 5) |

## 9. Open questions

- ~~Name and scope; repo owner.~~ Settled 2026-11-14 (§8): `pmndrs/motion-vectors`,
  scoped like the upscaler and denoiser. `motion` alone collides with the Motion
  animation library; `reprojection` was the alternative for a broader scope.
  `@pmndrs/motion-vectors` was unpublished on npm that day; claimed with 0.1.0
  on 2026-11-19.
- ~~Downsampler as a dependency or vendored?~~ Settled 2026-11-19: a
  dependency, added when a product first needs it (§3.6).
- **Second consumer order.** Is the denoiser the right first non-upscaler consumer, or is the GI work closer?
