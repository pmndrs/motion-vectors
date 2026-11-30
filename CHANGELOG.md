# Changelog

## Unreleased

### `@pmndrs/motion-vectors/webgpu`

- `MotionFromDepth` (and through it `MotionAnalyzer.encodeCameraMotion`)
  reads depth from a one-channel float colour texture too: `r32float` or
  `r16float` holding device depth, such as a deferred G-buffer's depth or
  depth a compute pass wrote. Before, only a depth format bound
  (`texture_depth_2d`). The shader now reads `texture_2d<f32>` through an
  explicit `unfilterable-float` layout; a depth format, depth-stencil included,
  gives the same products as before, bit for bit, and the same depth values
  give the same products in either kind of texture. Other formats are refused
  with an error naming the format. `MOTION_DEPTH_FORMATS` and
  `MotionDepthFormat` list what it takes.

### `@pmndrs/motion-vectors/three`

- `MotionFromDepthPass`'s `depth` can be a `RedFormat` `FloatType` or
  `HalfFloatType` texture holding device depth.
- `MotionOracle` and `ORACLE_OUTPUT`: the oracle the lab audits three's
  `velocity` with, now public, so a consumer can run the oracle audit
  (`MotionAnalyzer.encodeCompare`) on its own three scene. It knows camera
  and rigid (`matrixWorld`) motion by itself. Deformations (skinning, morphs,
  instancing, batching, `positionNode`, `displacementMap`) need the caller's
  `previousLocal`. Moved from `lab/src/oracle.ts`, unchanged, plus argument
  checks: object ids 1–7, one node material per instrumented mesh.
- `UPSTREAM`, `threeHandles`, `THREE_REVISION`, `UpstreamCase`,
  `UpstreamCaseId`: the table of what three's own `velocity` handles per
  release (R12), which the node defers to, now exported.

### Lab

- `npm run check:depth-formats` (`lab/depth-formats.html`,
  `scripts/check-depth-formats.mjs`): the same frames through `MotionFromDepth`
  and `CutDetector` from every depth format and from `r32float` / `r16float`,
  compared byte for byte. CI runs it on SwiftShader.

## 0.1.1 (2026-11-20)

### `@pmndrs/motion-vectors/webgpu`

- `WarpingError` takes `{ resample: 'bilinear' | 'catmull-rom' }` at
  construction (`WarpingErrorOptions`, `WarpingResample`,
  `WARPING_RESAMPLE_FILTERS`). `'bilinear'`, the default, is unchanged. Its
  blur of the previous frame under sub-pixel motion makes sharp images read
  less stable. `'catmull-rom'` (16-tap, deringed) cuts that bias 14–17× on
  smooth detail and works on unfilterable formats (docs/MOTION.md §9,
  "Resampling bias").

### Lab

- `npm run measure:resample` (`lab/resample.html`,
  `scripts/measure-resample.mjs`): each resample filter on exact sub-pixel
  translations of synthetic images, with and without genuine flicker.

## 0.1.0 (alpha)

The first release. The API may still change before 1.0; the motion contract
([CONTRACT.md](CONTRACT.md)) is settled and is what consumers should code
against.

### Contract

- One texel per pixel: `.xy` motion (NDC, current − previous, three's
  `velocity` convention), `.z` a `MotionFlag` (0 no surface, 1 exact, 2 camera
  only, 3 rigid fallback, 4 no previous position), `.w` the previous
  view-space linear depth (0 when unknown).
- Frame semantics (one previous frame per `beginFrame()`), jitter-free
  motion, and the per-engine conventions, with conformance bars measured
  against an exact oracle.

### Package

- ESM, TypeScript declarations, `sideEffects: false`. One dependency,
  `@webgpu/types` (types only), so the `/webgpu` and `/three` declarations
  compile in a consumer without extra installs. `three`, `pixi.js` and
  `@pixi/3d` are optional peers.

### `@pmndrs/motion-vectors`

- Contract constants (`MOTION_SCALE`, `MotionFlag`), cut-decision math
  (`cutVerdict`), histogram distances and CPU reference reprojection.

### `@pmndrs/motion-vectors/webgpu`

Engine-free passes on a bare `GPUDevice`:

- `MotionFromDepth`: camera motion from depth and the camera matrices,
  ~23 µs at 1280×720.
- `CutDetector`: cut detection keyed on depth consistency, entirely on the
  GPU, writing a 1×1 flag a consumer reads in the same frame, ~30 µs at
  1280×720.
- `WarpingError`: a reference-free temporal-stability metric for benches.
- `MotionAnalyzer`: the audit (warp residuals, exact oracle comparison, luma
  histograms).

### `@pmndrs/motion-vectors/three`

- `MotionVectors`: a drop-in for three's `velocity` (`WebGPURenderer`, three
  `>=0.186.0`). Exact where three is not: `positionNode` deformation, morph
  targets, `displacementMap`, several renders per frame, skinning history.
  `setPreviousPosition` for deformation the node can't see, flagged rigid
  otherwise. It defers each case to three once three handles it.
- `MotionFromDepthPass`: motion from depth and cut detection from a three
  depth texture and camera.

### `@pmndrs/motion-vectors/pixi` (experimental)

- `MotionVectors` and `motionOutput` for `@pixi/3d`: camera and object motion
  for tracked meshes, in the contract.

### Audits

- three's `velocity` (docs/MOTION.md §7–§8) and Babylon.js's (§11) measured
  against the oracle; the upstream issue drafts are in `docs/upstream/`.
