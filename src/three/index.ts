/// <reference types="@webgpu/types" preserve="true" />
/**
 * `@pmndrs/motion-vectors/three`: motion vectors for three.js `WebGPURenderer`
 * (docs/PLAN.md §3.2), the glue that publishes textures as three textures, and
 * the oracle that audits a three scene's motion (`MotionOracle`).
 */
export { MotionFlag } from '../flags.js';
export { MotionVectors, type PreviousPosition } from './MotionVectors.js';
export { MotionOracle, ORACLE_OUTPUT } from './MotionOracle.js';
export { THREE_REVISION, threeHandles, UPSTREAM, type UpstreamCase, type UpstreamCaseId } from './upstream.js';
export { cameraMatrices, type MotionFromDepthFrame, MotionFromDepthPass, type MotionFromDepthPassOptions } from './MotionFromDepthPass.js';
export { createThreeTextureAllocator, getGPUTexture } from './textures.js';
