import { PerspectiveCamera } from 'three';

import { CutDetector, type CutResult, MotionFromDepth } from '../../src/webgpu/index.js';

/**
 * Depth input formats lab, driven by `scripts/check-depth-formats.mjs` over
 * CDP. Engine-free: a bare device, the package's `/webgpu` passes, and a small
 * rasterized scene (a ground slab and a dozen boxes, with sky around them).
 *
 * Each case renders the same three frames (a start, a small camera move that
 * is no cut, a jump that is one) into a reference depth texture and hands the
 * same depth values to a second pipeline in another format. `MotionFromDepth`
 * and `CutDetector` run on both, and every product is read back and compared
 * byte for byte: the motion (rgba16float), the linear depth (r32float), the
 * cut verdict's words and the 1×1 cut flag.
 *
 * - depth format → `r32float`: the r32float copy is written by a compute pass
 *   that reads the depth through `texture_depth_2d` (the binding 0.1.x used),
 *   so equal products also say the new binding reads a depth format exactly as
 *   the old one did.
 * - `r16float` → `depth32float`: the r16float is rendered from the depth (one
 *   f16 rounding), and a depth32float is written back from it through
 *   `frag_depth`; the two are checked to hold the same values first.
 */

interface CaseRequest {
    /** The reference input's format: a depth format, or `r16float`. */
    format: GPUTextureFormat;
    width?: number;
    height?: number;
}

interface FrameCompare {
    /** Every byte of the motion texture equal between the two inputs. */
    motionEqual: boolean;
    /** Texels whose motion bytes differ. */
    motionDiffering: number;
    linearDepthEqual: boolean;
    linearDepthDiffering: number;
    /** `CutDetector.read()` equal (counts, verdict). */
    cutEqual: boolean;
    /** The 1×1 cut flag's bytes equal. */
    flagEqual: boolean;
    reference: CutResult;
    candidate: CutResult;
    /** Texels per flag value (`.z`) of the reference motion. */
    flags: Record<string, number>;
    /** Largest motion of the reference, in render pixels. */
    maxMotionPx: number;
}

interface CaseResult {
    reference: GPUTextureFormat;
    candidate: GPUTextureFormat;
    /** For `r16float`: the depth32float written from it holds the same values. */
    inputsEqual: boolean;
    frames: FrameCompare[];
}

//* Device
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error('No WebGPU adapter.');
const optional: GPUFeatureName[] = adapter.features.has('depth32float-stencil8') ? ['depth32float-stencil8'] : [];
const device = await adapter.requestDevice({ requiredFeatures: optional });
const info = adapter.info ?? ({} as GPUAdapterInfo);
const adapterInfo = { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description };

//* Scene
const SCENE_SHADER = /* wgsl */ `
@group(0) @binding(0) var<uniform> viewProj : mat4x4f;

const CORNERS = array<vec3f, 8>(
    vec3f(-1.0, -1.0, -1.0), vec3f(1.0, -1.0, -1.0), vec3f(1.0, 1.0, -1.0), vec3f(-1.0, 1.0, -1.0),
    vec3f(-1.0, -1.0, 1.0), vec3f(1.0, -1.0, 1.0), vec3f(1.0, 1.0, 1.0), vec3f(-1.0, 1.0, 1.0),
);
const FACES = array<u32, 36>(0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5);
// Box centre (xyz) and half size (w).
const BOXES = array<vec4f, 12>(
    vec4f(0.0, 0.6, 0.0, 0.6), vec4f(2.2, 0.4, -1.0, 0.4), vec4f(-2.5, 0.9, -1.5, 0.9), vec4f(1.0, 0.3, 2.0, 0.3),
    vec4f(-1.2, 0.5, 2.4, 0.5), vec4f(4.0, 1.2, -4.0, 1.2), vec4f(-4.5, 0.7, 1.0, 0.7), vec4f(0.5, 1.5, -6.0, 1.5),
    vec4f(3.2, 0.25, 1.4, 0.25), vec4f(-3.0, 0.35, -3.8, 0.35), vec4f(6.0, 0.8, 2.5, 0.8), vec4f(-6.5, 1.0, -2.0, 1.0),
);

@vertex
fn main(@builtin(vertex_index) v : u32, @builtin(instance_index) i : u32) -> @builtin(position) vec4f {
    var corners = CORNERS;
    var faces = FACES;
    var boxes = BOXES;
    let corner = corners[faces[v]];
    // Instance 0 is a 24 × 24 ground slab under the boxes; past its edge is sky.
    var p = corner * vec3f(12.0, 0.05, 12.0) - vec3f(0.0, 0.05, 0.0);
    if (i > 0u) {
        let box = boxes[i - 1u];
        p = corner * box.w + box.xyz;
    }
    return viewProj * vec4f(p, 1.0);
}
`;

const COPY_SHADER = /* wgsl */ `
@group(0) @binding(0) var depthIn : texture_depth_2d;
@group(0) @binding(1) var floatIn : texture_2d<f32>;
@group(0) @binding(2) var floatOut : texture_storage_2d<r32float, write>;

// The depth read as 0.1.x's MotionFromDepth bound it.
@compute @workgroup_size(8, 8)
fn fromDepth(@builtin(global_invocation_id) gid : vec3u) {
    if (any(gid.xy >= textureDimensions(floatOut))) { return; }
    textureStore(floatOut, vec2i(gid.xy), vec4f(textureLoad(depthIn, vec2i(gid.xy), 0), 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn fromFloat(@builtin(global_invocation_id) gid : vec3u) {
    if (any(gid.xy >= textureDimensions(floatOut))) { return; }
    textureStore(floatOut, vec2i(gid.xy), vec4f(textureLoad(floatIn, vec2i(gid.xy), 0).r, 0.0, 0.0, 1.0));
}

@vertex
fn fullscreen(@builtin(vertex_index) v : u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((v << 1u) & 2u), f32(v & 2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn toColour(@builtin(position) p : vec4f) -> @location(0) vec4f {
    return vec4f(textureLoad(depthIn, vec2i(p.xy), 0), 0.0, 0.0, 1.0);
}

@fragment
fn toDepth(@builtin(position) p : vec4f) -> @builtin(frag_depth) f32 {
    return textureLoad(floatIn, vec2i(p.xy), 0).r;
}
`;

const sceneModule = device.createShaderModule({ label: 'depth-formats-scene', code: SCENE_SHADER });
const copyModule = device.createShaderModule({ label: 'depth-formats-copy', code: COPY_SHADER });
const sceneUniform = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

const scenePipelines = new Map<GPUTextureFormat, GPURenderPipeline>();
function scenePipeline(format: GPUTextureFormat): GPURenderPipeline {
    let pipeline = scenePipelines.get(format);
    if (!pipeline) {
        pipeline = device.createRenderPipeline({
            label: `depth-formats-scene-${format}`,
            layout: 'auto',
            vertex: { module: sceneModule, entryPoint: 'main' },
            primitive: { topology: 'triangle-list', cullMode: 'none' },
            depthStencil: { format, depthWriteEnabled: true, depthCompare: 'less' },
        });
        scenePipelines.set(format, pipeline);
    }
    return pipeline;
}

const copyLayout = device.createBindGroupLayout({
    entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'r32float' } },
    ],
});
const renderCopyLayout = device.createBindGroupLayout({
    entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
    ],
});
const computeLayout = device.createPipelineLayout({ bindGroupLayouts: [copyLayout] });
const renderLayout = device.createPipelineLayout({ bindGroupLayouts: [renderCopyLayout] });
const fromDepthPipeline = device.createComputePipeline({ layout: computeLayout, compute: { module: copyModule, entryPoint: 'fromDepth' } });
const fromFloatPipeline = device.createComputePipeline({ layout: computeLayout, compute: { module: copyModule, entryPoint: 'fromFloat' } });
const toR16Pipeline = device.createRenderPipeline({
    layout: renderLayout,
    vertex: { module: copyModule, entryPoint: 'fullscreen' },
    fragment: { module: copyModule, entryPoint: 'toColour', targets: [{ format: 'r16float' }] },
});
const toDepth32Pipeline = device.createRenderPipeline({
    layout: renderLayout,
    vertex: { module: copyModule, entryPoint: 'fullscreen' },
    fragment: { module: copyModule, entryPoint: 'toDepth', targets: [] },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
});

//* Frames
/** Camera position, target and sub-pixel jitter per frame: a start, a small move (no cut), a jump (a cut). */
const FRAMES: { position: [number, number, number]; target: [number, number, number]; jitter: [number, number] }[] = [
    { position: [6, 3.2, 9], target: [0, 0.5, 0], jitter: [0.3, -0.2] },
    { position: [6.25, 3.25, 8.8], target: [0.05, 0.5, 0], jitter: [-0.25, 0.4] },
    { position: [-8, 5, -6], target: [2, 0, 1], jitter: [0.1, 0.1] },
];

function frameMatrices(frame: (typeof FRAMES)[number], width: number, height: number) {
    const camera = new PerspectiveCamera(50, width / height, 0.1, 100);
    camera.position.set(...frame.position);
    camera.lookAt(...frame.target);
    camera.updateMatrixWorld(true);
    camera.updateProjectionMatrix();
    const view = camera.matrixWorldInverse;
    const jittered = camera.projectionMatrix.clone();
    jittered.elements[8] += (2 * frame.jitter[0]) / width;
    jittered.elements[9] += (2 * frame.jitter[1]) / height;
    const rendered = jittered.clone().multiply(view);
    return {
        rendered: new Float32Array(rendered.elements),
        matrices: {
            viewProjection: camera.projectionMatrix.clone().multiply(view).elements,
            inverseViewProjectionJittered: rendered.clone().invert().elements,
            view: view.elements,
        },
    };
}

const isDepthFormat = (format: GPUTextureFormat) => format.startsWith('depth');
const depthView = (texture: GPUTexture) => texture.createView({ aspect: texture.format.endsWith('stencil8') ? 'depth-only' : 'all' });

function renderScene(encoder: GPUCommandEncoder, target: GPUTexture): void {
    const stencil = target.format.endsWith('stencil8');
    const pass = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
            view: target.createView(),
            depthClearValue: 1,
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
            ...(stencil ? { stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'store' } : {}),
        },
    });
    const pipeline = scenePipeline(target.format);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: sceneUniform } }] }));
    pass.draw(36, 13);
    pass.end();
}

/** Copies a depth-format or one-channel float texture into `out` (r32float) through a compute pass. */
function copyToR32(encoder: GPUCommandEncoder, source: GPUTexture, out: GPUTexture, dummies: Dummies): void {
    const depth = isDepthFormat(source.format);
    const pass = encoder.beginComputePass();
    pass.setPipeline(depth ? fromDepthPipeline : fromFloatPipeline);
    pass.setBindGroup(
        0,
        device.createBindGroup({
            layout: copyLayout,
            entries: [
                { binding: 0, resource: depth ? depthView(source) : dummies.depth.createView() },
                { binding: 1, resource: depth ? dummies.float.createView() : source.createView() },
                { binding: 2, resource: out.createView() },
            ],
        }),
    );
    pass.dispatchWorkgroups(Math.ceil(out.width / 8), Math.ceil(out.height / 8));
    pass.end();
}

function renderCopy(encoder: GPUCommandEncoder, source: GPUTexture, target: GPUTexture, dummies: Dummies): void {
    const depthSource = isDepthFormat(source.format);
    const toDepth = isDepthFormat(target.format);
    const pass = encoder.beginRenderPass(
        toDepth
            ? { colorAttachments: [], depthStencilAttachment: { view: target.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } }
            : { colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] },
    );
    pass.setPipeline(toDepth ? toDepth32Pipeline : toR16Pipeline);
    pass.setBindGroup(
        0,
        device.createBindGroup({
            layout: renderCopyLayout,
            entries: [
                { binding: 0, resource: depthSource ? depthView(source) : dummies.depth.createView() },
                { binding: 1, resource: depthSource ? dummies.float.createView() : source.createView() },
            ],
        }),
    );
    pass.draw(3);
    pass.end();
}

interface Dummies {
    depth: GPUTexture;
    float: GPUTexture;
}

//* Readback
async function readTexture(texture: GPUTexture, bytesPerTexel: number): Promise<Uint8Array> {
    const row = texture.width * bytesPerTexel;
    const bytesPerRow = Math.ceil(row / 256) * 256;
    const buffer = device.createBuffer({ size: bytesPerRow * texture.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, { width: texture.width, height: texture.height });
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buffer.getMappedRange());
    const packed = new Uint8Array(row * texture.height);
    for (let y = 0; y < texture.height; y++) packed.set(padded.subarray(y * bytesPerRow, y * bytesPerRow + row), y * row);
    buffer.unmap();
    buffer.destroy();
    return packed;
}

/** Texels (of `bytesPerTexel`) whose bytes differ. */
function differing(a: Uint8Array, b: Uint8Array, bytesPerTexel: number): number {
    let count = 0;
    for (let texel = 0; texel < a.length; texel += bytesPerTexel) {
        for (let byte = 0; byte < bytesPerTexel; byte++) {
            if (a[texel + byte] !== b[texel + byte]) {
                count++;
                break;
            }
        }
    }
    return count;
}

function half(bits: number): number {
    const exponent = (bits >> 10) & 0x1f;
    const mantissa = bits & 0x3ff;
    const sign = bits & 0x8000 ? -1 : 1;
    if (exponent === 0) return sign * 2 ** -14 * (mantissa / 1024);
    if (exponent === 31) return mantissa ? NaN : sign * Infinity;
    return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}

function motionStats(bytes: Uint8Array, width: number, height: number): { flags: Record<string, number>; maxMotionPx: number } {
    const words = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const flags: Record<string, number> = {};
    let maxMotionPx = 0;
    for (let texel = 0; texel < width * height; texel++) {
        const flag = String(Math.round(half(words[texel * 4 + 2])));
        flags[flag] = (flags[flag] ?? 0) + 1;
        if (flag !== '0') maxMotionPx = Math.max(maxMotionPx, Math.hypot(half(words[texel * 4]) * width * 0.5, half(words[texel * 4 + 1]) * height * 0.5));
    }
    return { flags, maxMotionPx };
}

//* Run
async function run(request: CaseRequest): Promise<CaseResult> {
    const width = request.width ?? 1280;
    const height = request.height ?? 720;
    const r16 = request.format === 'r16float';
    // The reference input and its twin in the other kind of format.
    const reference = r16 ? 'r16float' : request.format;
    const candidate: GPUTextureFormat = r16 ? 'depth32float' : 'r32float';
    const scratch = r16 ? 'depth32float' : request.format;

    const texture = (format: GPUTextureFormat, usage: number) => device.createTexture({ size: { width, height }, format, usage });
    const binding = GPUTextureUsage.TEXTURE_BINDING;
    const scene = texture(scratch, GPUTextureUsage.RENDER_ATTACHMENT | binding);
    const referenceInput = r16 ? texture('r16float', GPUTextureUsage.RENDER_ATTACHMENT | binding) : scene;
    const candidateInput = r16 ? texture('depth32float', GPUTextureUsage.RENDER_ATTACHMENT | binding) : texture('r32float', GPUTextureUsage.STORAGE_BINDING | binding | GPUTextureUsage.COPY_SRC);
    const check = [0, 1].map(() => texture('r32float', GPUTextureUsage.STORAGE_BINDING | binding | GPUTextureUsage.COPY_SRC));
    const dummies: Dummies = {
        depth: device.createTexture({ size: { width: 1, height: 1 }, format: 'depth32float', usage: binding }),
        float: device.createTexture({ size: { width: 1, height: 1 }, format: 'r32float', usage: binding }),
    };

    const pipelines = await Promise.all(
        [0, 1].map(async () => {
            const fromDepth = new MotionFromDepth(device);
            const cuts = new CutDetector(device);
            await Promise.all([fromDepth.init(), cuts.init()]);
            fromDepth.configure(width, height);
            return { fromDepth, cuts };
        }),
    );

    device.pushErrorScope('validation');
    const frames: FrameCompare[] = [];
    let inputsEqual = true;
    try {
        for (const frame of FRAMES) {
            const { rendered, matrices } = frameMatrices(frame, width, height);
            device.queue.writeBuffer(sceneUniform, 0, rendered);
            const encoder = device.createCommandEncoder();
            renderScene(encoder, scene);
            if (r16) {
                renderCopy(encoder, scene, referenceInput, dummies);
                renderCopy(encoder, referenceInput, candidateInput, dummies);
                copyToR32(encoder, referenceInput, check[0], dummies);
                copyToR32(encoder, candidateInput, check[1], dummies);
            } else copyToR32(encoder, scene, candidateInput, dummies);
            for (const [index, input] of [referenceInput, candidateInput].entries()) {
                const { fromDepth, cuts } = pipelines[index];
                fromDepth.encode(encoder, input, matrices);
                cuts.encode(encoder, fromDepth);
            }
            device.queue.submit([encoder.finish()]);
            if (r16) inputsEqual &&= differing(await readTexture(check[0], 4), await readTexture(check[1], 4), 4) === 0;

            const [motionA, motionB] = await Promise.all(pipelines.map(({ fromDepth }) => readTexture(fromDepth.motion.gpu, 8)));
            const [depthA, depthB] = await Promise.all(pipelines.map(({ fromDepth }) => readTexture(fromDepth.linearDepth, 4)));
            const [flagA, flagB] = await Promise.all(pipelines.map(({ cuts }) => readTexture(cuts.flag.gpu, 8)));
            const [cutA, cutB] = [await pipelines[0].cuts.read(), await pipelines[1].cuts.read()];
            for (const { fromDepth } of pipelines) fromDepth.endFrame();

            const motionDiffering = differing(motionA, motionB, 8);
            const linearDepthDiffering = differing(depthA, depthB, 4);
            frames.push({
                motionEqual: motionDiffering === 0,
                motionDiffering,
                linearDepthEqual: linearDepthDiffering === 0,
                linearDepthDiffering,
                cutEqual: JSON.stringify(cutA) === JSON.stringify(cutB),
                flagEqual: differing(flagA, flagB, 8) === 0,
                reference: cutA,
                candidate: cutB,
                ...motionStats(motionA, width, height),
            });
        }
    } finally {
        const error = await device.popErrorScope();
        for (const { fromDepth, cuts } of pipelines) {
            fromDepth.dispose();
            cuts.dispose();
        }
        for (const resource of new Set([scene, referenceInput, candidateInput, ...check, dummies.depth, dummies.float])) resource.destroy();
        if (error) throw new Error(`${reference} vs ${candidate}: ${error.message}`);
    }
    return { reference, candidate, inputsEqual, frames };
}

declare global {
    interface Window {
        __depthFormatsLab?: {
            ready: boolean;
            adapter: typeof adapterInfo;
            /** Reference formats this device can run. */
            formats: GPUTextureFormat[];
            run: (request: CaseRequest) => Promise<CaseResult>;
        };
    }
}
const formats: GPUTextureFormat[] = ['depth32float', 'depth24plus', 'depth24plus-stencil8', 'depth16unorm', ...(optional.length ? (['depth32float-stencil8'] as const) : []), 'r16float'];
window.__depthFormatsLab = { ready: true, adapter: adapterInfo, formats, run };
