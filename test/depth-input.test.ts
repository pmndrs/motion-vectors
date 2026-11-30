import { afterEach, describe, expect, it, vi } from 'vitest';

import { depthInputAspect, MOTION_DEPTH_FORMATS, MotionFromDepth } from '../src/webgpu/MotionFromDepth.js';
import { CAMERA_MOTION_SHADER } from '../src/webgpu/shaders/cameraMotion.js';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const MATRICES = { viewProjection: IDENTITY, inverseViewProjectionJittered: IDENTITY, view: IDENTITY };

/** A device that records what `MotionFromDepth` asks of it; no GPU. */
function recordingDevice() {
    const layouts: GPUBindGroupLayoutDescriptor[] = [];
    const bindGroups: GPUBindGroupDescriptor[] = [];
    const writes: number[] = [];
    const texture = () => ({ createView: () => ({}), destroy: () => {} });
    const device = {
        createBuffer: () => ({ destroy: () => {} }),
        createTexture: texture,
        createShaderModule: () => ({}),
        createBindGroupLayout: (descriptor: GPUBindGroupLayoutDescriptor) => (layouts.push(descriptor), { descriptor }),
        createPipelineLayout: () => ({}),
        createComputePipelineAsync: async () => ({}),
        createBindGroup: (descriptor: GPUBindGroupDescriptor) => (bindGroups.push(descriptor), {}),
        queue: { writeBuffer: () => writes.push(1) },
    } as unknown as GPUDevice;
    const encoder = {
        beginComputePass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {} }),
    } as unknown as GPUCommandEncoder;
    return { device, encoder, layouts, bindGroups, writes };
}

/** A host depth texture of `format` that records the views made of it. */
function hostDepth(format: GPUTextureFormat) {
    const views: GPUTextureViewDescriptor[] = [];
    const texture = { format, width: 4, height: 4, createView: (descriptor: GPUTextureViewDescriptor) => (views.push(descriptor), {}) } as unknown as GPUTexture;
    return { texture, views };
}

describe('motion from depth: accepted depth formats', () => {
    afterEach(() => vi.unstubAllGlobals());

    it('takes every depth format and the one-channel float colour formats', () => {
        for (const format of ['depth16unorm', 'depth24plus', 'depth32float', 'r32float', 'r16float'] as const) expect(depthInputAspect(format)).toBe('all');
        // A depth-stencil format binds through its depth aspect.
        for (const format of ['depth24plus-stencil8', 'depth32float-stencil8'] as const) expect(depthInputAspect(format)).toBe('depth-only');
        expect(MOTION_DEPTH_FORMATS).toEqual(['depth16unorm', 'depth24plus', 'depth24plus-stencil8', 'depth32float', 'depth32float-stencil8', 'r32float', 'r16float']);
    });

    it('refuses formats that hold no depth, or more than one channel', () => {
        for (const format of ['stencil8', 'rgba16float', 'rg32float', 'r8unorm', 'r32uint'] as const)
            expect(() => depthInputAspect(format)).toThrow(/depth must be a depth format, r32float or r16float, not /);
    });

    it('declares depth as texture_2d<f32> read only by textureLoad, so it binds as unfilterable-float', () => {
        expect(CAMERA_MOTION_SHADER).toMatch(/@binding\(1\) var depthTex : texture_2d<f32>;/);
        expect(CAMERA_MOTION_SHADER).not.toMatch(/texture_depth|sampler|textureSample/);
        expect([...CAMERA_MOTION_SHADER.matchAll(/\bdepthTex\b/g)]).toHaveLength(2);
        expect(CAMERA_MOTION_SHADER).toMatch(/let d = textureLoad\(depthTex, pixel, 0\)\.r;/);
    });

    it('binds through an explicit unfilterable-float layout, with the depth aspect of a depth-stencil texture', async () => {
        vi.stubGlobal('GPUBufferUsage', { UNIFORM: 0, COPY_DST: 0 });
        vi.stubGlobal('GPUTextureUsage', { TEXTURE_BINDING: 0, STORAGE_BINDING: 0, COPY_SRC: 0 });
        vi.stubGlobal('GPUShaderStage', { COMPUTE: 4 });
        const { device, encoder, layouts, bindGroups } = recordingDevice();
        const fromDepth = new MotionFromDepth(device);
        await fromDepth.init();
        expect(layouts).toHaveLength(1);
        expect(layouts[0].entries).toContainEqual({ binding: 1, visibility: 4, texture: { sampleType: 'unfilterable-float' } });
        fromDepth.configure(4, 4);

        for (const [format, aspect] of [
            ['depth32float', 'all'],
            ['depth24plus-stencil8', 'depth-only'],
            ['r32float', 'all'],
            ['r16float', 'all'],
        ] as const) {
            const depth = hostDepth(format);
            fromDepth.encode(encoder, depth.texture, MATRICES);
            expect(depth.views).toEqual([{ aspect, baseMipLevel: 0, mipLevelCount: 1 }]);
            expect(bindGroups.at(-1)?.layout).toBe(fromDepth['_layout']);
        }
    });

    it('refuses an unreadable format before it touches the frame state', async () => {
        vi.stubGlobal('GPUBufferUsage', { UNIFORM: 0, COPY_DST: 0 });
        vi.stubGlobal('GPUTextureUsage', { TEXTURE_BINDING: 0, STORAGE_BINDING: 0, COPY_SRC: 0 });
        vi.stubGlobal('GPUShaderStage', { COMPUTE: 4 });
        const { device, encoder, writes } = recordingDevice();
        const fromDepth = new MotionFromDepth(device);
        await fromDepth.init();
        fromDepth.configure(4, 4);
        expect(() => fromDepth.encode(encoder, hostDepth('rgba16float').texture, MATRICES)).toThrow(/not rgba16float/);
        expect(writes).toHaveLength(0);
    });
});
