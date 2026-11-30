import { BoxGeometry, Matrix4, Mesh, MeshBasicMaterial, MeshStandardNodeMaterial, PerspectiveCamera } from 'three/webgpu';
import { describe, expect, it } from 'vitest';

import * as three from '../src/three/index.js';
import { MotionOracle, ORACLE_OUTPUT } from '../src/three/MotionOracle.js';
import { COMPARE_OBJECTS } from '../src/webgpu/shaders/motionCompare.js';

const mesh = () => new Mesh(new BoxGeometry(), new MeshStandardNodeMaterial());

function cameraAt(x: number) {
    const camera = new PerspectiveCamera(50, 16 / 9, 0.1, 100);
    camera.position.set(x, 1, 5);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);
    const viewProjection = new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    return { viewProjection, view: camera.matrixWorldInverse.clone() };
}

/** The previous model matrix the oracle holds for its `index`-th instrumented mesh. */
const previousModel = (oracle: MotionOracle, index: number) => (oracle as unknown as { _tracked: { previous: { value: Matrix4 } }[] })._tracked[index].previous.value;

describe('MotionOracle', () => {
    it('is exported from /three with the upstream table', () => {
        expect(three.MotionOracle).toBe(MotionOracle);
        expect(three.ORACLE_OUTPUT).toBe('oracle');
        expect(three.threeHandles('projection', 187)).toBe(true);
        expect(three.UPSTREAM.positionNode.requirement).toBe('R6');
        expect(three.THREE_REVISION).toBeGreaterThanOrEqual(186);
    });

    it('writes its MRT output on the material of each instrumented mesh', () => {
        const oracle = new MotionOracle();
        const box = mesh();
        oracle.instrument(box, 1);
        const mrtNode = (box.material as MeshStandardNodeMaterial).mrtNode as unknown as { outputNodes: Record<string, unknown> };
        expect(Object.keys(mrtNode.outputNodes)).toEqual([ORACLE_OUTPUT]);
        expect(oracle.staticNode).toBeTruthy();
    });

    it('refuses ids the comparison cannot hold, shared materials and non-node materials', () => {
        const oracle = new MotionOracle();
        for (const id of [0, COMPARE_OBJECTS, -1, 1.5]) expect(() => oracle.instrument(mesh(), id)).toThrow(/object id must be an integer from 1 to 7/);
        const shared = new MeshStandardNodeMaterial();
        oracle.instrument(new Mesh(new BoxGeometry(), shared), 1);
        expect(() => oracle.instrument(new Mesh(new BoxGeometry(), shared), 2)).toThrow(/its own material/);
        expect(() => oracle.instrument(new Mesh(new BoxGeometry(), new MeshBasicMaterial()), 3)).toThrow(/single node material/);
    });

    it('rolls camera, object and time history once per frame, with no previous position on the first frame', () => {
        const oracle = new MotionOracle();
        const box = mesh();
        oracle.instrument(box, 1);
        const first = cameraAt(0);
        box.position.set(0, 0, 0);
        box.updateMatrixWorld(true);
        oracle.beginFrame(first.viewProjection, 1, first.view);
        // First frame: previous = current, flagged unknown.
        expect(oracle.known.value).toBe(0);
        expect(oracle.previousViewProjection.value.equals(first.viewProjection)).toBe(true);
        expect(previousModel(oracle, 0).equals(box.matrixWorld)).toBe(true);
        expect(oracle.previousTime.value).toBe(1);

        const firstModel = box.matrixWorld.clone();
        const second = cameraAt(0.5);
        box.position.set(0.25, 0, 0);
        box.updateMatrixWorld(true);
        oracle.beginFrame(second.viewProjection, 1.5, second.view);
        expect(oracle.known.value).toBe(1);
        expect(oracle.viewProjection.value.equals(second.viewProjection)).toBe(true);
        expect(oracle.previousViewProjection.value.equals(first.viewProjection)).toBe(true);
        expect(oracle.previousView.value.equals(first.view)).toBe(true);
        expect(previousModel(oracle, 0).equals(firstModel)).toBe(true);
        expect([oracle.previousTime.value, oracle.time.value]).toEqual([1, 1.5]);

        // After a reset the next frame starts over.
        oracle.reset();
        oracle.beginFrame(second.viewProjection, 2, second.view);
        expect(oracle.known.value).toBe(0);
        expect(oracle.previousViewProjection.value.equals(second.viewProjection)).toBe(true);
        expect(previousModel(oracle, 0).equals(box.matrixWorld)).toBe(true);
        expect(oracle.previousTime.value).toBe(2);
    });
});
