import * as THREE from 'three/webgpu';
import { float, modelWorldMatrix, mrt, positionLocal, select, uniform, vec4, vertexStage } from 'three/tsl';

import { COMPARE_OBJECTS, ORACLE_NO_PREVIOUS, ORACLE_VALID, oracleCode } from '../webgpu/shaders/motionCompare.js';

type Vec3Node = THREE.Node<'vec3'>;
const matrixUniform = () => uniform(new THREE.Matrix4());
type MatrixUniform = ReturnType<typeof matrixUniform>;

/** The MRT output the oracle writes: name the render target's oracle texture this. */
export const ORACLE_OUTPUT = 'oracle';

interface Tracked {
    readonly mesh: THREE.Mesh;
    readonly previous: MatrixUniform;
    readonly last: THREE.Matrix4;
    primed: boolean;
}

/**
 * The exact motion a three scene should report, from the scene's own state:
 * for the surface point under each pixel, where it was last frame. Rendered
 * as one more MRT output next to the motion under test, it is the reference
 * `MotionAnalyzer.encodeCompare` (`/webgpu`) scores that motion against, per
 * pixel and per object, in render pixels. This is how the lab audits three's
 * `velocity` (CONTRACT.md, "Conformance").
 *
 * It keeps its own history (unjittered camera matrices, one previous model
 * matrix per instrumented mesh, rolled by {@link beginFrame}), so none of
 * three's velocity bookkeeping can leak into it. What it knows by itself:
 *
 * - **Camera motion** of everything drawn.
 * - **Rigid object motion** (`matrixWorld`: translation, rotation, scale,
 *   parenting) of each {@link instrument}ed mesh.
 *
 * What it only knows if you tell it: **any deformation**. Skinning, morph
 * targets, `InstancedMesh` and `BatchedMesh` instance matrices, a
 * `positionNode`, `displacementMap`: pass `previousLocal`, last frame's local
 * position, evaluated from your scene's own math (last frame's bone, instance
 * or morph state, last frame's {@link time}). Without it a deforming mesh is
 * treated as rigid, so the oracle is wrong on it. Never build `previousLocal`
 * from three's own previous data (`positionPrevious`, previous instance
 * matrices): the audit would compare three with itself.
 *
 * Output (`oracle` MRT slot, rgba16float): `.xy` motion in three's `velocity`
 * convention, `.z` the marker (`ORACLE_VALID` / `ORACLE_NO_PREVIOUS`) and the
 * object id packed as `oracleCode(marker, id)`, `.w` the previous linear depth
 * (the contract's `.w`, 0 with no previous position). The first frame and the
 * one after {@link reset} have no previous position.
 *
 * ```ts
 * const oracle = new MotionOracle();
 * oracle.instrument(car, 1);                      // rigid: matrixWorld is enough
 * oracle.instrument(flag, 2, flagPositionAt(oracle.previousTime)); // deforming
 * renderer.setMRT(mrt({ output, velocity, [ORACLE_OUTPUT]: oracle.staticNode }));
 * // per frame, after matrices update, before rendering:
 * oracle.beginFrame(viewProjection, time, camera.matrixWorldInverse);
 * ```
 *
 * Limits: object ids 1 … `COMPARE_OBJECTS − 1` (0 is everything not
 * instrumented, assumed static); each instrumented mesh needs its own
 * material, and {@link instrument} replaces that material's `mrtNode`; the
 * comparison's sums hold up to 1920×1080.
 */
export class MotionOracle {
    /** This frame's unjittered view-projection. */
    readonly viewProjection = matrixUniform();
    /** Last frame's unjittered view-projection. */
    readonly previousViewProjection = matrixUniform();
    /** Last frame's view matrix (for the previous linear depth). */
    readonly previousView = matrixUniform();
    /** 1 once a previous frame exists, 0 on the first frame and after a reset. */
    readonly known = uniform(0);
    /** Scene time this frame and last frame (seconds), for `previousLocal` nodes of deformations. */
    readonly time = uniform(0);
    readonly previousTime = uniform(0);
    /** MRT entry for anything not instrumented: static world geometry, object id 0. */
    readonly staticNode: THREE.Node<'vec4'>;

    private readonly _tracked: Tracked[] = [];
    private readonly _materials = new WeakSet<THREE.Material>();
    private _primed = false;
    private readonly _view = new THREE.Matrix4();

    constructor() {
        this.staticNode = this._node(float(0), modelWorldMatrix, positionLocal);
    }

    /**
     * Gives a mesh its own oracle by setting its material's `mrtNode`. The
     * mesh must own its material: the oracle keeps one previous model matrix per material.
     * @param mesh - The mesh (a `SkinnedMesh`, `InstancedMesh` or `BatchedMesh` too, with `previousLocal`)
     * @param id - Object id in the comparison (1 … `COMPARE_OBJECTS − 1`; 0 is static world)
     * @param previousLocal - Last frame's local position, if the mesh deforms (default: rigid)
     */
    instrument(mesh: THREE.Mesh, id: number, previousLocal?: Vec3Node): void {
        if (!Number.isInteger(id) || id < 1 || id >= COMPARE_OBJECTS) throw new Error(`MotionOracle: object id must be an integer from 1 to ${COMPARE_OBJECTS - 1}, got ${id}.`);
        const material = mesh.material as THREE.NodeMaterial;
        if (Array.isArray(mesh.material) || !material?.isNodeMaterial) throw new Error('MotionOracle: the mesh needs a single node material.');
        if (this._materials.has(material)) throw new Error('MotionOracle: each instrumented mesh needs its own material.');
        this._materials.add(material);
        const previous = matrixUniform();
        material.mrtNode = mrt({ [ORACLE_OUTPUT]: this._node(float(id), previous, previousLocal ?? positionLocal) });
        this._tracked.push({ mesh, previous, last: new THREE.Matrix4(), primed: false });
    }

    /**
     * Rolls history: call once per frame, after the scene's matrices update
     * and before rendering.
     * @param viewProjection - This frame's unjittered view-projection
     * @param time - This frame's scene time (what {@link time} reads)
     * @param view - This frame's view matrix
     */
    beginFrame(viewProjection: THREE.Matrix4, time: number, view: THREE.Matrix4): void {
        this.known.value = this._primed ? 1 : 0;
        this.previousViewProjection.value.copy(this._primed ? this.viewProjection.value : viewProjection);
        this.viewProjection.value.copy(viewProjection);
        this.previousView.value.copy(this._primed ? this._view : view);
        this._view.copy(view);
        this.previousTime.value = this._primed ? this.time.value : time;
        this.time.value = time;
        this._primed = true;
        for (const tracked of this._tracked) {
            tracked.previous.value.copy(tracked.primed ? tracked.last : tracked.mesh.matrixWorld);
            tracked.last.copy(tracked.mesh.matrixWorld);
            tracked.primed = true;
        }
    }

    /** Forgets history: the next frame reports zero motion everywhere. */
    reset(): void {
        this._primed = false;
        for (const tracked of this._tracked) tracked.primed = false;
    }

    private _node(id: THREE.Node<'float'>, previousModel: THREE.Node<'mat4'>, previousLocal: Vec3Node): THREE.Node<'vec4'> {
        // Same evaluation as three's VelocityNode: clip positions per fragment
        // from interpolated local positions. The previous local position is
        // evaluated per vertex, as the current deformation is rasterized.
        const previousInterpolated = vertexStage(previousLocal);
        const current = this.viewProjection.mul(modelWorldMatrix).mul(vec4(positionLocal, 1));
        const previousWorld = previousModel.mul(vec4(previousInterpolated, 1));
        const previous = this.previousViewProjection.mul(previousWorld);
        const valid = previous.w.greaterThan(0).and(this.known.greaterThan(0.5));
        const motion = current.xy.div(current.w).sub(previous.xy.div(previous.w));
        const previousDepth = this.previousView.mul(previousWorld).z.negate();
        return vec4(
            select(valid, motion, motion.mul(0)),
            select(valid, float(oracleCode(ORACLE_VALID, 0)), float(oracleCode(ORACLE_NO_PREVIOUS, 0))).add(id),
            select(valid, previousDepth, float(0)),
        );
    }
}
