#!/usr/bin/env node
/**
 * Depth input formats check: drives lab/depth-formats.html over CDP. The same
 * rasterized frames go through `MotionFromDepth` and `CutDetector` once with a
 * depth-format texture and once with a one-channel float colour texture
 * holding the same values (depth16unorm, depth24plus, depth24plus-stencil8,
 * depth32float and, where the device has it, depth32float-stencil8 against
 * r32float; r16float against depth32float), and every product is compared
 * byte for byte.
 *
 * Usage: node scripts/check-depth-formats.mjs [--width 1280] [--height 720]
 *   [--url http://127.0.0.1:5611] [--port 9415] [--adapter swiftshader]
 *
 * Fails (exit 1) unless, for every case and frame, the motion, the linear
 * depth, the cut verdict and the cut flag are equal byte for byte, and the
 * frames are what they claim: a first frame (reset), a small camera move (no
 * cut, sky and surface both present, motion over a pixel), and a jump (a cut).
 *
 * Writes results/depth-formats/depth-formats.json (gitignored).
 */
import { spawn } from 'node:child_process';
import { openSync } from 'node:fs';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { browserExecutable } from './lib/browser-executable.mjs';
import { CDP } from './lib/cdp-client.mjs';
import { parseCliOrExit } from './lib/cli-flags.mjs';
import { DEFAULT_BENCH_URL, parsePort, removeTempDirectory, resolveServerUrl, spawnVite, stopChild, waitForUrl } from './lib/local-processes.mjs';

const USAGE = `Usage: node scripts/check-depth-formats.mjs [options]
  --width <px> --height <px>   frame size (default 1280x720)
  --url <origin>         lab origin (default ${DEFAULT_BENCH_URL}); started if nothing answers
  --port <n>             Chrome DevTools port (default 9415)
  --adapter swiftshader  software WebGPU (no GPU)
Writes results/depth-formats/.`;
const cli = parseCliOrExit(process.argv.slice(2), ['width', 'height', 'url', 'port', 'adapter'], USAGE);
const width = Number(cli.width ?? 1280);
const height = Number(cli.height ?? 720);
const server = resolveServerUrl(cli.url, DEFAULT_BENCH_URL);
const port = parsePort(cli.port, '--port') ?? 9415;
const OUTPUT = resolve(import.meta.dirname, '..', 'results', 'depth-formats');

/** The small move (frame 1) must leave both surface and sky in view, and move more than a pixel. */
const SURFACE_RANGE = [0.2, 0.98];
const MIN_MOTION_PX = 1;

async function main() {
    let vite = null;
    let chrome = null;
    let profile = null;
    let client = null;
    const failures = [];
    try {
        await mkdir(OUTPUT, { recursive: true });
        try {
            await waitForUrl(server.origin, { attempts: 1 });
        } catch {
            vite = spawnVite('lab/vite.config.ts', server);
            await waitForUrl(server.origin, { child: vite });
        }
        profile = await mkdtemp(join(tmpdir(), 'motion-depth-formats-'));
        chrome = spawn(
            browserExecutable(),
            [
                '--headless=new',
                '--enable-unsafe-webgpu',
                `--remote-debugging-port=${port}`,
                `--user-data-dir=${profile}`,
                ...(cli.adapter === 'swiftshader' ? ['--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader', '--enable-features=Vulkan'] : []),
                ...(process.env.CI ? ['--no-sandbox'] : []),
                ...(process.env.CHROME_FLAGS ?? '').split(' ').filter(Boolean),
                'about:blank',
            ],
            { stdio: ['ignore', 'ignore', openSync(join(OUTPUT, 'chrome.log'), 'w')] },
        );
        const cdpBase = `http://127.0.0.1:${port}`;
        await waitForUrl(`${cdpBase}/json/version`);
        const created = await fetch(`${cdpBase}/json/new?about:blank`, { method: 'PUT' }).then((response) => response.json());
        client = await CDP.connect(created.webSocketDebuggerUrl);
        await Promise.all([client.send('Page.enable'), client.send('Runtime.enable'), client.send('Log.enable')]);
        await client.send('Page.navigate', { url: `${server.origin}/depth-formats.html` });
        for (let attempt = 0; ; attempt++) {
            if ((await client.evaluate('window.__depthFormatsLab?.ready === true')) === true) break;
            if (attempt > 600) throw new Error(`Timed out waiting for the depth formats lab.\n${logs(client).join('\n')}`);
            await new Promise((resolveWait) => setTimeout(resolveWait, 100));
        }
        const adapter = await client.evaluate('window.__depthFormatsLab.adapter');
        const formats = await client.evaluate('window.__depthFormatsLab.formats');
        console.log(`adapter: ${[adapter.vendor, adapter.architecture, adapter.device, adapter.description].filter(Boolean).join(' / ') || 'unknown'}`);
        console.log(`MotionFromDepth + CutDetector, ${width}×${height}, frames: first, small move, jump`);

        const cases = [];
        for (const format of formats) {
            const expression = `window.__depthFormatsLab.run(${JSON.stringify({ format, width, height })})`;
            const response = await client.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, 2 * 60 * 1000);
            if (response.exceptionDetails) {
                const error = response.exceptionDetails.exception?.description ?? response.exceptionDetails.text;
                failures.push(`${format}: ${error}`);
                cases.push({ format, error });
                console.log(`  ${format.padEnd(22)} fails: ${error.split('\n')[0].slice(0, 120)}`);
                continue;
            }
            const result = response.result.value;
            cases.push(result);
            const name = `${result.reference} vs ${result.candidate}`;
            if (!result.inputsEqual) failures.push(`${name}: the two inputs don't hold the same depth values`);
            const columns = result.frames.map((frame, index) => {
                const equal = frame.motionEqual && frame.linearDepthEqual && frame.cutEqual && frame.flagEqual;
                if (!frame.motionEqual) failures.push(`${name}, frame ${index}: motion differs on ${frame.motionDiffering} texels`);
                if (!frame.linearDepthEqual) failures.push(`${name}, frame ${index}: linear depth differs on ${frame.linearDepthDiffering} texels`);
                if (!frame.cutEqual) failures.push(`${name}, frame ${index}: cut verdicts differ (${JSON.stringify(frame.reference)} vs ${JSON.stringify(frame.candidate)})`);
                if (!frame.flagEqual) failures.push(`${name}, frame ${index}: cut flags differ`);
                const verdict = frame.reference;
                const detail = !verdict.hasPrevious
                    ? 'reset'
                    : `cut ${verdict.cut ? 'yes' : 'no'}, ${(verdict.share * 100).toFixed(1)} % inconsistent${index === 1 ? `, surface ${(verdict.surface * 100).toFixed(0)} %, up to ${frame.maxMotionPx.toFixed(1)} px` : ''}`;
                return `${equal ? 'equal' : 'DIFF'} (${detail})`;
            });
            console.log(`  ${name.padEnd(36)} ${columns.join(' | ')}`);

            // The frames are what they claim, so equal products mean something.
            const [first, move, jump] = result.frames;
            if (!(first.reference.cut && !first.reference.hasPrevious)) failures.push(`${name}: the first frame isn't a reset`);
            if (move.reference.cut) failures.push(`${name}: the small move reads as a cut (share ${move.reference.share})`);
            if (!(move.reference.surface >= SURFACE_RANGE[0] && move.reference.surface <= SURFACE_RANGE[1]))
                failures.push(`${name}: the small move's surface share ${move.reference.surface} is outside ${SURFACE_RANGE.join('–')}`);
            if (!(move.flags['0'] > 0 && move.flags['2'] > 0)) failures.push(`${name}: the small move lacks sky (flag 0) or surface (flag 2): ${JSON.stringify(move.flags)}`);
            if (!(move.maxMotionPx > MIN_MOTION_PX)) failures.push(`${name}: the small move moves ${move.maxMotionPx} px at most`);
            if (!jump.reference.cut) failures.push(`${name}: the jump isn't a cut (share ${jump.reference.share})`);
        }

        await writeFile(join(OUTPUT, 'depth-formats.json'), `${JSON.stringify({ adapter, width, height, cases }, null, 2)}\n`);
        await writeFile(join(OUTPUT, 'browser-log.txt'), `${logs(client).join('\n')}\n`);
    } finally {
        client?.close();
        await stopChild(chrome);
        await removeTempDirectory(profile, 'Chrome profile');
        await stopChild(vite);
    }
    if (failures.length) {
        console.error(`\ndepth formats: ${failures.length} failed\n  ${failures.join('\n  ')}`);
        process.exitCode = 1;
    } else console.log('\ndepth formats: every product equal byte for byte');
    console.log(`\nartifacts: ${OUTPUT}`);
}

function logs(client) {
    return client.events
        .filter((event) => event.method === 'Log.entryAdded' || event.method === 'Runtime.exceptionThrown' || event.method === 'Runtime.consoleAPICalled')
        .map((event) => {
            if (event.method === 'Log.entryAdded') return `[${event.params.entry.level}] ${event.params.entry.text}`;
            if (event.method === 'Runtime.exceptionThrown') return `[exception] ${event.params.exceptionDetails.exception?.description ?? event.params.exceptionDetails.text}`;
            return `[console.${event.params.type}] ${event.params.args.map((arg) => arg.value ?? arg.description).join(' ')}`;
        });
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
