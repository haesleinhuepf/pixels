import { POINTWISE, adjustImage, processImage, warpImage } from './processing.js';

// Geometric transforms (fisheye, warp).
const shader = `
struct Params { width: u32, height: u32, effect: u32, padding: u32, strength: f32, start_x: f32, start_y: f32, delta_x: f32, delta_y: f32, radius: f32 }
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> destination: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn channel(pixel: u32, c: u32) -> f32 { return f32((pixel >> (c * 8u)) & 255u); }
fn pixel(x: i32, y: i32) -> u32 {
  let px = clamp(x, 0, i32(params.width) - 1);
  let py = clamp(y, 0, i32(params.height) - 1);
  return source[u32(py) * params.width + u32(px)];
}
fn sample(x: f32, y: f32, c: u32) -> f32 {
  let sx = clamp(x, 0.0, f32(params.width - 1u));
  let sy = clamp(y, 0.0, f32(params.height - 1u));
  let x0 = i32(floor(sx)); let y0 = i32(floor(sy));
  let x1 = min(x0 + 1, i32(params.width) - 1); let y1 = min(y0 + 1, i32(params.height) - 1);
  let fx = sx - f32(x0); let fy = sy - f32(y0);
  let a = mix(channel(pixel(x0,y0),c), channel(pixel(x1,y0),c), fx);
  let b = mix(channel(pixel(x0,y1),c), channel(pixel(x1,y1),c), fx);
  return mix(a,b,fy);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  let count = params.width * params.height;
  if (index >= count) { return; }
  let x = i32(index % params.width); let y = i32(index / params.width);
  let center = source[index];
  var color = vec3<f32>(channel(center,0u), channel(center,1u), channel(center,2u));
  {
    var sx = f32(x); var sy = f32(y);
    if (params.effect == 7u) {
      let cx = (f32(params.width) - 1.0) / 2.0; let cy = (f32(params.height) - 1.0) / 2.0;
      let nx = (f32(x) - cx) / (f32(params.width) / 2.0);
      let ny = (f32(y) - cy) / (f32(params.height) / 2.0);
      let r = min(1.0, length(vec2<f32>(nx,ny)));
      let scale = 1.0 - params.strength * 0.7 * pow(1.0 - r, 2.0);
      sx = cx + (f32(x) - cx) * scale; sy = cy + (f32(y) - cy) * scale;
    } else {
      let distance = distance(vec2<f32>(f32(x), f32(y)), vec2<f32>(params.start_x, params.start_y));
      let influence = pow(max(0.0, 1.0 - distance / params.radius), 2.0);
      sx -= params.delta_x * influence;
      sy -= params.delta_y * influence;
    }
    color = vec3<f32>(sample(sx,sy,0u),sample(sx,sy,1u),sample(sx,sy,2u));
  }
  let rgb = vec3<u32>(round(clamp(color,vec3<f32>(0.0),vec3<f32>(255.0))));
  destination[index] = rgb.x | (rgb.y << 8u) | (rgb.z << 16u) | (center & 0xff000000u);
}
`;

let devicePromise, pipelinePromise;
const effects = { fisheye: 7, warp: 8 };

// Neighbourhood filters, run as a sequence of passes. Modes:
// 0 box / 1 gaussian / 2 min / 3 max: 1D pass along `axis` (separable, square window);
// 4 median over a (2r+1)² window (r <= 5); 5 top-hat: original - source; 6 edge blur: radial blend of original and source.
const filterShader = `
struct Params { width: u32, height: u32, mode: u32, radius: i32, sigma: f32, strength: f32, axis: u32, padding: u32 }
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read> original: array<u32>;
@group(0) @binding(2) var<storage, read_write> destination: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn unpack(p: u32) -> vec3<f32> { return vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u)); }
fn at(x: i32, y: i32) -> u32 {
  let px = clamp(x, 0, i32(params.width) - 1);
  let py = clamp(y, 0, i32(params.height) - 1);
  return source[u32(py) * params.width + u32(px)];
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= params.width * params.height) { return; }
  let x = i32(index % params.width); let y = i32(index / params.width);
  let r = params.radius;
  var color: vec3<f32>;
  if (params.mode <= 3u) {
    let direction = select(vec2<i32>(0, 1), vec2<i32>(1, 0), params.axis == 0u);
    var sum = vec3<f32>(0.0); var total = 0.0;
    var low = vec3<f32>(255.0); var high = vec3<f32>(0.0);
    for (var k = -r; k <= r; k++) {
      let value = unpack(at(x + k * direction.x, y + k * direction.y));
      let weight = select(1.0, exp(-f32(k * k) / (2.0 * params.sigma * params.sigma)), params.mode == 1u);
      sum += value * weight; total += weight;
      low = min(low, value); high = max(high, value);
    }
    color = select(select(sum / total, low, params.mode == 2u), high, params.mode == 3u);
  } else if (params.mode == 4u) {
    var values: array<u32, 121>;
    var n = 0u;
    for (var dy = -r; dy <= r; dy++) { for (var dx = -r; dx <= r; dx++) { values[n] = at(x + dx, y + dy); n++; } }
    let needed = vec3<u32>((n + 1u) / 2u);
    var lo = vec3<u32>(0u); var hi = vec3<u32>(255u);
    for (var iteration = 0; iteration < 8; iteration++) {
      let mid = (lo + hi) / 2u;
      var count = vec3<u32>(0u);
      for (var i = 0u; i < n; i++) { count += select(vec3<u32>(0u), vec3<u32>(1u), vec3<u32>(unpack(values[i])) <= mid); }
      let enough = count >= needed;
      hi = select(hi, mid, enough); lo = select(mid + 1u, lo, enough);
    }
    color = vec3<f32>(lo);
  } else if (params.mode == 5u) {
    color = max(vec3<f32>(0.0), unpack(original[index]) - unpack(source[index]));
  } else {
    let radius = length(vec2<f32>((f32(x)-f32(params.width)/2.0)/(f32(params.width)/2.0),(f32(y)-f32(params.height)/2.0)/(f32(params.height)/2.0)));
    color = mix(unpack(original[index]), unpack(source[index]), clamp((radius - 0.35) / 0.55, 0.0, 1.0));
  }
  let rgb = vec3<u32>(round(clamp(color, vec3<f32>(0.0), vec3<f32>(255.0))));
  destination[index] = rgb.x | (rgb.y << 8u) | (rgb.z << 16u) | (original[index] & 0xff000000u);
}
`;
const FILTER_MODES = { mean: 0, gaussian: 1, min: 2, max: 3, median: 4 };
let filterPipelinePromise;

// Passes as [mode, radius, sigma, axis, source, destination]; buffers: 0 original, 1 and 2 scratch.
function filterPasses(effect, amount) {
  const separable = (mode, radius, sigma, from, to) => [[mode, radius, sigma, 0, from, to], [mode, radius, sigma, 1, to, from === 0 ? 2 : from]];
  if (effect === 'median') return [[4, Math.min(5, amount), 0, 0, 0, 1]];
  if (effect === 'tophat') return [...separable(2, amount, 0, 0, 1), ...separable(3, amount, 0, 2, 1), [5, 0, 0, 0, 2, 1]];
  if (effect === 'edgeblur') return [...separable(1, amount, amount / 3, 0, 1), [6, 0, 0, 0, 2, 1]];
  if (effect === 'gaussian') return separable(1, Math.ceil(3 * amount), amount, 0, 1);
  return separable(FILTER_MODES[effect], amount, 0, 0, 1);
}

async function runFilter(image, effect, amount) {
  const device = await getDevice();
  if (!device) return null;
  const count = image.width * image.height;
  const passes = filterPasses(effect, amount);
  const buffers = [0, 1, 2].map(() => device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }));
  const readback = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const uniforms = [];
  try {
    device.queue.writeBuffer(buffers[0], 0, new Uint32Array(image.data.buffer, image.data.byteOffset, count));
    if (!filterPipelinePromise) {
      const module = device.createShaderModule({ code: filterShader });
      filterPipelinePromise = device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
        .catch(error => { filterPipelinePromise = null; throw error; });
    }
    const pipeline = await filterPipelinePromise;
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    for (const [mode, radius, sigma, axis, from, to] of passes) {
      const params = new ArrayBuffer(32), view = new DataView(params);
      view.setUint32(0, image.width, true); view.setUint32(4, image.height, true);
      view.setUint32(8, mode, true); view.setInt32(12, radius, true);
      view.setFloat32(16, sigma, true); view.setFloat32(20, amount, true);
      view.setUint32(24, axis, true); view.setUint32(28, 0, true);
      const uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      uniforms.push(uniform);
      device.queue.writeBuffer(uniform, 0, params);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: buffers[from] } }, { binding: 1, resource: { buffer: buffers[0] } },
        { binding: 2, resource: { buffer: buffers[to] } }, { binding: 3, resource: { buffer: uniform } }
      ] }));
      pass.dispatchWorkgroups(Math.ceil(count / 64));
    }
    pass.end();
    encoder.copyBufferToBuffer(buffers[passes.at(-1)[5]], 0, readback, 0, count * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8ClampedArray(readback.getMappedRange().slice(0));
    readback.unmap();
    return new ImageData(bytes, image.width, image.height);
  } finally { buffers.forEach(b => b.destroy()); readback.destroy(); uniforms.forEach(u => u.destroy()); }
}

async function getDevice() {
  if (!navigator.gpu) return null;
  if (!devicePromise) devicePromise = navigator.gpu.requestAdapter().then(adapter => adapter?.requestDevice() ?? null);
  return devicePromise;
}

async function run(image, effect, strength, start = { x: 0, y: 0 }, end = start, radius = Math.max(image.width, image.height) * 0.2) {
  const device = await getDevice();
  if (!device) return null;
  const count = image.width * image.height;
  const input = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const output = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const params = new ArrayBuffer(40), view = new DataView(params);
  view.setUint32(0, image.width, true); view.setUint32(4, image.height, true);
  view.setUint32(8, effects[effect], true); view.setUint32(12, 0, true);
  view.setFloat32(16, strength, true);
  view.setFloat32(20, end.x, true); view.setFloat32(24, end.y, true);
  view.setFloat32(28, end.x - start.x, true); view.setFloat32(32, end.y - start.y, true);
  view.setFloat32(36, radius, true);
  const uniform = device.createBuffer({ size: 40, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  try {
    device.queue.writeBuffer(input, 0, new Uint32Array(image.data.buffer, image.data.byteOffset, count));
    device.queue.writeBuffer(uniform, 0, params);
    if (!pipelinePromise) {
      const module = device.createShaderModule({ code: shader });
      pipelinePromise = device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
        .catch(error => { pipelinePromise = null; throw error; });
    }
    const pipeline = await pipelinePromise;
    const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }, { binding: 2, resource: { buffer: uniform } }
    ] });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(Math.ceil(count / 64)); pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, count * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8ClampedArray(readback.getMappedRange().slice(0));
    readback.unmap();
    return new ImageData(bytes, image.width, image.height);
  } finally { input.destroy(); output.destroy(); readback.destroy(); uniform.destroy(); }
}

// amount: radius in pixels (sigma for gaussian) for neighbourhood filters and edge blur; 0..1 for fisheye;
// raw slider value for pointwise adjustments.
export async function processImageGPU(image, effect, amount) {
  if (POINTWISE.has(effect)) return adjustImage(image, effect, amount);
  const noop = effect !== 'fisheye' && effect !== 'tophat' && amount <= 0;
  if (noop) return new ImageData(new Uint8ClampedArray(image.data), image.width, image.height);
  try {
    const result = effect === 'fisheye' ? await run(image, effect, amount) : await runFilter(image, effect, amount);
    if (result) return result;
  } catch { /* use CPU fallback */ }
  return processImage(image, effect, amount);
}

export async function warpImageGPU(image, start, end, radius) {
  try {
    if (!navigator.gpu) return warpImage(image, start, end, radius);
    const device = await getDevice();
    if (!device) return warpImage(image, start, end, radius);
    return await run(image, 'warp', 1, start, end, radius);
  } catch { return warpImage(image, start, end, radius); }
}
