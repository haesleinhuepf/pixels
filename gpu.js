import { POINTWISE, adjustImage, processImage, warpImage } from './processing.js';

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
fn minimum_at(x: i32, y: i32, c: u32) -> f32 {
  var value = 255.0;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) { value = min(value, channel(pixel(x + dx, y + dy), c)); } }
  return value;
}
fn filtered(x: i32, y: i32, c: u32, operation: u32) -> f32 {
  if (operation == 5u) {
    var value = 0.0;
    for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) { value = max(value, minimum_at(x + dx, y + dy, c)); } }
    return max(0.0, channel(pixel(x, y), c) - value);
  }
  var values: array<f32, 9>;
  var weights: array<f32, 9> = array<f32, 9>(1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0);
  var index = 0u;
  var sum = 0.0;
  var total = 0.0;
  var low = 255.0;
  var high = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let value = channel(pixel(x + dx, y + dy), c);
      values[index] = value;
      let weight = select(1.0, weights[index], operation == 2u || operation == 6u);
      sum += value * weight;
      total += weight;
      low = min(low, value);
      high = max(high, value);
      index++;
    }
  }
  if (operation == 1u) {
    for (var i = 0u; i < 9u; i++) { for (var j = i + 1u; j < 9u; j++) { if (values[j] < values[i]) { let t = values[i]; values[i] = values[j]; values[j] = t; } } }
    return values[4];
  }
  if (operation == 3u) { return low; }
  if (operation == 4u) { return high; }
  return sum / total;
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
  if (params.effect == 7u || params.effect == 8u) {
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
  } else {
    let radius = length(vec2<f32>((f32(x)-f32(params.width)/2.0)/(f32(params.width)/2.0),(f32(y)-f32(params.height)/2.0)/(f32(params.height)/2.0)));
    let blend = select(params.strength, params.strength * clamp((radius - 0.35) / 0.55, 0.0, 1.0), params.effect == 6u);
    for (var c = 0u; c < 3u; c++) { color[c] = mix(channel(center,c), filtered(x,y,c,params.effect), blend); }
  }
  let rgb = vec3<u32>(round(clamp(color,vec3<f32>(0.0),vec3<f32>(255.0))));
  destination[index] = rgb.x | (rgb.y << 8u) | (rgb.z << 16u) | (center & 0xff000000u);
}
`;

let devicePromise, pipelinePromise;
const effects = { mean: 0, median: 1, gaussian: 2, min: 3, max: 4, tophat: 5, edgeblur: 6, fisheye: 7, warp: 8 };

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

// strength: 0..1 for neighbourhood filters and fisheye; raw slider value for pointwise adjustments.
export async function processImageGPU(image, effect, strength) {
  if (POINTWISE.has(effect)) return adjustImage(image, effect, strength);
  try { const result = await run(image, effect, strength); if (result) return result; } catch { /* use CPU fallback */ }
  return processImage(image, effect, strength);
}

export async function warpImageGPU(image, start, end, radius) {
  try {
    if (!navigator.gpu) return warpImage(image, start, end, radius);
    const device = await getDevice();
    if (!device) return warpImage(image, start, end, radius);
    return await run(image, 'warp', 1, start, end, radius);
  } catch { return warpImage(image, start, end, radius); }
}
