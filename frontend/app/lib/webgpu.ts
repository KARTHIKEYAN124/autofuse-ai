/// <reference types="@webgpu/types" />

export async function benchmarkGPU() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter !== false) {
    throw new Error("Hardware WebGPU is unavailable. Enable graphics acceleration in a supported browser or choose OpenMP.");
  }
  const device = await adapter.requestDevice();
  const count = 65536;
  const input = Float32Array.from({ length: count }, (_, i) => (i % 257 - 128) / 32);
  try {
    const source = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: input.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(source, 0, input);
    const shader = device.createShaderModule({ code: `
      @group(0) @binding(0) var<storage, read> x: array<f32>;
      @group(0) @binding(1) var<storage, read_write> y: array<f32>;
      @compute @workgroup_size(256)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        y[id.x] = max(0.0, (x[id.x] + 0.5) * 1.5);
      }` });
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: shader, entryPoint: "main" } });
    const bindings = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [source, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const samples: number[] = [];
    for (let run = 0; run < 6; run++) {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(count / 256);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, input.byteLength);
      const commands = encoder.finish();
      const start = performance.now();
      device.queue.submit([commands]);
      await readback.mapAsync(GPUMapMode.READ);
      if (run) samples.push(performance.now() - start);
      const values = new Float32Array(readback.getMappedRange());
      if (!values.every((v, i) => v === Math.max(0, (input[i] + 0.5) * 1.5))) {
        throw new Error("WebGPU output failed numerical validation.");
      }
      readback.unmap();
    }
    return { vendor: adapter.info.vendor || "GPU", median: samples.sort((a,b) => a-b)[2] };
  } finally {
    device.destroy();
  }
}
