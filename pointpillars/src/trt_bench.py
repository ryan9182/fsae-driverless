import numpy as np
import torch
import tensorrt as trt

N_WARMUP, N_RUNS = 50, 500
logger = trt.Logger(trt.Logger.WARNING)


# TensorRT 11+ is strongly typed: precision comes from the ONNX graph, not a builder flag
def build(onnx_path):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise SystemExit(f"ONNX parse failed: {onnx_path}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise SystemExit(f"Engine build failed: {onnx_path}")
    return trt.Runtime(logger).deserialize_cuda_engine(plan)


def bench(engine):
    ctx = engine.create_execution_context()
    stream = torch.cuda.Stream()
    bufs = []   # keep references so the buffers stay alive
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        dtype = torch.float16 if engine.get_tensor_dtype(name) == trt.DataType.HALF else torch.float32
        t = torch.randn(shape, dtype=dtype, device="cuda")   # dense convs: timing doesn't depend on values
        bufs.append(t)
        ctx.set_tensor_address(name, t.data_ptr())

    for _ in range(N_WARMUP):
        ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    ms = []
    for _ in range(N_RUNS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(stream)
        ctx.execute_async_v3(stream.cuda_stream)
        e.record(stream)
        e.synchronize()
        ms.append(s.elapsed_time(e))
    ms = np.asarray(ms)
    return f"median {np.median(ms):6.2f} ms | p95 {np.percentile(ms, 95):6.2f} ms | mean {ms.mean():6.2f} ms"


print(f"GPU: {torch.cuda.get_device_name(0)} | TensorRT {trt.__version__} | batch 1 | {N_RUNS} runs")
print(f"TensorRT FP32 inference: {bench(build('pointpillars.onnx'))}")
print(f"TensorRT FP16 inference: {bench(build('pointpillars_fp16.onnx'))}")
