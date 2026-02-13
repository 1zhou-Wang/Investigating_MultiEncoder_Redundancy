import pathlib

path = pathlib.Path("/mnt/petrelfs/wangyizhou1/MER/VLMEvalKit/inference_time/eagle_7b_x4.txt")

values = []
with path.open() as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        value = float(line.split()[0])  # drop the trailing "ms" if present
        values.append(value)

avg_ms = sum(values) / len(values)
print(f"Average inference time: {avg_ms:.3f} ms over {len(values)} runs")