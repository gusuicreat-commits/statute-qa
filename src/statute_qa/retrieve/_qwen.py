import os

LOCAL_IMPORT_ERROR = "本地向量检索需要 sentence-transformers 和 torch，请运行 uv sync --extra local"


def model_kwargs(gpu_memory_gb: float | None) -> dict[str, object]:
    # 禁用从 Hub 下载的算子。默认由 sentence-transformers 选择设备和模型精度。
    os.environ["USE_HUB_KERNELS"] = "NO"
    if gpu_memory_gb is None:
        return {}
    import psutil

    cpu_gb = psutil.virtual_memory().available / 2**30
    return {"device_map": "auto", "max_memory": {0: f"{gpu_memory_gb}GiB", "cpu": f"{cpu_gb:.0f}GiB"}}


def check_device_map(transformers_model: object) -> None:
    if "disk" in getattr(transformers_model, "hf_device_map", {}).values():
        raise RuntimeError("显卡和内存都放不下模型，有部分层落到了磁盘；请调大 --gpu-memory 或换更大内存的机器")
