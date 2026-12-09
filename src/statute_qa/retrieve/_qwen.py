import os

LOCAL_IMPORT_ERROR = "本地向量检索需要 sentence-transformers 和 torch，请运行 uv sync --extra local"


def config_precision(name: str, revision: str) -> str:
    try:
        from transformers import AutoConfig
    except ImportError as error:
        raise ImportError(LOCAL_IMPORT_ERROR) from error
    config = AutoConfig.from_pretrained(name, revision=revision)
    dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if dtype is None:
        raise ValueError(f"{name}@{revision} 的配置缺少模型精度")
    return str(dtype).removeprefix("torch.")


def check_precision(dtype: object, expected: str) -> None:
    actual = str(dtype).removeprefix("torch.")
    if actual != expected:
        raise RuntimeError(f"模型加载精度 {actual} 与配置精度 {expected} 不一致")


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
