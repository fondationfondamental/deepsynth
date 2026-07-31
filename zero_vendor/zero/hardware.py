"""Adapted from libzero 0.0.8 (Yura52/zero): GPU info reporting only."""

from typing import Any, Dict


def get_gpus_info() -> Dict[str, Any]:
    """Get information about GPU devices: driver version, memory, utilization.

    Requires `pynvml` (`pip install nvidia-ml-py` or `pip install pynvml`).
    Raises RuntimeError if pynvml/NVML isn't available (e.g. no NVIDIA GPU,
    such as on Apple Silicon / MPS).
    """
    try:
        import pynvml
    except ImportError as err:
        raise RuntimeError(
            "pynvml is not installed. Install it with `pip install nvidia-ml-py` "
            "to get GPU info, or skip this call if you're not on an NVIDIA GPU."
        ) from err

    try:
        pynvml.nvmlInit()
    except Exception as err:
        raise RuntimeError(
            "Failed to get information about GPU memory. "
            "Make sure NVIDIA drivers/NVML are available."
        ) from err

    n_devices = pynvml.nvmlDeviceGetCount()
    devices = []
    for device_id in range(n_devices):
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8")
        devices.append(
            {
                "name": name,
                "memory_total": memory_info.total,
                "memory_free": memory_info.free,
                "memory_used": memory_info.used,
                "utilization": pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
            }
        )

    driver = pynvml.nvmlSystemGetDriverVersion()
    if isinstance(driver, bytes):
        driver = driver.decode("utf-8")

    return {"driver": driver, "devices": devices}
