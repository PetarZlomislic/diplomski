"""What each compute service has left right now, and the flavors a job could run on.

Every number here comes from scripts/plan.py or scripts/submit.py, so the dashboard and
`submit.py auto` always agree. These functions block on network and subprocess calls, so they
are plain `def`: FastAPI runs them in a worker thread instead of on the event loop.
"""
import os
import re
import shutil
import subprocess

from .bridge import plan, submit
from .models import ComputeStatus, HardwareOption, ServiceStatus


def hf_service() -> tuple[ServiceStatus, list[HardwareOption]]:
    """HF Jobs: whether the account can run jobs, and every single-device flavor's live price."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return ServiceStatus(service="hf", available=False,
                             reason="huggingface-hub not installed"), []

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if why := submit.hf_unusable(api):
        return ServiceStatus(service="hf", available=False, reason=why, balance_known=False), []

    # The Hub exposes no credit balance; a submit either runs or is refused with 402.
    status = ServiceStatus(
        service="hf", available=True, balance_known=False,
        note="The Hub does not expose the credit balance; a job is refused with 402 once it "
             "runs out.")
    try:
        hardware = [HardwareOption(name=o.name, service="hf", price_per_hour=o.price_h,
                                   vcpu=o.vcpu, gpu=o.gpu, disk_gb=o.disk_gb, ram_gb=o.ram_gb)
                    for o in plan.hf_options(api)]
    except Exception as e:  # a rate limit must not blank the whole card
        status.note = f"Could not list flavors ({type(e).__name__})."
        hardware = []
    return status, sorted(hardware, key=lambda h: h.price_per_hour)


def kaggle_service() -> tuple[ServiceStatus, list[HardwareOption]]:
    """Kaggle: GPU hours left on the weekly quota, and whether the kernel is free."""
    kernel = os.environ.get("KAGGLE_KERNEL")
    option = plan.kaggle_option()
    hardware = [HardwareOption(name="kaggle", service="kaggle", price_per_hour=option.price_h,
                               vcpu=option.vcpu, gpu=option.gpu, disk_gb=option.disk_gb,
                               ram_gb=option.ram_gb)]

    def unavailable(reason: str) -> tuple[ServiceStatus, list[HardwareOption]]:
        return ServiceStatus(service="kaggle", available=False, reason=reason,
                             session_cap_h=plan.KAGGLE["gpu_h"]), hardware

    if not shutil.which("kaggle"):
        return unavailable("kaggle CLI not found (uv tool install kaggle)")
    if not kernel:
        return unavailable("KAGGLE_KERNEL not set")

    quota, err = submit.gpu_quota(retries=1)  # a dashboard refresh must not hang on retries
    if quota is None:
        return unavailable(f"cannot read the GPU quota (`kaggle quota`: {err})")

    hours_left = float(quota["remaining"].rstrip("h"))
    status = ServiceStatus(service="kaggle", available=hours_left > 0,
                           hours_left=hours_left, refreshes_at=quota.get("refreshAt"),
                           session_cap_h=plan.KAGGLE["gpu_h"])
    if hours_left <= 0:
        status.reason = "weekly GPU quota used up"
        return status, hardware

    # A push replaces whatever the kernel is running, so a busy kernel blocks a new job.
    try:
        res = subprocess.run(["kaggle", "kernels", "status", kernel], capture_output=True,
                             text=True, timeout=60, env=os.environ | {"PYTHONUTF8": "1"})
        if re.search(r"running|queued", res.stdout, re.IGNORECASE):
            status.available = False
            status.reason = f"{kernel} is still running (a push would replace it)"
    except (subprocess.TimeoutExpired, OSError):
        status.note = "could not check whether the kernel is busy"
    return status, hardware


def compute_status() -> ComputeStatus:
    """Both services, each failing independently so one outage still shows the other."""
    services, hardware = [], []
    for probe in (kaggle_service, hf_service):
        try:
            status, hw = probe()
        except Exception as e:
            name = probe.__name__.split("_")[0]
            status, hw = ServiceStatus(service=name, available=False,
                                       reason=f"{type(e).__name__}: {e}"[:160]), []
        services.append(status)
        hardware += hw
    return ComputeStatus(services=services, hardware=hardware)
