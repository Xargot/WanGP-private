import gradio as gr
import threading
import atexit
from pathlib import Path
import psutil


class GpuBackend:
    """Base class for GPU stat providers."""
    def query(self, device=None):
        """Returns (gpu_percent, vram_used_bytes, vram_total_bytes)."""
        raise NotImplementedError


class NvmlBackend(GpuBackend):
    def __init__(self):
        import pynvml
        import torch
        pynvml.nvmlInit()
        self._nvml = pynvml
        # NVML numbers every card of the machine, whatever CUDA_VISIBLE_DEVICES selects: the card WanGP runs on is found by its UUID
        self._handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}")

    def devices(self):
        nvml = self._nvml
        for index in range(nvml.nvmlDeviceGetCount()):
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                name = nvml.nvmlDeviceGetName(handle)
            except nvml.NVMLError:
                continue  # One inaccessible device must not hide the rest.
            yield name.decode(errors="replace") if isinstance(name, bytes) else name, handle

    def query(self, device=None):
        handle = self._handle if device is None else device
        util = self._nvml.nvmlDeviceGetUtilizationRates(handle)
        mem = self._nvml.nvmlDeviceGetMemoryInfo(handle)
        return util.gpu, mem.used, mem.total


class AmdsmiBackend(GpuBackend):
    def __init__(self):
        import amdsmi
        amdsmi.amdsmi_init()
        devices = amdsmi.amdsmi_get_processor_handles()
        if not devices:
            raise RuntimeError("No AMD GPU found via amdsmi")
        self._amdsmi = amdsmi
        self._handle = devices[0]

    def devices(self):
        for index, device in enumerate(self._amdsmi.amdsmi_get_processor_handles()):
            try:
                name = self._amdsmi.amdsmi_get_gpu_asic_info(device).get("market_name")
            except Exception:
                name = None
            yield name or f"AMD GPU {index + 1}", device

    def query(self, device=None):
        a = self._amdsmi
        handle = self._handle if device is None else device
        busy = a.amdsmi_get_gpu_activity(handle)
        gpu_percent = busy.get("gfx_activity", 0) or 0
        vram_info = a.amdsmi_get_gpu_vram_usage(handle)
        vram_used = (vram_info.get("vram_used") or 0) * 2**20
        vram_total = (vram_info.get("vram_total") or 0) * 2**20
        return gpu_percent, vram_used, vram_total


class SysfsBackend(GpuBackend):
    """Linux sysfs fallback for AMD GPUs."""
    def __init__(self):
        first = next(self.devices(), None)
        if first is None:
            raise RuntimeError("No AMD sysfs GPU found")
        _, self._device = first

    def devices(self):
        drm = Path("/sys/class/drm")
        for card in sorted(drm.glob("card[0-9]*")):
            device = card / "device"
            if not (device / "gpu_busy_percent").is_file() or (device / "vendor").read_text().strip() != "0x1002":
                continue
            product = device / "product_name"
            yield product.read_text().strip() if product.is_file() else f"AMD GPU ({card.name})", device

    def query(self, device=None):
        d = self._device if device is None else device
        gpu_pct = int((d / "gpu_busy_percent").read_text().strip())
        used = int((d / "mem_info_vram_used").read_text().strip())
        total = int((d / "mem_info_vram_total").read_text().strip())
        return gpu_pct, used, total


def init_gpu_backend():
    """Try backends in order: NVML (NVIDIA), sysfs (AMD, safe), amdsmi (AMD, native)."""
    backends = [
        ("NVML", NvmlBackend),
        ("sysfs", SysfsBackend),
        ("amdsmi", AmdsmiBackend),
    ]
    for name, cls in backends:
        try:
            instance = cls()
            instance.query()
            print(f"GPU backend: {name}")
            return instance
        except Exception:
            continue
    print("Warning: No supported GPU backend found. GPU stats will not be available.")
    return None


gpu_backend = init_gpu_backend()


def hardware_stats():
    """Read host CPU and memory usage and stats for each card exposed by the GPU backend."""
    cpu_percent = psutil.cpu_percent(interval=0.15)
    ram = psutil.virtual_memory()
    cards = []
    if gpu_backend is not None:
        try:
            for name, device in gpu_backend.devices():
                try:
                    load, used, total = gpu_backend.query(device)
                except Exception:
                    load = used = total = None
                cards.append({"name": name, "gpu_percent": load, "vram_used_bytes": used, "vram_total_bytes": total})
        except Exception:
            pass  # CPU and RAM remain useful when the driver cannot enumerate cards.
    return {"cpu_percent": cpu_percent, "ram_percent": ram.percent, "ram_used_bytes": ram.total - ram.available,
            "ram_total_bytes": ram.total, "gpus": cards}


def live_stats():
    """The whole GPU's VRAM use and load (when a GPU backend is available), the system's and WanGP's RAM, in GB."""
    ram = psutil.virtual_memory()
    stats = {"ram_used_gb": round((ram.total - ram.available) / 2**30, 1), "ram_total_gb": round(ram.total / 2**30, 1),
             "process_ram_gb": round(psutil.Process().memory_info().rss / 2**30, 1)}
    if gpu_backend is not None:
        load, used, total = gpu_backend.query()
        stats.update(gpu_load=load, vram_used_gb=round(used / 2**30, 1), vram_total_gb=round(total / 2**30, 1))
    return stats

class SystemStatsApp:
    def __init__(self):
        self.running = True
        self.html, self.last_disk_io = self.get_system_stats(True, psutil.disk_io_counters())
        self.worker = threading.Thread(target=self.sample, name='wangp-system-stats', daemon=True)
        self.worker.start()
        atexit.register(self.cleanup)

    def sample(self):
        # Sample once for all pages. psutil's one-second CPU interval stays off
        # Gradio workers; browser ticks only read the completed HTML snapshot.
        while self.running:
            self.html, self.last_disk_io = self.get_system_stats(False, self.last_disk_io)

    def cleanup(self):
        self.running = False
        self.worker.join(timeout=2)

    def get_system_stats(self, first, last_disk_io):

        # Set a reasonable maximum speed for the bar graph display.
        # 100 MB/s will represent a 100% full bar.
        MAX_SSD_SPEED_MB_S = 100.0
        # Get CPU and RAM stats
        if first :
            cpu_percent = psutil.cpu_percent(interval=.01)
        else:    
            cpu_percent = psutil.cpu_percent(interval=1) # This provides our 1-second delay
        memory_info = psutil.virtual_memory()
        ram_percent = memory_info.percent
        ram_used_gb = memory_info.used / (1024**3)
        ram_total_gb = memory_info.total / (1024**3)

        # Get new disk IO counters and calculate the read/write speed in MB/s
        current_disk_io = psutil.disk_io_counters()
        read_mb_s = (current_disk_io.read_bytes - last_disk_io.read_bytes) / (1024**2)
        write_mb_s = (current_disk_io.write_bytes - last_disk_io.write_bytes) / (1024**2)
        total_disk_speed = read_mb_s + write_mb_s

        # Update the last counters for the next loop
        last_disk_io = current_disk_io

        # Calculate the bar height as a percentage of our defined max speed
        ssd_bar_height = min(100.0, (total_disk_speed / MAX_SSD_SPEED_MB_S) * 100)

        # Get GPU stats
        gpu_percent, vram_percent, vram_used_gb, vram_total_gb = 0, 0, 0, 0

        if gpu_backend is not None:
            try:
                gpu_percent, vram_used, vram_total = gpu_backend.query()
                vram_used_gb = vram_used / (1024**3)
                vram_total_gb = vram_total / (1024**3)
                vram_percent = (vram_used / vram_total) * 100 if vram_total else 0
            except Exception:
                pass

        stats_html = f"""
        <style>
        /* Gradio dims pending HTML even when progress is hidden. */
        #wangp-system-stats .html-container {{
            opacity: 1;
            transition: none;
        }}

        .stats-container {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            padding: 0px 5px;
            height: 60px;
            width: 100%;
            box-sizing: border-box;
        }}
        
        .stats-block {{
            width: calc(18% - 5px);
            min-width: 100px;
            text-align: center;
            font-family: sans-serif;
        }}
        
        .stats-bar-background {{
            width: 90%;
            height: 30px;
            background-color: #e9ecef;
            border: 1px solid #dee2e6;
            border-radius: 8px;
            overflow: hidden;
            position: relative;
            margin: 0 auto;
        }}
        
        .stats-bar-fill {{
            position: absolute;
            bottom: 0;
            left: 0;
            height: 100%;
            background-color: #0d6efd;
        }}
        
        .stats-title {{
            margin-top: 5px;
            font-size: 11px;
            font-weight: bold;
        }}
        
        .stats-detail {{
            font-size: 10px;
            margin-top: -2px;
        }}
        </style>
        
        <div class="stats-container">
            <!-- CPU Stat Block -->
            <div class="stats-block">
                <div class="stats-bar-background">
                    <div class="stats-bar-fill" style="width: {cpu_percent}%;"></div>
                </div>
                <div class="stats-title">CPU: {cpu_percent:.1f}%</div>
            </div>
            
            <!-- RAM Stat Block -->
            <div class="stats-block">
                <div class="stats-bar-background">
                    <div class="stats-bar-fill" style="width: {ram_percent}%;"></div>
                </div>
                <div class="stats-title">RAM {ram_percent:.1f}%</div>
                <div class="stats-detail">{ram_used_gb:.1f} / {ram_total_gb:.1f} GB</div>
            </div>
            
            <!-- SSD Activity Stat Block -->
            <div class="stats-block">
                <div class="stats-bar-background">
                    <div class="stats-bar-fill" style="width: {ssd_bar_height}%;"></div>
                </div>
                <div class="stats-title">SSD R/W</div>
                <div class="stats-detail">{read_mb_s:.1f} / {write_mb_s:.1f} MB/s</div>
            </div>
            
            <!-- GPU Stat Block -->
            <div class="stats-block">
                <div class="stats-bar-background">
                    <div class="stats-bar-fill" style="width: {gpu_percent}%;"></div>
                </div>
                <div class="stats-title">GPU: {gpu_percent:.1f}%</div>
            </div>
            
            <!-- VRAM Stat Block -->
            <div class="stats-block">
                <div class="stats-bar-background">
                    <div class="stats-bar-fill" style="width: {vram_percent}%;"></div>
                </div>
                <div class="stats-title">VRAM {vram_percent:.1f}%</div>
                <div class="stats-detail">{vram_used_gb:.1f} / {vram_total_gb:.1f} GB</div>
            </div>
        </div>
        """
        return stats_html, last_disk_io

    def get_gradio_element(self):
        self.system_stats_display = gr.HTML(self.html, elem_id="wangp-system-stats")
        return self.system_stats_display

    def setup_events(self, main, state):
        gr.Timer(1).tick(lambda: self.html, outputs=self.system_stats_display, queue=False, show_progress='hidden', api_name=False)
