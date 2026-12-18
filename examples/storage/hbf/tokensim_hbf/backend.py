"""HBF parameters and operation-size bandwidth curves owned by this plugin.

hbf-plus adds three things, all optional, so existing configurations behave
as before:

* ``preset`` and ``stacks``: start from a named device in ``presets.py``
  and scale capacity and bandwidth by the device count. Explicit keys
  override the preset. The experiments default to the HBFSim (MBZUAI) stack
  (``hbfsim_mbzuai``); without a preset the plugin keeps the defaults below,
  128 GiB/s each way and 12/120 us read/write latency.
* endurance and energy metadata (``pe_cycles``, ``dwpd_rating``,
  ``dwpd_capacity_bytes``, ``write_amplification``, ``*_energy_pj_per_bit``,
  ``idle_power_w``) that the analysis scripts read from the result's offload
  profile. ``dwpd_capacity_bytes`` is the capacity a DWPD rating is stated
  on, when it differs from the modeled ``capacity_bytes``, and it scales
  with ``stacks`` like the capacity.
* the bandwidth bound. Each direction's bandwidth is the smallest of the
  array rate (``seq_*`` and ``random_4k_*``), the package link
  (``link_bandwidth_bytes_per_s``) and, with ``thermal_cap`` (on by default),
  the rate the power budget sustains, ``stacks * (power_budget_w -
  idle_power_w) / energy per byte``: HBF Sucks? Eq. 2, the bound HBFSim's
  thermal model and the paper's 3D-ICE study (Section 8.1) report.
  ``describe()`` records which bound binds.
* flash timing after HBFSim and HBF-EventLab, off unless set:
  ``ecc_decode_latency_us`` adds the ECC decode delay to every read
  (HBFSim's ``hbf-ecc-decode-latency-ns``), and ``command_credits`` bounds
  each direction at ``stacks * channels * command_credits * command_bytes``
  bytes in flight divided by the operation's latency (Little's law). That is
  the Maximum Outstanding Commands (MOCS) limit per channel of the OCP
  specification, 1,024 in HBF-EventLab's experiments (arXiv 2611.19861,
  Section 4.2). A command carries one 4 KiB page by default (OCP v0.7.0
  burst length, and HBFSim's page commands); HBF-EventLab sends 64 B.
"""

from dataclasses import asdict, dataclass
import math

from TokenSim.config.validation import integer, number
from TokenSim.storage import IOCost, IORequest

from .presets import SCALED_KEYS, expand_preset

GIB = 1 << 30
RANDOM_IO_BYTES = 4 * (1 << 10)
SEQUENTIAL_IO_BYTES = 10 * (1 << 20)


@dataclass(frozen=True)
class HBFConfig:
    capacity_bytes: int
    seq_read_bandwidth_bytes_per_s: float = 128 * GIB
    seq_write_bandwidth_bytes_per_s: float = 128 * GIB
    random_4k_read_bandwidth_bytes_per_s: float | None = None
    random_4k_write_bandwidth_bytes_per_s: float | None = None
    read_latency_us: float = 12.0
    write_latency_us: float = 120.0
    # hbf-plus metadata and power cap (see the module docstring)
    preset: str | None = None
    kind: str = "hbf"
    stacks: float = 1.0
    pe_cycles: float | None = None
    dwpd_rating: float | None = None
    dwpd_capacity_bytes: float | None = None
    write_amplification: float = 1.0
    read_energy_pj_per_bit: float | None = None
    write_energy_pj_per_bit: float | None = None
    idle_power_w: float | None = None
    power_budget_w: float | None = None
    link_bandwidth_bytes_per_s: float | None = None
    thermal_cap: bool = True
    # Geometry per device, for erase-unit reclaim and read-disturb accounting
    # (not scaled by ``stacks``): planes, pages per erase block, page size.
    planes: int | None = None
    pages_per_block: int | None = None
    page_bytes: int = 4096
    erase_latency_us: float | None = None
    channels: int | None = None
    ecc_decode_latency_us: float | None = None
    command_credits: int | None = None
    command_bytes: int = 4096
    source: str | None = None
    binding_bounds: dict | None = None  # filled in: which bound sets each rate

    def __post_init__(self):
        object.__setattr__(
            self,
            "capacity_bytes",
            integer(int(self.capacity_bytes), "HBF capacity_bytes", minimum=1),
        )
        for direction in ("read", "write"):
            seq_name = f"seq_{direction}_bandwidth_bytes_per_s"
            number(getattr(self, seq_name), f"HBF {seq_name}", positive=True)
            random_name = f"random_4k_{direction}_bandwidth_bytes_per_s"
            if getattr(self, random_name) is None:
                object.__setattr__(self, random_name, 0.8 * getattr(self, seq_name))
            number(getattr(self, random_name), f"HBF {random_name}", positive=True)
            number(getattr(self, f"{direction}_latency_us"), f"HBF {direction} latency")
            for name in (seq_name, random_name, f"{direction}_latency_us"):
                object.__setattr__(self, name, float(getattr(self, name)))
        number(self.stacks, "HBF stacks", positive=True)
        number(self.write_amplification, "HBF write_amplification", positive=True)
        if self.dwpd_capacity_bytes is not None:
            number(self.dwpd_capacity_bytes, "HBF dwpd_capacity_bytes", positive=True)
        if self.ecc_decode_latency_us is not None:
            number(self.ecc_decode_latency_us, "HBF ecc_decode_latency_us")
        for name in ("channels", "command_credits"):
            if getattr(self, name) is not None:
                integer(getattr(self, name), f"HBF {name}", minimum=1)
        integer(self.command_bytes, "HBF command_bytes", minimum=1)
        self._apply_bandwidth_bounds()

    def _apply_bandwidth_bounds(self):
        """Each direction runs at min(array, link, power) for the device count."""
        bounds = {}
        for direction in ("read", "write"):
            caps = {"array": getattr(self, f"seq_{direction}_bandwidth_bytes_per_s")}
            if self.link_bandwidth_bytes_per_s:
                caps["link"] = float(self.link_bandwidth_bytes_per_s)
            energy = getattr(self, f"{direction}_energy_pj_per_bit")
            if self.thermal_cap and self.power_budget_w is not None and energy:
                headroom = self.power_budget_w - (self.idle_power_w or 0.0)
                if headroom <= 0:
                    raise ValueError("power_budget_w must exceed idle_power_w")
                caps["power"] = self.stacks * headroom / (energy * 8e-12)
            credits = self._credit_bound(direction)
            if credits is not None:
                caps["credits"] = credits
            binding = min(caps, key=caps.get)
            bounds[direction] = {"binding": binding, **caps}
            if binding == "array":
                continue  # the device's own rates stand, as upstream keeps them
            for prefix in ("seq", "random_4k"):
                name = f"{prefix}_{direction}_bandwidth_bytes_per_s"
                object.__setattr__(self, name, min(getattr(self, name), caps[binding]))
        object.__setattr__(self, "binding_bounds", bounds)

    # command credits: bandwidth cap = bytes in flight / command latency
    def _credit_bound(self, direction):
        """Bytes in flight over the command latency, or None when off."""
        if not (self.command_credits and self.channels):
            return None
        latency_us = getattr(self, f"{direction}_latency_us")
        if direction == "read":
            # reads also wait for ECC decode
            latency_us += self.ecc_decode_latency_us or 0.0
        if latency_us <= 0:
            return None
        # outstanding commands: stacks x channels x credits, command_bytes each
        in_flight = self.stacks * self.channels * self.command_credits
        return in_flight * self.command_bytes / (latency_us * 1e-6)


# device presets: one device's preset + overrides, capacity and bandwidth x stacks
def build_config(config: dict) -> HBFConfig:
    """Merge a preset with explicit options, then scale by ``stacks``.

    With a preset, every option describes ONE device (one stack or one
    drive), like the preset itself; capacity and bandwidth are multiplied by
    ``stacks`` afterwards. Without a preset the options are absolute, as in
    TokenSim's original HBF configurations.
    """
    options = dict(config)
    preset = options.pop("preset", None)
    # no preset: options are absolute, as in TokenSim's HBF configs
    if preset is None:
        return HBFConfig(**options)
    stacks = options.pop("stacks", 1.0)
    per_device = expand_preset(preset, 1.0)
    per_device.update(options)
    # scale capacity and bandwidth keys by the stack count
    for key in SCALED_KEYS:
        if per_device.get(key) is not None:
            per_device[key] = per_device[key] * stacks
    return HBFConfig(preset=preset, stacks=stacks, **per_device)


class HBFBackend:
    def __init__(self, config):
        self.config = build_config(config)

    @property
    def capacity_bytes(self):
        return self.config.capacity_bytes

    def estimate_io(self, request: IORequest) -> IOCost:
        if not request.nbytes:
            return IOCost(0.0)
        direction = request.operation
        latency_us = getattr(self.config, f"{direction}_latency_us")
        if direction == "read":
            latency_us += self.config.ecc_decode_latency_us or 0.0
        return IOCost(latency_us / 1e6 + request.nbytes / self._bandwidth(request))

    def _bandwidth(self, request):
        random_bw = getattr(
            self.config, f"random_4k_{request.operation}_bandwidth_bytes_per_s"
        )
        sequential_bw = getattr(
            self.config, f"seq_{request.operation}_bandwidth_bytes_per_s"
        )
        if request.access_pattern == "random":
            return float(random_bw)
        if request.access_pattern == "sequential":
            return float(sequential_bw)
        if request.nbytes <= RANDOM_IO_BYTES:
            return float(random_bw)
        if request.nbytes >= SEQUENTIAL_IO_BYTES:
            return float(sequential_bw)
        position = math.log(request.nbytes / RANDOM_IO_BYTES) / math.log(
            SEQUENTIAL_IO_BYTES / RANDOM_IO_BYTES
        )
        return float(random_bw + (sequential_bw - random_bw) * position)

    def describe(self):
        description = asdict(self.config)
        description["kind"] = self.config.kind
        return description
