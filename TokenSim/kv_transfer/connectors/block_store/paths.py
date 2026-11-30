"""Latency of moving KV between the GPU and the store along its access path."""

from __future__ import annotations


class TransferPaths:
    """Prices a transfer along the store's access path (hbf-plus ``offload_path``).

    "store" keeps TokenSim's cross-node store transfer plus the host link.
    "local" is a node-local tier behind the host link. Its offload bytes
    stream through the link while the media serves them, so the plan holds
    only the link latency and ``_link_seconds`` gives the byte time that
    overlaps the media. "package" is on-package HBF: offload traffic pays only
    the package link's latency, since the media model already bounds the
    bytes by min(array, link, power). Host-memory traffic keeps the host link
    in both local modes.
    """

    def _host_bytes_seconds(self, transfer) -> float:
        return transfer.bytes / (
            self.host_link.bandwidth_per_direction_bytes_per_s
            * self.options.transfer_utilization
        )

    def _transfer_latency(self, transfer, *, offload: bool = False):
        """Time to move a transfer between the GPU and the store."""
        path = self.options.offload_path
        if path == "package" and offload:
            return self.options.package_link_latency_us / 1e6
        if self.host_link is None:
            return transfer.latency
        host_latency = self.host_link.latency_us / 1e6
        if path == "local" and offload:
            return host_latency
        host = host_latency + self._host_bytes_seconds(transfer)
        if path in {"local", "package"} or self.options.mode == "embedded":
            return host
        transfer.bandwidth_bytes_per_s = min(
            transfer.bandwidth_bytes_per_s * transfer.parallel_paths,
            self.network_link.bandwidth_per_direction_bytes_per_s
            * self.options.transfer_utilization,
        )
        transfer.parallel_paths = 1
        return transfer.latency + host

    def _link_seconds(self, transfer, *, offload: bool = False) -> float:
        """Host-link byte time that overlaps the media on the "local" path."""
        if (
            self.options.offload_path != "local"
            or not offload
            or self.host_link is None
        ):
            return 0.0
        return self._host_bytes_seconds(transfer)
