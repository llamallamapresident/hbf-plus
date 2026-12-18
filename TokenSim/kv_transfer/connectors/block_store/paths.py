"""Latency of moving KV between the GPU and the store along its access path.

Flow stage: KV store (hbf-plus ``offload_path``; docs/hbf-plus.md, Access path).
"""

from __future__ import annotations


class TransferPaths:
    """Prices a transfer along the store's access path.

    "store" (TokenSim's cross-node path), "local" (behind the host link), "package" (HBF).
    """

    def _host_bytes_seconds(self, transfer) -> float:
        """Seconds the transfer's bytes take on the host link."""
        return transfer.bytes / (
            self.host_link.bandwidth_per_direction_bytes_per_s
            * self.options.transfer_utilization
        )

    # account for host, network, or package link time
    def _transfer_latency(self, transfer, *, offload: bool = False):
        """Time to move a transfer between the GPU and the store.

        Offload bytes pay only a link latency on "local" and "package".
        On the store path it mutates ``transfer``: ``bandwidth_bytes_per_s`` becomes the smaller
        of it times ``parallel_paths`` and the network link's usable rate, and ``parallel_paths`` 1.
        """
        path = self.options.offload_path
        # package bandwidth is already priced by the HBF media model
        if path == "package" and offload:
            return self.options.package_link_latency_us / 1e6  # microseconds to seconds
        if self.host_link is None:
            return transfer.latency
        host_latency = self.host_link.latency_us / 1e6
        # price local offload byte time separately so it can overlap media I/O
        if path == "local" and offload:
            return host_latency
        # account for host link setup and bytes before any network cost
        host = host_latency + self._host_bytes_seconds(transfer)
        if path in {"local", "package"} or self.options.mode == "embedded":
            return host
        # cap the aggregate store rate at the usable network bandwidth
        transfer.bandwidth_bytes_per_s = min(
            transfer.bandwidth_bytes_per_s * transfer.parallel_paths,
            self.network_link.bandwidth_per_direction_bytes_per_s
            * self.options.transfer_utilization,
        )
        transfer.parallel_paths = 1  # bandwidth already includes the parallel paths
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
