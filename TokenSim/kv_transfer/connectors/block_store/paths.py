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

    # fix 3: time KV over its tier's own link, not always cross-node
    def _transfer_latency(self, transfer, *, offload: bool = False):
        """Time to move a transfer between the GPU and the store.

        Offload bytes pay only a link latency on "local" and "package".
        On the store path it mutates ``transfer``: ``bandwidth_bytes_per_s`` becomes the smaller
        of it times ``parallel_paths`` and the network link's usable rate, and ``parallel_paths`` 1.
        """
        path = self.options.offload_path
        # HBF on package: media model times the bytes, add package-link latency
        if path == "package" and offload:
            return self.options.package_link_latency_us / 1e6  # microseconds to seconds
        if self.host_link is None:
            return transfer.latency
        host_latency = self.host_link.latency_us / 1e6
        # SSD behind host PCIe: link bytes overlap media I/O (_link_seconds)
        if path == "local" and offload:
            return host_latency
        # host PCIe latency + bytes, the whole path for local and package
        host = host_latency + self._host_bytes_seconds(transfer)
        if path in {"local", "package"} or self.options.mode == "embedded":
            return host
        # store path (upstream TokenSim): add the cross-node network, capped at its rate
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
