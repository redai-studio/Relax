# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.utils.misc import get_current_node_ip, get_free_port


class RayActor:
    @staticmethod
    def _get_current_node_ip_and_free_port(start_port=10000, consecutive=1, max_port=None):
        return get_current_node_ip(), get_free_port(start_port=start_port, consecutive=consecutive, max_port=max_port)

    @staticmethod
    def _get_current_node_ip():
        return get_current_node_ip()

    @staticmethod
    def _allocate_port_batches(
        start_port: int, consecutive_list: list[int], genrm_ports: tuple[int, int] | None = None
    ):
        cursor = start_port
        allocated: list[int] = []
        for consecutive in consecutive_list:
            while True:
                if genrm_ports and cursor < genrm_ports[1] and cursor + consecutive > genrm_ports[0]:
                    cursor = genrm_ports[1]
                port = get_free_port(start_port=cursor, consecutive=consecutive)
                if genrm_ports and port < genrm_ports[1] and port + consecutive > genrm_ports[0]:
                    cursor = genrm_ports[1]
                    continue
                allocated.append(port)
                cursor = port + consecutive
                break
        return allocated, cursor

    def get_master_addr_and_port(self):
        return self.master_addr, self.master_port
