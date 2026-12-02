# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hot-Switch SPGroupManager: pre-builds C5-aligned dynamic SP process groups.

Works both with official TorchTitan ``ParallelismContext`` / ``DeviceMesh`` and
with plain ``torch.distributed`` worlds (for standalone benchmarks & tests).
"""

from __future__ import annotations

import contextlib
import itertools
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup


_ACTIVE_STATE = threading.local()
_GLOBAL_MANAGER: "HotSwitchSPManager | None" = None


def set_global_sp_manager(manager: "HotSwitchSPManager | None") -> None:
    global _GLOBAL_MANAGER
    _GLOBAL_MANAGER = manager


def get_global_sp_manager() -> "HotSwitchSPManager | None":
    return _GLOBAL_MANAGER


def get_active_sp_size() -> int:
    return int(getattr(_ACTIVE_STATE, "sp_size", 1))


def get_active_sp_group(sp_size: int | None = None) -> ProcessGroup | None:
    eff_sp = get_active_sp_size() if sp_size is None else int(sp_size)
    if eff_sp <= 1:
        return None
    mgr = getattr(_ACTIVE_STATE, "manager", None) or _GLOBAL_MANAGER
    if mgr is None:
        raise RuntimeError(
            f"Active sp_size={eff_sp} > 1 but no HotSwitchSPManager is registered."
        )
    return mgr.get_group(eff_sp)


@contextlib.contextmanager
def active_sp_context(
    sp_size: int,
    manager: "HotSwitchSPManager | None" = None,
) -> Iterator[None]:
    """Activate ``sp_size`` for dynamic Ulysses SP attention calls in this scope."""
    prev_sp = getattr(_ACTIVE_STATE, "sp_size", 1)
    prev_mgr = getattr(_ACTIVE_STATE, "manager", None)
    _ACTIVE_STATE.sp_size = int(sp_size)
    if manager is not None:
        _ACTIVE_STATE.manager = manager
    try:
        yield
    finally:
        _ACTIVE_STATE.sp_size = prev_sp
        _ACTIVE_STATE.manager = prev_mgr


def enumerate_dp_shard_cp_groups(world_mesh: Any) -> list[list[int]]:
    """Enumerate all ``dp_shard`` (+ ``cp``) rank groups across ``world_mesh``.

    ``dist.new_group`` is a world-level collective: every rank must invoke it
    with identical ``ranks`` lists in identical order even when
    ``dp_replicate > 1`` or ``tp > 1`` or ``pp > 1``.
    """
    names = list(world_mesh.mesh_dim_names)
    raw = world_mesh.mesh

    sp_dim_names = {"dp_shard"}
    if "dp_shard_mod_ep" in names:
        sp_dim_names = {"dp_shard_mod_ep"}
        if "dp_shard_in_ep" in names:
            sp_dim_names.add("dp_shard_in_ep")
    if "cp" in names:
        sp_dim_names.add("cp")

    other_dim_indices = [i for i, n in enumerate(names) if n not in sp_dim_names]
    other_ranges = [range(raw.shape[d]) for d in other_dim_indices]

    groups: list[list[int]] = []
    for combo in itertools.product(*other_ranges):
        idx: list[int | slice] = [slice(None)] * raw.dim()
        for dim_pos, val in zip(other_dim_indices, combo):
            idx[dim_pos] = val
        groups.append(raw[tuple(idx)].flatten().tolist())
    return groups


class HotSwitchSPManager:
    """Manage multiple C5-aligned SP communication groups with O(1) lookup.

    C5 Alignment Contract:
        For any candidate ``sp_size``, groups are contiguous aligned intervals
        ``[j * sp_size, (j + 1) * sp_size)`` within each base DP-shard group.
        This matches ``hot_switch_solve``'s interval search exactly.
    """

    def __init__(
        self,
        all_possible_sp_sizes: Sequence[int],
        dp_world_size: int,
        all_base_ranks_groups: Sequence[Sequence[int]] | None = None,
        *,
        backend: str | None = None,
        register_global: bool = True,
    ) -> None:
        if not dist.is_initialized():
            raise RuntimeError("HotSwitchSPManager requires torch.distributed initialized.")

        self._sp_groups: dict[int, ProcessGroup | None] = {}
        self._sp_local_ranks: dict[int, int] = {}
        self._sp_group_ranks: dict[int, list[int]] = {}
        self._dp_world_size = int(dp_world_size)
        self._all_possible_sp_sizes = sorted({int(s) for s in all_possible_sp_sizes})
        if all_base_ranks_groups is None:
            world = dist.get_world_size()
            assert world == self._dp_world_size, (
                f"When all_base_ranks_groups is omitted, world_size ({world}) "
                f"must equal dp_world_size ({self._dp_world_size})"
            )
            all_base_ranks_groups = [list(range(world))]
        self._all_base_ranks_groups = [list(g) for g in all_base_ranks_groups]

        global_rank = dist.get_rank()
        pg_backend = backend or dist.get_backend()

        for sp_size in self._all_possible_sp_sizes:
            assert sp_size > 0 and (sp_size & (sp_size - 1)) == 0, (
                f"sp_size must be a power of 2, got {sp_size}"
            )
            assert self._dp_world_size % sp_size == 0, (
                f"dp_world_size={self._dp_world_size} not divisible by sp_size={sp_size}"
            )

            if sp_size == 1:
                self._sp_groups[1] = None
                self._sp_local_ranks[1] = 0
                self._sp_group_ranks[1] = [global_rank]
                continue

            for base_ranks in self._all_base_ranks_groups:
                num_sub = len(base_ranks) // sp_size
                for j in range(num_sub):
                    group_ranks = base_ranks[j * sp_size : (j + 1) * sp_size]
                    pg = dist.new_group(group_ranks, backend=pg_backend)
                    if global_rank in group_ranks:
                        self._sp_groups[sp_size] = pg
                        self._sp_local_ranks[sp_size] = group_ranks.index(global_rank)
                        self._sp_group_ranks[sp_size] = list(group_ranks)

        self._self_check(global_rank)
        if register_global:
            set_global_sp_manager(self)

    def warmup_groups(self, device: torch.device) -> None:
        """Eagerly initialize every SP > 1 communicator before heavy VRAM allocation."""
        for sp_size in self._all_possible_sp_sizes:
            if sp_size <= 1:
                continue
            pg = self._sp_groups.get(sp_size)
            if pg is None:
                continue
            send_buf = torch.zeros(sp_size, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, device=device)
            recv_buf = torch.empty_like(send_buf)
            dist.all_to_all_single(recv_buf, send_buf, group=pg)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dist.barrier()

    @classmethod
    def from_parallelism_context(
        cls,
        parallelism_context: Any,
        all_possible_sp_sizes: Sequence[int],
        *,
        register_global: bool = True,
    ) -> "HotSwitchSPManager":
        """Construct from official TorchTitan's ``ParallelismContext``."""
        world_mesh = parallelism_context.build_mesh()
        all_groups = enumerate_dp_shard_cp_groups(world_mesh)
        dp_world_size = len(all_groups[0])
        return cls(
            all_possible_sp_sizes=all_possible_sp_sizes,
            dp_world_size=dp_world_size,
            all_base_ranks_groups=all_groups,
            register_global=register_global,
        )

    def _self_check(self, global_rank: int) -> None:
        """Verify C5 alignment and intra-rank SP group invariants."""
        for sp_size, pg in self._sp_groups.items():
            expected = self._sp_group_ranks[sp_size]
            if sp_size == 1:
                assert pg is None
                assert expected == [global_rank]
                assert self._sp_local_ranks[1] == 0
                continue

            actual = dist.get_process_group_ranks(pg)
            assert actual == expected, (
                f"rank={global_rank} sp={sp_size}: PG ranks {actual} != {expected}"
            )
            assert len(expected) == sp_size
            assert global_rank in expected
            assert self._sp_local_ranks[sp_size] == expected.index(global_rank)

            found_alignment = False
            for base_ranks in self._all_base_ranks_groups:
                if global_rank not in base_ranks:
                    continue
                pos = base_ranks.index(global_rank)
                j = pos // sp_size
                if base_ranks[j * sp_size : (j + 1) * sp_size] == expected:
                    found_alignment = True
                    break
            assert found_alignment, (
                f"rank={global_rank} sp={sp_size}: group {expected} violates C5 alignment"
            )

    def get_group(self, sp_size: int) -> ProcessGroup | None:
        return self._sp_groups[sp_size]

    def get_local_rank(self, sp_size: int) -> int:
        return self._sp_local_ranks[sp_size]

    def get_group_ranks(self, sp_size: int) -> list[int]:
        return list(self._sp_group_ranks[sp_size])

    @property
    def dp_world_size(self) -> int:
        return self._dp_world_size

    @property
    def all_possible_sp_sizes(self) -> list[int]:
        return list(self._all_possible_sp_sizes)
