# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Global packing plans carried through TQ metadata, without tensor
transfers."""

import hashlib
import json
from collections import Counter

from relax.utils.data.document_packing import document_packs, padded_length


PLAN_KEY = "_sft_packed_length_rounds_v1"


def _make_room(packs, loads, sizes, size, capacity):
    """Swap two placed documents to free enough space in one pack."""
    for source, pack in enumerate(packs):
        if loads[source] > capacity:
            continue
        needed = loads[source] + size - capacity
        for dest, other in enumerate(packs):
            if dest == source or loads[dest] > capacity:
                continue
            room = capacity - loads[dest]
            if room < needed:
                continue
            for j, larger in enumerate(pack):
                for k, smaller in enumerate(other):
                    delta = sizes[larger] - sizes[smaller]
                    if needed <= delta <= room:
                        pack[j], other[k] = smaller, larger
                        loads[source] -= delta
                        loads[dest] += delta
                        return source
    return None


def build_document_packs(lengths, sizes, dp_size, capacity, *, allow_oversize_singleton: bool = False):
    """Build whole-document packs in complete DP rounds before rank
    assignment."""
    ordered = sorted(lengths, key=lambda i: (-sizes[i], i))
    if not allow_oversize_singleton and sizes[ordered[0]] > capacity:
        raise ValueError("A document exceeds the physical packing capacity")
    oversized_cnt = sum(1 for i in ordered if sizes[i] > capacity)
    # Keep oversized singletons unmerged while bounding multi-document packs
    # to capacity (max_tokens_per_gpu).
    remaining_total = sum(sizes[i] for i in ordered[oversized_cnt:])
    min_packs = oversized_cnt + (remaining_total + capacity - 1) // capacity
    max_rounds = len(ordered) // dp_size
    min_rounds = max(1, (min_packs + dp_size - 1) // dp_size)
    if max_rounds > 0:
        min_rounds = min(min_rounds, max_rounds)
    for count in range(min_rounds * dp_size, len(ordered) + 1, dp_size):
        packs = [[i] for i in ordered[:count]]
        loads = [sizes[i] for i in ordered[:count]]
        for i in ordered[count:]:
            target = min(range(count), key=loads.__getitem__)
            if loads[target] + sizes[i] > capacity:
                target = _make_room(packs, loads, sizes, sizes[i], capacity)
                if target is None:
                    break
            packs[target].append(i)
            loads[target] += sizes[i]
        else:
            return packs
    raise ValueError("Cannot form complete nonempty packing rounds")


def _pair_document_packs(ids, lengths, sizes, dp_size, limit, cp, ratio, *, allow_oversize_singleton: bool = False):
    packs = [
        [ids[j] for j in pack]
        for pack in document_packs(
            [lengths[i] for i in ids], limit, cp, ratio, allow_oversize_singleton=allow_oversize_singleton
        )
    ]
    target = (len(packs) + dp_size - 1) // dp_size * dp_size
    # Split, never duplicate, discard or fabricate samples to fill rank slots.
    while len(packs) < target:
        index = max((j for j, p in enumerate(packs) if len(p) > 1), key=lambda j: sum(sizes[i] for i in packs[j]))
        pack = packs.pop(index)
        packs.extend([pack[:-1], pack[-1:]])
    return packs


def schedule_packs(packs, lengths, dp_size, ep_width, mbs, sort_rounds):
    """Place finished packs in rank order, without changing document
    membership."""
    if sort_rounds:
        packs = sorted(packs, key=lambda pack: (sum(lengths[i] for i in pack), tuple(pack)))
    destinations = [g * ep_width + j for j in range(ep_width) for g in range(dp_size // ep_width)]
    rank_packs = [[] for _ in range(dp_size)]
    for start in range(0, len(packs), dp_size * mbs):
        ranks = destinations if not sort_rounds or start // (dp_size * mbs) % 2 == 0 else destinations[::-1]
        for offset, pack in enumerate(packs[start : start + dp_size * mbs]):
            rank_packs[ranks[offset % dp_size]].append(pack)
    return rank_packs


def packed_assignments(
    lengths: dict[int, int],
    dp_size: int,
    ep_width: int,
    mbs: int,
    limit: int,
    cp: int,
    ratio: int,
    *,
    identity_count: int | None = None,
    greedy: bool = False,
    sort_rounds: bool = True,
    allow_oversize_singleton: bool = False,
) -> tuple[list[list[int]], dict[int, dict]]:
    """Plan exactly one selected optimizer batch and serialize its rank
    assignments."""
    if dp_size <= 0 or ep_width <= 0 or dp_size % ep_width or mbs <= 0:
        raise ValueError("Invalid packed-round geometry")
    if identity_count is not None and len(lengths) != identity_count:
        raise ValueError("Packed Turbo GRPO requires one physical row per sample identity")
    if not lengths or len(lengths) % dp_size or limit <= 0:
        raise ValueError("Packed rounds require a complete positive global batch and token budget")
    sizes = {i: padded_length(length, cp, ratio) for i, length in lengths.items()}
    capacity = min(limit, max(sizes.values())) if cp > 1 else limit
    if greedy:
        packs = build_document_packs(
            lengths, sizes, dp_size, capacity, allow_oversize_singleton=allow_oversize_singleton
        )
    else:
        ids = sorted(lengths, key=lambda i: (lengths[i], i))
        packs = _pair_document_packs(
            ids, lengths, sizes, dp_size, limit, cp, ratio, allow_oversize_singleton=allow_oversize_singleton
        )
    rank_packs = schedule_packs(packs, lengths, dp_size, ep_width, mbs, sort_rounds)
    digest = hashlib.sha256(json.dumps(rank_packs, separators=(",", ":")).encode()).hexdigest()
    assignments, updates = [], {}
    for rank, groups in enumerate(rank_packs):
        flat = [i for p in groups for i in p]
        assignments.append(flat)
        header = dict(
            version=1,
            digest=digest,
            data_rank=rank,
            groups=groups,
            ids=flat,
            lengths=[lengths[i] for i in flat],
            global_count=len(lengths),
            capacity=capacity,
            limit=limit,
            cp=cp,
            ratio=ratio,
            mbs=mbs,
        )
        if allow_oversize_singleton:
            header["allow_oversize_singleton"] = True
        for i in flat:
            updates[i] = {PLAN_KEY: {"digest": digest}}
        updates[flat[0]][PLAN_KEY] = header
    return assignments, updates


def restore_packed_plans(
    lengths: list[int],
    envelopes: list[dict],
    data_rank: int,
    mbs: int,
    limit: int,
    cp: int,
    ratio: int,
    *,
    allow_oversize_singleton: bool = False,
) -> list[dict]:
    """Validate fetched identities and boundaries; map plans to local sample
    indices."""
    result, offset = [], 0
    for envelope in envelopes:
        ids, metadata = envelope["ids"], envelope["metadata"]
        entries = [m[PLAN_KEY] for m in metadata]
        headers = [e for e in entries if "groups" in e]
        if len(headers) != 1 or len(entries) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("Missing or ambiguous packed-round metadata")
        h = headers[0]
        if (
            h["version"],
            h["data_rank"],
            h["mbs"],
            h["limit"],
            h["cp"],
            h["ratio"],
            bool(h.get("allow_oversize_singleton", False)),
        ) != (
            1,
            data_rank,
            mbs,
            limit,
            cp,
            ratio,
            allow_oversize_singleton,
        ):
            raise ValueError("Packed-round metadata differs from runtime geometry")
        if ids != h["ids"] or any(e["digest"] != h["digest"] for e in entries):
            raise ValueError("Packed-round identities/order/digest mismatch")
        local = lengths[offset : offset + len(ids)]
        if local != h["lengths"] or sorted(i for p in h["groups"] for i in p) != sorted(ids):
            raise ValueError("Packed-round lengths or coverage mismatch")
        index = {identity: offset + j for j, identity in enumerate(ids)}
        groups = [[index[i] for i in p] for p in h["groups"]]
        sizes = [sum(padded_length(lengths[i], cp, ratio) for i in p) for p in groups]
        exceeds_budget = any(
            size > h["capacity"] and (not allow_oversize_singleton or len(group) > 1)
            for group, size in zip(groups, sizes)
        )
        if any(not p for p in groups) or not 0 < h["capacity"] <= limit or exceeds_budget:
            raise ValueError("Packed-round token budget violated")
        result.append(
            dict(
                groups=groups,
                sizes=sizes,
                capacity=h["capacity"],
                digest=h["digest"],
                global_count=h["global_count"],
                local_count=len(ids),
                ids=ids,
            )
        )
        offset += len(ids)
    if offset != len(lengths) or not result:
        raise ValueError("Packed-round metadata does not cover fetched samples")
    return result


def packed_microbatches(plans_by_rank: list[list[dict]], mbs: int, data_size: int) -> list[list[list[int]]]:
    """Batch up to MBS packs with identical token-budget splits on all ranks.

    Packed model forwards concatenate documents with isolated attention and MTP
    boundaries. No pack is split or reordered here, and no round is merged into
    its neighbor. CP/TP copies are included in plans_by_rank.
    """
    if not plans_by_rank or mbs <= 0 or data_size <= 0 or len(plans_by_rank) % data_size:
        raise ValueError("Invalid packed microbatch geometry")
    n = len(plans_by_rank[0])
    if any(len(plans) != n for plans in plans_by_rank):
        raise ValueError("Packed ranks fetched different optimizer batches")
    result = [[] for _ in plans_by_rank]
    for batch in range(n):
        plans = [p[batch] for p in plans_by_rank]
        count = len(plans[0]["groups"])
        signatures = {(p["digest"], p["global_count"], p["capacity"], len(p["groups"])) for p in plans}
        if len(signatures) != 1 or count == 0:
            raise ValueError("Packed ranks disagree on global plan or pack count")
        if sum(p["local_count"] for p in plans) != plans[0]["global_count"] * (len(plans) // data_size):
            raise ValueError("Packed ranks disagree on global sample count")
        identities = Counter(i for p in plans for i in p["ids"])
        if len(identities) != plans[0]["global_count"] or set(identities.values()) != {len(plans) // data_size}:
            raise ValueError("Packed ranks duplicate or omit global sample identities")
        capacity = plans[0]["capacity"]
        for start in range(0, count, mbs):
            end = min(start + mbs, count)
            cursor = start
            while cursor < end:
                stop = cursor + 1
                while stop < end and all(sum(p["sizes"][cursor : stop + 1]) <= capacity for p in plans):
                    stop += 1
                for rank, plan in enumerate(plans):
                    result[rank].append([i for pack in plan["groups"][cursor:stop] for i in pack])
                cursor = stop
    return result
