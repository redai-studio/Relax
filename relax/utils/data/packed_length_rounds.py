# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Global packing plans carried through TQ metadata, without tensor
transfers."""

import hashlib
import json
from collections import Counter

from relax.utils.data.document_packing import document_packs, padded_length
from relax.utils.data.packing_consumer import ConsumptionPlan


PLAN_KEY = "_sft_packed_length_rounds_v1"


def _make_room(packs, loads, sizes, size, capacity):
    """Swap two placed documents to free enough space in one pack."""
    for source, pack in enumerate(packs):
        needed = loads[source] + size - capacity
        for dest, other in enumerate(packs):
            if dest == source:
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


def build_document_packs(lengths, sizes, dp_size, capacity):
    """Build whole-document packs in complete DP rounds before rank
    assignment."""
    ordered = sorted(lengths, key=lambda i: (-sizes[i], i))
    total = sum(sizes.values())
    if sizes[ordered[0]] > capacity:
        raise ValueError("A document exceeds the physical packing capacity")
    min_rounds = (total + capacity * dp_size - 1) // (capacity * dp_size)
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


def _pair_document_packs(ids, lengths, sizes, dp_size, limit, cp, ratio):
    packs = [[ids[j] for j in pack] for pack in document_packs([lengths[i] for i in ids], limit, cp, ratio)]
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
        packs = build_document_packs(lengths, sizes, dp_size, capacity)
    else:
        ids = sorted(lengths, key=lambda i: (lengths[i], i))
        packs = _pair_document_packs(ids, lengths, sizes, dp_size, limit, cp, ratio)
    rank_packs = schedule_packs(packs, lengths, dp_size, ep_width, mbs, sort_rounds)
    return _serialize(rank_packs, lengths, capacity, limit, cp, ratio, mbs)


def sealed_assignments(
    plan: ConsumptionPlan, lengths: dict[int, int], *, limit: int, cp: int, ratio: int, mbs: int
) -> tuple[list[list[int]], dict[int, dict]]:
    """Serialize a complete update against its actual rows and declared backend limit."""
    counts = {len(rank) for rank in plan.ranks}
    if len(counts) != 1 or 0 in counts or mbs < 1 or plan.lengths != lengths:
        raise ValueError("Sealed plan does not cover the expected update")
    rank_packs = []
    seen = set()
    for rank in plan.ranks:
        groups = []
        for pack in rank:
            if not pack.ids or len(pack.offsets) != len(pack.ids) + 1 or pack.offsets[0]:
                raise ValueError("Invalid sealed boundaries")
            for identity in pack.ids:
                if identity in seen:
                    raise ValueError("Duplicate sealed identity")
                seen.add(identity)
            physical = sum(padded_length(lengths[i], cp, ratio) for i in pack.ids)
            if physical != pack.physical_tokens or physical > limit:
                raise ValueError("Sealed plan differs from runtime physical budget")
            groups.append(list(pack.ids))
        rank_packs.append(groups)
    return _serialize(rank_packs, lengths, limit, limit, cp, ratio, mbs, sealed=plan.digest)


def _layout_hash(layout: object) -> str:
    return hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()


def _serialize(rank_packs, lengths, capacity, limit, cp, ratio, mbs, *, sealed=None):
    if sealed is None:
        digest = _layout_hash(rank_packs)
    else:
        hashes = [_layout_hash([groups, [lengths[i] for pack in groups for i in pack]]) for groups in rank_packs]
        digest = _layout_hash([sealed, hashes])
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
        if sealed is not None:
            header.update(version=2, sealed=sealed)
        for i in flat:
            updates[i] = {PLAN_KEY: {"digest": digest}}
        updates[flat[0]][PLAN_KEY] = header
    return assignments, updates


def restore_packed_plans(
    lengths: list[int], envelopes: list[dict], data_rank: int, mbs: int, limit: int, cp: int, ratio: int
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
        if (h["version"], h["data_rank"], h["mbs"], h["limit"], h["cp"], h["ratio"]) != (
            2 if "sealed" in h else 1,
            data_rank,
            mbs,
            limit,
            cp,
            ratio,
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
        if any(not p for p in groups) or not 0 < h["capacity"] <= limit or max(sizes) > h["capacity"]:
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
        if "sealed" in h:
            if [i for pack in h["groups"] for i in pack] != ids:
                raise ValueError("Sealed identity order changed")
            result[-1].update(sealed=h["sealed"], data_rank=data_rank, row_hash=_layout_hash([h["groups"], local]))
        offset += len(ids)
    if offset != len(lengths) or not result:
        raise ValueError("Packed-round metadata does not cover fetched samples")
    return result


def _validate_sealed_ranks(plans: list[dict], data_size: int) -> None:
    if len({p.get("sealed") for p in plans}) != 1:
        raise ValueError("Ranks disagree on sealed update")
    replicas = Counter(p["data_rank"] for p in plans)
    if replicas != {rank: len(plans) // data_size for rank in range(data_size)}:
        raise ValueError("Sealed update is missing rank replicas")
    hashes = [None] * data_size
    for p in plans:
        rank = p["data_rank"]
        if hashes[rank] is not None and hashes[rank] != p["row_hash"]:
            raise ValueError("Sealed replica boundaries or lengths disagree")
        hashes[rank] = p["row_hash"]
    if _layout_hash([plans[0]["sealed"], hashes]) != plans[0]["digest"]:
        raise ValueError("Sealed boundaries or lengths disagree with plan digest")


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
        step = mbs
        if any("sealed" in p for p in plans):
            _validate_sealed_ranks(plans, data_size)
            # One sealed pack per forward until a backend supports independent lanes.
            step = 1
        for start in range(0, count, step):
            end = min(start + step, count)
            cursor = start
            while cursor < end:
                stop = cursor + 1
                while stop < end and all(sum(p["sizes"][cursor : stop + 1]) <= capacity for p in plans):
                    stop += 1
                for rank, plan in enumerate(plans):
                    result[rank].append([i for pack in plan["groups"][cursor:stop] for i in pack])
                cursor = stop
    return result
