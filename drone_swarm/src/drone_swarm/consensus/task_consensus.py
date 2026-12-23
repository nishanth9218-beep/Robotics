"""Decentralized CBBA (Consensus-Based Bundle Algorithm) for task & sector allocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ..math3d import Vec3


@dataclass(frozen=True)
class SwarmTask:
    """A mappable sector, frontier waypoint, or target encirclement slot."""

    task_id: str
    position: Vec3
    priority: float = 1.0


@dataclass
class TaskBid:
    """Winner tuple for a single task under max-consensus CBBA."""

    task_id: str
    bid_score: float
    winner_id: int
    timestamp: float


class CbbaTaskConsensus:
    """Leaderless decentralized task allocator with fault-tolerant bid invalidation.

    Every drone runs an identical instance of `CbbaTaskConsensus`:
    1. Invalidates bids belonging to offline drones (`alive_ids`).
    2. Computes local marginal utility for available tasks (nearest distance +
       battery margin + hysteresis bonus to avoid task thrashing).
    3. Exchanges `winning_bids` with 1-hop mesh neighbors and resolves conflicts
       deterministically (higher bid wins; ties break to lower drone_id).
    """

    def __init__(
        self,
        self_id: int,
        max_bundle_size: int = 1,
        hysteresis_bonus: float = 15.0,
    ) -> None:
        self.self_id = self_id
        self.max_bundle_size = max_bundle_size
        self.hysteresis_bonus = hysteresis_bonus
        self.winning_bids: Dict[str, TaskBid] = {}
        self.assigned_bundle: List[str] = []

    def invalidate_offline_winners(self, alive_ids: Set[int]) -> List[str]:
        """Immediately release tasks held by drones no longer in the alive set."""
        released: List[str] = []
        for tid, bid in list(self.winning_bids.items()):
            if bid.winner_id not in alive_ids:
                del self.winning_bids[tid]
                released.append(tid)
                if tid in self.assigned_bundle:
                    self.assigned_bundle.remove(tid)
        return released

    def score_task(
        self,
        task: SwarmTask,
        ego_pos: Vec3,
        battery_pct: float,
    ) -> float:
        dist = ego_pos.dist_xy(task.position)
        hysteresis = self.hysteresis_bonus if task.task_id in self.assigned_bundle else 0.0
        battery_penalty = max(0.0, 100.0 - battery_pct) * 0.25
        return 1000.0 * task.priority - dist - battery_penalty + hysteresis

    @staticmethod
    def _bid_beats(candidate: TaskBid, current: Optional[TaskBid]) -> bool:
        if current is None:
            return True
        if candidate.bid_score > current.bid_score + 1e-6:
            return True
        if abs(candidate.bid_score - current.bid_score) <= 1e-6:
            return candidate.winner_id < current.winner_id
        return False

    def build_bundle(
        self,
        tasks: Iterable[SwarmTask],
        ego_pos: Vec3,
        battery_pct: float,
        alive_ids: Set[int],
        now_s: float,
    ) -> List[str]:
        """Greedy local bundle construction against current winning_bids table."""
        self.invalidate_offline_winners(alive_ids)
        task_map = {t.task_id: t for t in tasks}

        # Prune completed/removed tasks
        for tid in list(self.winning_bids.keys()):
            if tid not in task_map:
                del self.winning_bids[tid]
        self.assigned_bundle = [
            tid
            for tid in self.assigned_bundle
            if tid in task_map
            and self.winning_bids.get(tid) is not None
            and self.winning_bids[tid].winner_id == self.self_id
        ]

        # Re-score held tasks
        for tid in self.assigned_bundle:
            sc = self.score_task(task_map[tid], ego_pos, battery_pct)
            self.winning_bids[tid] = TaskBid(
                task_id=tid, bid_score=sc, winner_id=self.self_id, timestamp=now_s
            )

        while len(self.assigned_bundle) < self.max_bundle_size:
            best_tid: Optional[str] = None
            best_bid: Optional[TaskBid] = None
            for tid, task in task_map.items():
                if tid in self.assigned_bundle:
                    continue
                sc = self.score_task(task, ego_pos, battery_pct)
                cand = TaskBid(
                    task_id=tid, bid_score=sc, winner_id=self.self_id, timestamp=now_s
                )
                cur = self.winning_bids.get(tid)
                if self._bid_beats(cand, cur):
                    if best_bid is None or cand.bid_score > best_bid.bid_score:
                        best_tid = tid
                        best_bid = cand
            if best_tid is None or best_bid is None:
                break
            self.assigned_bundle.append(best_tid)
            self.winning_bids[best_tid] = best_bid

        return list(self.assigned_bundle)

    def export_bids(self) -> Dict[str, Tuple[float, int, float]]:
        return {
            tid: (b.bid_score, b.winner_id, b.timestamp)
            for tid, b in self.winning_bids.items()
        }

    def merge_peer_bids(
        self,
        sender_id: int,
        peer_bids: Dict[str, Tuple[float, int, float]],
        alive_ids: Set[int],
    ) -> bool:
        """CBBA max-consensus conflict resolution with a neighbor's bid table."""
        self.invalidate_offline_winners(alive_ids)
        changed = False
        for tid, (score, winner_id, ts) in peer_bids.items():
            winner_id = int(winner_id)
            if winner_id not in alive_ids:
                continue
            cand = TaskBid(
                task_id=tid, bid_score=float(score), winner_id=winner_id, timestamp=float(ts)
            )
            cur = self.winning_bids.get(tid)
            if cur is None:
                self.winning_bids[tid] = cand
                changed = True
            elif cur.winner_id == winner_id:
                # Same winner: take fresher score/timestamp
                if cand.timestamp > cur.timestamp:
                    self.winning_bids[tid] = cand
            elif self._bid_beats(cand, cur):
                # Outbid! If we thought we owned this task, drop it from bundle
                if cur.winner_id == self.self_id and tid in self.assigned_bundle:
                    self.assigned_bundle.remove(tid)
                self.winning_bids[tid] = cand
                changed = True
        return changed

    def primary_task(self, tasks: Iterable[SwarmTask]) -> Optional[SwarmTask]:
        if not self.assigned_bundle:
            return None
        tid = self.assigned_bundle[0]
        for t in tasks:
            if t.task_id == tid:
                return t
        return None
