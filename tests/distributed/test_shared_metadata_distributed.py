# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import os
import uuid
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.common_utils import TestCase, run_tests

from torch_spyre._C import (
    PoolConfig,
    PoolStatus,
    SlotReservation,
    SlotStatus,
    SlotUtilized,
    attach_pool,
    create_pool,
    destroy_pool,
    detach_pool,
)

# Skip all tests if RANK is not defined, or WORLD_SIZE is not set or less than 2
if "RANK" not in os.environ:
    pytest.skip(
        "RANK environment variable not defined, skipping distributed tests",
        allow_module_level=True,
    )

if "WORLD_SIZE" not in os.environ:
    pytest.skip(
        "WORLD_SIZE environment variable not defined, skipping distributed tests",
        allow_module_level=True,
    )

try:
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if world_size < 2:
        pytest.skip(
            f"WORLD_SIZE is {world_size}, need at least 2 for distributed tests",
            allow_module_level=True,
        )
except ValueError:
    pytest.skip(
        "WORLD_SIZE environment variable is not a valid integer, skipping distributed tests",
        allow_module_level=True,
    )

C10D_BACKEND = "spyreccl"

NUM_SLOTS = 2
SLOT_BYTES = 10

# The directory only stores pool_id and hands it back
POOL_ID = 0

BLOCK_HASH = 0x1000


class TestSharedMetadataCrossProcess(TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up the distributed environment once for all tests."""
        if not dist.distributed_c10d.is_backend_available(C10D_BACKEND):
            raise RuntimeError(f"Error: Missing the C10 Backend {C10D_BACKEND}")
        if C10D_BACKEND != dist.get_default_backend_for_device("spyre"):
            raise RuntimeError(
                f"Error: Missing a C10 Backend for 'spyre'! Expected {C10D_BACKEND}"
            )

        if not dist.is_initialized():
            # A dead rank shouldn't hang its peer for more than 5 minutes.
            dist.init_process_group(
                f"cpu:gloo,spyre:{C10D_BACKEND}", timeout=timedelta(minutes=5)
            )

        cls.comm_size = dist.get_world_size()
        cls.comm_rank = dist.get_rank()

    @classmethod
    def tearDownClass(cls):
        """Clean up the distributed environment after all tests."""
        if dist.is_initialized():
            dist.destroy_process_group()

    def setUp(self):
        super().setUp()
        # Pools outlive the processes that made them, so a fixed name would
        # collide with a pool a killed run left behind. Rank 0 picks a per-run
        # name and broadcasts it so every rank uses the same one.
        name = f"{self.id()}.{uuid.uuid4().hex}" if self.comm_rank == 0 else None
        self.pool_name = self._broadcast(name)

    def _broadcast(self, obj):
        """Send obj from rank 0 to every rank; it is pickled on the way."""
        objs = [obj]
        dist.broadcast_object_list(objs, src=0, device=torch.device("cpu"))
        return objs[0]

    @contextlib.contextmanager
    def _step(self):
        """
        Run one step of a test on this rank, then sync with the other ranks.
        If any rank's step fails, every rank raises here, instead of the other
        ranks waiting forever at a later barrier.
        """
        error = None
        try:
            yield
        except Exception as e:
            error = e
        failed = torch.tensor([0 if error is None else 1])
        dist.all_reduce(failed)
        if error is not None:
            raise error
        if failed.item():
            raise RuntimeError("Another rank failed this step")

    def _cleanup(self, descriptor, pool):
        """
        Detach and destroy, also after a failed step. All ranks get here
        together, since _step() makes them fail at the same step.
        """
        if pool is not None:
            detach_pool(pool)
        dist.barrier()  # Ensure every rank has detached
        if self.comm_rank == 0 and descriptor is not None:
            status = destroy_pool(descriptor)
            self.assertIn(status, (PoolStatus.Ok, PoolStatus.NotFound))

    def _create_and_attach(self):
        """
        Rank 0 creates the pool and broadcasts its descriptor. Every rank then
        attaches. Returns (descriptor, pool, metadata); descriptor is None on
        every rank except 0.
        """
        descriptor = pool = metadata = None
        with self._step():
            if self.comm_rank == 0:
                config = PoolConfig(self.pool_name, NUM_SLOTS, SLOT_BYTES)
                status, descriptor = create_pool(config)
                self.assertEqual(status, PoolStatus.Ok)

        # The delegator hands the descriptor to the workers
        received = self._broadcast(descriptor)

        try:
            with self._step():
                result = attach_pool(received)
                status, pool = result.status, result.pool
                self.assertEqual(status, PoolStatus.Ok)
                metadata = result.metadata
        except BaseException:
            self._cleanup(descriptor, pool)
            raise
        return descriptor, pool, metadata

    def test_cross_process_publish_and_evict(self):
        """
        A block published in one process is found by lookup in another, and
        an eviction in the other process is seen back in the first.
        """
        descriptor, pool, metadata = self._create_and_attach()
        try:
            with self._step():
                # Nothing is published yet, in either process
                self.assertIsNone(metadata.lookup(BLOCK_HASH))

            slot_id = None
            with self._step():
                if self.comm_rank == 0:
                    reservation = metadata.claim(BLOCK_HASH, POOL_ID)
                    self.assertIsInstance(reservation, SlotReservation)
                    slot = reservation.slot
                    metadata.publish(
                        BLOCK_HASH, slot.pool_id, slot.slot_id, reservation.generation
                    )
                    slot_id = slot.slot_id

            # Process 1 needs the slot process 0 published, to compare against
            slot_id = self._broadcast(slot_id)

            with self._step():
                if self.comm_rank == 1:
                    found = metadata.lookup(BLOCK_HASH)
                    self.assertIsNotNone(found)
                    self.assertEqual(found.slot_id, slot_id)
                    self.assertTrue(metadata.evict(BLOCK_HASH))

            with self._step():
                if self.comm_rank == 0:
                    # Process 1's eviction removed the entry process 0 published
                    self.assertIsNone(metadata.lookup(BLOCK_HASH))
        finally:
            self._cleanup(descriptor, pool)

    def test_cross_process_claim_is_visible(self):
        """
        A slot reserved in one process is reported as already taken when
        another process claims the same hash, and is not yet visible to
        lookup.
        """
        descriptor, pool, metadata = self._create_and_attach()
        try:
            slot_id = None
            with self._step():
                if self.comm_rank == 0:
                    reservation = metadata.claim(BLOCK_HASH, POOL_ID)
                    self.assertIsInstance(reservation, SlotReservation)
                    slot_id = reservation.slot.slot_id

            slot_id = self._broadcast(slot_id)

            with self._step():
                if self.comm_rank == 1:
                    duplicate = metadata.claim(BLOCK_HASH, POOL_ID)
                    self.assertIsInstance(duplicate, SlotUtilized)
                    self.assertEqual(duplicate.status, SlotStatus.RESERVED)
                    self.assertEqual(duplicate.slot.slot_id, slot_id)
                    self.assertIsNone(metadata.lookup(BLOCK_HASH))
        finally:
            self._cleanup(descriptor, pool)


if __name__ == "__main__":
    run_tests()
