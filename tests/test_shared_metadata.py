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


import gc
import uuid

from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)

from torch_spyre._C import (
    ChunkEntry,
    PoolConfig,
    PoolFull,
    PoolStatus,
    PoolUnavailable,
    SharedMetadata,
    SlotRef,
    SlotReservation,
    SlotStatus,
    SlotUtilized,
    attach_pool,
    create_pool,
    destroy_pool,
    detach_pool,
)

# The directory is created with one entry per pool slot, so a pool of
# NUM_SLOTS slots lets a test claim exactly NUM_SLOTS hashes before PoolFull.
NUM_SLOTS = 4
SLOT_BYTES = 128

# The directory only stores pool_id and hands it back
POOL_ID = 0

HASH_A = 0x1000
HASH_B = 0x2000
HASH_UNKNOWN = 0xDEAD


class TestSharedMetadata(TestCase):
    """
    Tests for the SharedMetadata functionality in the torch_spyre module.
    """

    def setUp(self):
        super().setUp()
        # Pools outlive the process that made them, so a killed run leaves its
        # pool behind. A per-run name keeps that leftover from colliding with
        # this run.
        self.pool_name = f"{self.id()}.{uuid.uuid4().hex}"

    def _destroy_checked(self, descriptor):
        # NotFound means the test destroyed the pool itself. Anything else,
        # such as PoolBusy, means the test leaked an attachment.
        self.assertIn(destroy_pool(descriptor), (PoolStatus.Ok, PoolStatus.NotFound))

    def _create(self, num_slots=NUM_SLOTS, slot_bytes=SLOT_BYTES):
        config = PoolConfig(self.pool_name, num_slots, slot_bytes)
        status, descriptor = create_pool(config)
        self.assertEqual(status, PoolStatus.Ok)
        # Pools outlive every attachment until destroyed. Cleanups run last-in
        # first-out, so this runs after any detach registered by _attach().
        self.addCleanup(self._destroy_checked, descriptor)
        return descriptor

    def _attach(self, descriptor):
        result = attach_pool(descriptor)
        status, pool = result.status, result.pool
        self.assertEqual(status, PoolStatus.Ok)
        self.addCleanup(detach_pool, pool)
        return result

    def _metadata(self):
        # Create and attach a pool. Returns just its SharedMetadata.
        descriptor = self._create()
        return self._attach(descriptor).metadata

    def _claim(self, metadata, hash):
        # Claim a slot for hash and check that it was reserved.
        reservation = metadata.claim(hash, POOL_ID)
        self.assertIsInstance(reservation, SlotReservation)
        return reservation

    def _publish(self, metadata, hash, chunks=None):
        # Claim a slot for hash and publish it. Returns the reservation.
        reservation = self._claim(metadata, hash)
        slot = reservation.slot
        if chunks is None:
            metadata.publish(hash, slot.pool_id, slot.slot_id, reservation.generation)
        else:
            metadata.publish(
                hash, slot.pool_id, slot.slot_id, reservation.generation, chunks
            )
        return reservation

    # attach_pool() and AttachResult

    def test_attach_returns_pool_and_metadata(self):
        descriptor = self._create()
        result = self._attach(descriptor)

        self.assertEqual(result.status, PoolStatus.Ok)
        self.assertIsNotNone(result.pool)
        self.assertIsInstance(result.metadata, SharedMetadata)
        self.assertEqual(result.pool.slot_count(), NUM_SLOTS)

        # Reading pool again gives the same object, not a second attachment
        self.assertIs(result.pool, result.pool)

    def test_failed_attach_has_no_pool_or_metadata(self):
        descriptor = self._create()
        self.assertEqual(destroy_pool(descriptor), PoolStatus.Ok)

        # A pool that is gone attaches as NotFound, with nothing attached
        result = attach_pool(descriptor)
        self.assertEqual(result.status, PoolStatus.NotFound)
        self.assertIsNone(result.pool)
        self.assertIsNone(result.metadata)

    def test_pool_and_metadata_lifetimes_are_independent(self):
        descriptor = self._create()

        # Detaching the pool does not invalidate the directory
        first = self._attach(descriptor)
        first_pool, first_metadata = first.pool, first.metadata
        self._publish(first_metadata, HASH_A)
        detach_pool(first_pool)
        self.assertIsNotNone(first_metadata.lookup(HASH_A))

        # Dropping the directory does not invalidate the pool. The result
        # holds a reference to the directory too, so drop it as well.
        second = self._attach(descriptor)
        second_pool, second_metadata = second.pool, second.metadata
        del second_metadata, second
        gc.collect()
        self.assertEqual(second_pool.slot_count(), NUM_SLOTS)

    # claim()

    def test_claim_returns_reservation(self):
        metadata = self._metadata()

        reservation = metadata.claim(HASH_A, POOL_ID)

        self.assertIsInstance(reservation, SlotReservation)
        self.assertEqual(reservation.status, SlotStatus.RESERVED)
        self.assertEqual(reservation.slot.pool_id, POOL_ID)
        self.assertLess(reservation.slot.slot_id, NUM_SLOTS)

    def test_duplicate_claim_is_slot_utilized(self):
        metadata = self._metadata()
        reservation = self._claim(metadata, HASH_A)

        # Claiming the same hash again hands back the existing slot
        before = metadata.claim(HASH_A, POOL_ID)
        self.assertIsInstance(before, SlotUtilized)
        self.assertEqual(before.status, SlotStatus.RESERVED)
        self.assertEqual(before.slot.slot_id, reservation.slot.slot_id)

        # Once published, the same claim reports the slot as VALID
        slot = reservation.slot
        metadata.publish(HASH_A, slot.pool_id, slot.slot_id, reservation.generation)
        after = metadata.claim(HASH_A, POOL_ID)
        self.assertIsInstance(after, SlotUtilized)
        self.assertEqual(after.status, SlotStatus.VALID)

    def test_claim_beyond_capacity_is_pool_full(self):
        metadata = self._metadata()
        for i in range(NUM_SLOTS):
            self._claim(metadata, HASH_A + i)

        full = metadata.claim(HASH_B, POOL_ID)

        self.assertIsInstance(full, PoolFull)
        self.assertEqual(full.pool_id, POOL_ID)

    # publish()

    def test_publish_makes_slot_visible(self):
        metadata = self._metadata()
        reservation = self._claim(metadata, HASH_A)
        self.assertIsNone(metadata.lookup(HASH_A))

        slot = reservation.slot
        metadata.publish(HASH_A, slot.pool_id, slot.slot_id, reservation.generation)

        found = metadata.lookup(HASH_A)
        self.assertIsNotNone(found)
        self.assertEqual(found.slot_id, slot.slot_id)

    def test_publish_wrong_generation_raises(self):
        metadata = self._metadata()
        reservation = self._claim(metadata, HASH_A)
        slot = reservation.slot

        with self.assertRaises(RuntimeError):
            metadata.publish(
                HASH_A, slot.pool_id, slot.slot_id, reservation.generation + 1
            )

        # The slot was not published
        self.assertIsNone(metadata.lookup(HASH_A))

    # lookup()

    def test_lookup_misses_until_published(self):
        metadata = self._metadata()

        # Nothing inserted
        self.assertIsNone(metadata.lookup(HASH_A))

        # Claimed but not published
        self._claim(metadata, HASH_A)
        self.assertIsNone(metadata.lookup(HASH_A))

    def test_lookup_hit_returns_slot_ref(self):
        metadata = self._metadata()
        reservation = self._publish(metadata, HASH_A)

        found = metadata.lookup(HASH_A)

        self.assertIsInstance(found, SlotRef)
        self.assertEqual(found.pool_id, reservation.slot.pool_id)
        self.assertEqual(found.slot_id, reservation.slot.slot_id)

    # abort()

    def test_abort_frees_slot(self):
        metadata = self._metadata()
        reservations = [self._claim(metadata, HASH_A + i) for i in range(NUM_SLOTS)]
        self.assertIsInstance(metadata.claim(HASH_B, POOL_ID), PoolFull)

        # Abort the first reservation
        aborted = reservations[0]
        metadata.abort(
            HASH_A, aborted.slot.pool_id, aborted.slot.slot_id, aborted.generation
        )
        self.assertIsNone(metadata.lookup(HASH_A))

        # The first slot is claimable again
        again = metadata.claim(HASH_B, POOL_ID)
        self.assertIsInstance(again, SlotReservation)
        self.assertEqual(again.slot.slot_id, aborted.slot.slot_id)

    def test_abort_published_slot_raises(self):
        metadata = self._metadata()
        reservation = self._publish(metadata, HASH_A)
        slot = reservation.slot

        # Only a RESERVED slot can be aborted
        with self.assertRaises(RuntimeError):
            metadata.abort(HASH_A, slot.pool_id, slot.slot_id, reservation.generation)

        # The slot is still published
        self.assertIsNotNone(metadata.lookup(HASH_A))

    # evict()

    def test_evict_removes_entry_and_frees_slot(self):
        metadata = self._metadata()
        for i in range(NUM_SLOTS):
            self._publish(metadata, HASH_A + i)
        self.assertIsInstance(metadata.claim(HASH_B, POOL_ID), PoolFull)

        self.assertTrue(metadata.evict(HASH_A))

        # The entry is gone and the slot can be claimed again
        self.assertIsNone(metadata.lookup(HASH_A))
        self.assertIsInstance(metadata.claim(HASH_B, POOL_ID), SlotReservation)

    def test_evict_unknown_hash_returns_false(self):
        metadata = self._metadata()

        self.assertFalse(metadata.evict(HASH_UNKNOWN))

    # chunk_desc_at()

    def test_chunks_round_trip(self):
        metadata = self._metadata()
        chunks = [ChunkEntry(1, 1024), ChunkEntry(2, 2048)]
        reservation = self._publish(metadata, HASH_A, chunks)

        read = metadata.chunk_desc_at(reservation.slot.slot_id)

        self.assertEqual(
            [(chunk.domain_id, chunk.size) for chunk in read],
            [(1, 1024), (2, 2048)],
        )

    def test_chunks_default_to_empty(self):
        metadata = self._metadata()
        reservation = self._publish(metadata, HASH_A)

        self.assertEqual(metadata.chunk_desc_at(reservation.slot.slot_id), [])

    def test_chunk_desc_at_out_of_range_raises(self):
        metadata = self._metadata()

        # std::out_of_range from flex translates to IndexError in pybind11
        with self.assertRaises(IndexError):
            metadata.chunk_desc_at(NUM_SLOTS)

    # release_slot()

    def test_release_slot_does_not_raise(self):
        metadata = self._metadata()
        reservation = self._publish(metadata, HASH_A)
        found = metadata.lookup(HASH_A)

        # flex implements release_slot as a no-op; the call must succeed and leave the entry in place
        metadata.release_slot(found.slot_id)
        self.assertEqual(metadata.lookup(HASH_A).slot_id, reservation.slot.slot_id)

    # Value types

    def test_value_types_are_reachable(self):
        # The three SlotStatus values are distinct
        self.assertNotEqual(SlotStatus.EMPTY, SlotStatus.RESERVED)
        self.assertNotEqual(SlotStatus.RESERVED, SlotStatus.VALID)
        self.assertNotEqual(SlotStatus.EMPTY, SlotStatus.VALID)

        # claim() never returns PoolUnavailable today, so it can only be built
        self.assertIsInstance(PoolUnavailable(), PoolUnavailable)

        # ChunkEntry is the one value type callers build, and it is read-only
        entry = ChunkEntry(7, 4096)
        self.assertEqual(entry.domain_id, 7)
        self.assertEqual(entry.size, 4096)
        with self.assertRaises(AttributeError):
            entry.size = 1


if __name__ == "__main__":
    run_tests()
