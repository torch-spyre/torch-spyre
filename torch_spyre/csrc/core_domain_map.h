/*
 * Copyright 2026 The Torch-Spyre Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstdint>
#include <vector>

namespace spyre {

// Memory domain id (the index) -> the cores local to that domain. The same
// shape as Flex's MemoryDomain::core_affinity, and domains may overlap: on
// 1p5 a core at the edge of a domain is local to two of them.
using CoreAffinity = std::vector<std::vector<uint32_t>>;

// Where shards and localized replicas go, derived from a CoreAffinity for one
// active core count. Domain ids here are LOGICAL: ids of the core_affinity()
// table, which on a device with fewer Flex domains (emulation, VF) are folded
// onto Flex's by flex_domain() only at allocation time.
struct CoreDomainMap {
  // core_to_domain[c]: the home domain of core c. Shard c, and the per-core
  // replica copy c, are placed there.
  std::vector<uint32_t> core_to_domain;
  // The distinct home domains, ascending. One "hbm_group" copy per entry:
  // copy j lives in domains[j], so every copy has at least one reader.
  std::vector<uint32_t> domains;
  // core_to_group[c]: the index in `domains` of core c's home domain, i.e. the
  // "hbm_group" copy that core c reads.
  std::vector<uint32_t> core_to_group;
};

// The core -> memory domain table torch-spyre places by. TEMPORARY BRIDGE:
// the table is the REAL 1p5 table of Flex's Device1p5MemoryTopology::populate
// (flex/src/memory_interface/1p5/device_1p5_memory_topology.cpp), which Flex
// owns. torch-spyre carries a copy only because Flex cannot report it on the
// emulated and VF devices: EMUL1p5 has 4 synthetic, disjoint domains and a VF
// has one, and Flex's Bind places an allocation only into pre-allocated
// regions of the domain it names, so a domain the device lacks cannot be
// bound. Emulation also runs on 1p0 addressing, which has too few usable
// tensor segments to back 8 domains. What torch-spyre owns for good is the
// policy below (home domains, copy counts, readers), not this table. On native
// 1p5 (#5830) this function returns Flex's own topology and flex_domain() is
// the identity; the table and the fold are only needed for the emulated and VF
// devices. The rest of the placement code does not change.
const CoreAffinity& core_affinity();

// Pick each core's home domain from `affinity`: of the domains listing the
// core, the one that is home to the fewest lower-numbered cores so far (ties
// to the lowest id). That spreads cores evenly over overlapping domains: on
// the 1p5 table core c gets domain c / 2. Throws std::invalid_argument if
// num_cores is 0 or a core has no domain listing it.
CoreDomainMap build_core_domain_map(const CoreAffinity& affinity,
                                    uint32_t num_cores);

// build_core_domain_map(core_affinity(), num_cores).
CoreDomainMap core_domain_map(uint32_t num_cores);

// The Flex memory domain a logical domain is bound to when the device has
// num_flex_domains of them. The identity on native 1p5 (8 domains); on
// emulation (4) and VF (1) it folds the logical domains onto the ones Flex
// has, because Flex cannot bind to a domain the device lacks. Part of the
// temporary bridge above, needed only on those devices. Mirrored in Python by
// fold_domain (torch_spyre/sharding.py): change both.
inline uint32_t flex_domain(uint32_t logical_domain,
                            uint32_t num_flex_domains) {
  return logical_domain % num_flex_domains;
}

}  // namespace spyre
