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

#include "core_domain_map.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace spyre {

const CoreAffinity& core_affinity() {
  // One domain per HBM half-stack, as in Device1p5MemoryTopology::populate.
  // Runs of three cores overlap by one core with the next domain; the second
  // half-stack of HBM 1 and of HBM 3 has two.
  static const CoreAffinity kAffinity = {
      {0, 1, 2},     // HBM 0, half-stack 0
      {2, 3, 4},     // HBM 0, half-stack 1
      {4, 5, 6},     // HBM 1, half-stack 0
      {6, 7},        // HBM 1, half-stack 1
      {8, 9, 10},    // HBM 2, half-stack 0
      {10, 11, 12},  // HBM 2, half-stack 1
      {12, 13, 14},  // HBM 3, half-stack 0
      {14, 15},      // HBM 3, half-stack 1
  };
  return kAffinity;
}

CoreDomainMap build_core_domain_map(const CoreAffinity& affinity,
                                    uint32_t num_cores) {
  if (num_cores == 0) {
    throw std::invalid_argument("a core-to-domain map needs at least one core");
  }
  // Every active core needs a domain. Checked before anything is sized by
  // num_cores, so a huge count fails here, at the first unlisted core, instead
  // of allocating.
  std::set<uint32_t> listed;
  for (const std::vector<uint32_t>& cores : affinity) {
    listed.insert(cores.begin(), cores.end());
  }
  for (uint32_t c = 0; c < num_cores; ++c) {
    if (listed.count(c) == 0) {
      throw std::invalid_argument("no memory domain lists core " +
                                  std::to_string(c));
    }
  }
  // listing[c]: the domains that list core c, ascending. Cores at or past
  // num_cores are inactive and ignored.
  std::vector<std::vector<uint32_t>> listing(num_cores);
  for (uint32_t d = 0; d < affinity.size(); ++d) {
    for (uint32_t core : affinity[d]) {
      if (core < num_cores &&
          (listing[core].empty() || listing[core].back() != d)) {
        listing[core].push_back(d);
      }
    }
  }

  CoreDomainMap map;
  map.core_to_domain.resize(num_cores);
  std::vector<uint32_t> load(affinity.size(), 0);
  for (uint32_t c = 0; c < num_cores; ++c) {
    uint32_t home = listing[c].front();
    for (uint32_t d : listing[c]) {
      if (load[d] < load[home]) {
        home = d;
      }
    }
    ++load[home];
    map.core_to_domain[c] = home;
  }

  map.domains = map.core_to_domain;
  std::sort(map.domains.begin(), map.domains.end());
  map.domains.erase(std::unique(map.domains.begin(), map.domains.end()),
                    map.domains.end());
  map.core_to_group.resize(num_cores);
  for (uint32_t c = 0; c < num_cores; ++c) {
    map.core_to_group[c] = static_cast<uint32_t>(
        std::lower_bound(map.domains.begin(), map.domains.end(),
                         map.core_to_domain[c]) -
        map.domains.begin());
  }
  return map;
}

CoreDomainMap core_domain_map(uint32_t num_cores) {
  return build_core_domain_map(core_affinity(), num_cores);
}

}  // namespace spyre
