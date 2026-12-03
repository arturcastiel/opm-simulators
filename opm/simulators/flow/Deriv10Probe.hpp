/*
  Copyright 2026 Equinor ASA.

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/
/*!
 * \file
 * \brief Measurement switches of the deriv10 study (not for merging): the
 *        environment variable OPM_DERIV10 selects the behaviour at run time,
 *        so that one binary times both.
 *
 * Words in OPM_DERIV10 (any order, any separator):
 *  - eager:   the cell update constructs its parameter cache with derivatives
 *             before the flash, as before;
 *  - nostore: the linearization keeps no storage derivatives and the CPR
 *             weights compute the storage term again, as before;
 *  - check:   the CPR weights compute the storage term again and compare its
 *             derivatives with the kept ones bit for bit; the counts are
 *             printed to stderr at exit ("DERIV10CHECK ...").
 */
#ifndef OPM_DERIV10_PROBE_HPP
#define OPM_DERIV10_PROBE_HPP

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Opm::Deriv10Probe {

inline bool word(const char* name)
{
    const char* value = std::getenv("OPM_DERIV10");
    return value != nullptr && std::strstr(value, name) != nullptr;
}

inline bool eagerCache()
{
    static const bool on = word("eager");
    return on;
}

inline bool noStore()
{
    static const bool on = word("nostore");
    return on;
}

inline bool check()
{
    static const bool on = word("check");
    return on;
}

struct CheckCounts
{
    std::atomic<long> cells{0};
    std::atomic<long> mismatches{0};
    std::atomic<long> missing{0};

    ~CheckCounts()
    {
        if (check()) {
            std::fprintf(stderr, "DERIV10CHECK cells %ld mismatches %ld missing %ld\n",
                         cells.load(), mismatches.load(), missing.load());
        }
    }
};

inline CheckCounts checkCounts;

//! Count one cell's comparison: kept derivatives against recomputed ones,
//! bit for bit (as doubles, so +0 and -0 compare equal; NaN never does).
template <class Kept, class Storage>
void compare(const Kept* kept, const Storage& storage, int numEq)
{
    if (kept == nullptr) {
        ++checkCounts.missing;
        return;
    }
    ++checkCounts.cells;
    for (int ii = 0; ii < numEq; ++ii) {
        for (int jj = 0; jj < numEq; ++jj) {
            if (!((*kept)[ii][jj] == storage[ii].derivative(jj))) {
                ++checkCounts.mismatches;
                return;
            }
        }
    }
}

} // namespace Opm::Deriv10Probe

#endif // OPM_DERIV10_PROBE_HPP
