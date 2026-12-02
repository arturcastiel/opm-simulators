// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
/*
  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 2 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.

  Consult the COPYING file in the top-level source directory of this
  module for the precise wording of the license and the list of
  copyright holders.
*/
/*!
 * \file
 * \brief For benchmarks, with OPM_ASSEMBLY_STRUCTURE defined: which derivative
 *        slots of the storage and flux terms of the flash model are nonzero.
 *
 * Each named quantity tallies how often it was evaluated and how many of its
 * derivative slots were nonzero; the table goes to stderr at exit. The
 * counts are those of the calling thread: all of them in a run with one
 * thread.
 */
#ifndef OPM_ASSEMBLY_STRUCTURE_HH
#define OPM_ASSEMBLY_STRUCTURE_HH

#if defined(OPM_ASSEMBLY_STRUCTURE)

#include <array>
#include <cstdio>
#include <map>
#include <string>

namespace Opm::detail {

struct AssemblyStructure
{
    struct Entry
    {
        long count = 0;    //!< evaluations
        long slots = 0;    //!< derivative slots in all of them
        long nonzero = 0;  //!< nonzero derivative slots
        long zeroValue = 0; //!< evaluations whose value is zero
        std::array<long, 16> histogram{}; //!< evaluations by their number of nonzero slots
    };
    std::map<std::string, Entry> entries;

    template <class Eval>
    void add(const std::string& name, const Eval& value)
    {
        auto& e = entries[name];
        ++e.count;
        int nz = 0;
        for (int k = 0; k < value.size(); ++k) {
            nz += value.derivative(k) != 0.0;
        }
        e.slots += value.size();
        e.nonzero += nz;
        e.zeroValue += value.value() == 0.0;
        ++e.histogram[nz < 16 ? nz : 15];
    }

    void count(const std::string& name)
    {
        ++entries[name].count;
    }

    ~AssemblyStructure()
    {
        std::fprintf(stderr, "ASMSTRUCT quantity | evaluations | value zero | slots | nonzero slots | share nonzero | by nonzero slots 0,1,2,...\n");
        for (const auto& [name, e] : entries) {
            std::fprintf(stderr, "ASMSTRUCT %s | %ld | %ld | %ld | %ld | %.4f |", name.c_str(), e.count,
                         e.zeroValue, e.slots, e.nonzero, e.slots ? double(e.nonzero) / e.slots : 0.0);
            for (long h : e.histogram) {
                std::fprintf(stderr, " %ld", h);
            }
            std::fprintf(stderr, "\n");
        }
    }

    static AssemblyStructure& get()
    {
        static thread_local AssemblyStructure structure;
        return structure;
    }
};

} // namespace Opm::detail

#define OPM_ASSEMBLY_TALLY(name, value) ::Opm::detail::AssemblyStructure::get().add(name, value)
#define OPM_ASSEMBLY_COUNT(name) ::Opm::detail::AssemblyStructure::get().count(name)
#else
#define OPM_ASSEMBLY_TALLY(name, value) ((void)0)
#define OPM_ASSEMBLY_COUNT(name) ((void)0)
#endif

#endif // OPM_ASSEMBLY_STRUCTURE_HH
