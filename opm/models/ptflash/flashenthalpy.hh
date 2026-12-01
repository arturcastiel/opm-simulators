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
 *
 * \brief Phase enthalpies of the PT-flash model for its energy equation.
 *
 * The molar enthalpy of a phase is the ideal-gas part, from the cp polynomial
 * of each component (ComponentCp, datum: the ideal gas at 298.15 K), plus the
 * departure enthalpy of the cubic equation of state of the fluid system
 * (MixtureEnthalpy, eos_departure model). It is the enthalpy that the
 * isenthalpic flash (PHFlash) inverts, so an energy variable computed with it
 * and a temperature found from it are consistent.
 *
 * The cp polynomials are those shipped with the component classes, found by
 * the component names of the deck (CNAMES). A component without one stops the
 * run at the first enthalpy evaluation.
 */
#ifndef OPM_FLASH_ENTHALPY_HH
#define OPM_FLASH_ENTHALPY_HH

#include <opm/material/components/C1.hpp>
#include <opm/material/components/C10.hpp>
#include <opm/material/components/ComponentCp.hpp>
#include <opm/material/components/H2O.hpp>
#include <opm/material/components/N2.hpp>
#include <opm/material/components/SimpleCO2.hpp>
#include <opm/material/constraintsolvers/MixtureEnthalpy.hpp>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

namespace Opm {

template <class Scalar, class FluidSystem>
class FlashEnthalpy
{
    static constexpr int numComponents = FluidSystem::numComponents;

public:
    using Table = CpTable<Scalar, numComponents>;
    using Enthalpy = MixtureEnthalpy<Scalar, FluidSystem>;

    //! The ideal-gas heat capacity of every component of the fluid system,
    //! found by the component name. Built at the first call, after the fluid
    //! system has been initialised from the deck.
    static const Table& cpTable()
    {
        static const Table table = makeTable_();
        return table;
    }

    /*!
     * \brief Specific enthalpy [J/kg] of phase phaseIdx of a flashed state, on
     *        the cubic root of that phase, with the derivatives of the state.
     *
     * The temperature derivative of the departure part is a central
     * difference (MixtureEnthalpy::departurePhaseEnthalpy); every other
     * derivative is carried by the value type.
     */
    template <class FluidState>
    static typename FluidState::ValueType
    specificPhaseEnthalpy(const FluidState& fluidState,
                          const unsigned phaseIdx,
                          const unsigned eosRegionIdx)
    {
        return Enthalpy::departurePhaseEnthalpy(fluidState, phaseIdx, cpTable(), eosRegionIdx)
             / fluidState.averageMolarMass(phaseIdx);
    }

private:
    static std::string upper_(std::string_view s)
    {
        std::string out(s);
        std::ranges::transform(out, out.begin(),
                               [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return out;
    }

    static ComponentCp<Scalar> lookup_(const std::string& name)
    {
        if (name == "CO2" || name == "CARBONDIOXIDE")
            return SimpleCO2<Scalar>::idealGasHeatCapacityPolynomial();
        if (name == "C1" || name == "CH4" || name == "METHANE")
            return C1<Scalar>::idealGasHeatCapacityPolynomial();
        if (name == "N2" || name == "NITROGEN")
            return N2<Scalar>::idealGasHeatCapacityPolynomial();
        if (name == "C10" || name == "NC10" || name == "DECANE")
            return C10<Scalar>::idealGasHeatCapacityPolynomial();
        if (name == "H2O" || name == "WATER")
            return H2O<Scalar>::idealGasHeatCapacityPolynomial();
        throw std::runtime_error("Thermal compositional run: no ideal-gas heat capacity for "
                                 "component '" + name + "' (known: CO2, C1, N2, C10, H2O)");
    }

    static Table makeTable_()
    {
        Table table{};
        for (int compIdx = 0; compIdx < numComponents; ++compIdx) {
            table[compIdx] = lookup_(upper_(FluidSystem::componentName(compIdx)));
        }
        return table;
    }
};

} // namespace Opm

#endif // OPM_FLASH_ENTHALPY_HH
