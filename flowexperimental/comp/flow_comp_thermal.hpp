/*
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
#ifndef FLOW_COMP_THERMAL_HPP
#define FLOW_COMP_THERMAL_HPP

// The thermal PT-flash simulator: the compositional model of flow_comp with an
// energy equation and the temperature as a primary variable.
//
// Energy storage: the internal energy of the hydrocarbon phases (specific
// enthalpy from FlashEnthalpy: ideal-gas cp of the components plus the
// departure of the cubic equation of state) and of the rock (HEATCR/HEATCRT or
// SPECROCK, times the rock fraction). Energy flux: the enthalpy the phases
// carry upstream, and conduction (THCONR or THCROCK and friends) with the
// thermal half-transmissibilities of the faces. Wells inject at the
// temperature of WINJTEMP/WTEMP.
//
// Two hydrocarbon phases only: the water phase has no enthalpy here yet.

#include <flowexperimental/comp/flow_comp.hpp>

#include <opm/material/thermal/EnergyModuleType.hpp>

namespace Opm {

template <int numComp>
int dispatchFlowCompThermal(int argc, char** argv);

} // namespace Opm

namespace Opm::Properties {

namespace TTag {

template <int NumComp>
struct FlowCompThermalProblem {
    using InheritsFrom = std::tuple<FlowCompProblem<NumComp, /*EnableWater=*/false>>;
};

} // namespace TTag

template <class TypeTag, int NumComp>
struct EnableEnergy<TypeTag, TTag::FlowCompThermalProblem<NumComp>>
{ static constexpr bool value = true; };

// The problem reads the thermal properties of the rock and the thermal
// half-transmissibilities, and the TPFA linearizer passes them to the faces,
// for this energy module type.
template <class TypeTag, int NumComp>
struct EnergyModuleType<TypeTag, TTag::FlowCompThermalProblem<NumComp>>
{ static constexpr EnergyModules value = EnergyModules::FullyImplicitThermal; };

// The flash propagates the derivatives of the temperature.
template <class TypeTag, int NumComp>
struct FlashSolver<TypeTag, TTag::FlowCompThermalProblem<NumComp>>
{
private:
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;

public:
    using type = Opm::PTFlash<Scalar, FluidSystem, /*isThermal=*/true>;
};

} // namespace Opm::Properties

#endif // FLOW_COMP_THERMAL_HPP
