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

// The thermal laws of the deck (HEATCR, THCONR, ...) for the compositional fluid
// system of flow_comp3_2p_thermal. opm-common instantiates the law manager for
// the black-oil fluid system only; this unit adds the compositional one from
// the same implementation.

#include "config.h"

#include <opm/material/thermal/EclThermalLawManager.cpp>

#include <opm/material/fluidsystems/GenericOilGasWaterFluidSystem.hpp>

template class Opm::EclThermalLawManager<double, Opm::GenericOilGasWaterFluidSystem<double, 3, false>>;
