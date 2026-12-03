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
 * \ingroup FlashModel
 *
 * \brief Declares the parameters for the compositional
 *        multi-phase model based on flash calculations.
 */
#ifndef EWOMS_PTFLASH_PARAMETERS_HH
#define EWOMS_PTFLASH_PARAMETERS_HH

#include <opm/models/flash/flashparameters.hh>

namespace Opm::Parameters {

//! Two-phase flash method
struct FlashTwoPhaseMethod { static constexpr auto value = "ssi+newton"; };

//! The verbosity level of the flash solver
struct FlashVerbosity { static constexpr int value = 0; };

//! Predict a cell's two-phase flash from its last answer and the sensitivities
//! of that answer; the flash only checks the prediction
struct FlashPredictSplit { static constexpr bool value = false; };

//! An accepted prediction takes the remembered sensitivities as its derivatives
struct FlashReuseDerivatives { static constexpr bool value = false; };

//! Skip the stability test of a single-phase cell whose last test was decisive
//! and whose state has hardly changed since
struct FlashPhaseMemory { static constexpr bool value = false; };

//! After the first update of a time step, a single phase whose equation of state
//! has one root keeps the phase label of the cell's previous Newton iterate
struct FlashKeepSinglePhaseLabel { static constexpr bool value = false; };

//! With the energy equation: the energy primary variable, "temperature" [K]
//! or "enthalpy" (the molar enthalpy of the hydrocarbon mixture [J/mol], whose
//! temperature an isenthalpic flash finds)
struct EnergyPrimaryVariable { static constexpr auto value = "temperature"; };

//! With the temperature primary: also run the isenthalpic flash of every cell
//! on the enthalpy of its flashed state, for its cost and agreement only; the
//! simulation does not use the result
struct FlashPhShadow { static constexpr bool value = false; };

//! Temperature tolerance [K] of the isenthalpic flash
template <class Scalar>
struct FlashPhTemperatureTolerance { static constexpr Scalar value = 1e-8; };

} // namespace Opm::Parameters

#endif
