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

//! Start the stability trials of a single-phase cell at the stationary points
//! they reached in the cell's last test
struct FlashWarmStabilityTrials { static constexpr bool value = false; };

//! With warm stability trials, grow only the trial that reached a stationary
//! point in the cell's last test when the other collapsed (approximate)
struct FlashSingleSidedStability { static constexpr bool value = false; };

//! With the phase memory, skip only cells whose last test had both trials
//! collapse, while the relative moves stay below a tenth of the critical
//! distance (approximate)
struct FlashLambdaSkip { static constexpr bool value = false; };

} // namespace Opm::Parameters

#endif
