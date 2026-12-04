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
 *
 * \brief The TPFA linearizer takes the flux terms of the last linearization
 *        where the model's cached quantities are the same.
 *
 *        - The first linearization of a time step after the one the previous
 *          step converged on (a new time level and step size, the same
 *          quantities) gives the system of a linearization that computes
 *          every flux again, bit for bit.
 *        - After the quantities change, the linearization gives the system of
 *          one that computes every flux again, bit for bit: the kept flux
 *          terms of the old quantities are not taken.
 */
#include "config.h"

#define BOOST_TEST_MODULE TpfaFluxReuse
#include <boost/test/unit_test.hpp>

#include "SimulatorFixture.hpp"

#include <opm/simulators/flow/FlowGenericProblem_impl.hpp>

#include <flowexperimental/comp/flow_comp.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

// Two columns of three cells: gas over oil with water below, a pressure that
// differs from cell to cell, so that every face carries a flux of every phase.
const std::string deck = R"(RUNSPEC
METRIC
OIL
GAS
WATER
DIMENS
2 1 3 /
COMPS
3 /
FULLIMP
START
1 'JAN' 2016 /
UNIFOUT

GRID
DX
6*10 /
DY
6*10 /
DZ
6*2 /
TOPS
2*1000 /
PERMX
6*100 /
PERMY
6*100 /
PERMZ
6*50 /
PORO
6*0.2 /

PROPS
CNAMES
CO2
METHANE
DECANE
/
EOS
PR /
BIC
0
0
0
/
ACF
0.22394 0.01142 0.4884 /
PCRIT
73.773 45.992 21.03 /
TCRIT
304.128 190.564 617.7 /
MW
44.00 16.04 142.28 /
VCRIT
0.09412 0.09863 0.60980 /
SGFN
0.0  0.00 0.0
0.1  0.00 0.0
0.2  0.05 0.0
0.4  0.10 0.0
0.6  0.40 0.0
0.8  0.60 0.0
0.99 0.70 0.0
/
SWFN
0.01 0.00 0.0
0.20 0.00 0.0
0.40 0.01 0.0
0.60 0.20 0.0
0.80 0.80 0.0
1.00 1.00 0.0
/
SOF3
0.0  0.00 0.0
0.1  0.00 0.0
0.2  0.05 0.05
0.4  0.10 0.10
0.6  0.40 0.40
0.8  0.60 0.60
0.99 0.70 0.70
/
STCOND
15.0 1.0 /
ROCK
68.9476 1.0e-5 /
PVTW
75.0 1.03 4.0E-5 0.3 0.0 /
DENSITY
800.0 1000.0 1.0 /

SOLUTION
PRESSURE
60 75 70 90 85 95 /
SGAS
0.3 0.3 0.2 0.2 0.1 0.1 /
SWAT
0.2 0.2 0.3 0.3 0.6 0.6 /
TEMPI
6*150 /
ZMF
0.1 0.2 0.1 0.2 0.1 0.2
0.6 0.5 0.4 0.3 0.2 0.1
0.3 0.3 0.5 0.5 0.7 0.7 /

SCHEDULE
TSTEP
1.0 /
END
)";

using TypeTag = Opm::Properties::TTag::FlowCompProblem<3, true>;
using Simulator = Opm::GetPropType<TypeTag, Opm::Properties::Simulator>;
using GlobalEqVector = Opm::GetPropType<TypeTag, Opm::Properties::GlobalEqVector>;
using SparseMatrixAdapter = Opm::GetPropType<TypeTag, Opm::Properties::SparseMatrixAdapter>;
using Matrix = typename SparseMatrixAdapter::IstlMatrix;
using Indices = Opm::GetPropType<TypeTag, Opm::Properties::Indices>;

struct System
{
    GlobalEqVector residual;
    Matrix matrix;
};

System linearize(Simulator& simulator)
{
    auto& linearizer = simulator.model().linearizer();
    linearizer.linearizeDomain();
    return {linearizer.residual(), linearizer.jacobian().istlMatrix()};
}

// The same entries, bit for bit (signed zeros apart).
bool sameBits(const System& a, const System& b)
{
    if (a.residual.size() != b.residual.size() || a.matrix.N() != b.matrix.N()) {
        return false;
    }
    for (std::size_t row = 0; row < a.residual.size(); ++row) {
        if (std::memcmp(&a.residual[row], &b.residual[row], sizeof(a.residual[row])) != 0) {
            return false;
        }
    }
    for (auto rowA = a.matrix.begin(), rowB = b.matrix.begin(); rowA != a.matrix.end(); ++rowA, ++rowB) {
        for (auto colA = rowA->begin(), colB = rowB->begin(); colA != rowA->end(); ++colA, ++colB) {
            if (colA.index() != colB.index() || std::memcmp(&*colA, &*colB, sizeof(*colA)) != 0) {
                return false;
            }
        }
    }
    return true;
}

bool sameMatrix(const System& a, const System& b)
{
    System c = b;
    c.residual = a.residual;
    return sameBits(a, c);
}

} // namespace

using Opm::SimulatorFixture;
BOOST_GLOBAL_FIXTURE(SimulatorFixture);

BOOST_AUTO_TEST_CASE(FluxTermsOfTheSameQuantities)
{
    const auto dir = std::filesystem::temp_directory_path() / "test_tpfa_flux_reuse";
    std::filesystem::create_directories(dir);
    const auto deck_file = dir / "FLUX_REUSE.DATA";
    std::ofstream(deck_file) << deck;

    auto simulator = Opm::initSimulator<TypeTag>(deck_file.c_str(), "test_tpfa_flux_reuse");
    auto& model = simulator->model();
    auto& linearizer = model.linearizer();
    model.applyInitialSolution();
    simulator->setEpisodeIndex(-1);
    simulator->setEpisodeLength(0.0);
    simulator->startNextEpisode(/*episodeStartTime=*/0.0, /*episodeLength=*/86400.0);
    simulator->setTimeStepSize(86400.0);
    simulator->problem().beginEpisode();
    simulator->problem().resetIterationForNewTimestep();
    simulator->problem().beginTimeStep();
    model.invalidateAndUpdateIntensiveQuantities(/*timeIdx=*/0);

    // the linearization a step converges on
    const System converged = linearize(*simulator);

    // the next time step at the same quantities: new time level, new step size
    model.advanceTimeLevel();
    simulator->setTimeStepSize(2 * 86400.0);
    const System next = linearize(*simulator);
    // the stored transmissibilities read again, the same: every flux computed
    linearizer.updateDiscretizationParameters();
    const System computed = linearize(*simulator);
    BOOST_CHECK(!sameMatrix(converged, next)); // the storage term changed
    BOOST_CHECK(sameBits(next, computed));

    // new quantities: a cell's pressure changed
    auto& solution = model.solution(/*timeIdx=*/0);
    solution[3][Indices::pressure0Idx] *= 1.01;
    model.invalidateAndUpdateIntensiveQuantities(/*timeIdx=*/0);
    const System changed = linearize(*simulator);
    linearizer.updateDiscretizationParameters();
    const System changedComputed = linearize(*simulator);
    BOOST_CHECK(!sameBits(computed, changed));
    BOOST_CHECK(sameBits(changed, changedComputed));

    std::filesystem::remove_all(dir);
}
