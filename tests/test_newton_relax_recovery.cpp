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

#include "config.h"

#define BOOST_TEST_MODULE NewtonRelaxRecovery
#include <boost/test/unit_test.hpp>

#include <opm/simulators/flow/NewtonRelaxationRecovery.hpp>

#include <stdexcept>
#include <vector>

using Opm::NewtonRelaxationRecovery;
using Rule = NewtonRelaxationRecovery::Rule;
using History = std::vector<std::vector<double>>;

namespace {

const History falling{{1.0e-3, 2.0e-3}, {1.0e-4, 2.0e-4}};
const History oneRising{{1.0e-3, 2.0e-3}, {1.0e-4, 3.0e-3}};

}

BOOST_AUTO_TEST_CASE(ReadsTheRule)
{
    BOOST_CHECK(NewtonRelaxationRecovery{}.rule() == Rule::Off);
    BOOST_CHECK(NewtonRelaxationRecovery{"off"}.rule() == Rule::Off);

    const NewtonRelaxationRecovery reset{"reset:2"};
    BOOST_CHECK(reset.rule() == Rule::Reset);
    BOOST_CHECK_EQUAL(reset.iterations(), 2);
    BOOST_CHECK(NewtonRelaxationRecovery{"step:1"}.rule() == Rule::Step);
    BOOST_CHECK(NewtonRelaxationRecovery{"mono:3"}.rule() == Rule::Monotone);
    BOOST_CHECK(NewtonRelaxationRecovery{"rate:1"}.rule() == Rule::Rate);
    BOOST_CHECK_EQUAL(NewtonRelaxationRecovery{"mono:3"}.iterations(), 3);

    for (const auto* bad : {"", "on", "reset", "reset:", "reset:0", "reset:-1", "reset:x", "dampen:1"}) {
        BOOST_CHECK_THROW(NewtonRelaxationRecovery{bad}, std::invalid_argument);
    }
}

BOOST_AUTO_TEST_CASE(OffKeepsTheLoweredRelaxation)
{
    NewtonRelaxationRecovery off;
    for (int it = 0; it < 5; ++it) {
        BOOST_CHECK_EQUAL(off.relaxation(false, 0.9, 0.1, falling, false), 0.9);
    }
}

BOOST_AUTO_TEST_CASE(ResetAfterKQuietIterations)
{
    NewtonRelaxationRecovery reset{"reset:2"};
    BOOST_CHECK_EQUAL(reset.relaxation(true, 0.9, 0.1, falling, false), 0.9);
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.9, 0.1, falling, false), 0.9);
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.9, 0.1, falling, false), 1.0);
}

BOOST_AUTO_TEST_CASE(AnOscillationRestartsTheCount)
{
    NewtonRelaxationRecovery reset{"reset:2"};
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.9, 0.1, falling, false), 0.9);
    BOOST_CHECK_EQUAL(reset.relaxation(true, 0.8, 0.1, falling, false), 0.8);
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.8, 0.1, falling, false), 0.8);
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.8, 0.1, falling, false), 1.0);
}

BOOST_AUTO_TEST_CASE(ANewTimeStepRestartsTheCount)
{
    NewtonRelaxationRecovery reset{"reset:2"};
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.9, 0.1, falling, false), 0.9);
    reset.beginTimeStep();
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.9, 0.1, falling, false), 0.9);
    BOOST_CHECK_EQUAL(reset.relaxation(false, 0.9, 0.1, falling, false), 1.0);
}

BOOST_AUTO_TEST_CASE(StepRaisesByTheIncrementUpToExactlyOne)
{
    NewtonRelaxationRecovery step{"step:1"};
    // the stabilization's own arithmetic: 1 - 0.1 - 0.1 - 0.1
    double relaxation = 1.0;
    for (int i = 0; i < 3; ++i) {
        relaxation -= 0.1;
    }
    relaxation = step.relaxation(false, relaxation, 0.1, falling, false);
    BOOST_CHECK_CLOSE(relaxation, 0.8, 1e-10);
    relaxation = step.relaxation(false, relaxation, 0.1, falling, false);
    BOOST_CHECK_CLOSE(relaxation, 0.9, 1e-10);
    relaxation = step.relaxation(false, relaxation, 0.1, falling, false);
    BOOST_CHECK_EQUAL(relaxation, 1.0);
}

BOOST_AUTO_TEST_CASE(MonotoneNeedsEveryNormToFall)
{
    NewtonRelaxationRecovery mono{"mono:1"};
    BOOST_CHECK_EQUAL(mono.relaxation(false, 0.9, 0.1, oneRising, false), 0.9);
    BOOST_CHECK_EQUAL(mono.relaxation(false, 0.9, 0.1, History{{1.0e-3, 2.0e-3}}, false), 0.9);
    BOOST_CHECK_EQUAL(mono.relaxation(false, 0.9, 0.1, falling, false), 1.0);
}

BOOST_AUTO_TEST_CASE(RateNeedsTheDampedContraction)
{
    // at relaxation 0.9 every norm must fall to 1.2 * 0.1 = 0.12 of its value
    NewtonRelaxationRecovery rate{"rate:1"};
    const History slow{{1.0e-3, 2.0e-3}, {1.0e-4, 5.0e-4}};    // 0.1 and 0.25
    const History damped{{1.0e-3, 2.0e-3}, {1.0e-4, 2.2e-4}};  // 0.1 and 0.11
    BOOST_CHECK_EQUAL(rate.relaxation(false, 0.9, 0.1, slow, false), 0.9);
    BOOST_CHECK_EQUAL(rate.relaxation(false, 0.9, 0.1, damped, false), 1.0);
    // at relaxation 0.5 a contraction to 0.5 is the damped rate
    NewtonRelaxationRecovery half{"rate:1"};
    const History halving{{1.0e-3, 2.0e-3}, {5.0e-4, 1.0e-3}};
    BOOST_CHECK_EQUAL(half.relaxation(false, 0.5, 0.1, halving, false), 1.0);
    BOOST_CHECK_EQUAL(NewtonRelaxationRecovery{"rate:1"}.relaxation(false, 0.9, 0.1, halving, false), 0.9);
}

BOOST_AUTO_TEST_CASE(NothingToRecoverAtOne)
{
    NewtonRelaxationRecovery reset{"reset:1"};
    BOOST_CHECK_EQUAL(reset.relaxation(false, 1.0, 0.1, falling, false), 1.0);
}
