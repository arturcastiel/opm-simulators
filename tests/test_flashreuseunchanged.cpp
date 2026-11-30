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

// The cell-by-cell update of FlashIntensiveQuantities keeps the cell's last
// flash, without flashing again, only where the reuseUnchanged setting is on,
// the update may warm-start, and the flash inputs are bitwise those of the
// last flash of the same time level.

#include "config.h"

#define BOOST_TEST_MODULE FlashReuseUnchanged
#include <boost/test/unit_test.hpp>

#include <opm/material/densead/Evaluation.hpp>
#include <opm/material/densead/Math.hpp>
#include <opm/models/ptflash/flashintensivequantities.hh>

#include <array>
#include <cmath>
#include <stdexcept>

namespace {

using Evaluation = Opm::DenseAd::Evaluation<double, 3>;

// Fixed molar volumes and properties: only the flash calls are of interest.
struct TestFluidSystem
{
    using Scalar = double;
    static constexpr int numComponents = 3;
    static constexpr int numPhases = 2;
    static constexpr unsigned oilPhaseIdx = 0;
    static constexpr unsigned gasPhaseIdx = 1;
    static constexpr unsigned waterPhaseIdx = 2;

    static bool phaseIsActive(unsigned phase) { return phase < numPhases; }
    static double molarMass(unsigned) { return 0.02; }
    static double acentricFactor(unsigned, unsigned) { return 0.0; }
    static double criticalTemperature(unsigned, unsigned) { return 300.0; }
    static double criticalPressure(unsigned, unsigned) { return 1.0e6; }

    template<class Eval>
    struct ParameterCache {
        explicit ParameterCache(unsigned) {}
        template<class FluidState>
        void updatePhase(const FluidState&, unsigned) {}
        Eval molarVolume(unsigned) const { return Eval{1.0}; }
        Eval correctedMolarVolume(unsigned) const { return Eval{1.0}; }
        void setPvtRegionIndex(unsigned) {}
    };

    template<class FluidState, class Cache>
    static auto density(const FluidState&, const Cache&, unsigned)
    { return typename FluidState::ValueType{700.0}; }

    template<class FluidState, class Cache>
    static auto viscosity(const FluidState&, const Cache&, unsigned)
    { return typename FluidState::ValueType{0.001}; }
};

// A two-phase answer whose liquid fraction depends on the pressure; counts
// its calls and throws when asked.
struct CountingFlash
{
    static inline int calls = 0;
    static inline bool fail = false;

    template<class FluidState, class Method>
    static bool solve(FluidState& fs, Method, double, unsigned, int)
    {
        ++calls;
        if (fail) {
            throw std::runtime_error("flash failed");
        }
        fs.setLvalue(0.3 + 1e-9 * fs.pressure(0));
        for (unsigned phase = 0; phase < 2; ++phase) {
            for (unsigned comp = 0; comp < 3; ++comp) {
                fs.setMoleFraction(phase, comp, fs.moleFraction(comp));
            }
        }
        return false;
    }
};

struct TestMaterialLaw
{
    struct Params {};
    template<class Values, class FluidState>
    static void relativePermeabilities(Values& values, const Params&, const FluidState& fs)
    {
        for (unsigned phase = 0; phase < values.size(); ++phase) {
            values[phase] = fs.saturation(phase);
        }
    }
};

struct TestDiscretization
{
    template<class Context>
    void update(const Context&, unsigned, unsigned) {}

protected:
    double extrusionFactor_ = 1.0;
};

struct TestFluxModule
{
    struct FluxIntensiveQuantities {
        template<class Context>
        void update_(const Context&, unsigned, unsigned) {}
    };
};

struct TestGridView { static constexpr int dimensionworld = 3; };

struct TestContext {};

} // namespace

namespace Opm::Properties {
namespace TTag {
struct FlashReuseTest {};
} // namespace TTag

#define TEST_TYPE_PROPERTY(Name, ...) \
    template<class TypeTag> \
    struct Name<TypeTag, TTag::FlashReuseTest> { using type = __VA_ARGS__; }
TEST_TYPE_PROPERTY(Scalar, double);
TEST_TYPE_PROPERTY(Evaluation, ::Evaluation);
TEST_TYPE_PROPERTY(FluidSystem, TestFluidSystem);
TEST_TYPE_PROPERTY(ElementContext, TestContext);
TEST_TYPE_PROPERTY(DiscIntensiveQuantities, TestDiscretization);
TEST_TYPE_PROPERTY(FluxModule, TestFluxModule);
TEST_TYPE_PROPERTY(MaterialLaw, TestMaterialLaw);
TEST_TYPE_PROPERTY(MaterialLawParams, TestMaterialLaw::Params);
TEST_TYPE_PROPERTY(GridView, TestGridView);
TEST_TYPE_PROPERTY(ThreadManager, void);
TEST_TYPE_PROPERTY(FlashSolver, CountingFlash);
TEST_TYPE_PROPERTY(Indices, Opm::FlashIndices<TypeTag, 0>);
#undef TEST_TYPE_PROPERTY

#define TEST_VALUE_PROPERTY(Name, Value) \
    template<class TypeTag> \
    struct Name<TypeTag, TTag::FlashReuseTest> { static constexpr auto value = Value; }
TEST_VALUE_PROPERTY(NumComponents, 3);
TEST_VALUE_PROPERTY(NumPhases, 2);
TEST_VALUE_PROPERTY(EnableEnergy, false);
TEST_VALUE_PROPERTY(EnableDiffusion, false);
TEST_VALUE_PROPERTY(EnableWater, false);
#undef TEST_VALUE_PROPERTY
} // namespace Opm::Properties

namespace {

using IntensiveQuantities =
    Opm::FlashIntensiveQuantities<Opm::Properties::TTag::FlashReuseTest>;

// Pressure, then the first two overall mole fractions.
struct TestPrimaryVariables
{
    std::array<double, 3> values{1.0e7, 0.3, 0.2};
    Evaluation makeEvaluation(unsigned index, unsigned timeIdx) const
    {
        return timeIdx == 0 ? Evaluation::createVariable(values[index], static_cast<int>(index))
                            : Evaluation{values[index]};
    }
};

struct TestProblem
{
    double temperature(unsigned, unsigned) const { return temperatureValue; }
    double extrusionFactor() const { return 1.0; }
    unsigned eosRegionIndex(unsigned) const { return 0; }
    unsigned pvtRegionIndex(unsigned) const { return 0; }
    TestMaterialLaw::Params materialLawParams(unsigned) const { return {}; }
    double porosity(unsigned, unsigned) const { return 0.2; }
    double rockCompressibility(unsigned) const { return 0.0; }
    double rockReferencePressure(unsigned) const { return 0.0; }
    Dune::FieldMatrix<double, 3, 3> intrinsicPermeability(unsigned) const
    { return Dune::FieldMatrix<double, 3, 3>{1.0}; }

    double temperatureValue = 350.0;
};

IntensiveQuantities::FlashSettings settings(bool reuseUnchanged)
{
    IntensiveQuantities::FlashSettings flashSettings{1e-8, 0, Opm::PTFlashMethod::SsiNewton};
    flashSettings.reuseUnchanged = reuseUnchanged;
    return flashSettings;
}

struct Fixture
{
    Fixture()
    {
        CountingFlash::calls = 0;
        CountingFlash::fail = false;
    }

    TestProblem problem;
    TestPrimaryVariables priVars;
    IntensiveQuantities iq;
};

} // namespace

BOOST_FIXTURE_TEST_SUITE(FlashReuseUnchanged, Fixture)

BOOST_AUTO_TEST_CASE(UnchangedInputsKeepTheLastFlash)
{
    iq.update(problem, priVars, 0, 0, settings(true), /*warmStartFlash=*/false);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 1);
    const IntensiveQuantities first = iq;

    iq.update(problem, priVars, 0, 0, settings(true), /*warmStartFlash=*/true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 1);
    BOOST_CHECK(iq.fluidState().L() == first.fluidState().L());
    for (unsigned phase = 0; phase < 2; ++phase) {
        BOOST_CHECK(iq.fluidState().saturation(phase) == first.fluidState().saturation(phase));
        BOOST_CHECK(iq.mobility(phase) == first.mobility(phase));
        for (unsigned comp = 0; comp < 3; ++comp) {
            BOOST_CHECK(iq.fluidState().moleFraction(phase, comp)
                        == first.fluidState().moleFraction(phase, comp));
        }
    }
}

BOOST_AUTO_TEST_CASE(AnyChangeFlashesAgain)
{
    iq.update(problem, priVars, 0, 0, settings(true), false);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 1);

    // the pressure by one unit in the last place
    priVars.values[0] = std::nextafter(priVars.values[0], 2.0e7);
    iq.update(problem, priVars, 0, 0, settings(true), true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 2);

    // a mole fraction
    priVars.values[1] = std::nextafter(priVars.values[1], 1.0);
    iq.update(problem, priVars, 0, 0, settings(true), true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 3);

    // the temperature
    problem.temperatureValue += 1e-9;
    iq.update(problem, priVars, 0, 0, settings(true), true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 4);

    // the same values at another time level: other derivatives
    iq.update(problem, priVars, 0, 1, settings(true), true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 5);

    // nothing changed since
    iq.update(problem, priVars, 0, 1, settings(true), true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 5);
}

BOOST_AUTO_TEST_CASE(OffOrColdFlashesAgain)
{
    iq.update(problem, priVars, 0, 0, settings(false), false);
    iq.update(problem, priVars, 0, 0, settings(false), true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 2);

    // an update that may not warm-start does not keep the last flash either
    iq.update(problem, priVars, 0, 0, settings(true), false);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 3);
}

BOOST_AUTO_TEST_CASE(AFlashThatThrowsLeavesNothingToKeep)
{
    iq.update(problem, priVars, 0, 0, settings(true), false);
    priVars.values[0] *= 1.01;
    CountingFlash::fail = true;
    BOOST_CHECK_THROW(iq.update(problem, priVars, 0, 0, settings(true), true), std::runtime_error);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 2);

    // the inputs of the failed flash are in the fluid state, its answer is not
    CountingFlash::fail = false;
    iq.update(problem, priVars, 0, 0, settings(true), true);
    BOOST_CHECK_EQUAL(CountingFlash::calls, 3);
}

BOOST_AUTO_TEST_SUITE_END()
