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

// The derivatives of the enthalpy primary variable of the PT-flash model:
// FlashEnthalpy::splitAtTemperature() turns the derivatives of the thermal P-T
// flash at fixed temperature into derivatives in (p, z, h) by one Schur step on
// the enthalpy row. They must equal central differences of the isenthalpic
// flash itself, and the split must store exactly the enthalpy h.

#include "config.h"

#define BOOST_TEST_MODULE PtFlashEnthalpyPrimary
#include <boost/test/unit_test.hpp>

#include <opm/material/components/C1.hpp>
#include <opm/material/components/C10.hpp>
#include <opm/material/components/SimpleCO2.hpp>
#include <opm/material/constraintsolvers/MixtureEnthalpy.hpp>
#include <opm/material/constraintsolvers/PHFlash.hpp>
#include <opm/material/constraintsolvers/PTFlash.hpp>
#include <opm/material/constraintsolvers/PTFlashMethod.hpp>
#include <opm/material/densead/Evaluation.hpp>
#include <opm/material/fluidstates/CompositionalFluidState.hpp>
#include <opm/material/fluidsystems/GenericOilGasWaterFluidSystem.hpp>

#include <opm/models/ptflash/flashenthalpy.hh>

#include <array>
#include <cmath>

namespace {

using Scalar = double;
using FluidSystem = Opm::GenericOilGasWaterFluidSystem<Scalar, 3, false>;
constexpr int numComponents = 3;
// slots: 0 pressure, 1-2 the first two overall mole fractions, 3 the enthalpy
constexpr unsigned pressureSlot = 0;
constexpr unsigned enthalpySlot = 3;
using Eval = Opm::DenseAd::Evaluation<Scalar, 4>;
using State = Opm::CompositionalFluidState<Eval, FluidSystem>;
using PhEval = Opm::DenseAd::Evaluation<Scalar, 1>;
using PhState = Opm::CompositionalFluidState<PhEval, FluidSystem>;
using ThermalFlash = Opm::PTFlash<Scalar, FluidSystem, /*isThermal=*/true>;
using PH = Opm::PHFlash<Scalar, FluidSystem>;
using Thermo = Opm::FlashEnthalpy<Scalar, FluidSystem>;
constexpr auto method = Opm::PTFlashMethod::SsiNewton;
constexpr Scalar flashTolerance = 1e-12;

template <class Component>
void registerComponent()
{
    using CompParam = typename FluidSystem::ComponentParam;
    FluidSystem::addComponent(CompParam{Component::name(), Component::molarMass(),
                                        Component::criticalTemperature(),
                                        Component::criticalPressure(),
                                        Component::criticalVolume(),
                                        Component::acentricFactor()});
}

struct Fixture
{
    Fixture()
    {
        FluidSystem::init();
        registerComponent<Opm::SimpleCO2<Scalar>>();
        registerComponent<Opm::C1<Scalar>>();
        registerComponent<Opm::C10<Scalar>>();
    }
};

BOOST_GLOBAL_FIXTURE(Fixture);

PH::Config phConfig()
{
    PH::Config cfg;
    cfg.cpTable = Thermo::cpTable();
    cfg.model = Opm::EnthalpyModel::eos_departure;
    cfg.tempMin = 250.0;
    cfg.tempMax = 600.0;
    cfg.temperatureTolerance = 1e-11;
    cfg.enthalpyTolerance = 1e-6;
    return cfg;
}

template <class FS>
void setFeed(FS& fs, Scalar p, const std::array<Scalar, numComponents>& z, Scalar T)
{
    for (unsigned phaseIdx = 0; phaseIdx < 2; ++phaseIdx) {
        fs.setPressure(phaseIdx, p);
    }
    fs.setTemperature(T);  // before Wilson's ratios, which depend on it
    for (int c = 0; c < numComponents; ++c) {
        fs.setMoleFraction(c, z[c]);
        fs.setKvalue(c, fs.wilsonK_(c, 0));
    }
    fs.setLvalue(-1.0);
}

// The molar enthalpy of the mixture at (p, T, z), on the isenthalpic flash's model.
Scalar enthalpyAt(Scalar p, const std::array<Scalar, numComponents>& z, Scalar T)
{
    PhState fs;
    setFeed(fs, p, z, T);
    Opm::PTFlash<Scalar, FluidSystem>::solve(fs, method, flashTolerance, 0);
    return Opm::MixtureEnthalpy<Scalar, FluidSystem>::mixtureEnthalpy(
        fs, Thermo::cpTable(), 0, Opm::EnthalpyModel::eos_departure);
}

// The isenthalpic flash's temperature and liquid fraction at (p, h, z).
std::array<Scalar, 2> flashPH(Scalar p, const std::array<Scalar, numComponents>& z, Scalar h, Scalar Tstart)
{
    PhState fs;
    setFeed(fs, p, z, Tstart);
    BOOST_REQUIRE(PH::solve(fs, h, phConfig(), method, flashTolerance, 0));
    return {Opm::getValue(fs.temperature(0)), Opm::getValue(fs.L())};
}

// PHFlash's own implicit-function-theorem sensitivities at (p, h, z) (opm-common fs7-ph7 d0c928e30).
PH::Sensitivities sensitivitiesPH(Scalar p, const std::array<Scalar, numComponents>& z, Scalar h, Scalar Tstart)
{
    PhState fs;
    setFeed(fs, p, z, Tstart);
    BOOST_REQUIRE(PH::solve(fs, h, phConfig(), method, flashTolerance, 0));
    const auto sens = PH::sensitivities(fs, phConfig(), 0);
    BOOST_REQUIRE(sens.has_value());
    return *sens;
}

// The state of the simulator's cell at (p, z, h) after splitAtTemperature().
struct Result
{
    Eval T, L;
    Thermo::Split<Eval> split;
};

Result splitAt(Scalar p, const std::array<Scalar, numComponents>& z, Scalar h, Scalar Tstart)
{
    const auto [T, L] = flashPH(p, z, h, Tstart);
    State fs;
    const Eval pe = Eval::createVariable(p, pressureSlot);
    const Eval z0 = Eval::createVariable(z[0], 1);
    const Eval z1 = Eval::createVariable(z[1], 2);
    for (unsigned phaseIdx = 0; phaseIdx < 2; ++phaseIdx) {
        fs.setPressure(phaseIdx, pe);
    }
    fs.setMoleFraction(0, z0);
    fs.setMoleFraction(1, z1);
    fs.setMoleFraction(2, 1.0 - z0 - z1);
    fs.setTemperature(Eval(T));  // Wilson's ratios depend on it; splitAtTemperature() seeds it
    for (int c = 0; c < numComponents; ++c) {
        fs.setKvalue(c, fs.wilsonK_(c, 0));
    }
    fs.setLvalue(L > 0 && L < 1 ? L : -1.0);
    const Eval he = Eval::createVariable(h, enthalpySlot);
    Result r;
    r.split = Thermo::splitAtTemperature<ThermalFlash>(fs, he, enthalpySlot, T, method, flashTolerance, 0, 0);
    r.T = fs.temperature(0);
    r.L = fs.L();
    return r;
}

// Central differences of the isenthalpic flash against the Schur derivatives.
void checkState(Scalar p, const std::array<Scalar, numComponents>& z, Scalar T0)
{
    const Scalar h = enthalpyAt(p, z, T0);
    const Result r = splitAt(p, z, h, T0 + 3.0);
    BOOST_TEST_INFO("p = " << p << " Pa, T0 = " << T0 << " K, L = " << Opm::getValue(r.L));
    BOOST_CHECK(r.split.substituted);
    BOOST_CHECK_SMALL(Opm::getValue(r.T) - T0, 1e-7);
    // the split stores h exactly (after the shift by the flash residual)
    const Eval mixture = r.L * r.split.molarEnthalpy[0] + (1.0 - r.L) * r.split.molarEnthalpy[1];
    BOOST_CHECK_SMALL(Opm::getValue(mixture) - h, 1e-8 * std::abs(h) + 1e-9);
    // d(stored enthalpy)/dh = 1, d/dp = 0 at fixed h
    BOOST_CHECK_CLOSE(mixture.derivative(enthalpySlot), 1.0, 1e-6);

    const Scalar dh = 1e-3 * std::max(1.0, std::abs(r.split.heatCapacity));  // about 1e-3 K
    const auto up = flashPH(p, z, h + dh, T0);
    const auto down = flashPH(p, z, h - dh, T0);
    const Scalar dTdh = (up[0] - down[0]) / (2 * dh);
    const Scalar dLdh = (up[1] - down[1]) / (2 * dh);
    BOOST_CHECK_CLOSE(r.T.derivative(enthalpySlot), dTdh, 1e-3);
    if (Opm::getValue(r.L) > 0 && Opm::getValue(r.L) < 1) {
        BOOST_CHECK_SMALL(r.L.derivative(enthalpySlot) - dLdh, 1e-5 * std::abs(dLdh) + 1e-12);
    }

    // the Schur step against PHFlash's own sensitivities (the bordered Jacobian)
    const auto sens = sensitivitiesPH(p, z, h, T0);
    BOOST_CHECK_CLOSE(r.T.derivative(enthalpySlot), sens.dTdh, 1e-3);
    BOOST_CHECK_SMALL(r.T.derivative(pressureSlot) - sens.dTdp, 1e-5 * std::abs(sens.dTdp) + 1e-12);
    if (Opm::getValue(r.L) > 0 && Opm::getValue(r.L) < 1) {
        BOOST_CHECK_SMALL(r.L.derivative(enthalpySlot) - sens.dLdh, 1e-5 * std::abs(sens.dLdh) + 1e-12);
    }

    const Scalar dp = 1e-6 * p;
    const auto pUp = flashPH(p + dp, z, h, T0);
    const auto pDown = flashPH(p - dp, z, h, T0);
    const Scalar dTdp = (pUp[0] - pDown[0]) / (2 * dp);
    BOOST_CHECK_SMALL(r.T.derivative(pressureSlot) - dTdp, 1e-4 * std::abs(dTdp) + 1e-12);
}

} // namespace

BOOST_AUTO_TEST_CASE(TwoPhase)
{
    // CO2/C1/C10 0.30/0.40/0.30 at 60 bar and 320 K: two phases
    checkState(60e5, {0.30, 0.40, 0.30}, 320.0);
}

BOOST_AUTO_TEST_CASE(SingleVapour)
{
    // a lean gas, one phase: dT/dh = 1/C_p of the phase
    checkState(30e5, {0.05, 0.90, 0.05}, 330.0);
}

BOOST_AUTO_TEST_CASE(SingleLiquid)
{
    // an undersaturated oil, one phase
    checkState(300e5, {0.10, 0.30, 0.60}, 350.0);
}
