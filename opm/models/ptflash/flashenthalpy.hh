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
#include <opm/material/Constants.hpp>
#include <opm/material/common/MathToolbox.hpp>
#include <opm/material/constraintsolvers/MixtureEnthalpy.hpp>
#include <opm/material/constraintsolvers/PTFlashMethod.hpp>

#include <opm/common/OpmLog/OpmLog.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef _OPENMP
#include <omp.h>
#endif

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
     * \brief Molar enthalpy [J/mol] of phase phaseIdx of a flashed state, on
     *        the cubic root of that phase, with the derivatives of the state.
     *
     * As MixtureEnthalpy::departurePhaseEnthalpy: the ideal-gas part plus
     * -R T^2 dS/dT, S = sum_i w_i ln(phi_i) on the phase's root, dS/dT by a
     * difference over departureTemperatureStep. Near the critical region
     * the root of a phase can change inside +-step (a root that exists on one
     * side only); the central difference then measures the jump between the
     * roots, millions of J/mol (the PLUME decks, 297.7 K and 66 bar). Where the
     * forward and backward slopes disagree, the one-sided difference on the
     * side where the root stays (the smaller slope) is taken instead.
     *
     * Where the fluid system gives dS/dT exactly with its derivatives
     * (MixtureEnthalpy::exactDeparturePhaseEnthalpy()), that enthalpy is
     * taken instead of the differences.
     */
    template <class FluidState>
    static typename FluidState::ValueType
    molarPhaseEnthalpy(const FluidState& fluidState,
                       const unsigned phaseIdx,
                       const unsigned eosRegionIdx)
    {
        using Eval = typename FluidState::ValueType;
        using ParamCache = typename FluidSystem::template ParameterCache<Eval>;
        if (auto exact = Enthalpy::exactDeparturePhaseEnthalpy(fluidState, phaseIdx, cpTable(),
                                                               eosRegionIdx)) {
            return *exact;
        }
        const auto sumLnPhi = [&](const FluidState& state) {
            ParamCache cache(eosRegionIdx);
            return Enthalpy::phaseSumLnPhi(state, cache, phaseIdx);
        };
        const Eval& T = fluidState.temperature(phaseIdx);
        FluidState above = fluidState;
        FluidState below = fluidState;
        above.setTemperature(T + departureTemperatureStep);
        below.setTemperature(T - departureTemperatureStep);
        const Eval s0 = sumLnPhi(fluidState);
        const Eval sAbove = sumLnPhi(above);
        const Eval sBelow = sumLnPhi(below);
        const Scalar forward = (getValue(sAbove) - getValue(s0)) / departureTemperatureStep;
        const Scalar backward = (getValue(s0) - getValue(sBelow)) / departureTemperatureStep;
        Eval dSdT;
        if (std::abs(forward - backward)
            <= oneSidedSwitch * std::max(std::abs(forward), std::abs(backward)) + 1e-12) {
            dSdT = (sAbove - sBelow) / (2.0 * departureTemperatureStep);
        }
        else {
            auto& stats = oneSidedCount_();
            ++stats;
            dSdT = std::abs(forward) < std::abs(backward)
                ? (sAbove - s0) / departureTemperatureStep
                : (s0 - sBelow) / departureTemperatureStep;
        }
        Eval h = Enthalpy::phaseEnthalpy(fluidState, phaseIdx, cpTable())
               - Constants<Scalar>::R * T * T * dSdT;
        // The value from the exact temperature derivative on the same root (AD
        // in T, as the isenthalpic flash takes it); the differences above give
        // the derivatives with respect to the state only. Next to a spinodal,
        // where dS/dT diverges, a one-sided difference is still off by up to
        // about 14 J/mol (therm7/logs/probe_departure_fix.txt); the value is not.
        h.setValue(getValue(Enthalpy::phaseEnthalpy(fluidState, phaseIdx, cpTable()))
                   + Enthalpy::phaseResidualEnthalpy(fluidState, phaseIdx, eosRegionIdx));
        return h;
    }

    //! Specific enthalpy [J/kg] of phase phaseIdx, molarPhaseEnthalpy() over
    //! the phase's average molar mass.
    template <class FluidState>
    static typename FluidState::ValueType
    specificPhaseEnthalpy(const FluidState& fluidState,
                          const unsigned phaseIdx,
                          const unsigned eosRegionIdx)
    {
        return molarPhaseEnthalpy(fluidState, phaseIdx, eosRegionIdx)
             / fluidState.averageMolarMass(phaseIdx);
    }

    //! Step [K] of the temperature difference, as in MixtureEnthalpy
    static constexpr Scalar departureTemperatureStep = 1e-3;
    //! Relative disagreement of the forward and backward slopes above which
    //! a one-sided difference is taken
    static constexpr Scalar oneSidedSwitch = 1e-2;

    //! one-sided differences taken by this thread
    static long& oneSidedCount_()
    {
        thread_local long count = 0;
        return count;
    }

    //! The split at the temperature of an isenthalpic flash, see splitAtTemperature().
    template <class Eval>
    struct Split
    {
        //! molar enthalpies of the oil and gas phases [J/mol], shifted by mismatch
        std::array<Eval, 2> molarEnthalpy{};
        //! h - H(T) before the shift [J/mol]
        Scalar mismatch = 0.0;
        //! C_p,min = dH/dT along the equilibrium at fixed (p, z) [J/(mol K)]
        Scalar heatCapacity = 0.0;
        //! whether the Schur step ran (linearised, C_p,min finite and positive)
        bool substituted = false;
    };

    /*!
     * \brief The split at the temperature T that an isenthalpic flash found for
     *        the enthalpy h, with derivatives in the caller's variables
     *        (p, z, h): steps 2-5 of the enthalpy primary variable.
     *
     * \param fluidState the caller's state at its pressure and overall
     *        composition, with the K and L of the split of the isenthalpic
     *        flash as the start; slot e of its value type is the variable h,
     *        which does not enter a P-T flash.
     *
     * 2. The thermal P-T flash at T with the temperature seeded in slot e:
     *    the split with its derivatives at fixed T, and dX/dT in slot e.
     * 3. The molar enthalpy H of the split; its slot-e derivative is C_p,min.
     * 4. One Schur step on the enthalpy row, the implicit function theorem:
     *    dT/dh = 1/C_p,min, dT/dv = -dH/dv|_T / C_p,min (v = p, z), and every
     *    output X (L, x, y, the phase enthalpies, T) takes dX/dv + dX/dT dT/dv
     *    in place of dX/dv, and dX/dT dT/dh in slot e.
     * 5. The phase enthalpies are shifted by h - H(T), so that the split
     *    stores exactly the enthalpy h.
     *
     * Where C_p,min is not finite and positive (one degree of freedom) the
     * Schur step is skipped and Split::substituted is false: the caller decides.
     */
    template <class PtFlash, class FluidState, class Eval>
    static Split<Eval> splitAtTemperature(FluidState& fluidState,
                                          const Eval& h,
                                          const unsigned e,
                                          const Scalar temperature,
                                          const PTFlashMethod method,
                                          const Scalar tolerance,
                                          const unsigned eosRegionIdx,
                                          const int verbosity)
    {
        using Toolbox = MathToolbox<Eval>;
        const bool linearised = h.derivative(e) != 0.0;
        fluidState.setTemperature(linearised ? Toolbox::createVariable(temperature, e)
                                             : Toolbox::createConstant(temperature));
        PtFlash::solve(fluidState, method, tolerance, eosRegionIdx, verbosity);

        Split<Eval> split;
        for (unsigned i = 0; i < 2; ++i) {
            split.molarEnthalpy[i] = molarPhaseEnthalpy(fluidState, phase_(i), eosRegionIdx);
        }
        const Eval L = fluidState.L();
        const Eval mixture = L * split.molarEnthalpy[0] + (1.0 - L) * split.molarEnthalpy[1];
        split.mismatch = getValue(h) - getValue(mixture);
        split.heatCapacity = mixture.derivative(e);

        if (linearised && std::isfinite(split.heatCapacity) && split.heatCapacity > 0) {
            std::array<Scalar, Eval::numVars> dT{};
            for (int k = 0; k < Eval::numVars; ++k) {
                dT[k] = (h.derivative(k) - (static_cast<unsigned>(k) == e ? 0.0 : mixture.derivative(k)))
                      / split.heatCapacity;
            }
            Eval newL = fluidState.L();
            substitute_(newL, dT, e);
            fluidState.setLvalue(newL);
            for (unsigned i = 0; i < 2; ++i) {
                std::array<Eval, numComponents> w;
                for (int compIdx = 0; compIdx < numComponents; ++compIdx) {
                    w[compIdx] = fluidState.moleFraction(phase_(i), compIdx);
                    substitute_(w[compIdx], dT, e);
                }
                fluidState.setMoleFractions(phase_(i), w);
                substitute_(split.molarEnthalpy[i], dT, e);
            }
            Eval newT = Toolbox::createConstant(temperature);
            for (int k = 0; k < Eval::numVars; ++k) {
                newT.setDerivative(k, dT[k]);
            }
            fluidState.setTemperature(newT);
            split.substituted = true;
        }

        split.molarEnthalpy[0] += split.mismatch;
        split.molarEnthalpy[1] += split.mismatch;
        return split;
    }

private:
    static constexpr unsigned phase_(unsigned i)
    { return i == 0 ? FluidSystem::oilPhaseIdx : FluidSystem::gasPhaseIdx; }

    // X(v, T(v)): the total derivatives from those at fixed T, with dX/dT in
    // slot e on input and dX/dh there on output.
    template <class Eval, class Array>
    static void substitute_(Eval& x, const Array& dT, const unsigned e)
    {
        const Scalar dxdT = x.derivative(e);
        for (int k = 0; k < Eval::numVars; ++k) {
            if (static_cast<unsigned>(k) != e) {
                x.setDerivative(k, x.derivative(k) + dxdT * dT[k]);
            }
        }
        x.setDerivative(e, dxdT * dT[e]);
    }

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

/*!
 * \brief Counters of the energy variable's flashes, summed per thread and
 *        reported cumulatively: the isenthalpic flash of the enthalpy primary
 *        variable, or of the P-H shadow of the temperature primary variable.
 */
struct FlashEnergyStats
{
    long ptCalls = 0;          //!< P-T flashes of the property update
    double ptSeconds = 0.0;
    long phCalls = 0;          //!< isenthalpic flashes
    long phFailures = 0;       //!< ... that returned false or threw
    double phSeconds = 0.0;
    long derivativeFlashes = 0;     //!< P-T flashes at the P-H solution (h primary)
    double derivativeSeconds = 0.0;
    long singular = 0;         //!< cells with dH/dT not finite and positive (h primary)
    long splitMismatch = 0;    //!< P-T at T* found another phase state than the P-H flash
    double maxAbsDeltaT = 0.0; //!< shadow: max |T(P-H) - T|
    double maxAbsDeltaH = 0.0; //!< h primary: max |h - H(T*)| before the shift [J/mol]

    static constexpr int maxThreads = 256;

    static FlashEnergyStats& local()
    {
#ifdef _OPENMP
        const int t = std::min(omp_get_thread_num(), maxThreads - 1);
#else
        const int t = 0;
#endif
        return perThread_()[t];
    }

    static FlashEnergyStats total()
    {
        FlashEnergyStats sum;
        for (const auto& s : perThread_()) {
            sum.ptCalls += s.ptCalls;
            sum.ptSeconds += s.ptSeconds;
            sum.phCalls += s.phCalls;
            sum.phFailures += s.phFailures;
            sum.phSeconds += s.phSeconds;
            sum.derivativeFlashes += s.derivativeFlashes;
            sum.derivativeSeconds += s.derivativeSeconds;
            sum.singular += s.singular;
            sum.splitMismatch += s.splitMismatch;
            sum.maxAbsDeltaT = std::max(sum.maxAbsDeltaT, s.maxAbsDeltaT);
            sum.maxAbsDeltaH = std::max(sum.maxAbsDeltaH, s.maxAbsDeltaH);
        }
        return sum;
    }

    //! One line with the cumulative counts, if any isenthalpic flash ran.
    static void report()
    {
        const auto t = total();
        if (t.phCalls == 0) {
            return;
        }
        OpmLog::info(fmt::format(
            "Energy flashes: P-T {} in {:.3f} s ({:.2f} us each); P-H {} in {:.3f} s ({:.2f} us each, "
            "{:.2f} P-T equivalents), {} failed; P-T at the P-H solution {} in {:.3f} s; "
            "dH/dT singular {}; phase-state mismatch {}; max |dT| {:.3g} K; max |dH| {:.3g} J/mol",
            t.ptCalls, t.ptSeconds, t.ptCalls ? 1e6 * t.ptSeconds / t.ptCalls : 0.0,
            t.phCalls, t.phSeconds, 1e6 * t.phSeconds / t.phCalls,
            (t.ptCalls && t.ptSeconds > 0) ? (t.phSeconds / t.phCalls) / (t.ptSeconds / t.ptCalls) : 0.0,
            t.phFailures, t.derivativeFlashes, t.derivativeSeconds, t.singular, t.splitMismatch,
            t.maxAbsDeltaT, t.maxAbsDeltaH));
    }

private:
    static std::array<FlashEnergyStats, maxThreads>& perThread_()
    {
        static std::array<FlashEnergyStats, maxThreads> stats{};
        return stats;
    }
};

} // namespace Opm

#endif // OPM_FLASH_ENTHALPY_HH
