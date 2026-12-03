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
 * \copydoc Opm::FlashIntensiveQuantities
 */
#ifndef OPM_FLASH_INTENSIVE_QUANTITIES_HH
#define OPM_FLASH_INTENSIVE_QUANTITIES_HH

#include <dune/common/fmatrix.hh>
#include <dune/common/fvector.hh>

#include <opm/common/OpmLog/OpmLog.hpp>

#include <opm/input/eclipse/EclipseState/Grid/FaceDir.hpp>

#include <opm/material/Constants.hpp>
#include <opm/material/common/ConditionalStorage.hpp>
#include <opm/material/common/MathToolbox.hpp>
#include <opm/material/common/Valgrind.hpp>
#include <opm/material/constraintsolvers/MixtureEnthalpy.hpp>
#include <opm/material/constraintsolvers/PHFlash.hpp>
#include <opm/material/constraintsolvers/PTFlashMethod.hpp>
#include <opm/material/densead/Evaluation.hpp>
#include <opm/material/fluidstates/CompositionalFluidState.hpp>

#include <opm/common/Exceptions.hpp>

#include <opm/models/common/energymodule.hh>
#include <opm/models/common/diffusionmodule.hh>

#include <opm/models/flash/flashproperties.hh>

#include <opm/models/ptflash/flashenthalpy.hh>
#include <opm/models/ptflash/flashindices.hh>
#include <opm/models/ptflash/flashparameters.hh>
#include <opm/models/ptflash/grav9trace.hh>
#include <cstdio>
#include <atomic>
#include <cstdlib>

#include <fmt/format.h>

#include <array>
#include <chrono>
#include <cmath>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace Opm {

namespace detail {

//! The memory a flash solver keeps of a cell's last flash, if it keeps one.
template <class FlashSolver, class = void>
struct FlashSolverMemory
{
    static constexpr bool available = false;
    struct Memory {};
    struct MemoryOptions
    {
        bool predict = false;
        bool reuse = false;
        bool phase_memory = false;
    };
};

template <class FlashSolver>
struct FlashSolverMemory<FlashSolver,
                         std::void_t<typename FlashSolver::Memory,
                                     typename FlashSolver::MemoryOptions>>
{
    static constexpr bool available = true;
    using Memory = typename FlashSolver::Memory;
    using MemoryOptions = typename FlashSolver::MemoryOptions;
};

} // namespace detail

/*!
 * \ingroup FlashModel
 * \ingroup IntensiveQuantities
 *
 * \brief Contains the intensive quantities of the ptflash-based compositional multi-phase model
 */
template <class TypeTag>
class FlashIntensiveQuantities
    : public GetPropType<TypeTag, Properties::DiscIntensiveQuantities>
    , public DiffusionIntensiveQuantities<TypeTag, getPropValue<TypeTag, Properties::EnableDiffusion>() >
    , public EnergyIntensiveQuantities<TypeTag, getPropValue<TypeTag, Properties::EnableEnergy>() >
    , public GetPropType<TypeTag, Properties::FluxModule>::FluxIntensiveQuantities
{
    using ParentType = GetPropType<TypeTag, Properties::DiscIntensiveQuantities>;

    using ElementContext = GetPropType<TypeTag, Properties::ElementContext>;
    using MaterialLaw = GetPropType<TypeTag, Properties::MaterialLaw>;
    using MaterialLawParams = GetPropType<TypeTag, Properties::MaterialLawParams>;
    using Indices = GetPropType<TypeTag, Properties::Indices>;
    using FluxModule = GetPropType<TypeTag, Properties::FluxModule>;
    using GridView = GetPropType<TypeTag, Properties::GridView>;
    using ThreadManager = GetPropType<TypeTag, Properties::ThreadManager>;

    // primary variable indices
    enum { z0Idx = Indices::z0Idx };
    enum { numPhases = getPropValue<TypeTag, Properties::NumPhases>() };
    enum { numComponents = getPropValue<TypeTag, Properties::NumComponents>() };
    static constexpr bool enableDiffusion = getPropValue<TypeTag, Properties::EnableDiffusion>();
    static constexpr bool enableEnergy = getPropValue<TypeTag, Properties::EnableEnergy>();
    enum { dimWorld = GridView::dimensionworld };
    enum { pressure0Idx = Indices::pressure0Idx };
    enum { water0Idx = Indices::water0Idx};

    static constexpr bool waterEnabled = Indices::waterEnabled;

    using Scalar = GetPropType<TypeTag, Properties::Scalar>;

    using Evaluation = GetPropType<TypeTag, Properties::Evaluation>;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;
    using FlashSolver = GetPropType<TypeTag, Properties::FlashSolver>;
    using ParameterCache = typename FluidSystem::template ParameterCache<Evaluation>;
    using Toolbox = MathToolbox<Evaluation>;

    using ComponentVector = Dune::FieldVector<Evaluation, numComponents>;
    using DimMatrix = Dune::FieldMatrix<Scalar, dimWorld, dimWorld>;

    using FlashMemoryTraits = detail::FlashSolverMemory<FlashSolver>;
    using FlashMemory = typename FlashMemoryTraits::Memory;

    using DiffusionIntensiveQuantities = ::Opm::DiffusionIntensiveQuantities<TypeTag, enableDiffusion>;
    using EnergyIntensiveQuantities = ::Opm::EnergyIntensiveQuantities<TypeTag, enableEnergy>;
    using FluxIntensiveQuantities = typename FluxModule::FluxIntensiveQuantities;

public:
    //! The type of the object returned by the fluidState() method
    using FluidState = CompositionalFluidState<Evaluation, FluidSystem, enableEnergy>;
    //! Fluid state without derivatives, e.g. for boundary conditions
    using ScalarFluidState = CompositionalFluidState<Scalar, FluidSystem, enableEnergy>;

    /// Minimum overall mole fraction of a component; the flash needs every
    /// component present.
    static constexpr Scalar compositionFloor = 1.0e-8;

    /// Minimum hydrocarbon share of the pore space, including cells that would
    /// otherwise hold water alone. Component-storage derivatives scale with this
    /// share, so it cannot vanish. The value matches the composition floor.
    static constexpr Scalar hydrocarbonFloor = compositionFloor;

    FlashIntensiveQuantities() = default;

    FlashIntensiveQuantities(const FlashIntensiveQuantities& other) = default;

    FlashIntensiveQuantities& operator=(const FlashIntensiveQuantities& other) = default;

    //! The run-time parameters of the flash
    struct FlashSettings
    {
        Scalar tolerance;
        int verbosity;
        PTFlashMethod method;
        //! What the flash may use of the cell's last flash; all off by default
        //! and where the switches are not registered.
        typename FlashMemoryTraits::MemoryOptions memory{};
        //! With the energy equation: the energy slot holds the molar enthalpy
        //! of the hydrocarbon mixture instead of the temperature
        bool enthalpyPrimary = false;
        //! With the temperature primary: run the isenthalpic flash on the side
        bool phShadow = false;
        //! temperature tolerance of the isenthalpic flash [K]
        Scalar phTemperatureTolerance = 1e-8;

        static FlashSettings fromParameters()
        {
            FlashSettings settings{
                Parameters::Get<Parameters::FlashTolerance<Scalar>>(),
                Parameters::Get<Parameters::FlashVerbosity>(),
                ptFlashMethodFromString(Parameters::Get<Parameters::FlashTwoPhaseMethod>())};
            settings.memory.predict = Parameters::Get<Parameters::FlashPredictSplit>(false);
            settings.memory.reuse = settings.memory.predict
                && Parameters::Get<Parameters::FlashReuseDerivatives>(false);
            settings.memory.phase_memory = Parameters::Get<Parameters::FlashPhaseMemory>(false);
            if constexpr (enableEnergy) {
                const std::string variable = Parameters::Get<Parameters::EnergyPrimaryVariable>();
                if (variable != "temperature" && variable != "enthalpy") {
                    throw std::invalid_argument("--energy-primary-variable must be 'temperature' or "
                                                "'enthalpy', not '" + variable + "'");
                }
                settings.enthalpyPrimary = variable == "enthalpy";
                settings.phShadow = !settings.enthalpyPrimary
                    && Parameters::Get<Parameters::FlashPhShadow>();
                settings.phTemperatureTolerance
                    = Parameters::Get<Parameters::FlashPhTemperatureTolerance<Scalar>>();
            }
            return settings;
        }
    };

    /*!
     * \copydoc IntensiveQuantities::update
     */
    void update(const ElementContext& elemCtx, unsigned dofIdx, unsigned timeIdx)
    {
        if constexpr (enableEnergy) {
            // The energy quantities are those of the cell-by-cell update (the
            // fluid system has no enthalpy of its own); the element context
            // adds the flux quantities. Used by the wells' initialisation.
            ParentType::update(elemCtx, dofIdx, timeIdx);
            update(elemCtx.problem(), elemCtx.primaryVars(dofIdx, timeIdx),
                   elemCtx.globalSpaceIndex(dofIdx, timeIdx), timeIdx,
                   FlashSettings::fromParameters());
            FluxIntensiveQuantities::update_(elemCtx, dofIdx, timeIdx);
        }
        else {
            updateWithContext_(elemCtx, dofIdx, timeIdx);
        }
    }

private:
    void updateWithContext_(const ElementContext& elemCtx, unsigned dofIdx, unsigned timeIdx)
    {
        ParentType::update(elemCtx, dofIdx, timeIdx);
        EnergyIntensiveQuantities::updateTemperatures_(fluidState_, elemCtx, dofIdx, timeIdx);

        const auto& priVars = elemCtx.primaryVars(dofIdx, timeIdx);
        const auto& problem = elemCtx.problem();
        const unsigned globalIdx = elemCtx.globalSpaceIndex(dofIdx, timeIdx);

        // Get initial K and L from storage initially (if enabled), else from the
        // previous time step
        const auto* hint = elemCtx.thermodynamicHint(dofIdx, timeIdx);
        if (!hint && timeIdx == 0) {
            hint = elemCtx.thermodynamicHint(dofIdx, 1);
        }

        ParameterCache paramCache(problem.eosRegionIndex(globalIdx));
        updatePhaseProperties_(problem, priVars, globalIdx, timeIdx,
                               hint, hint, problem.pvtRegionIndex(elemCtx, dofIdx, timeIdx),
                               problem.materialLawParams(elemCtx, dofIdx, timeIdx), paramCache,
                               FlashSettings::fromParameters());

        const Scalar rockCompressibility = problem.rockCompressibility(elemCtx, dofIdx, timeIdx);
        updatePorosity_(priVars, timeIdx, problem.porosity(elemCtx, dofIdx, timeIdx),
                        rockCompressibility,
                        rockCompressibility > 0.0
                            ? problem.rockReferencePressure(elemCtx, dofIdx, timeIdx) : 0.0);

        // intrinsic permeability
        intrinsicPerm_ = problem.intrinsicPermeability(elemCtx, dofIdx, timeIdx);

        // update the quantities specific for the velocity model
        FluxIntensiveQuantities::update_(elemCtx, dofIdx, timeIdx);

        // energy related quantities
        EnergyIntensiveQuantities::update_(fluidState_, paramCache, elemCtx, dofIdx, timeIdx);

        // update the diffusion specific quantities of the intensive quantities
        DiffusionIntensiveQuantities::update_(fluidState_, paramCache, elemCtx, dofIdx, timeIdx);
    }

public:

    /*!
     * \brief Update the quantities of a cell from its primary variables, without
     *        an element context.
     *
     * With warmStartFlash, the flash starts from the result of the previous
     * update of this object if that was two-phase.
     */
    template <class Problem, class PrimaryVariables>
    void update(const Problem& problem,
                const PrimaryVariables& priVars,
                unsigned globalIdx,
                unsigned timeIdx,
                const FlashSettings& flashSettings,
                bool warmStartFlash = false)
    {
        // the diffusion module needs an element context
        static_assert(!enableDiffusion);

        this->extrusionFactor_ = problem.extrusionFactor();
        if constexpr (enableEnergy) {
            // the cell's last answer, where an isenthalpic flash starts
            auto& start = *energyStart_;
            start.valid = warmStartFlash;
            if (warmStartFlash) {
                start.T = getValue(fluidState_.temperature(0));
                start.L = getValue(fluidState_.L());
                for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                    start.x[compIdx] = getValue(fluidState_.moleFraction(FluidSystem::oilPhaseIdx, compIdx));
                    start.y[compIdx] = getValue(fluidState_.moleFraction(FluidSystem::gasPhaseIdx, compIdx));
                }
            }
            if (flashSettings.enthalpyPrimary) {
                // the isenthalpic flash sets the temperature; it starts here
                fluidState_.setTemperature(Toolbox::createConstant(
                    warmStartFlash ? start.T : problem.temperature(globalIdx, timeIdx)));
            }
            else {
                // the temperature is a primary variable, with derivatives at the
                // time level being linearised only
                fluidState_.setTemperature(priVars.makeEvaluation(Indices::temperatureIdx, timeIdx));
            }
        }
        else {
            const Scalar T = problem.temperature(globalIdx, timeIdx);
            fluidState_.setTemperature(Toolbox::createConstant(T));
        }

        // Reuse the previous flash only if it was two-phase: from a single-phase
        // result the stability test would start with K-values that can be
        // trivial. Otherwise there is no hint: the cache entry of this cell has
        // just been invalidated, so the flash starts from Wilson K-values.
        const Scalar previousL = warmStartFlash ? getValue(fluidState_.L()) : Scalar{-1};
        hot10PrevL_ = previousL;
        hot10FirstIteration_ = problem.iterationContext().isFirstGlobalIteration();
        const FlashIntensiveQuantities* hint = previousL > 0 && previousL < 1 ? this : nullptr;
        if (hint) {
            // The flash leaves the K-values it started from in the fluid state, so
            // take the converged ones from its phase compositions.
            for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                fluidState_.setKvalue(
                    compIdx,
                    fluidState_.moleFraction(FluidSystem::gasPhaseIdx, compIdx)
                        / fluidState_.moleFraction(FluidSystem::oilPhaseIdx, compIdx));
            }
        }

        ParameterCache paramCache(problem.eosRegionIndex(globalIdx));
        updatePhaseProperties_(problem, priVars, globalIdx, timeIdx, hint,
                               warmStartFlash ? this : nullptr,
                               problem.pvtRegionIndex(globalIdx),
                               problem.materialLawParams(globalIdx), paramCache, flashSettings);

        const Scalar rockCompressibility = problem.rockCompressibility(globalIdx);
        updatePorosity_(priVars, timeIdx, problem.porosity(globalIdx, timeIdx), rockCompressibility,
                        rockCompressibility > 0.0 ? problem.rockReferencePressure(globalIdx) : 0.0);

        intrinsicPerm_ = problem.intrinsicPermeability(globalIdx);

        if constexpr (enableEnergy) {
            updateEnergyQuantities_(problem, globalIdx, timeIdx, flashSettings);
        }
        if (grav9::traceOn() && timeIdx == 0 && grav9::cellSelected(globalIdx)) {
            const auto& fs = fluidState_;
            std::printf("G9 CELL %u warm=%d prevL=%.6g p=%.10g z=%.10g,%.10g L=%.10g So=%.8g Sg=%.8g "
                        "rhoO=%.8g rhoG=%.8g muO=%.6g muG=%.6g krO=%.6g krG=%.6g T=%.10g hO=%.8g hG=%.8g\n",
                        globalIdx, hint != nullptr, previousL,
                        getValue(fs.pressure(0)), getValue(fs.moleFraction(0)), getValue(fs.moleFraction(1)),
                        getValue(fs.L()),
                        getValue(fs.saturation(FluidSystem::oilPhaseIdx)), getValue(fs.saturation(FluidSystem::gasPhaseIdx)),
                        getValue(fs.density(FluidSystem::oilPhaseIdx)), getValue(fs.density(FluidSystem::gasPhaseIdx)),
                        getValue(fs.viscosity(FluidSystem::oilPhaseIdx)), getValue(fs.viscosity(FluidSystem::gasPhaseIdx)),
                        getValue(relativePermeability_[FluidSystem::oilPhaseIdx]),
                        getValue(relativePermeability_[FluidSystem::gasPhaseIdx]),
                        getValue(fs.temperature(0)), hot10Enthalpy_(FluidSystem::oilPhaseIdx),
                        hot10Enthalpy_(FluidSystem::gasPhaseIdx));
        }
    }

private:
    Scalar hot10PrevL_{-1};
    bool hot10FirstIteration_{true};
    int hot10Changes_{0};

    double hot10Enthalpy_([[maybe_unused]] unsigned phaseIdx) const
    {
        if constexpr (enableEnergy) {
            return getValue(fluidState_.enthalpy(phaseIdx));
        }
        else {
            return 0.0;
        }
    }

    // The specific enthalpies of the hydrocarbon phases, the energy of the rock
    // and the thermal conductivity, for the energy equation. Needs the flashed
    // fluid state with its saturations.
    template <class Problem>
    void updateEnergyQuantities_(const Problem& problem, unsigned globalIdx, unsigned timeIdx,
                                 const FlashSettings& flashSettings)
    {
        const unsigned eosRegionIdx = problem.eosRegionIndex(globalIdx);
        auto& molar = *phaseMolarEnthalpy_;
        if (!flashSettings.enthalpyPrimary) {
            // with the enthalpy primary, the isenthalpic flash has set them
            for (unsigned i = 0; i < 2; ++i) {
                molar[i] = FlashEnthalpy<Scalar, FluidSystem>::molarPhaseEnthalpy(
                    fluidState_, hydrocarbonPhase_(i), eosRegionIdx);
            }
        }
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned phaseIdx = hydrocarbonPhase_(i);
            fluidState_.setEnthalpy(phaseIdx, molar[i] / fluidState_.averageMolarMass(phaseIdx));
        }
        if (flashSettings.phShadow && timeIdx == 0) {
            phShadow_(eosRegionIdx, flashSettings);
        }
        static_assert(!waterEnabled, "The energy equation of the PT-flash model has no water enthalpy yet");
        EnergyIntensiveQuantities::updateWithoutContext_(fluidState_,
                                                         problem.solidEnergyLawParams(globalIdx, timeIdx),
                                                         problem.thermalConductionLawParams(globalIdx, timeIdx),
                                                         problem.rockFraction(globalIdx, timeIdx));
    }

public:

private:
    // The flash and the phase properties, shared by both update() overloads
    template <class Problem, class PrimaryVariables>
    void updatePhaseProperties_(const Problem& problem,
                                const PrimaryVariables& priVars,
                                unsigned globalIdx,
                                unsigned timeIdx,
                                const FlashIntensiveQuantities* hint,
                                const FlashIntensiveQuantities* lastFlash,
                                unsigned pvtRegionIdx,
                                const MaterialLawParams& materialParams,
                                ParameterCache& paramCache,
                                const FlashSettings& flashSettings)
    {
        const unsigned eosRegionIdx = problem.eosRegionIndex(globalIdx);
        const Scalar flashTolerance = flashSettings.tolerance;
        const int flashVerbosity = flashSettings.verbosity;
        const PTFlashMethod ptFlashMethod = flashSettings.method;
        // Extract the overall component mole fractions; the last fraction is dependent.
        ComponentVector z(0.);
        {
            Evaluation lastZ = 1.0;
            for (unsigned compIdx = 0; compIdx < numComponents - 1; ++compIdx) {
                z[compIdx] = priVars.makeEvaluation(z0Idx + compIdx, timeIdx);
                lastZ -= z[compIdx];
            }
            z[numComponents - 1] = lastZ;

            Evaluation sumz = 0.0;
            for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                // Clamp only the value; preserve derivatives. Replacing the Evaluation with
                // max() when the bound applies removes composition derivatives from a
                // vanished component's conservation equation and makes the cell Jacobian
                // block singular.
                if (z[compIdx] < compositionFloor) {
                    z[compIdx].setValue(compositionFloor);
                }
                sumz += z[compIdx];
            }
            z /= sumz;
        }

        for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
            fluidState_.setMoleFraction(compIdx, z[compIdx]);
        }

        Evaluation p = priVars.makeEvaluation(pressure0Idx, timeIdx);
        for (int phaseIdx = 0; phaseIdx < numPhases; ++phaseIdx) {
            fluidState_.setPressure(phaseIdx, p);
        }

        if (hint) {
             for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                 const Evaluation& Ktmp = hint->fluidState().K(compIdx);
                 fluidState_.setKvalue(compIdx, Ktmp);
             }
             const Evaluation& Ltmp = hint->fluidState().L();
             fluidState_.setLvalue(Ltmp);
        }
        else {
             for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                 const Evaluation Ktmp = fluidState_.wilsonK_(compIdx, eosRegionIdx);
                 fluidState_.setKvalue(compIdx, Ktmp);
             }
             // A cell whose last flash was single-phase passes its label on:
             // the flash then tests its stability directly instead of first
             // trying a split from Wilson's estimate.
             const Scalar lastL = lastFlash ? getValue(lastFlash->fluidState().L()) : Scalar{-1};
             const Evaluation Ltmp = lastL == 0 || lastL == 1 ? lastL : -1.0;
             fluidState_.setLvalue(Ltmp);
         }

        /////////////
        // Compute the phase compositions and densities
        /////////////
        if (flashVerbosity >= 1) {
            OpmLog::debug(fmt::format("Updating the intensive quantities for cell {}",
                                      globalIdx));
        }
        // lastFlash, the cell's last flash, whose memory this flash may use,
        // can be this object: its memory is copied before it is rewritten.
        bool flashed = false;
        if constexpr (enableEnergy) {
            if (flashSettings.enthalpyPrimary) {
                isenthalpicFlash_(priVars, timeIdx, eosRegionIdx, flashSettings);
                flashed = true;
            }
        }
        // the P-T flash is timed only for the P-H shadow
        std::chrono::steady_clock::time_point ptStart{};
        if constexpr (enableEnergy) {
            if (flashSettings.phShadow) {
                ptStart = std::chrono::steady_clock::now();
            }
        }
        if constexpr (FlashMemoryTraits::available) {
            const auto& memoryOptions = flashSettings.memory;
            if (!flashed && (memoryOptions.predict || memoryOptions.phase_memory)) {
                const std::optional<FlashMemory> lastMemory =
                    lastFlash ? std::optional<FlashMemory>(lastFlash->flashMemory_) : std::nullopt;
                FlashSolver::solve(fluidState_, lastMemory ? &*lastMemory : nullptr,
                                   flashMemory_, memoryOptions, ptFlashMethod, flashTolerance,
                                   eosRegionIdx, flashVerbosity);
                flashed = true;
            }
        }
        if (!flashed) {
            FlashSolver::solve(fluidState_, ptFlashMethod, flashTolerance, eosRegionIdx,
                               flashVerbosity);
        }
        if constexpr (enableEnergy) {
            if (flashSettings.phShadow) {
                auto& stats = FlashEnergyStats::local();
                ++stats.ptCalls;
                stats.ptSeconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - ptStart).count();
            }
        }

        if (flashVerbosity >= 5) {
            std::string phaseCompositions;
            for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                fmt::format_to(
                    std::back_inserter(phaseCompositions),
                    "  component {}: x = {}, y = {}\n",
                    compIdx,
                    getValue(fluidState_.moleFraction(FluidSystem::oilPhaseIdx, compIdx)),
                    getValue(fluidState_.moleFraction(FluidSystem::gasPhaseIdx, compIdx)));
            }
            OpmLog::debug(fmt::format("After the flash for cell {}: liquid fraction = {}\n{}",
                                      globalIdx,
                                      getValue(fluidState_.L()),
                                      phaseCompositions));
        }

        // Update phases
        // the water properties of the cell's PVT region
        paramCache.setPvtRegionIndex(pvtRegionIdx);
        paramCache.updatePhase(fluidState_, FluidSystem::oilPhaseIdx);
        paramCache.updatePhase(fluidState_, FluidSystem::gasPhaseIdx);

        // hot10 diagnosis (HOT10_LABEL set): inside a time step's Newton loop, a single
        // phase with one equation-of-state root keeps the label of the cell's previous
        // iterate. With one root both labels have the same molar volume and composition.
        // HOT10_LABEL=1: always keep; HOT10_LABEL=2: allow one change per time step, keep after that.
        static const int hot10Label = std::getenv("HOT10_LABEL") ? std::atoi(std::getenv("HOT10_LABEL")) : 0;
        if (hot10FirstIteration_) {
            hot10Changes_ = 0;
        }
        if (hot10Label && !hot10FirstIteration_ && (hot10PrevL_ == 0 || hot10PrevL_ == 1)) {
            const Scalar Lnow = getValue(fluidState_.L());
            const bool flip = (Lnow == 0 || Lnow == 1) && Lnow != hot10PrevL_
                && getValue(paramCache.molarVolume(FluidSystem::oilPhaseIdx))
                    == getValue(paramCache.molarVolume(FluidSystem::gasPhaseIdx));
            if (flip && hot10Label == 2 && hot10Changes_ == 0) {
                ++hot10Changes_;
            }
            else if (flip) {
                fluidState_.setLvalue(Evaluation{hot10PrevL_});
                static std::atomic<long> holds{0};
                const long n = ++holds;
                if (n <= 2000 || grav9::traceOn()) {
                    std::printf("H10 HOLD cell=%u L=%g kept=%g n=%ld\n", globalIdx, Lnow, hot10PrevL_, n);
                }
            }
        }

        // Update saturation
        Evaluation Sw = 0.0;
        if constexpr (waterEnabled) {
            Sw = priVars.makeEvaluation(water0Idx, timeIdx);
        }
        const Evaluation L = fluidState_.L();
        const Evaluation Vm_L = paramCache.correctedMolarVolume(FluidSystem::oilPhaseIdx);
        const Evaluation Vm_V = paramCache.correctedMolarVolume(FluidSystem::gasPhaseIdx);

        // Every component storage term is proportional to the pore-space share
        // occupied by hydrocarbons. If a cell holds only water, a zero share
        // removes the composition from the residual: the component equations
        // then depend on no composition variable, and the cell's diagonal
        // Jacobian block is singular. Every equilibrated cell below the
        // water-oil contact starts in that state. Floor the value while retaining
        // its derivatives, as for the composition above.
        Evaluation hydrocarbon = 1 - Sw;
        // Remember physical presence before regularization. A positive share,
        // even below the floor, still represents hydrocarbon in the cell.
        hasHydrocarbon_ = getValue(hydrocarbon) > Scalar{0};
        if (hydrocarbon < hydrocarbonFloor) {
            hydrocarbon.setValue(hydrocarbonFloor);
        }
        Evaluation So = max(hydrocarbon * (L * Vm_L / ( L * Vm_L + (1 - L) * Vm_V)), 0.0);
        Evaluation Sg = max(hydrocarbon - So, 0.0);
        const Scalar sumS = getValue(So) + getValue(Sg) + getValue(Sw);
        So /= sumS;
        Sg /= sumS;

        fluidState_.setSaturation(FluidSystem::oilPhaseIdx, So);
        fluidState_.setSaturation(FluidSystem::gasPhaseIdx, Sg);
        if constexpr (waterEnabled) {
            Sw /= sumS;
            fluidState_.setSaturation(FluidSystem::waterPhaseIdx, Sw);
        }

        // The compressibility factor comes from the unshifted EOS root, unlike
        // the saturations above.
        const Scalar R = Opm::Constants<Scalar>::R;
        const Evaluation Z_L = (paramCache.molarVolume(FluidSystem::oilPhaseIdx) *
                                fluidState_.pressure(FluidSystem::oilPhaseIdx)) /
                               (R * fluidState_.temperature(FluidSystem::oilPhaseIdx));
        const Evaluation Z_V = (paramCache.molarVolume(FluidSystem::gasPhaseIdx) *
                                fluidState_.pressure(FluidSystem::gasPhaseIdx)) /
                               (R * fluidState_.temperature(FluidSystem::gasPhaseIdx));
        fluidState_.setCompressFactor(FluidSystem::oilPhaseIdx, Z_L);
        fluidState_.setCompressFactor(FluidSystem::gasPhaseIdx, Z_V);

        if (flashVerbosity >= 5) {
            OpmLog::debug(fmt::format("Flash phase properties for cell {}: "
                                      "oil saturation = {}, gas saturation = {}, "
                                      "oil molar volume = {}, gas molar volume = {}",
                                      globalIdx,
                                      getValue(So),
                                      getValue(Sg),
                                      getValue(Vm_L),
                                      getValue(Vm_V)));
        }

        /////////////
        // Compute rel. perm and viscosity and densities
        /////////////

        // calculate relative permeability
        MaterialLaw::relativePermeabilities(relativePermeability_,
                                            materialParams, fluidState_);
        Valgrind::CheckDefined(relativePermeability_);

        // set the phase viscosity and density; the parameter cache already holds
        // both hydrocarbon phases at their final composition and pressure
        for (unsigned phaseIdx = 0; phaseIdx < numPhases; ++phaseIdx) {
            const Evaluation& mu = FluidSystem::viscosity(fluidState_, paramCache, phaseIdx);

            fluidState_.setViscosity(phaseIdx, mu);

            mobility_[phaseIdx] = relativePermeability_[phaseIdx] / mu;
            Valgrind::CheckDefined(mobility_[phaseIdx]);

            const Evaluation& rho = FluidSystem::density(fluidState_, paramCache, phaseIdx);
            fluidState_.setDensity(phaseIdx, rho);
        }
    }

    //! The cell's last answer, where an isenthalpic flash starts.
    struct EnergyStart
    {
        bool valid = false;
        Scalar T = 0.0;
        Scalar L = -1.0;
        std::array<Scalar, numComponents> x{};
        std::array<Scalar, numComponents> y{};
    };

    static constexpr unsigned hydrocarbonPhase_(unsigned i)
    { return i == 0 ? FluidSystem::oilPhaseIdx : FluidSystem::gasPhaseIdx; }

    using PhEval = DenseAd::Evaluation<Scalar, 1>;
    using PhState = CompositionalFluidState<PhEval, FluidSystem>;
    using PhFlashSolver = PHFlash<Scalar, FluidSystem>;

    // A value-only state at the pressure and overall composition of the cell,
    // started from the cell's last answer if there is one: its temperature, and
    // its split (two-phase) or its label (single-phase), as PHFlash wants it.
    PhState isenthalpicStart_(const Scalar fallbackTemperature) const
    {
        const auto& start = *energyStart_;
        PhState state;
        for (unsigned phaseIdx = 0; phaseIdx < numPhases; ++phaseIdx) {
            state.setPressure(phaseIdx, getValue(fluidState_.pressure(phaseIdx)));
        }
        std::array<Scalar, numComponents> z{};
        for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
            z[compIdx] = getValue(fluidState_.moleFraction(compIdx));
            state.setMoleFraction(compIdx, z[compIdx]);
        }
        state.setTemperature(start.valid ? start.T : fallbackTemperature);
        const bool twoPhase = start.valid && start.L > 0 && start.L < 1;
        for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
            state.setMoleFraction(FluidSystem::oilPhaseIdx, compIdx, twoPhase ? start.x[compIdx] : z[compIdx]);
            state.setMoleFraction(FluidSystem::gasPhaseIdx, compIdx, twoPhase ? start.y[compIdx] : z[compIdx]);
            state.setKvalue(compIdx, twoPhase ? start.y[compIdx] / start.x[compIdx]
                                              : getValue(fluidState_.K(compIdx)));
        }
        state.setLvalue(start.valid ? start.L : Scalar{-1});
        return state;
    }

    static typename PhFlashSolver::Config isenthalpicConfig_(const FlashSettings& settings)
    {
        typename PhFlashSolver::Config cfg;
        cfg.cpTable = FlashEnthalpy<Scalar, FluidSystem>::cpTable();
        cfg.model = EnthalpyModel::eos_departure;
        cfg.tempMin = 250.0;   // the fit range of the cp polynomials shipped with OPM
        cfg.tempMax = 600.0;
        cfg.temperatureTolerance = settings.phTemperatureTolerance;
        cfg.newtonStart = true;
        return cfg;
    }

    /*!
     * \brief The flash of the enthalpy primary variable (therm7, step 3).
     *
     * 1. PHFlash on values finds T* with H(p, T*, z) = h, started from the
     *    cell's last answer.
     * 2. The thermal P-T flash at T*, with the temperature seeded in the energy
     *    slot (h does not enter a P-T flash): the split with its derivatives
     *    at fixed T, and dX/dT in that slot.
     * 3. The molar enthalpy of the split with the same derivatives; its slot-e
     *    derivative is C_p,min, the heat capacity along the equilibrium.
     * 4. One Schur step on the enthalpy row (the implicit function theorem):
     *    dT/dh = 1/C_p,min, dT/dv = -dH/dv|_T / C_p,min for v = p, z, and every
     *    output X takes dX/dv + dX/dT dT/dv.
     * 5. The phase enthalpies are shifted by h - H(T*) (below the flash
     *    tolerance) so that the stored energy equals the primary variable.
     *
     * Throws NumericalProblem (the time step is cut) where the isenthalpic flash
     * fails, where the P-T flash at T* finds another phase state, where H does
     * not match h, or where C_p,min is not finite and positive (one degree of
     * freedom: the limits dT/dh = 0, dL/dh = 1/(h_V - h_L) are not assembled yet).
     */
    template <class PrimaryVariables>
    void isenthalpicFlash_(const PrimaryVariables& priVars, unsigned timeIdx,
                           unsigned eosRegionIdx, const FlashSettings& settings)
    {
        constexpr unsigned e = Indices::temperatureIdx;
        using Clock = std::chrono::steady_clock;
        auto& stats = FlashEnergyStats::local();
        const Evaluation h = priVars.makeEvaluation(e, timeIdx);

        // 1. the temperature
        PhState state = isenthalpicStart_(getValue(fluidState_.temperature(0)));
        const auto t0 = Clock::now();
        bool solved = false;
        try {
            solved = PhFlashSolver::solve(state, getValue(h), isenthalpicConfig_(settings),
                                          settings.method, settings.tolerance, eosRegionIdx,
                                          settings.verbosity);
        }
        catch (const NumericalProblem&) {
            solved = false;
        }
        ++stats.phCalls;
        stats.phSeconds += std::chrono::duration<double>(Clock::now() - t0).count();
        if (!solved) {
            ++stats.phFailures;
            throw NumericalProblem(fmt::format("The isenthalpic flash failed at h = {} J/mol, "
                                               "p = {} Pa", getValue(h),
                                               getValue(fluidState_.pressure(0))));
        }
        const Scalar temperature = getValue(state.temperature(0));
        const Scalar splitL = getValue(state.L());
        const bool twoPhase = splitL > 0 && splitL < 1;

        // 2.-5. the split at T* with derivatives in (p, z, h)
        for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
            fluidState_.setKvalue(compIdx, twoPhase
                ? getValue(state.moleFraction(FluidSystem::gasPhaseIdx, compIdx))
                      / getValue(state.moleFraction(FluidSystem::oilPhaseIdx, compIdx))
                : getValue(fluidState_.wilsonK_(compIdx, eosRegionIdx)));
        }
        fluidState_.setLvalue(splitL);
        const auto t1 = Clock::now();
        const auto split = FlashEnthalpy<Scalar, FluidSystem>::template splitAtTemperature<FlashSolver>(
            fluidState_, h, e, temperature, settings.method, settings.tolerance, eosRegionIdx,
            settings.verbosity);
        ++stats.derivativeFlashes;
        stats.derivativeSeconds += std::chrono::duration<double>(Clock::now() - t1).count();
        stats.maxAbsDeltaH = std::max(stats.maxAbsDeltaH, std::abs(split.mismatch));

        const Scalar flashedL = getValue(fluidState_.L());
        if ((flashedL > 0 && flashedL < 1) != twoPhase) {
            ++stats.splitMismatch;
            throw NumericalProblem(fmt::format("The P-T flash at the temperature of the isenthalpic "
                                               "flash ({} K) found L = {}, the isenthalpic flash {}",
                                               temperature, flashedL, splitL));
        }
        // The single-phase enthalpy of PHFlash is on the stable cubic root, the
        // one here on the root of the phase label: they differ by a latent heat
        // where the label is wrong (therm7, step 0).
        if (std::abs(split.mismatch) > std::max(Scalar{1.0}, 1e-6 * std::abs(getValue(h)))) {
            throw NumericalProblem(fmt::format("The enthalpy of the split at {} K differs from the "
                                               "primary variable {} J/mol by {} J/mol", temperature,
                                               getValue(h), split.mismatch));
        }
        if (h.derivative(e) != 0.0 && !split.substituted) {
            ++stats.singular;
            throw NumericalProblem(fmt::format("dH/dT = {} J/(mol K) at {} K: no temperature "
                                               "derivatives of the enthalpy primary variable",
                                               split.heatCapacity, temperature));
        }
        *phaseMolarEnthalpy_ = split.molarEnthalpy;
    }

    // The P-H shadow of the temperature primary (therm7, step 2): the
    // isenthalpic flash of the enthalpy of the state just flashed, started
    // from the cell's last answer as the enthalpy primary would start it. Its
    // cost and its temperature are recorded; the cell keeps the P-T answer.
    void phShadow_(unsigned eosRegionIdx, const FlashSettings& settings) const
    {
        if (!energyStart_->valid) {
            return;
        }
        using Clock = std::chrono::steady_clock;
        auto& stats = FlashEnergyStats::local();
        const auto& molar = *phaseMolarEnthalpy_;
        const Scalar L = getValue(fluidState_.L());
        const Scalar hSpec = L * getValue(molar[0]) + (1 - L) * getValue(molar[1]);
        PhState state = isenthalpicStart_(energyStart_->T);
        const auto t0 = Clock::now();
        bool solved = false;
        try {
            solved = PhFlashSolver::solve(state, hSpec, isenthalpicConfig_(settings), settings.method,
                                          settings.tolerance, eosRegionIdx, settings.verbosity);
        }
        catch (const NumericalProblem&) {
            solved = false;
        }
        ++stats.phCalls;
        stats.phSeconds += std::chrono::duration<double>(Clock::now() - t0).count();
        if (!solved) {
            ++stats.phFailures;
            return;
        }
        stats.maxAbsDeltaT = std::max(stats.maxAbsDeltaT,
                                      std::abs(getValue(state.temperature(0))
                                               - getValue(fluidState_.temperature(0))));
    }

    // porosity, scaled with the pressure by the rock compressibility of the
    // cell's region as in the black-oil model
    template <class PrimaryVariables>
    void updatePorosity_(const PrimaryVariables& priVars,
                         unsigned timeIdx,
                         const Evaluation& referencePorosity,
                         Scalar rockCompressibility,
                         Scalar rockRefPressure)
    {
        porosity_ = referencePorosity;
        if (rockCompressibility > 0.0) {
            const Evaluation p = priVars.makeEvaluation(pressure0Idx, timeIdx);
            const Evaluation x = rockCompressibility * (p - rockRefPressure);
            porosity_ *= 1.0 + x + 0.5 * x * x;
        }
        Valgrind::CheckDefined(porosity_);
    }

public:

    /*!
     * \copydoc ImmiscibleIntensiveQuantities::fluidState
     */
    const FluidState& fluidState() const
    { return fluidState_; }

    /// Whether the primary variables leave any pore space for hydrocarbons,
    /// before the numerical floor is applied. Recomputed on every update.
    bool hasHydrocarbon() const
    { return hasHydrocarbon_; }

    /// Saturation for reporting. The solver keeps the regularized saturations
    /// in fluidState(); a cell with no hydrocarbon reports water alone.
    Scalar saturationForOutput(unsigned phaseIdx) const
    {
        if (!FluidSystem::phaseIsActive(phaseIdx)) {
            return Scalar{0};
        }
        if (!hasHydrocarbon_) {
            return phaseIdx == FluidSystem::waterPhaseIdx ? Scalar{1} : Scalar{0};
        }
        return getValue(fluidState_.saturation(phaseIdx));
    }

    /// Presence for reporting, independent of the numerical hydrocarbon floor.
    bool phaseIsPresent(unsigned phaseIdx) const
    { return saturationForOutput(phaseIdx) > Scalar{0}; }

    /*!
     * \copydoc ImmiscibleIntensiveQuantities::intrinsicPermeability
     */
    const DimMatrix& intrinsicPermeability() const
    { return intrinsicPerm_; }

    /*!
     * \copydoc ImmiscibleIntensiveQuantities::relativePermeability
     */
    const Evaluation& relativePermeability(unsigned phaseIdx) const
    { return relativePermeability_[phaseIdx]; }

    /*!
     * \copydoc ImmiscibleIntensiveQuantities::mobility
     */
    const Evaluation& mobility(unsigned phaseIdx) const
    { return mobility_[phaseIdx]; }

    /*!
     * \brief Mobility across a face. Directional relative permeabilities are
     *        not supported, so the face direction is not used.
     */
    const Evaluation& mobility(unsigned phaseIdx, FaceDir::DirEnum) const
    { return mobility_[phaseIdx]; }

    /*!
     * \brief Transmissibility multiplier from rock compaction. Compositional runs
     *        reject ROCKCOMP, so it is one.
     */
    Scalar rockCompTransMultiplier() const
    { return 1.0; }

    /*!
     * \copydoc ImmiscibleIntensiveQuantities::porosity
     */
    const Evaluation& porosity() const
    { return porosity_; }

private:
    //! What the next flash of this cell may use of this one.
    FlashMemory flashMemory_;
    //! With the energy equation: where the next isenthalpic flash starts, and
    //! the molar enthalpies of the hydrocarbon phases [J/mol]
    ConditionalStorage<enableEnergy, EnergyStart> energyStart_{};
    ConditionalStorage<enableEnergy, std::array<Evaluation, 2>> phaseMolarEnthalpy_{};
    bool hasHydrocarbon_{true};
    DimMatrix intrinsicPerm_;
    FluidState fluidState_;
    Evaluation porosity_;
    std::array<Evaluation,numPhases> relativePermeability_;
    std::array<Evaluation,numPhases> mobility_;
};

} // namespace Opm

#endif
