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
#include <opm/material/common/MathToolbox.hpp>
#include <opm/material/common/Valgrind.hpp>
#include <opm/material/constraintsolvers/PTFlashCertificate.hpp>
#include <opm/material/constraintsolvers/PTFlashMethod.hpp>
#include <opm/material/fluidstates/CompositionalFluidState.hpp>

#include <opm/models/common/energymodule.hh>
#include <opm/models/common/diffusionmodule.hh>

#include <opm/models/flash/flashproperties.hh>

#include <opm/models/ptflash/flashindices.hh>
#include <opm/models/ptflash/flashparameters.hh>

#include <opm/simulators/flow/Deriv10Probe.hpp>

#include <fmt/format.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <optional>
#include <string>
#include <type_traits>

namespace Opm {

namespace detail {

//! deriv10 measurement (not for merging): with OPM_DERIV10=check, the phase
//! properties from the flash's kept cache against those from a new cache.
struct Deriv10CacheCheck
{
    std::atomic<long> cells{0};
    std::atomic<long> mismatches{0};
    ~Deriv10CacheCheck()
    {
        if (cells.load() > 0) {
            std::fprintf(stderr, "DERIV10CACHECHECK phases %ld mismatches %ld\n",
                         cells.load(), mismatches.load());
        }
    }
};
inline Deriv10CacheCheck deriv10CacheCheck;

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

    //! Whether the flash solver can start from a prediction of a cell's last
    //! answer along the change of its state (a solve() with the last answer).
    static constexpr bool flashCanPredict
        = requires(FluidState& fluidState, const FluidState& previous) {
              FlashSolver::solve(fluidState, previous, PTFlashMethod::SsiNewton, Scalar{}, 0u, 0);
          };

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
            return settings;
        }
    };

    /*!
     * \copydoc IntensiveQuantities::update
     */
    void update(const ElementContext& elemCtx, unsigned dofIdx, unsigned timeIdx)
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

        // the energy and diffusion modules below read the parameter cache
        std::optional<ParameterCache> paramCache(std::in_place, problem.eosRegionIndex(globalIdx));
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
        EnergyIntensiveQuantities::update_(fluidState_, *paramCache, elemCtx, dofIdx, timeIdx);

        // update the diffusion specific quantities of the intensive quantities
        DiffusionIntensiveQuantities::update_(fluidState_, *paramCache, elemCtx, dofIdx, timeIdx);
    }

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
        // the energy and diffusion modules need an element context
        static_assert(!enableEnergy);
        static_assert(!enableDiffusion);

        this->extrusionFactor_ = problem.extrusionFactor();
        const Scalar T = problem.temperature(globalIdx, timeIdx);
        fluidState_.setTemperature(Toolbox::createConstant(T));

        // Reuse the previous flash only if it was two-phase: from a single-phase
        // result the stability test would start with K-values that can be
        // trivial. Otherwise there is no hint: the cache entry of this cell has
        // just been invalidated, so the flash starts from Wilson K-values.
        const Scalar previousL = warmStartFlash ? getValue(fluidState_.L()) : Scalar{-1};
        const FlashIntensiveQuantities* hint = previousL > 0 && previousL < 1 ? this : nullptr;
        if (hint) {
            // The flash leaves the K-values it started from in the fluid state, so
            // take the converged ones from its phase compositions, on values: the
            // flash reads those only.
            for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                fluidState_.setKvalue(
                    compIdx,
                    Evaluation(getValue(fluidState_.moleFraction(FluidSystem::gasPhaseIdx, compIdx))
                               / getValue(fluidState_.moleFraction(FluidSystem::oilPhaseIdx,
                                                                   compIdx))));
            }
        }

        // The cell's last two-phase answer with its derivatives, before the
        // update overwrites it: the flash predicts its start from it.
        std::optional<FluidState> lastAnswer;
        if constexpr (flashCanPredict) {
            if (hint && flashSettings.memory.predict) {
                lastAnswer.emplace(fluidState_);
            }
        }

        // set up by updatePhaseProperties_() where it is read
        std::optional<ParameterCache> paramCache;
        if (Deriv10Probe::eagerCache()) {
            paramCache.emplace(problem.eosRegionIndex(globalIdx));
        }
        updatePhaseProperties_(problem, priVars, globalIdx, timeIdx, hint,
                               warmStartFlash ? this : nullptr,
                               problem.pvtRegionIndex(globalIdx),
                               problem.materialLawParams(globalIdx), paramCache, flashSettings,
                               lastAnswer ? &*lastAnswer : nullptr);

        const Scalar rockCompressibility = problem.rockCompressibility(globalIdx);
        updatePorosity_(priVars, timeIdx, problem.porosity(globalIdx, timeIdx), rockCompressibility,
                        rockCompressibility > 0.0 ? problem.rockReferencePressure(globalIdx) : 0.0);

        intrinsicPerm_ = problem.intrinsicPermeability(globalIdx);
    }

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
                                std::optional<ParameterCache>& paramCache,
                                const FlashSettings& flashSettings,
                                const FluidState* lastAnswer = nullptr)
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
             // The flash starts from the values of K only: Wilson's ratios on
             // values, the values of the computation on evaluations.
             ScalarFluidState wilsonState;
             wilsonState.setTemperature(getValue(fluidState_.temperature(0)));
             wilsonState.setPressure(0, getValue(fluidState_.pressure(0)));
             for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                 fluidState_.setKvalue(compIdx,
                                       Evaluation(wilsonState.wilsonK_(compIdx, eosRegionIdx)));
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
        // the certified stability skip, if switched on, for this cell's flash
        const PTFlashCertificateScope<Scalar, numComponents> certificateScope(
            flashCertificate_, static_cast<int>(globalIdx));
        // lastFlash, the cell's last flash, whose memory this flash may use,
        // can be this object: its memory is copied before it is rewritten.
        bool flashed = false;
        if constexpr (FlashMemoryTraits::available) {
            const auto& memoryOptions = flashSettings.memory;
            if (memoryOptions.predict || memoryOptions.phase_memory) {
                const std::optional<FlashMemory> lastMemory =
                    lastFlash ? std::optional<FlashMemory>(lastFlash->flashMemory_) : std::nullopt;
                FlashSolver::solve(fluidState_, lastMemory ? &*lastMemory : nullptr,
                                   flashMemory_, memoryOptions, ptFlashMethod, flashTolerance,
                                   eosRegionIdx, flashVerbosity);
                flashed = true;
            }
        }
        if constexpr (flashCanPredict) {
            // From the first-order prediction of the cell's last two-phase
            // answer, which the flash checks with the fugacities at the new
            // state as any warm start: accepted only within its tolerance.
            if (!flashed && lastAnswer) {
                FlashSolver::solve(fluidState_, *lastAnswer, ptFlashMethod, flashTolerance,
                                   eosRegionIdx, flashVerbosity);
                flashed = true;
            }
        }
        if (!flashed) {
            FlashSolver::solve(fluidState_, ptFlashMethod, flashTolerance, eosRegionIdx,
                               flashVerbosity);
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
        if (paramCache) {
            paramCache->setPvtRegionIndex(pvtRegionIdx);
        }
        // The parameter cache with derivatives is read only where the fluid
        // system's generated properties do not apply and for the water phase,
        // so it is set up on first use.
        const auto cache = [&]() -> ParameterCache& {
            if (!paramCache) {
                paramCache.emplace(eosRegionIdx);
                paramCache->setPvtRegionIndex(pvtRegionIdx);
            }
            return *paramCache;
        };
        // The translated molar volumes, compressibility factors, densities and
        // viscosities of the oil and the gas phase: from the fluid system's
        // generated derivatives where it gives them, assembled with the
        // derivatives of the phase compositions and the pressure, otherwise
        // with automatic differentiation through the parameter cache.
        HydrocarbonProperties properties;
        if (!generatedProperties_(eosRegionIdx, properties)) {
            cache().updatePhase(fluidState_, FluidSystem::oilPhaseIdx);
            cache().updatePhase(fluidState_, FluidSystem::gasPhaseIdx);
            automaticProperties_(cache(), properties);
        }

        // Update saturation
        Evaluation Sw = 0.0;
        if constexpr (waterEnabled) {
            Sw = priVars.makeEvaluation(water0Idx, timeIdx);
        }
        const Evaluation L = fluidState_.L();
        const Evaluation& Vm_L = properties.correctedMolarVolume[FluidSystem::oilPhaseIdx];
        const Evaluation& Vm_V = properties.correctedMolarVolume[FluidSystem::gasPhaseIdx];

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
        fluidState_.setCompressFactor(FluidSystem::oilPhaseIdx,
                                      properties.compressFactor[FluidSystem::oilPhaseIdx]);
        fluidState_.setCompressFactor(FluidSystem::gasPhaseIdx,
                                      properties.compressFactor[FluidSystem::gasPhaseIdx]);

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

        // set the phase viscosity and density; those of the hydrocarbon phases
        // are above, the water's come from its PVT region
        for (unsigned phaseIdx = 0; phaseIdx < numPhases; ++phaseIdx) {
            const bool hydrocarbon = phaseIdx == static_cast<unsigned>(FluidSystem::oilPhaseIdx)
                || phaseIdx == static_cast<unsigned>(FluidSystem::gasPhaseIdx);
            const Evaluation mu = hydrocarbon
                ? properties.viscosity[phaseIdx]
                : FluidSystem::viscosity(fluidState_, cache(), phaseIdx);

            fluidState_.setViscosity(phaseIdx, mu);

            mobility_[phaseIdx] = relativePermeability_[phaseIdx] / mu;
            Valgrind::CheckDefined(mobility_[phaseIdx]);

            const Evaluation rho = hydrocarbon
                ? properties.density[phaseIdx]
                : FluidSystem::density(fluidState_, cache(), phaseIdx);
            fluidState_.setDensity(phaseIdx, rho);
        }

        // Every flux and storage term of the cell's components reads the
        // mass fractions of the hydrocarbon phases; they are computed once.
        for (const unsigned phaseIdx : {static_cast<unsigned>(FluidSystem::oilPhaseIdx),
                                        static_cast<unsigned>(FluidSystem::gasPhaseIdx)}) {
            for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                massFraction_[phaseIdx][compIdx] = fluidState_.massFraction(phaseIdx, compIdx);
            }
        }
    }

    //! The properties of the hydrocarbon phases after the flash, by phase index.
    struct HydrocarbonProperties
    {
        std::array<Evaluation, numPhases> correctedMolarVolume;
        std::array<Evaluation, numPhases> compressFactor;
        std::array<Evaluation, numPhases> density;
        std::array<Evaluation, numPhases> viscosity;
    };

    //! Whether the fluid system gives the hydrocarbon phase properties with
    //! their derivatives in the phase compositions and pressure on values.
    static constexpr bool hasGeneratedProperties_
        = requires(const ScalarFluidState& fluidState,
                   const typename FluidSystem::template ParameterCache<Scalar>& cache,
                   typename FluidSystem::PhasePropertyValues& values,
                   typename FluidSystem::PhasePropertySlopes& slopes) {
              FluidSystem::phasePropertyDerivatives(fluidState, cache, 0u, values, slopes);
          };

    /*!
     * \brief The hydrocarbon phase properties from the fluid system's
     *        derivatives on values (phasePropertyDerivatives()) and, by the
     *        chain rule, the derivatives of the phase compositions and pressure
     *        that the flash gave the fluid state: the same values and
     *        derivatives as automaticProperties_() to round-off.
     *
     * \return false where the fluid system does not give them for a phase, at
     *         a temperature with derivatives, and with the energy or diffusion
     *         module, which read the parameter cache.
     */
    bool generatedProperties_(const unsigned eosRegionIdx, HydrocarbonProperties& properties) const
    {
        if constexpr (enableEnergy || enableDiffusion || !hasGeneratedProperties_) {
            return false;
        }
        else {
            const Evaluation& temperature = fluidState_.temperature(0);
            for (int k = 0; k < temperature.size(); ++k) {
                if (temperature.derivative(k) != 0.0) {
                    return false;
                }
            }
            ScalarFluidState values;
            values.setTemperature(getValue(temperature));
            for (const unsigned phaseIdx : {static_cast<unsigned>(FluidSystem::oilPhaseIdx),
                                            static_cast<unsigned>(FluidSystem::gasPhaseIdx)}) {
                values.setPressure(phaseIdx, getValue(fluidState_.pressure(phaseIdx)));
                for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                    values.setMoleFraction(phaseIdx, compIdx,
                                           getValue(fluidState_.moleFraction(phaseIdx, compIdx)));
                }
            }
            // A two-phase flash ends with a cache updated for both phases at
            // exactly this state, the cache updated below: it is taken where
            // the flash solver keeps it.
            using ScalarParameterCache = typename FluidSystem::template ParameterCache<Scalar>;
            const ScalarParameterCache* flashCache = nullptr;
            if constexpr (requires { FlashSolver::lastTwoPhaseCache(values, eosRegionIdx); }) {
                static const bool noReuse = Deriv10Probe::word("noreuse");
                if (!noReuse) {
                    flashCache = FlashSolver::lastTwoPhaseCache(values, eosRegionIdx);
                }
            }
            std::optional<ScalarParameterCache> cache;
            if (!flashCache) {
                cache.emplace(eosRegionIdx);
            }
            static const bool check = Deriv10Probe::check();
            std::optional<ScalarParameterCache> checkCache;
            if (check && flashCache) {
                checkCache.emplace(eosRegionIdx);
            }
            for (const unsigned phaseIdx : {static_cast<unsigned>(FluidSystem::oilPhaseIdx),
                                            static_cast<unsigned>(FluidSystem::gasPhaseIdx)}) {
                if (cache) {
                    cache->updatePhase(values, phaseIdx);
                }
                const ScalarParameterCache& phaseCache = cache ? *cache : *flashCache;
                typename FluidSystem::PhasePropertyValues value;
                typename FluidSystem::PhasePropertySlopes slope;
                if (!FluidSystem::phasePropertyDerivatives(values, phaseCache, phaseIdx, value, slope)) {
                    return false;
                }
                if (checkCache) {
                    checkCache->updatePhase(values, phaseIdx);
                    typename FluidSystem::PhasePropertyValues checkValue;
                    typename FluidSystem::PhasePropertySlopes checkSlope;
                    const bool given = FluidSystem::phasePropertyDerivatives(values, *checkCache, phaseIdx,
                                                                             checkValue, checkSlope);
                    ++detail::deriv10CacheCheck.cells;
                    if (!given || std::memcmp(&checkValue, &value, sizeof(value)) != 0
                        || std::memcmp(&checkSlope, &slope, sizeof(slope)) != 0) {
                        ++detail::deriv10CacheCheck.mismatches;
                    }
                }
                properties.correctedMolarVolume[phaseIdx]
                    = chainRule_(value[FluidSystem::correctedMolarVolumeIdx],
                                 slope[FluidSystem::correctedMolarVolumeIdx], phaseIdx);
                properties.compressFactor[phaseIdx]
                    = chainRule_(value[FluidSystem::compressFactorIdx],
                                 slope[FluidSystem::compressFactorIdx], phaseIdx);
                properties.density[phaseIdx] = chainRule_(value[FluidSystem::densityIdx],
                                                          slope[FluidSystem::densityIdx], phaseIdx);
                properties.viscosity[phaseIdx]
                    = chainRule_(value[FluidSystem::viscosityIdx],
                                 slope[FluidSystem::viscosityIdx], phaseIdx);
            }
            return true;
        }
    }

    //! A property of a phase with the derivatives it has through the phase's
    //! mole fractions and pressure: slope[j] is its derivative in x_j,
    //! slope[numComponents] in the pressure.
    template <class Slopes>
    Evaluation chainRule_(const Scalar value, const Slopes& slope, const unsigned phaseIdx) const
    {
        Evaluation result(value);
        const Evaluation& pressure = fluidState_.pressure(phaseIdx);
        for (int k = 0; k < result.size(); ++k) {
            Scalar derivative = slope[numComponents] * pressure.derivative(k);
            for (unsigned compIdx = 0; compIdx < numComponents; ++compIdx) {
                derivative += slope[compIdx] * fluidState_.moleFraction(phaseIdx, compIdx).derivative(k);
            }
            result.setDerivative(k, derivative);
        }
        return result;
    }

    //! The hydrocarbon phase properties with automatic differentiation, from
    //! the parameter cache updated for both phases.
    void automaticProperties_(const ParameterCache& paramCache,
                              HydrocarbonProperties& properties) const
    {
        const Scalar R = Opm::Constants<Scalar>::R;
        for (const unsigned phaseIdx : {static_cast<unsigned>(FluidSystem::oilPhaseIdx),
                                        static_cast<unsigned>(FluidSystem::gasPhaseIdx)}) {
            properties.correctedMolarVolume[phaseIdx] = paramCache.correctedMolarVolume(phaseIdx);
            properties.compressFactor[phaseIdx]
                = (paramCache.molarVolume(phaseIdx) * fluidState_.pressure(phaseIdx))
                / (R * fluidState_.temperature(phaseIdx));
            properties.viscosity[phaseIdx] = FluidSystem::viscosity(fluidState_, paramCache, phaseIdx);
            properties.density[phaseIdx] = FluidSystem::density(fluidState_, paramCache, phaseIdx);
        }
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

    /// The mass fraction of a component in the oil or the gas phase, as
    /// fluidState().massFraction() gives it, computed once per update.
    const Evaluation& massFraction(unsigned phaseIdx, unsigned compIdx) const
    { return massFraction_[phaseIdx][compIdx]; }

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
    bool hasHydrocarbon_{true};
    DimMatrix intrinsicPerm_;
    FluidState fluidState_;
    PTFlashCertificate<Scalar, numComponents> flashCertificate_;
    Evaluation porosity_;
    std::array<Evaluation,numPhases> relativePermeability_;
    std::array<Evaluation,numPhases> mobility_;
    std::array<std::array<Evaluation, numComponents>, numPhases> massFraction_;
};

} // namespace Opm

#endif
