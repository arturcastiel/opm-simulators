// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
/*
  Copyright 2026, SINTEF Digital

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
 * \copydoc Opm::FICompositionalModel
 */
#ifndef OPM_FI_COMPOSITIONAL_MODEL_HPP
#define OPM_FI_COMPOSITIONAL_MODEL_HPP

#include <opm/models/ptflash/flashmodel.hh>
#include <opm/models/utils/alignedallocator.hh>
#include <opm/models/utils/propertysystem.hh>

#include <dune/grid/common/gridenums.hh>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace Opm {

/*!
 * \brief PT-flash model that updates the cached intensive quantities cell by
 *        cell, without element contexts.
 */
template <class TypeTag>
class FICompositionalModel : public FlashModel<TypeTag>
{
    using ParentType = FlashModel<TypeTag>;
    using IntensiveQuantities = GetPropType<TypeTag, Properties::IntensiveQuantities>;
    using Simulator = GetPropType<TypeTag, Properties::Simulator>;

public:
    explicit FICompositionalModel(Simulator& simulator)
        : ParentType(simulator)
    {
        // study instrument: per-cell cost of the property update per report step
        if (const char* prefix = std::getenv("OPM_CELL_COST"); prefix != nullptr) {
            costPrefix_ = prefix;
        }
    }

    ~FICompositionalModel()
    {
        if (!costPrefix_.empty()) {
            writeCellCost_();
        }
    }

    void invalidateAndUpdateIntensiveQuantities(unsigned timeIdx) const
    {
        updateIntensiveQuantities_(timeIdx, /*mayWarmStart=*/true);
    }

    /*!
     * \brief Make the current solution the one of the previous time step.
     */
    void advanceTimeLevel()
    {
        ParentType::advanceTimeLevel();
        // the kept quantities belong to the solution of an earlier time step
        keptQuantitiesValid_ = false;
    }

    /*!
     * \brief Restore the solution of the previous time step after a failed one.
     *
     * As FvBaseDiscretization::updateFailed(), whose element-context update
     * flashes every cell from Wilson K-values, but cell by cell. The restored
     * quantities are kept: if the retried step fails too, they are restored
     * without a flash, since a flash of the same solution from Wilson K-values
     * gives the same result.
     */
    void updateFailed()
    {
        this->solution(/*timeIdx=*/0) = this->solution(/*timeIdx=*/1);
        if (keptQuantitiesValid_) {
            restoreKeptQuantities_();
            return;
        }
        updateIntensiveQuantities_(/*timeIdx=*/0, /*mayWarmStart=*/false);
        keepQuantities_();
    }

    template <class Serializer>
    void serializeOp(Serializer& serializer)
    {
        ParentType::serializeOp(serializer);
        // the cached flash results belong to the state before the load
        if (!serializer.isSerializing()) {
            hasFlashResults_ = false;
        }
    }

private:
    using IntensiveQuantitiesVector =
        std::vector<IntensiveQuantities,
                    aligned_allocator<IntensiveQuantities, alignof(IntensiveQuantities)>>;

    // Keep a copy of the cached quantities of time level 0.
    void keepQuantities_()
    {
        if (!this->storeIntensiveQuantities() ||
            this->cachedIntensiveQuantityHistorySize() == 0) {
            return;
        }

        const auto& cache = this->intensiveQuantityCache_[/*timeIdx=*/0];
        const unsigned numDof = cache.size();
        keptQuantities_.resize(numDof);
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (unsigned globalIdx = 0; globalIdx < numDof; ++globalIdx) {
            keptQuantities_[globalIdx] = cache[globalIdx];
        }
        keptQuantitiesValid_ = true;
    }

    // Make the kept quantities the cached quantities of time level 0.
    void restoreKeptQuantities_()
    {
        auto& cache = this->intensiveQuantityCache_[/*timeIdx=*/0];
        const unsigned numDof = cache.size();
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (unsigned globalIdx = 0; globalIdx < numDof; ++globalIdx) {
            cache[globalIdx] = keptQuantities_[globalIdx];
            this->setIntensiveQuantitiesCacheEntryValidity(globalIdx, /*timeIdx=*/0, true);
        }
        // as after the update they were kept from
        hasFlashResults_ = true;
    }

    // With mayWarmStart, each flash may start from the previous result of its cell.
    void updateIntensiveQuantities_(unsigned timeIdx, bool mayWarmStart) const
    {
        if (!this->storeIntensiveQuantities() ||
            timeIdx >= this->cachedIntensiveQuantityHistorySize()) {
            ParentType::invalidateAndUpdateIntensiveQuantities(timeIdx);
            return;
        }

        this->invalidateIntensiveQuantitiesCache(timeIdx);

        const auto& problem = this->simulator_.problem();
        const auto& solution = this->solution(timeIdx);
        const unsigned numDof = this->numGridDof();
        const auto flashSettings = IntensiveQuantities::FlashSettings::fromParameters();

        // Once every cell has a flash result, each flash starts from the previous
        // result of its cell, if thermodynamic hints are enabled.
        const bool warmStartFlash =
            mayWarmStart && timeIdx == 0 && this->enableThermodynamicHints_ && hasFlashResults_;

        // An exception must not escape the parallel loop, which would call
        // std::terminate(); rethrow it afterwards, so that a failed flash
        // chops the time step.
        std::mutex exceptionLock;
        std::exception_ptr exceptionPtr = nullptr;

        const bool record = !costPrefix_.empty() && timeIdx == 0;
        float* cost = nullptr;
        std::uint16_t* twoPhase = nullptr;
        std::uint16_t* updates = nullptr;
        const auto loopStart = std::chrono::steady_clock::now();
        if (record) {
            prepareCellCost_(numDof);
            const std::size_t ep = costEpisode_;
            cost = cellCost_[ep].data();
            twoPhase = cellTwoPhase_[ep].data();
            updates = cellUpdates_[ep].data();
        }

        // dynamic scheduling, since the flash costs more in two-phase cells
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
        for (unsigned globalIdx = 0; globalIdx < numDof; ++globalIdx) {
            try {
                const auto t0 = record ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
                this->intensiveQuantityCache_[timeIdx][globalIdx]
                    .update(problem, solution[globalIdx], globalIdx, timeIdx, flashSettings,
                            warmStartFlash);
                this->setIntensiveQuantitiesCacheEntryValidity(globalIdx, timeIdx, true);
                if (record) {
                    const auto t1 = std::chrono::steady_clock::now();
                    cost[globalIdx] += std::chrono::duration<float>(t1 - t0).count();
                    const auto L = getValue(this->intensiveQuantityCache_[timeIdx][globalIdx]
                                            .fluidState().L());
                    twoPhase[globalIdx] += (L > 0 && L < 1) ? 1 : 0;
                    ++updates[globalIdx];
                }
            }
            catch (...) {
                const std::lock_guard lock(exceptionLock);
                exceptionPtr = std::current_exception();
            }
        }

        if (record) {
            loopTime_[costEpisode_] += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - loopStart).count();
        }

        // a failed update can leave a cell without a usable result
        if (timeIdx == 0) {
            hasFlashResults_ = !exceptionPtr;
        }

        if (exceptionPtr) {
            std::rethrow_exception(exceptionPtr);
        }
    }

    // study instrument: per-cell property-update time [s], two-phase results and
    // updates, per report step; each rank writes <prefix>.r<rank>.bin at the end
    void prepareCellCost_(unsigned numDof) const
    {
        if (cellCart_.empty()) {
            const auto& vanguard = this->simulator_.vanguard();
            cellCart_.resize(numDof);
            cellInterior_.assign(numDof, 0);
            for (unsigned i = 0; i < numDof; ++i) {
                cellCart_[i] = vanguard.cartesianIndex(i);
            }
            const auto& gridView = this->simulator_.gridView();
            for (const auto& elem : elements(gridView)) {
                const auto idx = this->elementMapper().index(elem);
                cellInterior_[idx] = elem.partitionType() == Dune::InteriorEntity ? 1 : 0;
            }
            costRank_ = gridView.comm().rank();
        }
        const int ep = std::max(this->simulator_.episodeIndex(), 0);
        costEpisode_ = static_cast<std::size_t>(ep);
        while (cellCost_.size() <= costEpisode_) {
            cellCost_.emplace_back(numDof, 0.0f);
            cellTwoPhase_.emplace_back(numDof, 0);
            cellUpdates_.emplace_back(numDof, 0);
            loopTime_.push_back(0.0);
        }
    }

    void writeCellCost_() const
    {
        if (cellCart_.empty()) {
            return;
        }
        std::ofstream out(costPrefix_ + ".r" + std::to_string(costRank_) + ".bin",
                          std::ios::binary);
        const std::int32_t header[2] = {static_cast<std::int32_t>(cellCart_.size()),
                                        static_cast<std::int32_t>(cellCost_.size())};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(cellCart_.data()),
                  cellCart_.size() * sizeof(std::int32_t));
        out.write(reinterpret_cast<const char*>(cellInterior_.data()), cellInterior_.size());
        out.write(reinterpret_cast<const char*>(loopTime_.data()),
                  loopTime_.size() * sizeof(double));
        for (const auto& c : cellCost_) {
            out.write(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(float));
        }
        for (const auto& c : cellTwoPhase_) {
            out.write(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(std::uint16_t));
        }
        for (const auto& c : cellUpdates_) {
            out.write(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(std::uint16_t));
        }
    }

    std::string costPrefix_;
    mutable std::vector<std::int32_t> cellCart_;
    mutable std::vector<std::uint8_t> cellInterior_;
    mutable std::vector<std::vector<float>> cellCost_;
    mutable std::vector<std::vector<std::uint16_t>> cellTwoPhase_;
    mutable std::vector<std::vector<std::uint16_t>> cellUpdates_;
    mutable std::vector<double> loopTime_;
    mutable std::size_t costEpisode_ = 0;
    mutable int costRank_ = 0;

    // whether the cached quantities of every cell hold a flash result
    mutable bool hasFlashResults_ = false;

    // the quantities a failed time step restores, if valid
    IntensiveQuantitiesVector keptQuantities_;
    bool keptQuantitiesValid_ = false;
};

} // namespace Opm

#endif // OPM_FI_COMPOSITIONAL_MODEL_HPP
