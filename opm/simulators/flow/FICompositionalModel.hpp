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

#include <dune/common/fmatrix.hh>

#include <opm/models/ptflash/flashmodel.hh>
#include <opm/models/utils/alignedallocator.hh>
#include <opm/models/utils/propertysystem.hh>

#include <cstdint>
#include <exception>
#include <mutex>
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
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using Simulator = GetPropType<TypeTag, Properties::Simulator>;

    enum { numEq = getPropValue<TypeTag, Properties::NumEq>() };

public:
    //! The derivatives of a cell's storage term per unit bulk volume:
    //! [equation][primary variable].
    using StorageJacobian = Dune::FieldMatrix<Scalar, numEq, numEq>;

    explicit FICompositionalModel(Simulator& simulator)
        : ParentType(simulator)
    {}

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
            ++quantitiesStamp_;
        }
    }

    /*!
     * \brief Keep the derivatives of a cell's storage term that the
     *        linearization computed from the cell's current intensive
     *        quantities, for the CPR weights of the same linear system.
     *
     * Called by the linearizer from its cell loop, one cell per call; the
     * entries of different cells are independent.
     */
    template <class Block>
    void storeStorageJacobian(unsigned globalIdx, const Block& block) const
    {
        if (globalIdx >= storageJacobian_.size()) {
            return;
        }
        auto& kept = storageJacobian_[globalIdx];
        for (unsigned eqIdx = 0; eqIdx < numEq; ++eqIdx) {
            for (unsigned pvIdx = 0; pvIdx < numEq; ++pvIdx) {
                kept.block[eqIdx][pvIdx] = block[eqIdx][pvIdx];
            }
        }
        kept.stamp = quantitiesStamp_;
    }

    /*!
     * \brief A number that changes whenever the cached intensive quantities of
     *        time level 0 change: what the linearization computed from them
     *        holds while it is the same.
     */
    std::uint64_t quantitiesStamp() const
    {
        return quantitiesStamp_;
    }

    /*!
     * \brief The storage derivatives that the linearization kept for a cell,
     *        if they belong to its current intensive quantities; else nullptr.
     */
    const StorageJacobian* storageJacobian(unsigned globalIdx) const
    {
        if (globalIdx >= storageJacobian_.size()) {
            return nullptr;
        }
        const auto& kept = storageJacobian_[globalIdx];
        return kept.stamp == quantitiesStamp_ ? &kept.block : nullptr;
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
        ++quantitiesStamp_;
    }

    // With mayWarmStart, each flash may start from the previous result of its cell.
    void updateIntensiveQuantities_(unsigned timeIdx, bool mayWarmStart) const
    {
        if (timeIdx == 0) {
            // the kept storage derivatives belong to the quantities replaced here
            ++quantitiesStamp_;
            storageJacobian_.resize(this->numGridDof());
        }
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

        // dynamic scheduling, since the flash costs more in two-phase cells
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
        for (unsigned globalIdx = 0; globalIdx < numDof; ++globalIdx) {
            try {
                this->intensiveQuantityCache_[timeIdx][globalIdx]
                    .update(problem, solution[globalIdx], globalIdx, timeIdx, flashSettings,
                            warmStartFlash);
                this->setIntensiveQuantitiesCacheEntryValidity(globalIdx, timeIdx, true);
            }
            catch (...) {
                const std::lock_guard lock(exceptionLock);
                exceptionPtr = std::current_exception();
            }
        }

        // a failed update can leave a cell without a usable result
        if (timeIdx == 0) {
            hasFlashResults_ = !exceptionPtr;
        }

        if (exceptionPtr) {
            std::rethrow_exception(exceptionPtr);
        }
    }

    // whether the cached quantities of every cell hold a flash result
    mutable bool hasFlashResults_ = false;

    // the quantities a failed time step restores, if valid
    IntensiveQuantitiesVector keptQuantities_;
    bool keptQuantitiesValid_ = false;

    // A cell's storage derivatives, kept by the linearization, with the stamp
    // of the cached quantities of time level 0 they were computed from.
    struct KeptStorageJacobian
    {
        StorageJacobian block;
        std::uint64_t stamp = 0;
    };
    mutable std::vector<KeptStorageJacobian> storageJacobian_;
    // advanced whenever the cached quantities of time level 0 change
    mutable std::uint64_t quantitiesStamp_ = 1;
};

} // namespace Opm

#endif // OPM_FI_COMPOSITIONAL_MODEL_HPP
