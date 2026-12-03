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
#define BOOST_TEST_MODULE TestILU0CRS

#include <config.h>

#include <opm/simulators/linalg/BCRSMatrix.hpp>
#include <opm/simulators/linalg/ParallelOverlappingILU0.hpp>
#include <opm/simulators/linalg/ParallelOverlappingILU0_impl.hpp>
#include <opm/simulators/linalg/matrixblock.hh>

#include <boost/test/unit_test.hpp>

#include <dune/common/fvector.hh>
#include <dune/istl/bvector.hh>
#include <dune/istl/ilu.hh>
#include <dune/istl/paamg/pinfo.hh>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <set>
#include <vector>

#if HAVE_OPENMP
#include <omp.h>
#endif

namespace
{

// The ILU(0) of ParallelOverlappingILU0 with its CRS arrays in view.
template <int n>
struct ILUProbe
    : public Opm::ParallelOverlappingILU0<Opm::BCRSMatrix<Opm::MatrixBlock<double, n, n>>,
                                          Dune::BlockVector<Dune::FieldVector<double, n>>,
                                          Dune::BlockVector<Dune::FieldVector<double, n>>,
                                          Dune::Amg::SequentialInformation>
{
    using Base = Opm::ParallelOverlappingILU0<Opm::BCRSMatrix<Opm::MatrixBlock<double, n, n>>,
                                              Dune::BlockVector<Dune::FieldVector<double, n>>,
                                              Dune::BlockVector<Dune::FieldVector<double, n>>,
                                              Dune::Amg::SequentialInformation>;
    using Base::Base;
    using Base::inv_;
    using Base::levels_;
    using Base::lower_;
    using Base::lowerLevelRows_;
    using Base::upper_;
    using Base::upperLevelRows_;
    using CRS = typename Base::CRS;
};

// A structured nx x ny x nz grid numbered layer by layer with a 7-point
// stencil, and every cell of `well` coupled with every other cell of it (as
// the couplings a well adds to the reservoir matrix): rows whose lower part
// updates other lower entries. With `oneSided`, the couplings of a cell with
// the next one in x exist in its own row only (an unsymmetric pattern).
template <int n>
Opm::BCRSMatrix<Opm::MatrixBlock<double, n, n>>
makeMatrix(std::size_t nx, std::size_t ny, std::size_t nz, const std::vector<std::size_t>& well,
           bool oneSided, double shift)
{
    using Matrix = Opm::BCRSMatrix<Opm::MatrixBlock<double, n, n>>;
    const std::size_t nCells = nx * ny * nz;
    const auto cell = [nx, ny](std::size_t i, std::size_t j, std::size_t k) { return i + nx * (j + ny * k); };
    std::vector<std::set<std::size_t>> pattern(nCells);
    for (std::size_t c = 0; c < nCells; ++c) {
        const std::size_t i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
        pattern[c].insert(c);
        if (k > 0) pattern[c].insert(cell(i, j, k - 1));
        if (j > 0) pattern[c].insert(cell(i, j - 1, k));
        if (i > 0 && !oneSided) pattern[c].insert(cell(i - 1, j, k));
        if (i + 1 < nx) pattern[c].insert(cell(i + 1, j, k));
        if (j + 1 < ny) pattern[c].insert(cell(i, j + 1, k));
        if (k + 1 < nz) pattern[c].insert(cell(i, j, k + 1));
    }
    for (const auto a : well) {
        pattern[a].insert(well.begin(), well.end());
    }
    std::size_t nnz = 0;
    for (const auto& row : pattern) {
        nnz += row.size();
    }
    Matrix A(nCells, nCells, nnz, Matrix::row_wise);
    for (auto row = A.createbegin(); row != A.createend(); ++row) {
        for (const auto col : pattern[row.index()]) {
            row.insert(col);
        }
    }
    for (std::size_t r = 0; r < A.N(); ++r) {
        for (auto it = A[r].begin(); it != A[r].end(); ++it) {
            for (int a = 0; a < n; ++a) {
                for (int b = 0; b < n; ++b) {
                    const double v = std::sin(0.1 * (r * n + a) + 0.7 * (it.index() * n + b) + shift);
                    (*it)[a][b] = it.index() == r ? (a == b ? 3.0 * n + v : 0.5 * v) : -0.4 - 0.3 * v;
                }
            }
        }
    }
    return A;
}

template <class Matrix>
void copyValues(const Matrix& from, Matrix& to)
{
    for (std::size_t r = 0; r < to.N(); ++r) {
        auto fit = from[r].begin();
        for (auto it = to[r].begin(); it != to[r].end(); ++it, ++fit) {
            *it = *fit;
        }
    }
}

template <class CRS, class Inv>
bool sameBits(const CRS& lower, const CRS& upper, const Inv& inv,
              const CRS& lowerRef, const CRS& upperRef, const Inv& invRef)
{
    const auto sameValues = [](const auto& a, const auto& b)
    {
        return a.size() == b.size()
            && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
    };
    return lower.rows_ == lowerRef.rows_ && lower.cols_ == lowerRef.cols_
        && upper.rows_ == upperRef.rows_ && upper.cols_ == upperRef.cols_
        && sameValues(lower.values_, lowerRef.values_)
        && sameValues(upper.values_, upperRef.values_)
        && sameValues(inv, invRef);
}

void setThreads([[maybe_unused]] int n)
{
#if HAVE_OPENMP
    omp_set_num_threads(n);
#endif
}

// The factors of the preconditioner against those of Dune's decomposition of a
// copy of A, converted to CRS afterwards in the same layout: after the
// construction and after an update with other values of A.
template <int n>
void checkAgainstDune(std::size_t nx, std::size_t ny, std::size_t nz,
                      const std::vector<std::size_t>& well, bool oneSided, int threads)
{
    using Probe = ILUProbe<n>;
    setThreads(threads);
    auto A = makeMatrix<n>(nx, ny, nz, well, oneSided, 0.0);
    Probe ilu(A, 0, 1.0, Opm::MILU_VARIANT::ILU);
    for (const double shift : {0.0, 0.3}) {
        if (shift != 0.0) {
            copyValues(makeMatrix<n>(nx, ny, nz, well, oneSided, shift), A);
            ilu.update();
        }
        auto R = A;
        Dune::ILU::blockILU0Decomposition(R);
        typename Probe::CRS lowerRef, upperRef;
        std::vector<Opm::MatrixBlock<double, n, n>> invRef;
        if (ilu.levels_ == 1) {
            Opm::detail::convertToCRSLevels(R, lowerRef, upperRef, invRef,
                                            ilu.lowerLevelRows_, ilu.upperLevelRows_);
        } else {
            Opm::detail::convertToCRS(R, lowerRef, upperRef, invRef);
        }
        BOOST_CHECK_MESSAGE(sameBits(ilu.lower_, ilu.upper_, ilu.inv_, lowerRef, upperRef, invRef),
                            "factors differ from Dune's (block " << n << ", " << threads
                            << " threads, levels " << ilu.levels_ << ", shift " << shift << ")");
    }
    setThreads(1);
}

} // namespace

BOOST_AUTO_TEST_CASE(FactorsAreDunesBits)
{
    const std::vector<std::size_t> well{7, 30, 31, 95, 160, 161, 239};
    checkAgainstDune<3>(8, 6, 5, {}, false, 1);
    checkAgainstDune<3>(8, 6, 5, well, false, 1);
    checkAgainstDune<3>(8, 6, 5, well, true, 1);
    checkAgainstDune<6>(8, 6, 5, well, false, 1);
    checkAgainstDune<1>(8, 6, 5, well, true, 1);
}

BOOST_AUTO_TEST_CASE(FactorsAreDunesBitsInLevels)
{
    // 27,000 rows in 88 levels: apply() runs level by level over threads.
    checkAgainstDune<3>(30, 30, 30, {}, false, 4);
    checkAgainstDune<3>(30, 30, 30, {}, false, 1);
}

BOOST_AUTO_TEST_CASE(GhostLastFactorsAreTheBits)
{
    // Rows from interiorSize on are ghost rows: copied, not factorised.
    using Matrix = Opm::BCRSMatrix<Opm::MatrixBlock<double, 3, 3>>;
    using CRS = typename ILUProbe<3>::CRS;
    const Matrix A = makeMatrix<3>(8, 6, 5, {7, 30, 31, 95, 160, 161, 239}, false, 0.2);
    const std::size_t interiorSize = 200;
    Matrix R = A;
    Opm::detail::ghost_last_bilu0_decomposition(R, interiorSize);
    CRS lowerRef, upperRef, lower, upper;
    std::vector<Opm::MatrixBlock<double, 3, 3>> invRef, inv;
    Opm::detail::convertToCRS(R, lowerRef, upperRef, invRef);
    Opm::detail::convertToCRS(A, lower, upper, inv);
    std::vector<std::size_t> lowerPos(A.N()), upperPos(A.N());
    for (std::size_t i = 0; i < A.N(); ++i) {
        lowerPos[i] = i;
        upperPos[i] = A.N() - 1 - i;
    }
    Opm::detail::bilu0DecompositionCRS(A, lower, upper, inv, lowerPos, upperPos, interiorSize);
    BOOST_CHECK(sameBits(lower, upper, inv, lowerRef, upperRef, invRef));
}

BOOST_AUTO_TEST_CASE(SingularPivotThrows)
{
    // The first row's pivot is its diagonal block: zero, so its inversion fails
    // (blocks above 4x4 are inverted by an LU decomposition that checks).
    auto A = makeMatrix<6>(4, 3, 2, {}, false, 0.0);
    A[0][0] = 0.0;
    using ILU = ILUProbe<6>::Base;
    BOOST_CHECK_THROW(ILU(A, 0, 1.0, Opm::MILU_VARIANT::ILU), Dune::MatrixBlockError);
}
