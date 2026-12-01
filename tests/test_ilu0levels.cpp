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
#define BOOST_TEST_MODULE TestILU0Levels

#include <config.h>

#include <opm/simulators/linalg/BCRSMatrix.hpp>
#include <opm/simulators/linalg/ParallelOverlappingILU0.hpp>
#include <opm/simulators/linalg/matrixblock.hh>

#include <boost/test/unit_test.hpp>

#include <dune/common/fvector.hh>
#include <dune/istl/bvector.hh>
#include <dune/istl/paamg/pinfo.hh>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#if HAVE_OPENMP
#include <omp.h>
#endif

namespace
{

using Block = Opm::MatrixBlock<double, 3, 3>;
using Matrix = Opm::BCRSMatrix<Block>;
using Vector = Dune::BlockVector<Dune::FieldVector<double, 3>>;
using ILU = Dune::ParallelOverlappingILU0<Matrix, Vector, Vector, Dune::Amg::SequentialInformation>;

// A structured 30 x 30 x 30 grid numbered layer by layer, 7-point stencil with
// 3x3 blocks and unsymmetric values: 27,000 rows in 88 levels.
constexpr std::size_t nx = 30, ny = 30, nz = 30, nCells = nx * ny * nz;

Matrix makeMatrix(double shift)
{
    const auto cell = [](std::size_t i, std::size_t j, std::size_t k) { return i + nx * (j + ny * k); };
    Matrix A(nCells, nCells, 7 * nCells, Matrix::row_wise);
    for (auto row = A.createbegin(); row != A.createend(); ++row) {
        const std::size_t c = row.index();
        const std::size_t i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
        if (k > 0) row.insert(cell(i, j, k - 1));
        if (j > 0) row.insert(cell(i, j - 1, k));
        if (i > 0) row.insert(cell(i - 1, j, k));
        row.insert(c);
        if (i + 1 < nx) row.insert(cell(i + 1, j, k));
        if (j + 1 < ny) row.insert(cell(i, j + 1, k));
        if (k + 1 < nz) row.insert(cell(i, j, k + 1));
    }
    for (std::size_t r = 0; r < A.N(); ++r) {
        for (auto it = A[r].begin(); it != A[r].end(); ++it) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    const double v = std::sin(0.1 * (r * 3 + a) + 0.7 * (it.index() * 3 + b) + shift);
                    (*it)[a][b] = it.index() == r ? (a == b ? 9.0 + v : 0.5 * v) : -0.4 - 0.3 * v;
                }
            }
        }
    }
    return A;
}

Vector makeVector()
{
    Vector v(nCells);
    for (std::size_t i = 0; i < nCells; ++i) {
        for (int a = 0; a < 3; ++a) {
            v[i][a] = std::cos(0.37 * static_cast<double>(3 * i + a)) + 0.1;
        }
    }
    return v;
}

bool sameBits(const Vector& a, const Vector& b)
{
    return a.size() == b.size() && std::memcmp(&a[0][0], &b[0][0], 3 * a.size() * sizeof(double)) == 0;
}

void setThreads([[maybe_unused]] int n)
{
#if HAVE_OPENMP
    omp_set_num_threads(n);
#endif
}

// Applies an ILU(0) built with the given number of threads, before and after
// an update with other matrix values.
std::vector<Vector> run(int threads)
{
    setThreads(threads);
    Matrix A = makeMatrix(0.0);
    ILU ilu(A, 0, 1.0, Opm::MILU_VARIANT::ILU);
    const Vector d = makeVector();
    std::vector<Vector> out;
    Vector v(nCells);
    v = 0.0;
    ilu.apply(v, d);
    out.push_back(v);
    const Matrix B = makeMatrix(0.3);
    for (std::size_t r = 0; r < A.N(); ++r) {
        auto bit = B[r].begin();
        for (auto it = A[r].begin(); it != A[r].end(); ++it, ++bit) {
            *it = *bit;
        }
    }
    ilu.update();
    v = 0.0;
    ilu.apply(v, d);
    out.push_back(v);
    setThreads(1);
    return out;
}

} // namespace

BOOST_AUTO_TEST_CASE(LevelsGiveTheSerialBits)
{
    const auto serial = run(1);
    for (const int threads : {2, 3, 4}) {
        const auto levels = run(threads);
        BOOST_REQUIRE_EQUAL(levels.size(), serial.size());
        for (std::size_t k = 0; k < serial.size(); ++k) {
            BOOST_CHECK_MESSAGE(sameBits(levels[k], serial[k]),
                                "apply " << k << " at " << threads << " threads differs from the serial loops");
        }
    }
}

BOOST_AUTO_TEST_CASE(SolvesTheFactorisedSystem)
{
    // With exact factors (a block-diagonal matrix: no fill is dropped) the
    // preconditioner is the inverse, so A * (M^-1 d) = d.
    setThreads(4);
    Matrix A(nCells, nCells, nCells, Matrix::row_wise);
    for (auto row = A.createbegin(); row != A.createend(); ++row) {
        row.insert(row.index());
    }
    const Matrix full = makeMatrix(0.0);
    for (std::size_t r = 0; r < A.N(); ++r) {
        A[r][r] = full[r][r];
    }
    ILU ilu(A, 0, 1.0, Opm::MILU_VARIANT::ILU);
    const Vector d = makeVector();
    Vector v(nCells);
    v = 0.0;
    ilu.apply(v, d);
    Vector Av(nCells);
    A.mv(v, Av);
    Av -= d;
    BOOST_CHECK_SMALL(Av.infinity_norm(), 1e-12);
    setThreads(1);
}
