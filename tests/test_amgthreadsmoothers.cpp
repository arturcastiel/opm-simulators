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
#define BOOST_TEST_MODULE TestAmgThreadSmoothers

#include <config.h>

#include <opm/simulators/linalg/AmgThreadSmoothers.hpp>

#include <boost/test/unit_test.hpp>

#include <dune/common/fmatrix.hh>
#include <dune/common/fvector.hh>
#include <dune/istl/bcrsmatrix.hh>
#include <dune/istl/bvector.hh>
#include <dune/istl/paamg/aggregates.hh>
#include <dune/istl/preconditioners.hh>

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

using Matrix = Dune::BCRSMatrix<Dune::FieldMatrix<double, 1, 1>>;
using Vector = Dune::BlockVector<Dune::FieldVector<double, 1>>;

constexpr std::size_t nx = 6, ny = 5, nz = 4, nCells = nx * ny * nz;

// Cells of a structured grid numbered layer by layer (7-point stencil, unsymmetric values), then two
// vertical wells, each coupled to the cells of one column: (1,1) all layers and (4,3) layers 1-3.
std::vector<std::set<std::size_t>> wellPattern()
{
    std::vector<std::set<std::size_t>> rows(nCells + 2);
    const auto cell = [](std::size_t i, std::size_t j, std::size_t k) { return i + nx * (j + ny * k); };
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                auto& r = rows[cell(i, j, k)];
                r.insert(cell(i, j, k));
                if (i > 0) r.insert(cell(i - 1, j, k));
                if (i + 1 < nx) r.insert(cell(i + 1, j, k));
                if (j > 0) r.insert(cell(i, j - 1, k));
                if (j + 1 < ny) r.insert(cell(i, j + 1, k));
                if (k > 0) r.insert(cell(i, j, k - 1));
                if (k + 1 < nz) r.insert(cell(i, j, k + 1));
            }
        }
    }
    for (std::size_t w = 0; w < 2; ++w) {
        const std::size_t row = nCells + w;
        rows[row].insert(row);
        for (std::size_t k = w; k < nz; ++k) {
            const std::size_t c = w == 0 ? cell(1, 1, k) : cell(4, 3, k);
            rows[row].insert(c);
            rows[c].insert(row);
        }
    }
    return rows;
}

Matrix makeMatrix(const std::vector<std::set<std::size_t>>& rows)
{
    std::size_t nnz = 0;
    for (const auto& r : rows) {
        nnz += r.size();
    }
    Matrix A(rows.size(), rows.size(), nnz, Matrix::row_wise);
    std::size_t i = 0;
    for (auto row = A.createbegin(); row != A.createend(); ++row, ++i) {
        for (const auto j : rows[i]) {
            row.insert(j);
        }
    }
    for (std::size_t r = 0; r < A.N(); ++r) {
        double sum = 0.0;
        for (auto it = A[r].begin(); it != A[r].end(); ++it) {
            if (it.index() != r) {
                *it = -(1.0 + 0.1 * ((r * 7 + it.index() * 3) % 11)) / 3.0;
                sum += std::abs((*it)[0][0]);
            }
        }
        A[r][r] = sum + 0.37 + 0.01 * (r % 5);
    }
    return A;
}

Vector makeVector(std::size_t n)
{
    Vector v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = std::sin(0.3 * static_cast<double>(i)) + 0.1;
    }
    return v;
}

bool sameBits(const Vector& a, const Vector& b)
{
    if (a.size() != b.size()) {
        return false;
    }
    return std::memcmp(&a[0][0], &b[0][0], a.size() * sizeof(double)) == 0;
}

void setThreads([[maybe_unused]] int n)
{
#if HAVE_OPENMP
    omp_set_num_threads(n);
#endif
}

} // namespace

BOOST_AUTO_TEST_CASE(ColumnsKeepVerticalColumnsAndWells)
{
    const Matrix A = makeMatrix(wellPattern());
    const auto part = Dune::AmgPartition::columns(A, 3);
    BOOST_REQUIRE_EQUAL(part.size(), A.N());
    // the layer size nx * ny is found: every cell of a column is in the part of its position in the layer
    for (std::size_t c = 0; c < nCells; ++c) {
        BOOST_CHECK_EQUAL(part[c], static_cast<int>(((c % (nx * ny)) * 3) / (nx * ny)));
    }
    // each well joins the part of its column
    BOOST_CHECK_EQUAL(part[nCells], part[1 + nx * 1]);
    BOOST_CHECK_EQUAL(part[nCells + 1], part[4 + nx * 3]);
}

BOOST_AUTO_TEST_CASE(InheritFollowsFirstRowOfAggregate)
{
    using AggregatesMap = Dune::Amg::AggregatesMap<std::size_t>;
    AggregatesMap amap(6);
    const std::size_t aggregateOf[6] = {1, 0, 1, AggregatesMap::ISOLATED, 2, 0};
    for (std::size_t r = 0; r < 6; ++r) {
        amap[r] = aggregateOf[r];
    }
    const std::vector<int> fine = {3, 1, 0, 2, 2, 0};
    const auto coarse = Dune::AmgPartition::inherit(fine, amap, 3);
    BOOST_CHECK_EQUAL(coarse[0], 1); // aggregate 0: rows 1, 5 -> row 1
    BOOST_CHECK_EQUAL(coarse[1], 3); // aggregate 1: rows 0, 2 -> row 0
    BOOST_CHECK_EQUAL(coarse[2], 2); // aggregate 2: row 4
    BOOST_CHECK_EQUAL(Dune::AmgPartition::partsFor(100, 8, 30), 3);
    BOOST_CHECK_EQUAL(Dune::AmgPartition::partsFor(100, 8, 0), 8);
    BOOST_CHECK_EQUAL(Dune::AmgPartition::partsFor(10, 8, 30), 1);
    const auto merged = Dune::AmgPartition::merge({0, 1, 2, 3, 4, 5, 6, 7}, 8, 3);
    BOOST_CHECK((merged == std::vector<int>{0, 0, 0, 1, 1, 1, 2, 2}));
}

BOOST_AUTO_TEST_CASE(OnePartIsSeqILUBitForBit)
{
    const Matrix A = makeMatrix(wellPattern());
    const Vector d = makeVector(A.N());
    for (const double w : {1.0, 0.9}) {
        Vector vRef(A.N()), v(A.N());
        Dune::SeqILU<Matrix, Vector, Vector> ref(A, w);
        ref.apply(vRef, d);
        Dune::PartitionedILU0<Matrix, Vector, Vector> one(A, {}, 1, w);
        one.apply(v, d);
        BOOST_CHECK(sameBits(v, vRef));
    }
}

BOOST_AUTO_TEST_CASE(PartsAreSeqILUOfTheBlockDiagonal)
{
    const auto rows = wellPattern();
    const Matrix A = makeMatrix(rows);
    const auto part = Dune::AmgPartition::columns(A, 4);
    // the same matrix without the couplings between parts
    auto cut = rows;
    for (std::size_t i = 0; i < cut.size(); ++i) {
        std::erase_if(cut[i], [&](std::size_t j) { return part[j] != part[i]; });
    }
    Matrix B = makeMatrix(cut);
    for (std::size_t i = 0; i < B.N(); ++i) {
        for (auto it = B[i].begin(); it != B[i].end(); ++it) {
            *it = A[i][it.index()];
        }
    }
    const Vector d = makeVector(A.N());
    Vector vRef(A.N());
    Dune::SeqILU<Matrix, Vector, Vector> ref(B, 1.0);
    ref.apply(vRef, d);
    for (const int threads : {1, 4}) {
        setThreads(threads);
        Vector v(A.N());
        Dune::PartitionedILU0<Matrix, Vector, Vector> parts(A, part, 4, 1.0);
        parts.apply(v, d);
        BOOST_CHECK(sameBits(v, vRef));
    }
}

BOOST_AUTO_TEST_CASE(ThreadJacobiIsSeqJacBitForBit)
{
    const Matrix A = makeMatrix(wellPattern());
    const Vector d = makeVector(A.N());
    for (const int iterations : {1, 3}) {
        for (const double w : {1.0, 0.7}) {
            Vector vRef(A.N());
            vRef = 0.0;
            Dune::SeqJac<Matrix, Vector, Vector> ref(A, iterations, w);
            ref.apply(vRef, d);
            for (const int threads : {1, 4}) {
                setThreads(threads);
                Dune::ThreadJacobi<Matrix, Vector, Vector> jac(A, iterations, w);
                Vector v(A.N());
                v = 0.0;
                jac.apply(v, d);
                BOOST_CHECK(sameBits(v, vRef));
                Vector z(A.N());
                z = 1.0; // overwritten
                jac.applyFromZero(z, d);
                BOOST_CHECK(sameBits(z, vRef));
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(ThreadJacobiSeesValuesChangedInPlace)
{
    Matrix A = makeMatrix(wellPattern());
    const Vector d = makeVector(A.N());
    Dune::SeqJac<Matrix, Vector, Vector> ref(A, 1, 1.0);
    Dune::ThreadJacobi<Matrix, Vector, Vector> jac(A, 1, 1.0);
    for (std::size_t i = 0; i < A.N(); ++i) {
        A[i][i] *= 1.5 + 0.01 * (i % 3);
    }
    Vector vRef(A.N()), v(A.N());
    vRef = 0.0;
    ref.apply(vRef, d);
    jac.applyFromZero(v, d);
    BOOST_CHECK(sameBits(v, vRef));
}

BOOST_AUTO_TEST_CASE(L1JacobiUsesTheL1Diagonal)
{
    const Matrix A = makeMatrix(wellPattern());
    const Vector d = makeVector(A.N());
    Dune::ThreadJacobi<Matrix, Vector, Vector, true> jac(A, 1, 1.0);
    Vector v(A.N());
    jac.applyFromZero(v, d);
    for (std::size_t i = 0; i < A.N(); ++i) {
        double l1 = 0.0;
        for (auto it = A[i].begin(); it != A[i].end(); ++it) {
            l1 += it.index() == i ? (*it)[0][0] : std::abs((*it)[0][0]);
        }
        BOOST_CHECK_CLOSE(v[i][0], d[i][0] / l1, 1e-12);
    }
}
