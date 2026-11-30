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

#ifndef OPM_AMG_THREAD_SMOOTHERS_HEADER_INCLUDED
#define OPM_AMG_THREAD_SMOOTHERS_HEADER_INCLUDED

#include <dune/common/fmatrix.hh>
#include <dune/istl/istlexception.hh>
#include <dune/istl/paamg/aggregates.hh>
#include <dune/istl/paamg/graph.hh>
#include <dune/istl/paamg/smoother.hh>
#include <dune/istl/preconditioner.hh>
#include <dune/istl/solvercategory.hh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

namespace Dune
{

/// Partitions of the rows of an AMG level into a fixed number of parts (one part per row: its number).
namespace AmgPartition
{

    //! Contiguous ranges of rows.
    inline std::vector<int> rows(const std::size_t n, const int parts)
    {
        const std::size_t np = std::max<std::size_t>(1, std::min<std::size_t>(parts < 1 ? 1 : parts, n));
        std::vector<int> part(n);
        for (std::size_t i = 0; i < n; ++i) {
            part[i] = static_cast<int>((i * np) / n);
        }
        return part;
    }

    /*! \brief Whole vertical columns of a structured grid numbered layer by layer.
     *
     *  The layer size is the most frequent largest forward offset of a row; rows of extra unknowns
     *  appended after the cells (wells) occur too rarely to change it. A row is placed by its position
     *  within the layer, cut into contiguous ranges, so a part holds every layer of its positions and
     *  only lateral couplings are dropped. A row that couples backwards by more than one layer (a
     *  well) joins the part of its first coupled row, so a vertical well stays with its cells.
     *  Assumes a structured grid numbered layer by layer; on any other matrix it is still a valid
     *  partition, only its quality is unknown.
     */
    template <class Matrix>
    std::vector<int> columns(const Matrix& A, const int parts)
    {
        const std::size_t n = A.N();
        std::vector<std::size_t> count(n, 0); // rows by their largest forward offset (< n)
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t forward = 0;
            for (auto it = A[i].begin(); it != A[i].end(); ++it) {
                if (it.index() > i) {
                    forward = std::max(forward, it.index() - i);
                }
            }
            if (forward > 0) {
                ++count[forward];
            }
        }
        std::size_t stride = n;
        std::size_t most = 0;
        for (std::size_t offset = 1; offset < n; ++offset) {
            if (count[offset] > 0 && count[offset] >= most) {
                most = count[offset];
                stride = offset;
            }
        }
        const std::size_t np = std::max<std::size_t>(1, std::min<std::size_t>(parts < 1 ? 1 : parts, n));
        const std::size_t width = std::min(stride, n);
        std::vector<int> part(n, -1);
        std::vector<std::size_t> extra;
        for (std::size_t i = 0; i < n; ++i) {
            const auto first = A[i].begin();
            if (first != A[i].end() && first.index() + stride < i) {
                extra.push_back(i);
            } else {
                part[i] = static_cast<int>(std::min(np - 1, ((i % stride) * np) / width));
            }
        }
        for (const std::size_t i : extra) {
            const std::size_t j = A[i].begin().index();
            part[i] = part[j] >= 0 ? part[j] : static_cast<int>(std::min(np - 1, ((i % stride) * np) / width));
        }
        return part;
    }

    /*! \brief The partition of the next coarser level: each aggregate joins the part of its first
     *  (lowest numbered) row, so the parts of all levels cover the same region of the grid.
     */
    template <class AggregatesMap>
    std::vector<int> inherit(const std::vector<int>& finePart, const AggregatesMap& aggregates,
                             const std::size_t nCoarse)
    {
        std::vector<int> part(nCoarse, -1);
        for (std::size_t r = 0; r < finePart.size(); ++r) {
            const auto a = aggregates[r];
            if (a == AggregatesMap::ISOLATED || a == AggregatesMap::UNAGGREGATED) {
                continue;
            }
            const std::size_t c = static_cast<std::size_t>(a);
            if (c < nCoarse && part[c] < 0) {
                part[c] = finePart[r];
            }
        }
        for (std::size_t c = 0; c < nCoarse; ++c) {
            if (part[c] < 0) {
                part[c] = c > 0 ? part[c - 1] : 0;
            }
        }
        return part;
    }

    //! Number of parts used on a level of n rows: at most `parts`, at least minRows rows per part.
    inline int partsFor(const std::size_t n, const int parts, const std::size_t minRows)
    {
        const std::size_t np = static_cast<std::size_t>(std::max(parts, 1));
        if (minRows == 0) {
            return static_cast<int>(np);
        }
        return static_cast<int>(std::clamp<std::size_t>(n / minRows, 1, np));
    }

    //! Merge neighbouring parts of a partition into `to` parts (part p -> p * to / from).
    inline std::vector<int> merge(std::vector<int> part, const int from, const int to)
    {
        if (to < from) {
            for (int& p : part) {
                p = (p * to) / from;
            }
        }
        return part;
    }

} // namespace AmgPartition

/*! \brief Block-Jacobi ILU(0) over a given partition of the rows, one OpenMP task per part.
 *
 *  Each part gets the ILU(0) factorisation of its own diagonal block of the matrix (its rows in their
 *  natural order); couplings between parts are dropped, so factorisation and solves of the parts are
 *  independent. Within a part the arithmetic is that of Dune::SeqILU (left-looking factorisation with
 *  stored inverse diagonal, the upper solve over the columns from right to left), so with one part the
 *  result is that of Dune::SeqILU bit for bit. The partition is fixed by the caller, so the result does
 *  not depend on the number of threads.
 */
template <class M, class X, class Y>
class PartitionedILU0 : public Preconditioner<X, Y>
{
public:
    using matrix_type = M;
    using domain_type = X;
    using range_type = Y;
    using field_type = typename X::field_type;
    using block_type = typename M::block_type;
    using real_field_type = typename FieldTraits<field_type>::real_type;

    /*! \param A       the matrix (its values are copied)
     *  \param partOf  the part of each row (empty: one part)
     *  \param parts   number of parts
     *  \param w       relaxation factor applied to the result
     */
    PartitionedILU0(const M& A, const std::vector<int>& partOf, const int parts, const real_field_type w)
        : w_(w)
        , relax_(std::abs(w - real_field_type(1)) > 1e-15)
    {
        const std::size_t n = A.N();
        const int np = partOf.empty() ? 1 : std::max(parts, 1);
        parts_.resize(np);
        local_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const int p = partOf.empty() ? 0 : partOf[i];
            local_[i] = parts_[p].rows.size();
            parts_[p].rows.push_back(i);
        }
        bool ok = true;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) reduction(&& : ok) if (np > 1)
#endif
        for (int p = 0; p < np; ++p) {
            ok = factorPart(A, partOf, p) && ok;
        }
        if (!ok) {
            DUNE_THROW(ISTLError, "PartitionedILU0: diagonal entry missing or singular");
        }
    }

    void pre(X&, Y&) override {}
    void post(X&) override {}

    void apply(X& v, const Y& d) override
    {
        const int np = static_cast<int>(parts_.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) if (np > 1)
#endif
        for (int p = 0; p < np; ++p) {
            solvePart(parts_[p], v, d);
        }
    }

    SolverCategory::Category category() const override
    {
        return SolverCategory::sequential;
    }

private:
    struct Part
    {
        std::vector<std::size_t> rows;  //!< global row numbers, ascending
        std::vector<std::size_t> start; //!< local row -> its first entry
        std::vector<std::size_t> diag;  //!< local row -> its diagonal entry
        std::vector<std::size_t> cols;  //!< global column of each entry, ascending in a row
        std::vector<block_type> vals;
    };

    bool factorPart(const M& A, const std::vector<int>& partOf, const int p)
    {
        Part& part = parts_[p];
        const std::size_t nr = part.rows.size();
        part.start.assign(nr + 1, 0);
        part.diag.assign(nr, 0);
        const auto inPart = [&](const std::size_t j) { return partOf.empty() || partOf[j] == p; };
        for (std::size_t l = 0; l < nr; ++l) {
            std::size_t count = 0;
            for (auto it = A[part.rows[l]].begin(); it != A[part.rows[l]].end(); ++it) {
                count += inPart(it.index()) ? 1 : 0;
            }
            part.start[l + 1] = part.start[l] + count;
        }
        part.cols.resize(part.start[nr]);
        part.vals.resize(part.start[nr]);
        for (std::size_t l = 0; l < nr; ++l) {
            const std::size_t i = part.rows[l];
            std::size_t k = part.start[l];
            bool hasDiag = false;
            for (auto it = A[i].begin(); it != A[i].end(); ++it) {
                if (inPart(it.index())) {
                    if (it.index() == i) {
                        part.diag[l] = k;
                        hasDiag = true;
                    }
                    part.cols[k] = it.index();
                    part.vals[k] = *it;
                    ++k;
                }
            }
            if (!hasDiag) {
                return false;
            }
        }
        // left-looking ILU(0) with stored inverse diagonal, as ILU::blockILU0Decomposition
        for (std::size_t l = 0; l < nr; ++l) {
            const std::size_t rowEnd = part.start[l + 1];
            for (std::size_t ij = part.start[l]; ij < part.diag[l]; ++ij) {
                const std::size_t lj = local_[part.cols[ij]];
                part.vals[ij].rightmultiply(part.vals[part.diag[lj]]);
                std::size_t ik = ij + 1;
                std::size_t jk = part.diag[lj] + 1;
                const std::size_t jEnd = part.start[lj + 1];
                while (ik < rowEnd && jk < jEnd) {
                    if (part.cols[ik] == part.cols[jk]) {
                        block_type B(part.vals[jk]);
                        B.leftmultiply(part.vals[ij]);
                        part.vals[ik] -= B;
                        ++ik;
                        ++jk;
                    } else if (part.cols[ik] < part.cols[jk]) {
                        ++ik;
                    } else {
                        ++jk;
                    }
                }
            }
            try {
                part.vals[part.diag[l]].invert();
            }
            catch (const FMatrixError&) {
                return false;
            }
        }
        return true;
    }

    void solvePart(const Part& part, X& v, const Y& d) const
    {
        using dblock = typename Y::block_type;
        using vblock = typename X::block_type;
        const std::size_t nr = part.rows.size();
        // lower solve, unit diagonal
        for (std::size_t l = 0; l < nr; ++l) {
            dblock rhs(d[part.rows[l]]);
            for (std::size_t k = part.start[l]; k < part.diag[l]; ++k) {
                part.vals[k].mmv(v[part.cols[k]], rhs);
            }
            v[part.rows[l]] = rhs;
        }
        // upper solve over the columns from right to left, with the stored inverse diagonal
        for (std::size_t l = nr; l-- > 0;) {
            const std::size_t i = part.rows[l];
            vblock rhs(v[i]);
            for (std::size_t k = part.start[l + 1]; k-- > part.diag[l] + 1;) {
                part.vals[k].mmv(v[part.cols[k]], rhs);
            }
            part.vals[part.diag[l]].mv(rhs, v[i]);
        }
        if (relax_) {
            for (const std::size_t i : part.rows) {
                v[i] *= w_;
            }
        }
    }

    real_field_type w_;
    bool relax_;
    std::vector<std::size_t> local_; //!< global row -> its index within its part
    std::vector<Part> parts_;
};

/*! \brief Damped Jacobi over the OpenMP threads.
 *
 *  Each sweep is that of Dune::SeqJac (the residual of a row summed over its columns in order, the
 *  diagonal block solved, the update scaled by the relaxation factor), computed row by row in parallel
 *  loops, so the result is that of Dune::SeqJac bit for bit at any thread count. As SeqJac it reads the
 *  matrix at each application, so it sees the current values of a matrix updated in place. With L1
 *  each diagonal entry gets the absolute sum of the other blocks' entries of its row added (the l1
 *  diagonal, computed at construction), which makes the sweep convergent for any symmetric positive
 *  definite matrix.
 */
template <class M, class X, class Y, bool L1 = false>
class ThreadJacobi : public Preconditioner<X, Y>
{
public:
    using matrix_type = M;
    using domain_type = X;
    using range_type = Y;
    using field_type = typename X::field_type;
    using block_type = typename M::block_type;
    using real_field_type = typename FieldTraits<field_type>::real_type;

    ThreadJacobi(const M& A, const int iterations, const real_field_type w)
        : A_(A)
        , n_(iterations)
        , w_(w)
    {
        const long n = static_cast<long>(A_.N());
        diag_.resize(n);
        if constexpr (L1) {
            l1_.resize(n);
        }
        bool ok = true;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(&& : ok)
#endif
        for (long i = 0; i < n; ++i) {
            const auto d = A_[i].find(i);
            if (d == A_[i].end()) {
                ok = false;
                continue;
            }
            diag_[i] = &(*d);
            if constexpr (L1) {
                l1_[i] = *d;
                for (auto it = A_[i].begin(); it != A_[i].end(); ++it) {
                    if (it.index() != static_cast<std::size_t>(i)) {
                        for (int r = 0; r < block_type::rows; ++r) {
                            for (int c = 0; c < block_type::cols; ++c) {
                                l1_[i][r][r] += std::abs((*it)[r][c]);
                            }
                        }
                    }
                }
                diag_[i] = &l1_[i];
            }
        }
        if (!ok) {
            DUNE_THROW(ISTLError, "ThreadJacobi: diagonal entry missing");
        }
    }

    void pre(X&, Y&) override {}
    void post(X&) override {}

    //! \brief n sweeps starting from v.
    void apply(X& v, const Y& d) override
    {
        for (int s = 0; s < n_; ++s) {
            sweep(v, d);
        }
    }

    /*! \brief n sweeps starting from v = 0 (v is overwritten): the first sweep skips the products with
     *  the zero start, which do not change the sums, and adds its update to zero, as SeqJac does.
     */
    void applyFromZero(X& v, const Y& d)
    {
        const long n = static_cast<long>(A_.N());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < n; ++i) {
            typename Y::block_type rhs(d[i]);
            typename X::block_type vi;
            diag_[i]->solve(vi, rhs);
            v[i] = 0;
            v[i].axpy(w_, vi);
        }
        for (int s = 1; s < n_; ++s) {
            sweep(v, d);
        }
    }

    SolverCategory::Category category() const override
    {
        return SolverCategory::sequential;
    }

private:
    void sweep(X& x, const Y& b)
    {
        const long n = static_cast<long>(A_.N());
        tmp_.resize(A_.N());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < n; ++i) {
            typename Y::block_type rhs(b[i]);
            for (auto it = A_[i].begin(); it != A_[i].end(); ++it) {
                it->mmv(x[it.index()], rhs);
            }
            diag_[i]->solve(tmp_[i], rhs);
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < n; ++i) {
            x[i].axpy(w_, tmp_[i]);
        }
    }

    const M& A_;
    int n_;
    real_field_type w_;
    std::vector<const block_type*> diag_; //!< the diagonal blocks of A (L1: of l1_)
    std::vector<block_type> l1_;
    X tmp_;
};

namespace Amg
{

    //! Smoother arguments of PartitionedILU0 in an AMG hierarchy.
    template <class T>
    struct PartitionSmootherArgs : public DefaultSmootherArgs<T>
    {
        int parts = 8;            //!< parts of the finest level
        bool columns = true;      //!< finest level: whole vertical columns (else contiguous rows)
        bool inherit = true;      //!< coarser levels: the parts of the finer level (else contiguous rows)
        std::size_t minRows = 0;  //!< at least this many rows per part (fewer parts on small levels)
    };

    template <class M, class X, class Y>
    struct SmootherTraits<PartitionedILU0<M, X, Y>>
    {
        using Arguments = PartitionSmootherArgs<typename M::field_type>;
    };

    /*! \brief Construction of PartitionedILU0 level by level: the finest level is partitioned by its
     *  matrix, every coarser level from the partition and aggregates of the level above.
     */
    template <class M, class X, class Y>
    class ConstructionArgs<PartitionedILU0<M, X, Y>>
        : public DefaultConstructionArgs<PartitionedILU0<M, X, Y>>
    {
        using Base = DefaultConstructionArgs<PartitionedILU0<M, X, Y>>;
        using AggregatesMap = Dune::Amg::AggregatesMap<typename MatrixGraph<M>::VertexDescriptor>;

    public:
        using Base::setMatrix;

        void setMatrix(const M& matrix, const AggregatesMap& amap) override
        {
            Base::setMatrix(matrix);
            const auto args = this->getArgs();
            const std::size_t n = matrix.N();
            if (level_ == 0) {
                full_ = args.columns ? AmgPartition::columns(matrix, args.parts)
                                     : AmgPartition::rows(n, args.parts);
            } else {
                full_ = args.inherit ? AmgPartition::inherit(full_, *above_, n)
                                     : AmgPartition::rows(n, args.parts);
            }
            parts_ = AmgPartition::partsFor(n, args.parts, args.minRows);
            partOf_ = AmgPartition::merge(full_, args.parts, parts_);
            above_ = &amap;
            ++level_;
        }

        const std::vector<int>& partOf() const
        {
            return partOf_;
        }

        int parts() const
        {
            return parts_;
        }

    private:
        int level_ = 0;
        const AggregatesMap* above_ = nullptr;
        std::vector<int> full_;   //!< partition of the current level with all parts
        std::vector<int> partOf_; //!< the same, merged to the parts used on this level
        int parts_ = 1;
    };

    template <class M, class X, class Y>
    struct ConstructionTraits<PartitionedILU0<M, X, Y>>
    {
        using Arguments = ConstructionArgs<PartitionedILU0<M, X, Y>>;

        static std::shared_ptr<PartitionedILU0<M, X, Y>> construct(Arguments& args)
        {
            return std::make_shared<PartitionedILU0<M, X, Y>>(args.getMatrix(), args.partOf(), args.parts(),
                                                              args.getArgs().relaxationFactor);
        }
    };

    template <class M, class X, class Y, bool L1>
    struct ConstructionTraits<ThreadJacobi<M, X, Y, L1>>
    {
        using Arguments = DefaultConstructionArgs<ThreadJacobi<M, X, Y, L1>>;

        static std::shared_ptr<ThreadJacobi<M, X, Y, L1>> construct(Arguments& args)
        {
            return std::make_shared<ThreadJacobi<M, X, Y, L1>>(args.getMatrix(), args.getArgs().iterations,
                                                               args.getArgs().relaxationFactor);
        }
    };

    //! In the AMG cycle the update is zero before each smoothing step (presmooth, postsmooth).
    template <class M, class X, class Y, bool L1>
    struct SmootherApplier<ThreadJacobi<M, X, Y, L1>>
    {
        using Smoother = ThreadJacobi<M, X, Y, L1>;
        using Range = typename Smoother::range_type;
        using Domain = typename Smoother::domain_type;

        static void preSmooth(Smoother& smoother, Domain& v, const Range& d)
        {
            smoother.applyFromZero(v, d);
        }

        static void postSmooth(Smoother& smoother, Domain& v, const Range& d)
        {
            smoother.applyFromZero(v, d);
        }
    };

} // namespace Amg

} // namespace Dune

#endif // OPM_AMG_THREAD_SMOOTHERS_HEADER_INCLUDED
