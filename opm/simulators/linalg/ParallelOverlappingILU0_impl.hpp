/*
  Copyright 2015, 2022 Dr. Blatt - HPC-Simulation-Software & Services
  Copyright 2015 Statoil AS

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

#include <opm/simulators/linalg/ParallelOverlappingILU0.hpp>

#include <dune/common/version.hh>

#include <dune/istl/ilu.hh>
#include <dune/istl/owneroverlapcopy.hh>

#include <opm/common/ErrorMacros.hpp>
#include <opm/common/TimingMacros.hpp>

#include <opm/simulators/linalg/GraphColoring.hpp>
#include <opm/simulators/linalg/matrixblock.hh>

#include <algorithm>
#include <cassert>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace Opm
{
namespace detail
{

//! Compute Blocked ILU0 decomposition, when we know junk ghost rows are located at the end of A
template<class M>
void ghost_last_bilu0_decomposition (M& A, std::size_t interiorSize)
{
    OPM_TIMEBLOCK(GhostLastBlockILU0Decomp);
    // iterator types
    assert(interiorSize <= A.N());
    using rowiterator = typename M::RowIterator;
    using coliterator = typename M::ColIterator;
    using block = typename M::block_type;

    // implement left looking variant with stored inverse
    for (rowiterator i = A.begin(); i.index() < interiorSize; ++i)
    {
        // coliterator is diagonal after the following loop
        coliterator endij=(*i).end();           // end of row i
        coliterator ij;

        // eliminate entries left of diagonal; store L factor
        for (ij=(*i).begin(); ij.index()<i.index(); ++ij)
        {
            // find A_jj which eliminates A_ij
            coliterator jj = A[ij.index()].find(ij.index());

            // compute L_ij = A_jj^-1 * A_ij
            (*ij).rightmultiply(*jj);

            // modify row
            coliterator endjk=A[ij.index()].end();    // end of row j
            coliterator jk=jj; ++jk;
            coliterator ik=ij; ++ik;
            while (ik!=endij && jk!=endjk)
                if (ik.index()==jk.index())
                {
                    block B(*jk);
                    B.leftmultiply(*ij);
                    *ik -= B;
                    ++ik; ++jk;
                }
                else
                {
                    if (ik.index()<jk.index())
                        ++ik;
                    else
                        ++jk;
                }
        }

        // invert pivot and store it in A
        if (ij.index()!=i.index())
            DUNE_THROW(Dune::ISTLError,"diagonal entry missing");
        try {
            (*ij).invert();   // compute inverse of diagonal block
        }
        catch (Dune::FMatrixError & e) {
            DUNE_THROW(Dune::ISTLError,"ILU failed to invert matrix block");
        }
    }
}

//! compute ILU decomposition of A. A is overwritten by its decomposition
template<class M, class CRS, class InvVector>
void convertToCRS(const M& A, CRS& lower, CRS& upper, InvVector& inv)
{
  OPM_TIMEBLOCK(convertToCRS);
  // No need to do anything for 0 rows. Return to prevent indexing a
  // a zero sized array.
  if ( A.N() == 0 )
  {
    return;
  }

  using size_type = typename M :: size_type;

  lower.clear();
  upper.clear();
  inv.clear();
  lower.resize( A.N() );
  upper.resize( A.N() );
  inv.resize( A.N() );

  // Count the lower and upper matrix entries.
  size_type numLower = 0;
  size_type numUpper = 0;
  const auto endi = A.end();
  for (auto i = A.begin(); i != endi; ++i) {
    const size_type iIndex = i.index();
    size_type numLowerRow = 0;
    for (auto j = (*i).begin(); j.index() < iIndex; ++j) {
        ++numLowerRow;
    }
    numLower += numLowerRow;
    numUpper += (*i).size() - numLowerRow - 1;
  }
  assert(numLower + numUpper + A.N() == A.nonzeroes());

  lower.reserveAdditional( numLower );

  // implement left looking variant with stored inverse
  size_type row = 0;
  size_type colcount = 0;
  lower.rows_[ 0 ] = colcount;
  for (auto i=A.begin(); i!=endi; ++i, ++row)
  {
    const size_type iIndex  = i.index();

    // eliminate entries left of diagonal; store L factor
    for (auto j=(*i).begin(); j.index() < iIndex; ++j )
    {
      lower.push_back( (*j), j.index() );
      ++colcount;
    }
    lower.rows_[ iIndex+1 ] = colcount;
  }

  assert(colcount == numLower);

  const auto rbegini = std::make_reverse_iterator(A.begin());
  row = 0;
  colcount = 0;
  upper.rows_[ 0 ] = colcount ;

  upper.reserveAdditional( numUpper );

  // NOTE: upper and inv store entries in reverse order, reverse here
  // relative to ILU
  auto rindex = [](auto it) { return std::prev(it.base()).index(); };
  for (auto i=std::make_reverse_iterator(A.end()); i!=rbegini; ++i, ++ row )
  {
    const size_type iIndex = rindex(i);

    // store in reverse row order
    // eliminate entries left of diagonal; store L factor
    for (auto j=std::make_reverse_iterator(i->end()); rindex(j)>=iIndex; ++j )
    {
      const size_type jIndex = rindex(j);
      if( rindex(j) == iIndex )
      {
        inv[ row ] = (*j);
        break;
      }
      else if ( rindex(j) >= rindex(i) )
      {
        upper.push_back( (*j), jIndex );
        ++colcount ;
      }
    }
    upper.rows_[ row+1 ] = colcount;
  }
  assert(colcount == numUpper);
}

//! \brief convertToCRS with the rows stored in the given orders: position p of
//! lower holds row lowerRows[p] and position p of upper and inv row
//! upperRows[p], with the entries of each row in the order convertToCRS uses.
template<class M, class CRS, class InvVector, class Rows>
void convertToCRSLevels(const M& A, CRS& lower, CRS& upper, InvVector& inv,
                        const Rows& lowerRows, const Rows& upperRows)
{
  OPM_TIMEBLOCK(convertToCRS);
  using size_type = typename M :: size_type;
  const size_type n = A.N();
  if (n == 0) {
    return;
  }

  lower.clear();
  upper.clear();
  inv.clear();
  lower.resize(n);
  upper.resize(n);
  inv.resize(n);

  size_type numLower = 0;
  for (auto i = A.begin(); i != A.end(); ++i) {
    for (auto j = (*i).begin(); j.index() < i.index(); ++j) {
      ++numLower;
    }
  }
  lower.reserveAdditional(numLower);
  upper.reserveAdditional(A.nonzeroes() - numLower - n);

  size_type colcount = 0;
  lower.rows_[0] = colcount;
  for (size_type p = 0; p < n; ++p) {
    const size_type iIndex = lowerRows[p];
    const auto& row = A[iIndex];
    for (auto j = row.begin(); j.index() < iIndex; ++j) {
      lower.push_back(*j, j.index());
      ++colcount;
    }
    lower.rows_[p + 1] = colcount;
  }

  colcount = 0;
  upper.rows_[0] = colcount;
  for (size_type p = 0; p < n; ++p) {
    const size_type iIndex = upperRows[p];
    const auto& row = A[iIndex];
    // the entries right of the diagonal from the last one back, then the
    // diagonal (its inverse after the factorisation)
    for (auto j = row.end(); j != row.begin(); ) {
      --j;
      if (j.index() == iIndex) {
        inv[p] = *j;
        break;
      }
      upper.push_back(*j, j.index());
      ++colcount;
    }
    upper.rows_[p + 1] = colcount;
  }
}

//! \brief The ILU(0) decomposition of A computed straight in the CRS arrays
//! that convertToCRS or convertToCRSLevels has set up for A's structure.
//!
//! A's values are copied into lower, upper and inv, and the rows below
//! interiorSize are factorised with the block operations of
//! Dune::ILU::blockILU0Decomposition (ghost_last_bilu0_decomposition when
//! interiorSize < A.N()) in the same order, so the factors are the same bits
//! as those of the decomposition of a copy of A converted afterwards. Row i
//! sits at position lowerPos[i] of lower and at upperPos[i] of upper and inv;
//! lower holds a row's columns ascending, upper descending. The rows below
//! interiorSize have a diagonal entry.
template<class M, class CRS, class InvVector, class Positions>
void bilu0DecompositionCRS(const M& A, CRS& lower, CRS& upper, InvVector& inv,
                           const Positions& lowerPos, const Positions& upperPos,
                           const std::size_t interiorSize)
{
  OPM_TIMEBLOCK(bilu0DecompositionCRS);
  using size_type = typename M :: size_type;
  using block = typename M :: block_type;
  const size_type n = A.N();
  assert(interiorSize <= n);

  for (auto i = A.begin(); i != A.end(); ++i) {
    const size_type iIndex = i.index();
    size_type l = lower.rows_[lowerPos[iIndex]];
    size_type u = upper.rows_[upperPos[iIndex] + 1];
    for (auto j = (*i).begin(); j != (*i).end(); ++j) {
      if (j.index() < iIndex) {
        lower.values_[l++] = *j;
      }
      else if (j.index() == iIndex) {
        inv[upperPos[iIndex]] = *j;
      }
      else {
        upper.values_[--u] = *j;
      }
    }
  }

  for (size_type i = 0; i < interiorSize; ++i) {
    const size_type ui = upperPos[i];
    const size_type ijEnd = lower.rows_[lowerPos[i] + 1];
    // eliminate entries left of the diagonal; store the L factor
    for (size_type ij = lower.rows_[lowerPos[i]]; ij < ijEnd; ++ij) {
      // L_ij = A_ij A_jj^-1: inv holds the inverses of the rows before i
      const size_type uj = upperPos[lower.cols_[ij]];
      lower.values_[ij].rightmultiply(inv[uj]);

      // A_ik -= L_ij A_jk for the columns k right of j in both rows. Row j's
      // columns ascend from the end of its upper row; row i's from ij + 1 in
      // lower, then the diagonal, then from the end of its upper row.
      size_type jk = upper.rows_[uj + 1];
      const size_type jkEnd = upper.rows_[uj];
      const auto modify = [&](block& ik)
      {
        block B(upper.values_[jk - 1]);
        B.leftmultiply(lower.values_[ij]);
        ik -= B;
      };
      size_type ik = ij + 1;
      while (ik != ijEnd && jk != jkEnd) {
        if (lower.cols_[ik] == upper.cols_[jk - 1]) {
          modify(lower.values_[ik]);
          ++ik; --jk;
        }
        else if (lower.cols_[ik] < upper.cols_[jk - 1]) {
          ++ik;
        }
        else {
          --jk;
        }
      }
      if (ik == ijEnd) {
        while (jk != jkEnd && upper.cols_[jk - 1] < i) {
          --jk;
        }
        if (jk != jkEnd && upper.cols_[jk - 1] == i) {
          modify(inv[ui]);
          --jk;
        }
        size_type uk = upper.rows_[ui + 1];
        const size_type ukEnd = upper.rows_[ui];
        while (uk != ukEnd && jk != jkEnd) {
          if (upper.cols_[uk - 1] == upper.cols_[jk - 1]) {
            modify(upper.values_[uk - 1]);
            --uk; --jk;
          }
          else if (upper.cols_[uk - 1] < upper.cols_[jk - 1]) {
            --uk;
          }
          else {
            --jk;
          }
        }
      }
    }

    // invert the pivot and store it in inv
    try {
      inv[ui].invert();
    }
    catch (Dune::FMatrixError & e) {
      if (interiorSize == n) {
        DUNE_THROW(Dune::MatrixBlockError, "ILU failed to invert matrix block A["
                   << i << "][" << i << "]" << e.what();
                   th__ex.r=i; th__ex.c=i;);
      }
      DUNE_THROW(Dune::ISTLError,"ILU failed to invert matrix block");
    }
  }
}

template <class PI>
size_t set_interiorSize( [[maybe_unused]] size_t N, size_t interiorSize, [[maybe_unused]] const PI& comm)
{
    return interiorSize;
}

#if HAVE_MPI
template<>
size_t set_interiorSize(size_t N, size_t interiorSize, const Dune::OwnerOverlapCopyCommunication<int,int>& comm)
{
    // Fail with a clear message when a genuinely parallel smoother level (the
    // communicator still spans more than one rank) has a process with zero rows.
    //
    // This is the symptom of an unbalanced partition meeting a limitation in
    // dune-amg's parallel coarsening: AMG triggers redistribution to fewer ranks
    // on the *global* level size vs coarsenTarget, not on a per-rank minimum, so
    // a small partition can coarsen to zero rows at the first coarse level while
    // the global size is still above coarsenTarget. That level is then NOT
    // redistributed and AMG's presmooth() runs the smoother on the empty rank and
    // segfaults. Detect it collectively (every rank on this level calls this) and
    // throw the same error everywhere instead of crashing.
    //
    // TODO: the real fix belongs in dune-amg (redistribute/accumulate based on a
    // per-rank minimum, or make presmooth tolerate an empty local partition);
    // tracked as separate work. Workarounds: --linear-solver=ilu0 (no CPR/AMG),
    // a larger coarsenTarget so the first coarse level is redistributed, or fewer
    // MPI processes.
    if (comm.communicator().size() > 1 && comm.communicator().min(N) == 0) {
        OPM_THROW(std::runtime_error,
                  "Empty partition: too unbalanced partition for dune-amg? "
                  "A process has zero rows on a parallel AMG coarse level that "
                  "dune-amg did not redistribute to fewer processes. "
                  "Try --linear-solver=ilu0, a larger coarsenTarget, or fewer MPI "
                  "processes.");
    }

    if (interiorSize<=N)
        return interiorSize;
    auto indexSet = comm.indexSet();
    if (indexSet.size() == 0)
        return 0;

    size_t new_is = 0;
    bool anyOwner = false;
    for (auto idx = indexSet.begin(); idx!=indexSet.end(); ++idx)
    {
        if (idx->local().attribute()==1)
        {
            anyOwner = true;
            auto loc = idx->local().local();
            if (loc > new_is) {
                new_is = loc;
            }
        }
    }
    // An owner local index of new_is implies new_is+1 interior rows (owners are
    // ordered first). But on a partition with no owner cells (e.g. an empty/
    // zero-row sub-system on this rank, which an LGR distribution can produce)
    // there are zero interior rows; returning new_is+1 == 1 would exceed N == 0
    // and trip the interiorSize_ <= A.N() assertion. Guard the empty case.
    if (!anyOwner) {
        return 0;
    }
    return new_is + 1;
}
#endif

} // end namespace detail


template<class Matrix, class Domain, class Range, class ParallelInfoT>
Dune::SolverCategory::Category
ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::category() const
{
    return std::is_same_v<ParallelInfoT, Dune::Amg::SequentialInformation> ?
           Dune::SolverCategory::sequential : Dune::SolverCategory::overlapping;
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
ParallelOverlappingILU0(const Matrix& A,
                        const int n, const field_type w,
                        MILU_VARIANT milu, bool redblack,
                        bool reorder_sphere)
    : lower_(),
      upper_(),
      inv_(),
      comm_(nullptr), w_(w),
      relaxation_( std::abs( w - 1.0 ) > 1e-15 ),
      A_(&reinterpret_cast<const Matrix&>(A)), iluIteration_(n),
      milu_(milu), redBlack_(redblack), reorderSphere_(reorder_sphere)
{
    interiorSize_ = A.N();
    // BlockMatrix is a Subclass of FieldMatrix that just adds
    // methods. Therefore this cast should be safe.
    update();
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
ParallelOverlappingILU0(const Matrix& A,
                        const ParallelInfo& comm, const int n, const field_type w,
                        MILU_VARIANT milu, bool redblack,
                        bool reorder_sphere)
    : lower_(),
      upper_(),
      inv_(),
      comm_(&comm), w_(w),
      relaxation_( std::abs( w - 1.0 ) > 1e-15 ),
      A_(&reinterpret_cast<const Matrix&>(A)), iluIteration_(n),
      milu_(milu), redBlack_(redblack), reorderSphere_(reorder_sphere)
{
    interiorSize_ = A.N();
    // BlockMatrix is a Subclass of FieldMatrix that just adds
    // methods. Therefore this cast should be safe.
    update();
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
ParallelOverlappingILU0(const Matrix& A,
                        const field_type w, MILU_VARIANT milu, bool redblack,
                        bool reorder_sphere)
    : ParallelOverlappingILU0( A, 0, w, milu, redblack, reorder_sphere )
{}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
ParallelOverlappingILU0(const Matrix& A,
                        const ParallelInfo& comm, const field_type w,
                        MILU_VARIANT milu, bool redblack,
                        bool reorder_sphere)
    : lower_(),
      upper_(),
      inv_(),
      comm_(&comm), w_(w),
      relaxation_( std::abs( w - 1.0 ) > 1e-15 ),
      A_(&reinterpret_cast<const Matrix&>(A)), iluIteration_(0),
      milu_(milu), redBlack_(redblack), reorderSphere_(reorder_sphere)
{
    interiorSize_ = A.N();
    // BlockMatrix is a Subclass of FieldMatrix that just adds
    // methods. Therefore this cast should be safe.
    update();
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
ParallelOverlappingILU0(const Matrix& A,
                        const ParallelInfo& comm,
                        const field_type w, MILU_VARIANT milu,
                        size_type interiorSize, bool redblack,
                        bool reorder_sphere)
    : lower_(),
      upper_(),
      inv_(),
      comm_(&comm), w_(w),
      relaxation_( std::abs( w - 1.0 ) > 1e-15 ),
      interiorSize_(interiorSize),
      A_(&reinterpret_cast<const Matrix&>(A)), iluIteration_(0),
      milu_(milu), redBlack_(redblack), reorderSphere_(reorder_sphere)
{
    // BlockMatrix is a Subclass of FieldMatrix that just adds
    // methods. Therefore this cast should be safe.
    assert(interiorSize <= A_->N());
    update( );
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
void ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
apply (Domain& v, const Range& d)
{
    OPM_TIMEBLOCK(apply);
    Range& md = reorderD(d);
    Domain& mv = reorderV(v);

    // iterator types
    using dblock = typename Range ::block_type;
    using vblock = typename Domain::block_type;

    const size_type iEnd = lower_.rows();
    const size_type lastRow = iEnd - 1;
    size_type upperLoopStart = iEnd - interiorSize_;
    size_type lowerLoopEnd = interiorSize_;
    if (iEnd != upper_.rows())
    {
        OPM_THROW(std::logic_error,"ILU: number of lower and upper rows must be the same");
    }

    if (levels_ == 1) {
        // The serial loops below level by level: each row is solved with the
        // same operations in the same order, so the result does not depend on
        // the number of threads.
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            for (size_type l = 0; l + 1 < lowerLevelStart_.size(); ++l) {
                const long begin = static_cast<long>(lowerLevelStart_[l]);
                const long end = static_cast<long>(lowerLevelStart_[l + 1]);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (long p = begin; p < end; ++p) {
                    const size_type i = lowerLevelRows_[p];
                    dblock rhs( md[ i ] );
                    for (size_type col = lower_.rows_[ p ]; col < lower_.rows_[ p+1 ]; ++col)
                    {
                        lower_.values_[ col ].mmv( mv[ lower_.cols_[ col ] ], rhs );
                    }
                    mv[ i ] = rhs;  // Lii = I
                }
            }
            for (size_type l = 0; l + 1 < upperLevelStart_.size(); ++l) {
                const long begin = static_cast<long>(upperLevelStart_[l]);
                const long end = static_cast<long>(upperLevelStart_[l + 1]);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (long p = begin; p < end; ++p) {
                    vblock& vBlock = mv[ upperLevelRows_[p] ];
                    vblock rhs ( vBlock );
                    for (size_type col = upper_.rows_[ p ]; col < upper_.rows_[ p+1 ]; ++col)
                    {
                        upper_.values_[ col ].mmv( mv[ upper_.cols_[ col ] ], rhs );
                    }
                    // apply inverse and store result
                    inv_[ p ].mv( rhs, vBlock);
                }
            }
        }
        if( relaxation_ ) {
            mv *= w_;
        }
        reorderBack(mv, v);
        return;
    }

    // lower triangular solve
    for (size_type i = 0; i < lowerLoopEnd; ++i)
    {
        dblock rhs( md[ i ] );
        const size_type rowI     = lower_.rows_[ i ];
        const size_type rowINext = lower_.rows_[ i+1 ];

        for (size_type col = rowI; col < rowINext; ++col)
        {
            lower_.values_[ col ].mmv( mv[ lower_.cols_[ col ] ], rhs );
        }

        mv[ i ] = rhs;  // Lii = I
    }

    for (size_type i = upperLoopStart; i < iEnd; ++i)
    {
        vblock& vBlock = mv[ lastRow - i ];
        vblock rhs ( vBlock );
        const size_type rowI     = upper_.rows_[ i ];
        const size_type rowINext = upper_.rows_[ i+1 ];

        for (size_type col = rowI; col < rowINext; ++col)
        {
            upper_.values_[ col ].mmv( mv[ upper_.cols_[ col ] ], rhs );
        }

        // apply inverse and store result
        inv_[ i ].mv( rhs, vBlock);
    }

    copyOwnerToAll( mv );

    if( relaxation_ ) {
        mv *= w_;
    }
    reorderBack(mv, v);
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
template<class V>
void ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
copyOwnerToAll(V& v) const
{
    if( comm_ ) {
        comm_->copyOwnerToAll(v, v);
    }
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
void ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
update()
{
    OPM_TIMEBLOCK(update);
    // (For older DUNE versions the communicator might be
    // invalid if redistribution in AMG happened on the coarset level.
    // Therefore we check for nonzero size
    if (comm_ && comm_->communicator().size() <= 0)
    {
        if (A_->N() > 0)
        {
            OPM_THROW(std::logic_error, "Expected a matrix with zero rows for an invalid communicator.");
        }
        else
        {
            // simply set the communicator to null
            comm_ = nullptr;
        }
    }

    int ilu_setup_successful = 1;
    std::string message;
    const int rank = comm_ ? comm_->communicator().rank() : 0;

    if (redBlack_)
    {
        using Graph = Dune::Amg::MatrixGraph<const Matrix>;
        Graph graph(*A_);
        auto colorsTuple = colorVerticesWelshPowell(graph);
        const auto& colors = std::get<0>(colorsTuple);
        const auto& verticesPerColor = std::get<2>(colorsTuple);
        auto noColors = std::get<1>(colorsTuple);
        if ( reorderSphere_ )
        {
            ordering_ = reorderVerticesSpheres(colors, noColors, verticesPerColor,
                                               graph, 0);
        }
        else
        {
            ordering_ = reorderVerticesPreserving(colors, noColors, verticesPerColor,
                                                  graph);
        }
    }

    std::vector<std::size_t> inverseOrdering(ordering_.size());
    {
        OPM_TIMEBLOCK(createInverseOrdering);
        std::size_t index = 0;
        for (const auto newIndex : ordering_)
            {
                inverseOrdering[newIndex] = index++;
            }
    }

    const bool decompositionInCRS = iluIteration_ == 0 && ordering_.empty()
        && milu_ == MILU_VARIANT::ILU;
    try
    {
        OPM_TIMEBLOCK(iluDecomposition);
        if (decompositionInCRS) {

            if (comm_) {
                interiorSize_ = detail::set_interiorSize(A_->N(), interiorSize_, *comm_);
                assert(interiorSize_ <= A_->N());
            }

            // create ILU-0 decomposition straight in the CRS arrays, which are
            // set up once for the structure of A
            if (lowerPos_.size() != A_->N()) {
                setUpCRS_();
            }
            detail::bilu0DecompositionCRS(*A_, lower_, upper_, inv_,
                                          lowerPos_, upperPos_, interiorSize_);
        }
        else if (iluIteration_ == 0) {

            if (comm_) {
                interiorSize_ = detail::set_interiorSize(A_->N(), interiorSize_, *comm_);
                assert(interiorSize_ <= A_->N());
            }

            // create ILU-0 decomposition
            if (ordering_.empty())
            {
                OPM_TIMEBLOCK(iluDecompositionUpdateMatrix);
                if (ILU_) {
                    OPM_TIMEBLOCK(iluDecompositionCopyEntries);
                    // The ILU_ matrix is already a copy with the same
                    // sparse structure as A_, but the values of A_ may
                    // have changed, so we must copy all elements.
                    for (std::size_t row = 0; row < A_->N(); ++row) {
                        const auto& Arow = (*A_)[row];
                        auto Ait = Arow.begin();
                        auto Iit = (*ILU_)[row].begin();
                        for (; Ait != Arow.end(); ++Ait, ++Iit) {
                            *Iit = *Ait;
                        }
                    }
                } else {
                    OPM_TIMEBLOCK(iluDecompositionDuplicateMatrix);
                    // First call, must duplicate matrix.
                    ILU_ = std::make_unique<Matrix>(*A_);
                }
            }
            else
            {
                ILU_ = std::make_unique<Matrix>(A_->N(), A_->M(),
                                                A_->nonzeroes(), Matrix::row_wise);
                auto& newA = *ILU_;
                // Create sparsity pattern
                auto endcreateA = newA.createend();
                for (auto iter = newA.createbegin(); iter != endcreateA; ++iter)
                {
                    const auto& row = (*A_)[inverseOrdering[iter.index()]];
                    for (auto col = row.begin(), cend = row.end(); col != cend; ++col)
                    {
                        iter.insert(ordering_[col.index()]);
                    }
                }
                // Copy values
                for (auto iter = A_->begin(); iter != A_->end(); ++iter)
                {
                    auto newRow = newA.begin() + ordering_[iter.index()];
                    for (auto&& [A_ij, j] : sparseRange(*newRow))
                    {
                        (*newRow)[ordering_[j]] = A_ij;
                    }
                }
            }

            switch (milu_)
            {
            case MILU_VARIANT::MILU_1:
                detail::milu0_decomposition ( *ILU_);
                break;
            case MILU_VARIANT::MILU_2:
                detail::milu0_decomposition ( *ILU_, detail::identityFunctor<typename Matrix::field_type>,
                                              detail::signFunctor<typename Matrix::field_type> );
                break;
            case MILU_VARIANT::MILU_3:
                detail::milu0_decomposition ( *ILU_, detail::absFunctor<typename Matrix::field_type>,
                                              detail::signFunctor<typename Matrix::field_type> );
                break;
            case MILU_VARIANT::MILU_4:
                detail::milu0_decomposition ( *ILU_, detail::identityFunctor<typename Matrix::field_type>,
                                              detail::isPositiveFunctor<typename Matrix::field_type> );
                break;
            default:
                if (interiorSize_ == A_->N())
                    Dune::ILU::blockILU0Decomposition( *ILU_ );
                else
                    detail::ghost_last_bilu0_decomposition(*ILU_, interiorSize_);
                break;
            }
        }
        else {
            // create ILU-n decomposition
            ILU_ = std::make_unique<Matrix>(A_->N(), A_->M(), Matrix::row_wise);
            std::unique_ptr<detail::Reorderer> reorderer, inverseReorderer;
            if (ordering_.empty())
            {
                reorderer.reset(new detail::NoReorderer());
                inverseReorderer.reset(new detail::NoReorderer());
            }
            else
            {
                reorderer.reset(new detail::RealReorderer(ordering_));
                inverseReorderer.reset(new detail::RealReorderer(inverseOrdering));
            }

            milun_decomposition( *A_, iluIteration_, milu_, *ILU_, *reorderer, *inverseReorderer );
        }
    }
    catch (const Dune::MatrixBlockError& error)
    {
        message = error.what();
        std::cerr << "Exception occurred on process " << rank << " during " <<
                     "setup of ILU0 preconditioner with message: "
                  << message<<std::endl;
        ilu_setup_successful = 0;
    }

    // Check whether there was a problem on some process
    {
        OPM_TIMEBLOCK(checkParallelFailure);
        const bool parallel_failure = comm_ && comm_->communicator().min(ilu_setup_successful) == 0;
        const bool local_failure = ilu_setup_successful == 0;
        if (local_failure || parallel_failure)
        {
            throw Dune::MatrixBlockError();
        }
    }

    // store ILU in simple CRS format
    if (decompositionInCRS) {
        return;
    }
    if (useLevels_()) {
        detail::convertToCRSLevels(*ILU_, lower_, upper_, inv_, lowerLevelRows_, upperLevelRows_);
    } else {
        detail::convertToCRS(*ILU_, lower_, upper_, inv_);
    }
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
void ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
setUpCRS_()
{
    const size_type n = A_->N();
    for (size_type i = 0; i < interiorSize_; ++i) {
        if ((*A_)[i].find(i) == (*A_)[i].end()) {
            DUNE_THROW(Dune::ISTLError, "diagonal entry missing");
        }
    }
    lowerPos_.resize(n);
    upperPos_.resize(n);
    if (useLevels_()) {
        detail::convertToCRSLevels(*A_, lower_, upper_, inv_, lowerLevelRows_, upperLevelRows_);
        for (size_type p = 0; p < n; ++p) {
            lowerPos_[lowerLevelRows_[p]] = p;
            upperPos_[upperLevelRows_[p]] = p;
        }
    } else {
        detail::convertToCRS(*A_, lower_, upper_, inv_);
        for (size_type i = 0; i < n; ++i) {
            lowerPos_[i] = i;
            upperPos_[i] = n - 1 - i;
        }
    }
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
bool ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
useLevels_()
{
    if (levels_ >= 0) {
        return levels_ == 1;
    }
    levels_ = 0;
#ifdef _OPENMP
    // Serial ILU(0) without reordering on more than one thread, and enough
    // rows per level to share them out.
    const size_type n = A_->N();
    if (omp_get_max_threads() < 2 || comm_ != nullptr || iluIteration_ != 0 || !ordering_.empty()
        || milu_ != MILU_VARIANT::ILU || interiorSize_ != n || n < 4096) {
        return false;
    }
    const auto& A = *A_;
    constexpr size_type minRowsPerLevel = 128;
    // group rows by level; rows of a level keep the order of the serial loop
    auto group = [n](const std::vector<size_type>& level, size_type numLevels, bool ascending,
                     std::vector<size_type>& start, std::vector<size_type>& rows)
    {
        start.assign(numLevels + 1, 0);
        for (const auto l : level) {
            ++start[l + 1];
        }
        for (size_type l = 0; l < numLevels; ++l) {
            start[l + 1] += start[l];
        }
        rows.resize(n);
        std::vector<size_type> next(start.begin(), start.end() - 1);
        for (size_type k = 0; k < n; ++k) {
            const size_type i = ascending ? k : n - 1 - k;
            rows[next[level[i]]++] = i;
        }
    };
    std::vector<size_type> level(n, 0);
    size_type numLevels = 0;
    for (auto i = A.begin(); i != A.end(); ++i) {
        size_type l = 0;
        for (auto j = (*i).begin(); j.index() < i.index(); ++j) {
            l = std::max(l, level[j.index()] + 1);
        }
        level[i.index()] = l;
        numLevels = std::max(numLevels, l + 1);
    }
    if (numLevels * minRowsPerLevel > n) {
        return false;
    }
    group(level, numLevels, true, lowerLevelStart_, lowerLevelRows_);
    std::ranges::fill(level, 0);
    numLevels = 0;
    for (size_type k = 0; k < n; ++k) {
        const size_type i = n - 1 - k;
        size_type l = 0;
        for (auto j = A[i].begin(); j != A[i].end(); ++j) {
            if (j.index() > i) {
                l = std::max(l, level[j.index()] + 1);
            }
        }
        level[i] = l;
        numLevels = std::max(numLevels, l + 1);
    }
    if (numLevels * minRowsPerLevel > n) {
        lowerLevelStart_.clear();
        lowerLevelRows_.clear();
        return false;
    }
    group(level, numLevels, false, upperLevelStart_, upperLevelRows_);
    levels_ = 1;
    return true;
#else
    return false;
#endif
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
Range& ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
reorderD(const Range& d)
{
    if (ordering_.empty())
    {
        // As d is non-const in the apply method of the
        // solver casting away constness in this particular
        // setting is not undefined. It is ugly though but due
        // to the preconditioner interface of dune-istl.
        return const_cast<Range&>(d);
    }
    else
    {
        reorderedD_.resize(d.size());
        std::size_t i = 0;
        for (const auto index : ordering_)
        {
            reorderedD_[index] = d[i++];
        }
        return reorderedD_;
    }
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
Domain& ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
reorderV(Domain& v)
{
    if (ordering_.empty())
    {
        return v;
    }
    else
    {
        reorderedV_.resize(v.size());
        std::size_t i = 0;
        for (const auto index : ordering_)
        {
            reorderedV_[index] = v[i++];
        }
        return reorderedV_;
    }
}

template<class Matrix, class Domain, class Range, class ParallelInfoT>
void ParallelOverlappingILU0<Matrix,Domain,Range,ParallelInfoT>::
reorderBack(const Range& reorderedV, Range& v)
{
    if (!ordering_.empty())
    {
        std::size_t i = 0;
        for (const auto index : ordering_)
        {
            v[i++] = reorderedV[index];
        }
    }
}

} // end namespace Opm
