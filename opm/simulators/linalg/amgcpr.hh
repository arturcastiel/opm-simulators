// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:
#ifndef DUNE_AMG_AMG_CPR_HH
#define DUNE_AMG_AMG_CPR_HH

// NOTE: This file is a modified version of dune/istl/paamg/amg.hh from
// dune-istl release 2.6.0. Modifications have been kept as minimal as possible.

#include <opm/simulators/linalg/PreconditionerWithUpdate.hpp>
#include <opm/common/TimingMacros.hpp>
#include <dune/common/exceptions.hh>
#include <dune/common/version.hh>
#include <dune/istl/paamg/amg.hh>
#include <dune/istl/paamg/smoother.hh>
#include <dune/istl/paamg/transfer.hh>
#include <dune/istl/paamg/hierarchy.hh>
#include <dune/istl/solvers.hh>
#include <dune/istl/scalarproducts.hh>
#include <dune/istl/superlu.hh>
#include <dune/istl/umfpack.hh>
#include <dune/istl/solvertype.hh>
#include <dune/common/typetraits.hh>
#include <dune/common/exceptions.hh>

#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

namespace Dune
{
  namespace Amg
  {

#if HAVE_SUITESPARSE_UMFPACK
    /**
     * @brief UMFPack for a scalar sparse matrix whose pattern stays fixed while its values change.
     *
     * The symbolic analysis is done once, from the first matrix; refactor() redoes only the numeric
     * factorisation with the current values. The column-compressed copy, the control settings and the
     * solve are those of Dune::UMFPack, which redoes both steps for every new matrix.
     */
    template<class Matrix, class X>
    class RefactorUMFPack : public InverseOperator<X, X>
    {
      using Caller = UMFPackMethodChooser<double>;
    public:
      explicit RefactorUMFPack(const Matrix& A)
        : A_(&A), nonzeroes_(A.nonzeroes())
      {
        Caller::defaults(control_);
        control_[UMFPACK_PRL] = 1; // as Dune::UMFPack with verbosity 0
        const std::size_t n = A.N();
        colStart_.assign(n + 1, 0);
        for (auto row = A.begin(); row != A.end(); ++row) {
          for (auto col = row->begin(); col != row->end(); ++col) {
            ++colStart_[col.index() + 1];
          }
        }
        for (std::size_t j = 0; j < n; ++j) {
          colStart_[j + 1] += colStart_[j];
        }
        rowIndex_.resize(colStart_[n]);
        values_.resize(colStart_[n]);
        position_.resize(colStart_[n]);
        std::vector<long int> next(colStart_.begin(), colStart_.end() - 1);
        std::size_t k = 0;
        for (auto row = A.begin(); row != A.end(); ++row) {
          for (auto col = row->begin(); col != row->end(); ++col) {
            const long int p = next[col.index()]++;
            rowIndex_[p] = static_cast<long int>(row.index());
            position_[k++] = p;
          }
        }
        copyValues();
        double info[UMFPACK_INFO];
        Caller::symbolic(static_cast<int>(n), static_cast<int>(n), colStart_.data(), rowIndex_.data(),
                         values_.data(), &symbolic_, control_, info);
        factor();
      }

      ~RefactorUMFPack() override
      {
        if (numeric_) {
          Caller::free_numeric(&numeric_);
        }
        if (symbolic_) {
          Caller::free_symbolic(&symbolic_);
        }
      }

      RefactorUMFPack(const RefactorUMFPack&) = delete;
      RefactorUMFPack& operator=(const RefactorUMFPack&) = delete;

      //! Whether A is the matrix (same object, same pattern size) this solver was built for.
      bool sameMatrix(const Matrix& A) const
      {
        return &A == A_ && A.nonzeroes() == nonzeroes_;
      }

      //! New numeric factorisation of the current values, with the kept symbolic analysis.
      void refactor()
      {
        copyValues();
        factor();
      }

      void apply(X& x, X& b, InverseOperatorResult& res) override
      {
        if (b.size() > 0) {
          double info[UMFPACK_INFO];
          Caller::solve(UMFPACK_A, colStart_.data(), rowIndex_.data(), values_.data(),
                        reinterpret_cast<double*>(&x[0]), reinterpret_cast<double*>(&b[0]),
                        numeric_, control_, info);
        }
        res.iterations = 1;
        res.converged = true;
      }

      void apply(X& x, X& b, double /* reduction */, InverseOperatorResult& res) override
      {
        apply(x, b, res);
      }

      SolverCategory::Category category() const override
      {
        return SolverCategory::sequential;
      }

    private:
      void copyValues()
      {
        std::size_t k = 0;
        for (auto row = A_->begin(); row != A_->end(); ++row) {
          for (auto col = row->begin(); col != row->end(); ++col) {
            values_[position_[k++]] = (*col)[0][0];
          }
        }
      }

      void factor()
      {
        if (numeric_) {
          Caller::free_numeric(&numeric_);
        }
        double info[UMFPACK_INFO];
        Caller::numeric(colStart_.data(), rowIndex_.data(), values_.data(), symbolic_, &numeric_, control_, info);
        Caller::report_status(control_, info[UMFPACK_STATUS]);
      }

      const Matrix* A_;
      std::size_t nonzeroes_;
      std::vector<long int> colStart_;
      std::vector<long int> rowIndex_;
      std::vector<double> values_;
      std::vector<long int> position_; //!< BCRS entry -> its place in the column-compressed arrays
      void* symbolic_ = nullptr;
      void* numeric_ = nullptr;
      double control_[UMFPACK_CONTROL];
    };
#endif


#if HAVE_MPI
  template<class M, class T>
  void redistributeMatrixAmg(M&, M&, SequentialInformation&, SequentialInformation&, T&)
  {
    // noop
  }

  template<class M, class PI>
  typename std::enable_if<!std::is_same<PI,SequentialInformation>::value,void>::type
  redistributeMatrixAmg(M& mat, M& matRedist, PI& info, PI& infoRedist,
                        Dune::RedistributeInformation<PI>& redistInfo)
  {
    OPM_TIMEBLOCK(redistributeMatrixAmg);
    info.buildGlobalLookup(mat.N());
    redistributeMatrixEntries(mat, matRedist, info, infoRedist, redistInfo);
    info.freeGlobalLookup();
  }
#endif

    /**
     * @defgroup ISTL_PAAMG Parallel Algebraic Multigrid
     * @ingroup ISTL_Prec
     * @brief A Parallel Algebraic Multigrid based on Agglomeration.
     */

    /**
     * @addtogroup ISTL_PAAMG
     *
     * @{
     */

    /** @file
     * @author Markus Blatt
     * @brief The AMG preconditioner.
     */

    template<class M, class X, class S, class P, class K, class A>
    class KAMG;

    template<class T>
    class KAmgTwoGrid;

    /**
     * @brief Parallel algebraic multigrid based on agglomeration.
     *
     * \tparam M The matrix type
     * \tparam X The vector type
     * \tparam S The smoother type
     * \tparam A An allocator for X
     *
     * \todo drop the smoother template parameter and replace with dynamic construction
     */
    template<class M, class X, class S, class PI=SequentialInformation,
        class A=std::allocator<X> >
    class AMGCPR : public PreconditionerWithUpdate<X,X>
    {
      template<class M1, class X1, class S1, class P1, class K1, class A1>
      friend class KAMG;

      friend class KAmgTwoGrid<AMGCPR>;

    public:
      /** @brief The matrix operator type. */
      typedef M Operator;
      /**
       * @brief The type of the parallel information.
       * Either OwnerOverlapCommunication or another type
       * describing the parallel data distribution and
       * providing communication methods.
       */
      typedef PI ParallelInformation;
      /** @brief The operator hierarchy type. */
      typedef MatrixHierarchy<M, ParallelInformation, A> OperatorHierarchy;
      /** @brief The parallal data distribution hierarchy type. */
      typedef typename OperatorHierarchy::ParallelInformationHierarchy ParallelInformationHierarchy;

      /** @brief The domain type. */
      typedef X Domain;
      /** @brief The range type. */
      typedef X Range;
      /** @brief the type of the coarse solver. */
      typedef InverseOperator<X,X> CoarseSolver;
      /**
       * @brief The type of the smoother.
       *
       * One of the preconditioners implementing the Preconditioner interface.
       * Note that the smoother has to fit the ParallelInformation.*/
      typedef S Smoother;

      /** @brief The argument type for the construction of the smoother. */
      typedef typename SmootherTraits<Smoother>::Arguments SmootherArgs;

      /**
       * @brief Construct a new amg with a specific coarse solver.
       * @param matrices The already set up matix hierarchy.
       * @param coarseSolver The set up solver to use on the coarse
       * grid, must match the coarse matrix in the matrix hierarchy.
       * @param smootherArgs The  arguments needed for thesmoother to use
       * for pre and post smoothing.
       * @param parms The parameters for the AMG.
       */
      AMGCPR(const OperatorHierarchy& matrices, CoarseSolver& coarseSolver,
          const SmootherArgs& smootherArgs, const Parameters& parms);

      /**
       * @brief Construct an AMG with an inexact coarse solver based on the smoother.
       *
       * As coarse solver a preconditioned CG method with the smoother as preconditioner
       * will be used. The matrix hierarchy is built automatically.
       * @param fineOperator The operator on the fine level.
       * @param criterion The criterion describing the coarsening strategy. E. g. SymmetricCriterion
       * or UnsymmetricCriterion, and providing the parameters.
       * @param smootherArgs The arguments for constructing the smoothers.
       * @param pinfo The information about the parallel distribution of the data.
       */
      template<class C>
      AMGCPR(const Operator& fineOperator, const C& criterion,
          const SmootherArgs& smootherArgs=SmootherArgs(),
          const ParallelInformation& pinfo=ParallelInformation());

      /**
       * @brief Copy constructor.
       */
      AMGCPR(const AMGCPR& amg);

      ~AMGCPR();

      /** @brief Solve rows without off-diagonal entries directly in pre(), then copy x from the owners. */
      void setDirichletPresolve(bool on)
      {
        dirichletPresolve_ = on;
      }

      /** \copydoc Preconditioner::pre */
      void pre(Domain& x, Range& b) override;

      /** \copydoc Preconditioner::apply */
      void apply(Domain& v, const Range& d) override;

      //! Category of the preconditioner (see SolverCategory::Category)
      SolverCategory::Category category() const override
      {
        return category_;
      }

      bool hasPerfectUpdate() const override
      {
          return false;
      }

      /** \copydoc Preconditioner::post */
      void post(Domain& x) override;

      /**
       * @brief Get the aggregate number of each unknown on the coarsest level.
       * @param cont The random access container to store the numbers in.
       */
      template<class A1>
      void getCoarsestAggregateNumbers(std::vector<std::size_t,A1>& cont);

      std::size_t levels();

      std::size_t maxlevels();

      /**
       * @brief Recalculate the matrix hierarchy.
       *
       * It is assumed that the coarsening for the changed fine level
       * matrix would yield the same aggregates. In this case it suffices
       * to recalculate all the Galerkin products for the matrices of the
       * coarser levels.
       */
      void recalculateHierarchy()
      {
        OPM_TIMEBLOCK(recalculateHierarch);
        auto copyFlags = NegateSet<typename PI::OwnerSet>();
        const auto& matrices =  matrices_->matrices();
        const auto& aggregatesMapHierarchy = matrices_->aggregatesMaps();
        const auto& infoHierarchy = matrices_->parallelInformation();
        const auto& redistInfoHierarchy = matrices_->redistributeInformation();
        BaseGalerkinProduct productBuilder;
        auto aggregatesMap = aggregatesMapHierarchy.begin();
        auto info = infoHierarchy.finest();
        auto redistInfo = redistInfoHierarchy.begin();
        auto matrix = matrices.finest();
        auto coarsestMatrix = matrices.coarsest();

        using Matrix = typename M::matrix_type;

#if HAVE_MPI
        if(matrix.isRedistributed()) {
          redistributeMatrixAmg(const_cast<Matrix&>(matrix->getmat()),
                                const_cast<Matrix&>(matrix.getRedistributed().getmat()),
                                const_cast<PI&>(*info), const_cast<PI&>(info.getRedistributed()),
                                const_cast<Dune::RedistributeInformation<PI>&>(*redistInfo));
        }
#endif

        for(std::size_t level = 0; matrix!=coarsestMatrix; ++aggregatesMap, ++level) {
          const Matrix& fine = (matrix.isRedistributed() ? matrix.getRedistributed() : *matrix).getmat();
          ++matrix;
          ++info;
          ++redistInfo;
          if constexpr (std::is_same_v<PI, SequentialInformation>) {
            threadedGalerkinProduct(level, fine, *(*aggregatesMap), const_cast<Matrix&>(matrix->getmat()));
            continue;
          }
          productBuilder.calculate(fine, *(*aggregatesMap), const_cast<Matrix&>(matrix->getmat()), *info, copyFlags);
#if HAVE_MPI
          if(matrix.isRedistributed()) {
            redistributeMatrixAmg(const_cast<Matrix&>(matrix->getmat()),
                                  const_cast<Matrix&>(matrix.getRedistributed().getmat()),
                                  const_cast<PI&>(*info), const_cast<PI&>(info.getRedistributed()),
                                  const_cast<Dune::RedistributeInformation<PI>&>(*redistInfo));
          }
#endif
        }
      }

      /**
       * @brief The Galerkin product of one level of a sequential hierarchy, split over the OpenMP threads.
       *
       * Each thread computes whole coarse rows. A coarse entry sums the entries of the fine rows of its
       * aggregate in the order of BaseGalerkinProduct::calculate (fine rows ascending, then columns in the
       * order of the row), so the coarse matrix is the same bit for bit at any thread count. The map from
       * fine entries to coarse entries is found once per hierarchy and kept.
       */
      template<class Matrix, class AggregatesMapT>
      void threadedGalerkinProduct(std::size_t level, const Matrix& fine,
                                   const AggregatesMapT& aggregates, Matrix& coarse)
      {
        using Block = typename Matrix::block_type;
        const auto isolated = AggregatesMapT::ISOLATED;
        if (galerkinPlans_.size() <= level) {
          galerkinPlans_.resize(level + 1);
        }
        GalerkinPlan<Block>& plan = galerkinPlans_[level];
        const std::size_t nf = fine.N();
        const std::size_t nc = coarse.N();
        if (plan.rowStart.size() != nc + 1 || plan.entryStart.size() != nf + 1) {
          plan.rowStart.assign(nc + 1, 0);
          for (std::size_t r = 0; r < nf; ++r) {
            if (aggregates[r] != isolated) {
              ++plan.rowStart[aggregates[r] + 1];
            }
          }
          for (std::size_t c = 0; c < nc; ++c) {
            plan.rowStart[c + 1] += plan.rowStart[c];
          }
          plan.fineRows.assign(plan.rowStart[nc], 0);
          std::vector<std::size_t> next(plan.rowStart.begin(), plan.rowStart.end() - 1);
          plan.entryStart.assign(nf + 1, 0);
          plan.target.clear();
          for (std::size_t r = 0; r < nf; ++r) {
            const bool rowIn = aggregates[r] != isolated;
            if (rowIn) {
              plan.fineRows[next[aggregates[r]]++] = r;
            }
            for (auto col = fine[r].begin(); col != fine[r].end(); ++col) {
              Block* t = nullptr;
              if (rowIn && aggregates[col.index()] != isolated) {
                auto it = coarse[aggregates[r]].find(aggregates[col.index()]);
                if (it == coarse[aggregates[r]].end()) {
                  DUNE_THROW(ISTLError, "Galerkin product: coarse entry missing");
                }
                t = &(*it);
              }
              plan.target.push_back(t);
            }
            plan.entryStart[r + 1] = plan.target.size();
          }
        }
        const long n = static_cast<long>(nc);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long c = 0; c < n; ++c) {
          for (auto it = coarse[c].begin(); it != coarse[c].end(); ++it) {
            *it = 0;
          }
          for (std::size_t k = plan.rowStart[c]; k < plan.rowStart[c + 1]; ++k) {
            const std::size_t r = plan.fineRows[k];
            std::size_t e = plan.entryStart[r];
            for (auto col = fine[r].begin(); col != fine[r].end(); ++col, ++e) {
              if (Block* t = plan.target[e]) {
                *t += *col;
              }
            }
          }
        }
      }

      /**
       * @brief The direct solver of the coarsest level.
       *
       * For a sequential hierarchy of scalar double matrices solved with UMFPack, the solver of the
       * previous update is kept and only refactorised: the coarsest matrix keeps its pattern for the
       * life of the hierarchy, so its symbolic analysis is done once.
       */
      template<class CoarseMatrix>
      std::shared_ptr<CoarseSolver> coarseDirectSolver(const CoarseMatrix& mat)
      {
        using Selector = DirectSolverSelector<CoarseMatrix, X>;
#if HAVE_SUITESPARSE_UMFPACK
        if constexpr (std::is_same_v<PI, SequentialInformation>
                      && std::is_same_v<typename CoarseMatrix::field_type, double>
                      && CoarseMatrix::block_type::rows == 1 && CoarseMatrix::block_type::cols == 1
                      && Selector::solver == Selector::umfpack) {
          if (coarseDirect_ && coarseDirect_->sameMatrix(mat)) {
            coarseDirect_->refactor();
          } else {
            coarseDirect_ = std::make_shared<RefactorUMFPack<CoarseMatrix, X>>(mat);
          }
          return coarseDirect_;
        }
#endif
        return std::shared_ptr<CoarseSolver>(Selector::create(mat, false, false));
      }

#if HAVE_SUITESPARSE_UMFPACK
      std::shared_ptr<RefactorUMFPack<typename M::matrix_type, X>> coarseDirect_;
#endif

      template<class Block>
      struct GalerkinPlan
      {
        std::vector<std::size_t> rowStart;   //!< coarse row -> its range in fineRows
        std::vector<std::size_t> fineRows;   //!< the fine rows of each coarse row, ascending
        std::vector<std::size_t> entryStart; //!< fine row -> its first entry in target
        std::vector<Block*> target;          //!< fine entry -> coarse entry (nullptr: isolated)
      };
      std::vector<GalerkinPlan<typename M::matrix_type::block_type>> galerkinPlans_;

      struct TransferPlan
      {
        std::vector<std::size_t> rowStart; //!< coarse row -> its range in fineRows
        std::vector<std::size_t> fineRows; //!< the fine rows of each coarse row, ascending
      };
      std::vector<TransferPlan> transferPlans_;

      /**
       * @brief Restriction of one level of a sequential hierarchy, split over the OpenMP threads.
       *
       * Each coarse entry is the sum of the fine entries of its aggregate, added in ascending order from
       * zero as in Transfer::restrictVector, so the result is the same bit for bit at any thread count.
       * The fine rows of each aggregate are found once per hierarchy and kept.
       */
      template<class AggregatesMapT>
      void threadedRestrict(std::size_t level, const AggregatesMapT& aggregates, Range& coarse, const Range& fine)
      {
        if (transferPlans_.size() <= level) {
          transferPlans_.resize(level + 1);
        }
        TransferPlan& plan = transferPlans_[level];
        const std::size_t nf = fine.size();
        const std::size_t nc = coarse.size();
        if (plan.rowStart.size() != nc + 1) {
          plan.rowStart.assign(nc + 1, 0);
          for (std::size_t r = 0; r < nf; ++r) {
            if (aggregates[r] != AggregatesMapT::ISOLATED) {
              ++plan.rowStart[aggregates[r] + 1];
            }
          }
          for (std::size_t c = 0; c < nc; ++c) {
            plan.rowStart[c + 1] += plan.rowStart[c];
          }
          plan.fineRows.assign(plan.rowStart[nc], 0);
          std::vector<std::size_t> next(plan.rowStart.begin(), plan.rowStart.end() - 1);
          for (std::size_t r = 0; r < nf; ++r) {
            if (aggregates[r] != AggregatesMapT::ISOLATED) {
              plan.fineRows[next[aggregates[r]]++] = r;
            }
          }
        }
        const long n = static_cast<long>(nc);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long c = 0; c < n; ++c) {
          coarse[c] = 0;
          for (std::size_t k = plan.rowStart[c]; k < plan.rowStart[c + 1]; ++k) {
            coarse[c] += fine[plan.fineRows[k]];
          }
        }
      }

      /**
       * @brief Prolongation of one level of a sequential hierarchy, split over the OpenMP threads.
       *
       * The coarse update is scaled by the damping factor, then each fine entry is set to zero plus the
       * value of its aggregate, as in Transfer::prolongateVector after zeroing the fine vector.
       */
      template<class AggregatesMapT, class T>
      void threadedProlongate(const AggregatesMapT& aggregates, Domain& coarse, Domain& fine, T damp)
      {
        const long nc = static_cast<long>(coarse.size());
        const long nf = static_cast<long>(fine.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long c = 0; c < nc; ++c) {
          coarse[c] *= damp;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < nf; ++i) {
          fine[i] = 0;
          if (aggregates[i] != AggregatesMapT::ISOLATED) {
            fine[i] += coarse[aggregates[i]];
          }
        }
      }

      /**
       * @brief Update the coarse solver and the hierarchies.
       */
      template<class C>
      void updateSolver(C& criterion, const Operator& /* matrix */, const PI& pinfo);

      /**
       * @brief Update the coarse solver and the hierarchies.
       */
      void update() override;

      /**
       * @brief Check whether the coarse solver used is a direct solver.
       * @return True if the coarse level solver is a direct solver.
       */
      bool usesDirectCoarseLevelSolver() const;

    private:
      /**
       * @brief Create matrix and smoother hierarchies.
       * @param criterion The coarsening criterion.
       * @param matrix The fine level matrix operator.
       * @param pinfo The fine level parallel information.
       */
      template<class C>
      void createHierarchies(C& criterion, Operator& matrix,
                             const PI& pinfo)
      {
        //OPM_TIMEBLOCK(createHierarchies);
        // create shared_ptr with empty deleter
        std::shared_ptr< Operator > op( &matrix, []( Operator* ) {});
        std::shared_ptr< PI > pifo( const_cast< PI* > (&pinfo), []( PI * ) {});
        createHierarchies( criterion, op, pifo);
      }

      template<class C>
      void createHierarchies(C& criterion, std::shared_ptr< Operator > matrix,
                             std::shared_ptr< PI > pinfo );

      void setupCoarseSolver();

      /**
       * @brief A struct that holds the context of the current level.
       *
       * These are the iterators to the smoother, matrix, parallel information,
       * and so on needed for the computations on the current level.
       */
      struct LevelContext
      {
        typedef Smoother SmootherType;
        /**
         * @brief The iterator over the smoothers.
         */
        typename Hierarchy<Smoother,A>::Iterator smoother;
        /**
         * @brief The iterator over the matrices.
         */
        typename OperatorHierarchy::ParallelMatrixHierarchy::ConstIterator matrix;
        /**
         * @brief The iterator over the parallel information.
         */
        typename ParallelInformationHierarchy::Iterator pinfo;
        /**
         * @brief The iterator over the redistribution information.
         */
        typename OperatorHierarchy::RedistributeInfoList::const_iterator redist;
        /**
         * @brief The iterator over the aggregates maps.
         */
        typename OperatorHierarchy::AggregatesMapList::const_iterator aggregates;
        /**
         * @brief The iterator over the left hand side.
         */
        typename Hierarchy<Domain,A>::Iterator lhs;
        /**
         * @brief The iterator over the updates.
         */
        typename Hierarchy<Domain,A>::Iterator update;
        /**
         * @brief The iterator over the right hand sided.
         */
        typename Hierarchy<Range,A>::Iterator rhs;
        /**
         * @brief The level index.
         */
        std::size_t level;
      };


      /**
       * @brief Multigrid cycle on a level.
       * @param levelContext the iterators of the current level.
       */
      void mgc(LevelContext& levelContext);

      /**
       * @brief Pre- or postsmoothing on one level, as Dune's presmooth() and postsmooth().
       *
       * On a sequential hierarchy the residual update and the vector operations around the smoother are
       * split over the OpenMP threads. Each entry is computed as in Dune (the residual row by row with the
       * blocks' usmv), so the results do not depend on the thread count.
       */
      void smoothLevel(LevelContext& levelContext, std::size_t steps, bool pre)
      {
        if constexpr (!std::is_same_v<PI, SequentialInformation>) {
          if (pre) {
            presmooth(levelContext, steps);
          } else {
            postsmooth(levelContext, steps);
          }
        } else {
          auto& lhs = *levelContext.lhs;
          auto& rhs = *levelContext.rhs;
          auto& update = *levelContext.update;
          const auto& mat = levelContext.matrix->getmat();
          const long n = static_cast<long>(mat.N());
          const auto residual = [&]() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long i = 0; i < n; ++i) {
              auto& ri = rhs[i];
              for (auto it = mat[i].begin(); it != mat[i].end(); ++it) {
                it->usmv(-1.0, lhs[it.index()], ri);
              }
            }
          };
          const auto zeroLhs = [&]() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long i = 0; i < n; ++i) {
              lhs[i] = 0;
            }
          };
          const auto addToUpdate = [&]() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (long i = 0; i < n; ++i) {
              update[i] += lhs[i];
            }
          };
          using Applier = SmootherApplier<Smoother>;
          for (std::size_t s = 0; s < steps; ++s) {
            if (pre) {
              zeroLhs();
              Applier::preSmooth(*levelContext.smoother, lhs, rhs);
              addToUpdate();
              residual();
            } else {
              residual();
              zeroLhs();
              Applier::postSmooth(*levelContext.smoother, lhs, rhs);
              addToUpdate();
            }
          }
        }
      }

      void additiveMgc();

      /**
       * @brief Move the iterators to the finer level
       * @param levelContext the iterators of the current level.
       * @param processedFineLevel Whether the process computed on
       *         fine level or not.
       */
      void moveToFineLevel(LevelContext& levelContext,bool processedFineLevel);

      /**
       * @brief Move the iterators to the coarser level.
       * @param levelContext the iterators of the current level
       */
      bool moveToCoarseLevel(LevelContext& levelContext);

      /**
       * @brief Initialize iterators over levels with fine level.
       * @param levelContext the iterators of the current level
       */
      void initIteratorsWithFineLevel(LevelContext& levelContext);

      /**  @brief The matrix we solve. */
      std::shared_ptr<OperatorHierarchy> matrices_;
      /** @brief The arguments to construct the smoother */
      SmootherArgs smootherArgs_;
      /** @brief The hierarchy of the smoothers. */
      std::shared_ptr<Hierarchy<Smoother,A> > smoothers_;
      /** @brief The solver of the coarsest level. */
      std::shared_ptr<CoarseSolver> solver_;
      /** @brief The right hand side of our problem. */
      std::shared_ptr< Hierarchy<Range,A> > rhs_;
      /** @brief The left approximate solution of our problem. */
      std::shared_ptr< Hierarchy<Domain,A> > lhs_;
      /** @brief The total update for the outer solver. */
      std::shared_ptr< Hierarchy<Domain,A> > update_;
      /** @brief The type of the scalar product for the coarse solver. */
      using ScalarProduct = Dune::ScalarProduct<X>;
      /** @brief Scalar product on the coarse level. */
      std::shared_ptr<ScalarProduct> scalarProduct_;
      /** @brief Gamma, 1 for V-cycle and 2 for W-cycle. */
      std::size_t gamma_;
      /** @brief The number of pre and postsmoothing steps. */
      std::size_t preSteps_;
      /** @brief The number of postsmoothing steps. */
      std::size_t postSteps_;
      bool buildHierarchy_;
      bool additive;
      bool coarsesolverconverged;
      std::shared_ptr<Smoother> coarseSmoother_;
      /** @brief The solver category. */
      SolverCategory::Category category_;
      /** @brief The verbosity level. */
      std::size_t verbosity_;
      bool dirichletPresolve_ = false;
    };

    template<class M, class X, class S, class PI, class A>
    inline AMGCPR<M,X,S,PI,A>::AMGCPR(const AMGCPR& amg)
    : matrices_(amg.matrices_), smootherArgs_(amg.smootherArgs_),
      smoothers_(amg.smoothers_), solver_(amg.solver_),
      rhs_(), lhs_(), update_(),
      scalarProduct_(amg.scalarProduct_), gamma_(amg.gamma_),
      preSteps_(amg.preSteps_), postSteps_(amg.postSteps_),
      buildHierarchy_(amg.buildHierarchy_),
      additive(amg.additive), coarsesolverconverged(amg.coarsesolverconverged),
      coarseSmoother_(amg.coarseSmoother_),
      category_(amg.category_),
      verbosity_(amg.verbosity_),
      dirichletPresolve_(amg.dirichletPresolve_)
    {
      if(amg.rhs_)
        rhs_.reset( new Hierarchy<Range,A>(*amg.rhs_) );
      if(amg.lhs_)
        lhs_.reset( new Hierarchy<Domain,A>(*amg.lhs_) );
      if(amg.update_)
        update_.reset( new Hierarchy<Domain,A>(*amg.update_) );
    }

    template<class M, class X, class S, class PI, class A>
    AMGCPR<M,X,S,PI,A>::AMGCPR(const OperatorHierarchy& matrices, CoarseSolver& coarseSolver,
                         const SmootherArgs& smootherArgs,
                         const Parameters& parms)
      : matrices_(stackobject_to_shared_ptr(matrices)), smootherArgs_(smootherArgs),
        smoothers_(new Hierarchy<Smoother,A>), solver_(&coarseSolver),
        rhs_(), lhs_(), update_(), scalarProduct_(0),
        gamma_(parms.getGamma()), preSteps_(parms.getNoPreSmoothSteps()),
        postSteps_(parms.getNoPostSmoothSteps()), buildHierarchy_(false),
        additive(parms.getAdditive()), coarsesolverconverged(true),
        coarseSmoother_(),
// #warning should category be retrieved from matrices?
        category_(SolverCategory::category(*smoothers_->coarsest())),
        verbosity_(parms.debugLevel())
    {
      assert(matrices_->isBuilt());

      // build the necessary smoother hierarchies
      matrices_->coarsenSmoother(*smoothers_, smootherArgs_);
    }

    template<class M, class X, class S, class PI, class A>
    template<class C>
    AMGCPR<M,X,S,PI,A>::AMGCPR(const Operator& matrix,
                         const C& criterion,
                         const SmootherArgs& smootherArgs,
                         const PI& pinfo)
      : smootherArgs_(smootherArgs),
        smoothers_(new Hierarchy<Smoother,A>), solver_(),
        rhs_(), lhs_(), update_(), scalarProduct_(),
        gamma_(criterion.getGamma()), preSteps_(criterion.getNoPreSmoothSteps()),
        postSteps_(criterion.getNoPostSmoothSteps()), buildHierarchy_(true),
        additive(criterion.getAdditive()), coarsesolverconverged(true),
        coarseSmoother_(),
        category_(SolverCategory::category(pinfo)),
        verbosity_(criterion.debugLevel())
    {
      if(SolverCategory::category(matrix) != SolverCategory::category(pinfo))
        DUNE_THROW(InvalidSolverCategory, "Matrix and Communication must have the same SolverCategory!");
      createHierarchies(criterion, const_cast<Operator&>(matrix), pinfo);
    }

    template<class M, class X, class S, class PI, class A>
    AMGCPR<M,X,S,PI,A>::~AMGCPR()
    {
      if(buildHierarchy_) {
        if(solver_)
          solver_.reset();
        if(coarseSmoother_)
          coarseSmoother_.reset();
      }
    }

    template<class M, class X, class S, class PI, class A>
    template<class C>
    void AMGCPR<M,X,S,PI,A>::updateSolver(C& /* criterion */, const Operator& /* matrix */, const PI& /* pinfo */)
    {
      update();
    }

    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::update()
    {
      OPM_TIMEBLOCK(update);
      Timer watch;
      smoothers_.reset(new Hierarchy<Smoother,A>);
      solver_.reset();
      coarseSmoother_.reset();
      scalarProduct_.reset();
      buildHierarchy_= true;
      coarsesolverconverged = true;
      smoothers_.reset(new Hierarchy<Smoother,A>);
      recalculateHierarchy();
      matrices_->coarsenSmoother(*smoothers_, smootherArgs_);
      setupCoarseSolver();
      if (verbosity_>0 && matrices_->parallelInformation().finest()->communicator().rank()==0) {
        std::cout << "Recalculating galerkin and coarse smoothers "<< matrices_->maxlevels() << " levels "
                  << watch.elapsed() << " seconds." << std::endl;
      }
    }

    template<class M, class X, class S, class PI, class A>
    template<class C>
    void AMGCPR<M,X,S,PI,A>::createHierarchies(C& criterion, std::shared_ptr< Operator > matrix,
                                               std::shared_ptr< PI > pinfo )
    {
      OPM_TIMEBLOCK(createHierarchies);
      Timer watch;
      matrices_.reset(new OperatorHierarchy(matrix, pinfo));

      matrices_->template build<NegateSet<typename PI::OwnerSet> >(criterion);

      // build the necessary smoother hierarchies
      matrices_->coarsenSmoother(*smoothers_, smootherArgs_);
      setupCoarseSolver();
      if(verbosity_>0 && matrices_->parallelInformation().finest()->communicator().rank()==0)
        std::cout<<"Building hierarchy of "<<matrices_->maxlevels()<<" levels "
                 <<"(inclusive coarse solver) took "<<watch.elapsed()<<" seconds."<<std::endl;
    }

    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::setupCoarseSolver()
    {
      OPM_TIMEBLOCK(setupCoarseSolver);
      // test whether we should solve on the coarse level. That is the case if we
      // have that level and if there was a redistribution on this level then our
      // communicator has to be valid (size()>0) as the smoother might try to communicate
      // in the constructor.
      if(buildHierarchy_ && matrices_->levels()==matrices_->maxlevels()
         && ( ! matrices_->redistributeInformation().back().isSetup() ||
              matrices_->parallelInformation().coarsest().getRedistributed().communicator().size() ) )
      {
        // We have the carsest level. Create the coarse Solver
        SmootherArgs sargs(smootherArgs_);
        sargs.iterations = 1;

        typename ConstructionTraits<Smoother>::Arguments cargs;
        cargs.setArgs(sargs);
        if(matrices_->redistributeInformation().back().isSetup()) {
          // Solve on the redistributed partitioning
          cargs.setMatrix(matrices_->matrices().coarsest().getRedistributed().getmat());
          cargs.setComm(matrices_->parallelInformation().coarsest().getRedistributed());
        }else{
          cargs.setMatrix(matrices_->matrices().coarsest()->getmat());
          cargs.setComm(*matrices_->parallelInformation().coarsest());
        }

        coarseSmoother_ = ConstructionTraits<Smoother>::construct(cargs);
        scalarProduct_ = createScalarProduct<X>(cargs.getComm(),category());

        typedef DirectSolverSelector< typename M::matrix_type, X > SolverSelector;

        // Use superlu if we are purely sequential or with only one processor on the coarsest level.
        if( SolverSelector::isDirectSolver &&
            (std::is_same<ParallelInformation,SequentialInformation>::value // sequential mode
           || matrices_->parallelInformation().coarsest()->communicator().size()==1 //parallel mode and only one processor
           || (matrices_->parallelInformation().coarsest().isRedistributed()
               && matrices_->parallelInformation().coarsest().getRedistributed().communicator().size()==1
               && matrices_->parallelInformation().coarsest().getRedistributed().communicator().size()>0) )
          )
        { // redistribute and 1 proc
          if(matrices_->parallelInformation().coarsest().isRedistributed())
          {
            if(matrices_->matrices().coarsest().getRedistributed().getmat().N()>0)
            {
              // We are still participating on this level
              solver_.reset(SolverSelector::create(matrices_->matrices().coarsest().getRedistributed().getmat(), false, false));
            }
            else
              solver_.reset();
          }
          else
          {
            solver_ = coarseDirectSolver(matrices_->matrices().coarsest()->getmat());
          }
          if(verbosity_>0 && matrices_->parallelInformation().coarsest()->communicator().rank()==0)
            std::cout<< "Using a direct coarse solver (" << SolverSelector::name() << ")" << std::endl;
        }
        else
        {
          if(matrices_->parallelInformation().coarsest().isRedistributed())
          {
            if(matrices_->matrices().coarsest().getRedistributed().getmat().N()>0)
              // We are still participating on this level

              // we have to allocate these types using the rebound allocator
              // in order to ensure that we fulfill the alignement requirements
              solver_.reset(new BiCGSTABSolver<X>(const_cast<M&>(matrices_->matrices().coarsest().getRedistributed()),
                                                  // Cast needed for Dune <=2.5
                                                  reinterpret_cast<typename
                                                                   std::conditional<std::is_same<PI,SequentialInformation>::value,
                                                                                    Dune::SeqScalarProduct<X>,
                                                                                    Dune::OverlappingSchwarzScalarProduct<X,PI> >::type&>(*scalarProduct_),
                                                  *coarseSmoother_, 1E-2, 1000, 0));
            else
              solver_.reset();
          }else
          {
              solver_.reset(new BiCGSTABSolver<X>(const_cast<M&>(*matrices_->matrices().coarsest()),
                                                  // Cast needed for Dune <=2.5
                                                  reinterpret_cast<typename
                                                                   std::conditional<std::is_same<PI,SequentialInformation>::value,
                                                                                    Dune::SeqScalarProduct<X>,
                                                                                    Dune::OverlappingSchwarzScalarProduct<X,PI> >::type&>(*scalarProduct_),
                                                  *coarseSmoother_, 1E-2, 1000, 0));
            // // we have to allocate these types using the rebound allocator
            // // in order to ensure that we fulfill the alignement requirements
            // using Alloc = typename A::template rebind<BiCGSTABSolver<X>>::other;
            // Alloc alloc;
            // auto p = alloc.allocate(1);
            // alloc.construct(p,
            //   const_cast<M&>(*matrices_->matrices().coarsest()),
            //   *scalarProduct_,
            //   *coarseSmoother_, 1E-2, 1000, 0);
            // solver_.reset(p,[](BiCGSTABSolver<X>* p){
            //     Alloc alloc;
            //     alloc.destroy(p);
            //     alloc.deallocate(p,1);
            //   });
          }
        }
      }
    }

    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::pre(Domain& x, Range& b)
    {
      OPM_TIMEBLOCK(pre);
      if (dirichletPresolve_) {
        // Detect Matrix rows where all offdiagonal entries are
        // zero and set x such that  A_dd*x_d=b_d
        // Thus users can be more careless when setting up their linear
        // systems.
        typedef typename M::matrix_type Matrix;
        typedef typename Matrix::ConstRowIterator RowIter;
        typedef typename Matrix::ConstColIterator ColIter;
        typedef typename Matrix::block_type Block;
        Block zero;
        zero=typename Matrix::field_type();

        const Matrix& mat=matrices_->matrices().finest()->getmat();
        for(RowIter row=mat.begin(); row!=mat.end(); ++row) {
          bool isDirichlet = true;
          bool hasDiagonal = false;
          Block diagonal;
          for(ColIter col=row->begin(); col!=row->end(); ++col) {
            if(row.index()==col.index()) {
              if (*col != zero) {
                diagonal = *col;
                hasDiagonal = true;
              } else {
                  break;
              }
            }else{
              if (*col != zero) {
                isDirichlet = false;
                break;
              }
            }
          }
          if(isDirichlet && hasDiagonal)
            diagonal.solve(x[row.index()], b[row.index()]);
        }
        // The rows above are solved per rank.
        matrices_->parallelInformation().finest()->copyOwnerToAll(x,x);
      }

      if(smoothers_->levels()>0)
        smoothers_->finest()->pre(x,b);


      typedef std::shared_ptr< Range  >  RangePtr ;
      typedef std::shared_ptr< Domain >  DomainPtr;

      if (std::is_same_v<PI, SequentialInformation> && rhs_ && lhs_ && update_
          && rhs_->levels() == matrices_->levels()) {
        // A sequential hierarchy keeps its level vectors from the last application (see post()):
        // every entry of a coarser level is written in apply() before it is read.
        *rhs_->finest() = b;
        *lhs_->finest() = x;
        *update_->finest() = x;
      } else {
      // Hierarchy takes ownership of pointers
      RangePtr copy( new Range(b) );
      rhs_.reset( new Hierarchy<Range,A>(copy) );
      DomainPtr dcopy( new Domain(x) );
      lhs_.reset( new Hierarchy<Domain,A>(dcopy) );
      DomainPtr dcopy2( new Domain(x) );
      update_.reset( new Hierarchy<Domain,A>(dcopy2) );

      matrices_->coarsenVector(*rhs_);
      matrices_->coarsenVector(*lhs_);
      matrices_->coarsenVector(*update_);
      }

      // Preprocess all smoothers
      typedef typename Hierarchy<Smoother,A>::Iterator Iterator;
      typedef typename Hierarchy<Range,A>::Iterator RIterator;
      typedef typename Hierarchy<Domain,A>::Iterator DIterator;
      Iterator coarsest = smoothers_->coarsest();
      Iterator smoother = smoothers_->finest();
      RIterator rhs = rhs_->finest();
      DIterator lhs = lhs_->finest();
      if(smoothers_->levels()>0) {

        assert(lhs_->levels()==rhs_->levels());
        assert(smoothers_->levels()==lhs_->levels() || matrices_->levels()==matrices_->maxlevels());
        assert(smoothers_->levels()+1==lhs_->levels() || matrices_->levels()<matrices_->maxlevels());

        if(smoother!=coarsest)
          for(++smoother, ++lhs, ++rhs; smoother != coarsest; ++smoother, ++lhs, ++rhs)
            smoother->pre(*lhs,*rhs);
        smoother->pre(*lhs,*rhs);
      }


      // The preconditioner might change x and b. So we have to
      // copy the changes to the original vectors.
      x = *lhs_->finest();
      b = *rhs_->finest();

    }
    template<class M, class X, class S, class PI, class A>
    std::size_t AMGCPR<M,X,S,PI,A>::levels()
    {
      return matrices_->levels();
    }
    template<class M, class X, class S, class PI, class A>
    std::size_t AMGCPR<M,X,S,PI,A>::maxlevels()
    {
      return matrices_->maxlevels();
    }

    /** \copydoc Preconditioner::apply */
    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::apply(Domain& v, const Range& d)
    {
      OPM_TIMEBLOCK(apply);
      LevelContext levelContext;

      if(additive) {
        *(rhs_->finest())=d;
        additiveMgc();
        v=*lhs_->finest();
      }else{
        // Init all iterators for the current level
        initIteratorsWithFineLevel(levelContext);


        *levelContext.lhs = v;
        *levelContext.rhs = d;
        *levelContext.update=0;
        levelContext.level=0;

        mgc(levelContext);

        if(postSteps_==0||matrices_->maxlevels()==1)
          levelContext.pinfo->copyOwnerToAll(*levelContext.update, *levelContext.update);

        v=*levelContext.update;
      }

    }

    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::initIteratorsWithFineLevel(LevelContext& levelContext)
    {
      OPM_TIMEBLOCK(initIteratorsWithFineLevel);
      levelContext.smoother = smoothers_->finest();
      levelContext.matrix = matrices_->matrices().finest();
      levelContext.pinfo = matrices_->parallelInformation().finest();
      levelContext.redist =
        matrices_->redistributeInformation().begin();
      levelContext.aggregates = matrices_->aggregatesMaps().begin();
      levelContext.lhs = lhs_->finest();
      levelContext.update = update_->finest();
      levelContext.rhs = rhs_->finest();
    }

    template<class M, class X, class S, class PI, class A>
    bool AMGCPR<M,X,S,PI,A>
    ::moveToCoarseLevel(LevelContext& levelContext)
    {
      OPM_TIMEBLOCK(moveToCoarseLevel);
      bool processNextLevel=true;

      if(levelContext.redist->isSetup()) {
        levelContext.redist->redistribute(static_cast<const Range&>(*levelContext.rhs),
                             levelContext.rhs.getRedistributed());
        processNextLevel = levelContext.rhs.getRedistributed().size()>0;
        if(processNextLevel) {
          //restrict defect to coarse level right hand side.
          typename Hierarchy<Range,A>::Iterator fineRhs = levelContext.rhs++;
          ++levelContext.pinfo;
          Transfer<typename OperatorHierarchy::AggregatesMap::AggregateDescriptor,Range,ParallelInformation>
          ::restrictVector(*(*levelContext.aggregates), *levelContext.rhs,
                           static_cast<const Range&>(fineRhs.getRedistributed()),
                           *levelContext.pinfo);
        }
      }else{
        //restrict defect to coarse level right hand side.
        typename Hierarchy<Range,A>::Iterator fineRhs = levelContext.rhs++;
        ++levelContext.pinfo;
        if constexpr (std::is_same_v<PI, SequentialInformation>) {
          threadedRestrict(levelContext.level, *(*levelContext.aggregates), *levelContext.rhs,
                           static_cast<const Range&>(*fineRhs));
        } else {
        Transfer<typename OperatorHierarchy::AggregatesMap::AggregateDescriptor,Range,ParallelInformation>
        ::restrictVector(*(*levelContext.aggregates),
                         *levelContext.rhs, static_cast<const Range&>(*fineRhs),
                         *levelContext.pinfo);
        }
      }

      if(processNextLevel) {
        // prepare coarse system
        ++levelContext.lhs;
        ++levelContext.update;
        ++levelContext.matrix;
        ++levelContext.level;
        ++levelContext.redist;

        if(levelContext.matrix != matrices_->matrices().coarsest() || matrices_->levels()<matrices_->maxlevels()) {
          // next level is not the globally coarsest one
          ++levelContext.smoother;
          ++levelContext.aggregates;
        }
        // prepare the update on the next level
        *levelContext.update=0;
      }
      return processNextLevel;
    }

    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>
    ::moveToFineLevel(LevelContext& levelContext, bool processNextLevel)
    {
      OPM_TIMEBLOCK(moveToFineLevel);
      if(processNextLevel) {
        if(levelContext.matrix != matrices_->matrices().coarsest() || matrices_->levels()<matrices_->maxlevels()) {
          // previous level is not the globally coarsest one
          --levelContext.smoother;
          --levelContext.aggregates;
        }
        --levelContext.redist;
        --levelContext.level;
        //prolongate and add the correction (update is in coarse left hand side)
        --levelContext.matrix;

        //typename Hierarchy<Domain,A>::Iterator coarseLhs = lhs--;
        --levelContext.lhs;
        --levelContext.pinfo;
      }
      if(levelContext.redist->isSetup()) {
        // Need to redistribute during prolongateVector
        levelContext.lhs.getRedistributed()=0;
        Transfer<typename OperatorHierarchy::AggregatesMap::AggregateDescriptor,Range,ParallelInformation>
        ::prolongateVector(*(*levelContext.aggregates), *levelContext.update, *levelContext.lhs,
                           levelContext.lhs.getRedistributed(),
                           matrices_->getProlongationDampingFactor(),
                           *levelContext.pinfo, *levelContext.redist);
      }else if constexpr (std::is_same_v<PI, SequentialInformation>) {
        threadedProlongate(*(*levelContext.aggregates), *levelContext.update, *levelContext.lhs,
                           matrices_->getProlongationDampingFactor());
      }else{
        *levelContext.lhs=0;
        Transfer<typename OperatorHierarchy::AggregatesMap::AggregateDescriptor,Range,ParallelInformation>
        ::prolongateVector(*(*levelContext.aggregates), *levelContext.update, *levelContext.lhs,
                           matrices_->getProlongationDampingFactor(),
                           *levelContext.pinfo);
      }


      if(processNextLevel) {
        --levelContext.update;
        --levelContext.rhs;
      }

      if constexpr (std::is_same_v<PI, SequentialInformation>) {
        auto& update = *levelContext.update;
        const auto& lhs = *levelContext.lhs;
        const long n = static_cast<long>(update.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long i = 0; i < n; ++i) {
          update[i] += lhs[i];
        }
      } else {
        *levelContext.update += *levelContext.lhs;
      }
    }

    template<class M, class X, class S, class PI, class A>
    bool AMGCPR<M,X,S,PI,A>::usesDirectCoarseLevelSolver() const
    {
      return IsDirectSolver< CoarseSolver>::value;
    }

    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::mgc(LevelContext& levelContext){
      //OPM_TIMEBLOCK(mgc);
      if(levelContext.matrix == matrices_->matrices().coarsest() && levels()==maxlevels()) {
        // Solve directly
        InverseOperatorResult res;
        res.converged=true; // If we do not compute this flag will not get updated
        if(levelContext.redist->isSetup()) {
          levelContext.redist->redistribute(*levelContext.rhs, levelContext.rhs.getRedistributed());
          if(levelContext.rhs.getRedistributed().size()>0) {
            // We are still participating in the computation
            levelContext.pinfo.getRedistributed().copyOwnerToAll(levelContext.rhs.getRedistributed(),
                                                    levelContext.rhs.getRedistributed());
            solver_->apply(levelContext.update.getRedistributed(),
                           levelContext.rhs.getRedistributed(), res);
          }
          levelContext.redist->redistributeBackward(*levelContext.update, levelContext.update.getRedistributed());
          levelContext.pinfo->copyOwnerToAll(*levelContext.update, *levelContext.update);
        }else{
          levelContext.pinfo->copyOwnerToAll(*levelContext.rhs, *levelContext.rhs);
          solver_->apply(*levelContext.update, *levelContext.rhs, res);
        }

        if (!res.converged)
          coarsesolverconverged = false;
      }else{
        // presmoothing
        smoothLevel(levelContext, preSteps_, true);

#ifndef DUNE_AMG_NO_COARSEGRIDCORRECTION
        bool processNextLevel = moveToCoarseLevel(levelContext);

        if(processNextLevel) {
          // next level
          for(std::size_t i=0; i<gamma_; i++) {
            mgc(levelContext);
            // As in Dune's AMG: the coarsest level is solved exactly, so one
            // visit is enough; before another visit of a coarser level the
            // residual there takes out its last post-smoothing correction.
            if (levelContext.matrix == matrices_->matrices().coarsest() && levels()==maxlevels())
              break;
            if (i+1 < gamma_)
              levelContext.matrix->applyscaleadd(-1., *levelContext.lhs, *levelContext.rhs);
          }
        }

        moveToFineLevel(levelContext, processNextLevel);
#else
        *lhs=0;
#endif

        if(levelContext.matrix == matrices_->matrices().finest()) {
          coarsesolverconverged = matrices_->parallelInformation().finest()->communicator().prod(coarsesolverconverged);
          if(!coarsesolverconverged){
            //DUNE_THROW(MathError, "Coarse solver did not converge");
          }
        }
        // postsmoothing
        smoothLevel(levelContext, postSteps_, false);

      }
    }

    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::additiveMgc(){
      OPM_TIMEBLOCK(additiveMgc);
      // restrict residual to all levels
      typename ParallelInformationHierarchy::Iterator pinfo=matrices_->parallelInformation().finest();
      typename Hierarchy<Range,A>::Iterator rhs=rhs_->finest();
      typename Hierarchy<Domain,A>::Iterator lhs = lhs_->finest();
      typename OperatorHierarchy::AggregatesMapList::const_iterator aggregates=matrices_->aggregatesMaps().begin();

      for(typename Hierarchy<Range,A>::Iterator fineRhs=rhs++; fineRhs != rhs_->coarsest(); fineRhs=rhs++, ++aggregates) {
        ++pinfo;
        Transfer<typename OperatorHierarchy::AggregatesMap::AggregateDescriptor,Range,ParallelInformation>
        ::restrictVector(*(*aggregates), *rhs, static_cast<const Range&>(*fineRhs), *pinfo);
      }

      // pinfo is invalid, set to coarsest level
      //pinfo = matrices_->parallelInformation().coarsest
      // calculate correction for all levels
      lhs = lhs_->finest();
      typename Hierarchy<Smoother,A>::Iterator smoother = smoothers_->finest();

      for(rhs=rhs_->finest(); rhs != rhs_->coarsest(); ++lhs, ++rhs, ++smoother) {
        // presmoothing
        *lhs=0;
        smoother->apply(*lhs, *rhs);
      }

      // Coarse level solve
#ifndef DUNE_AMG_NO_COARSEGRIDCORRECTION
      InverseOperatorResult res;
      pinfo->copyOwnerToAll(*rhs, *rhs);
      solver_->apply(*lhs, *rhs, res);

      if(!res.converged)
        DUNE_THROW(MathError, "Coarse solver did not converge");
#else
      *lhs=0;
#endif
      // Prologate and add up corrections from all levels
      --pinfo;
      --aggregates;

      for(typename Hierarchy<Domain,A>::Iterator coarseLhs = lhs--; coarseLhs != lhs_->finest(); coarseLhs = lhs--, --aggregates, --pinfo) {
        Transfer<typename OperatorHierarchy::AggregatesMap::AggregateDescriptor,Range,ParallelInformation>
        ::prolongateVector(*(*aggregates), *coarseLhs, *lhs, 1.0, *pinfo);
      }
    }


    /** \copydoc Preconditioner::post */
    template<class M, class X, class S, class PI, class A>
    void AMGCPR<M,X,S,PI,A>::post([[maybe_unused]] Domain& x)
    {
      OPM_TIMEBLOCK(post);
      // Postprocess all smoothers
      typedef typename Hierarchy<Smoother,A>::Iterator Iterator;
      typedef typename Hierarchy<Domain,A>::Iterator DIterator;
      Iterator coarsest = smoothers_->coarsest();
      Iterator smoother = smoothers_->finest();
      DIterator lhs = lhs_->finest();
      if(smoothers_->levels()>0) {
        if(smoother != coarsest  || matrices_->levels()<matrices_->maxlevels())
          smoother->post(*lhs);
        if(smoother!=coarsest)
          for(++smoother, ++lhs; smoother != coarsest; ++smoother, ++lhs)
            smoother->post(*lhs);
        smoother->post(*lhs);
      }
      if constexpr (!std::is_same_v<PI, SequentialInformation>) {
      //delete &(*lhs_->finest());
      lhs_.reset();
      //delete &(*update_->finest());
      update_.reset();
      //delete &(*rhs_->finest());
      rhs_.reset();
      }
    }

    template<class M, class X, class S, class PI, class A>
    template<class A1>
    void AMGCPR<M,X,S,PI,A>::getCoarsestAggregateNumbers(std::vector<std::size_t,A1>& cont)
    {
      matrices_->getCoarsestAggregatesOnFinest(cont);
    }

  } // end namespace Amg
} // end namespace Dune

#endif
