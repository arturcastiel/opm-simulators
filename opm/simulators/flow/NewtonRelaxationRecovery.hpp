/*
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

#ifndef OPM_NEWTON_RELAXATION_RECOVERY_HEADER_INCLUDED
#define OPM_NEWTON_RELAXATION_RECOVERY_HEADER_INCLUDED

#include <string>
#include <vector>

namespace Opm::Parameters {

// Whether the Newton relaxation lowered by the update stabilization recovers
// within a time step: off, reset:K, step:K, mono:K or rate:K (NewtonRelaxationRecovery).
struct NewtonRelaxRecovery { static constexpr auto value = "off"; };

} // namespace Opm::Parameters

namespace Opm {

/// Raises the Newton relaxation again once the residual stops oscillating.
///
/// The update stabilization lowers the relaxation by a fixed increment each
/// time the residual oscillates and keeps the lowered value for the rest of
/// the time step, so the tail of the step converges linearly at the rate
/// (1 - relaxation). With a rule other than Off the relaxation recovers:
///   Reset    back to 1 after K iterations without oscillation;
///   Step     raised by the increment in every iteration without oscillation
///            from the K-th on;
///   Monotone back to 1 after K iterations without oscillation in which no
///            residual norm rose;
///   Rate     back to 1 after K iterations without oscillation in which every
///            residual norm fell at least to 1.2 (1 - relaxation) times its
///            previous value. Damped Newton contracts the residual by the
///            factor (1 - relaxation) exactly once the full step converges
///            quadratically, so this rule recovers in the tail of a step and
///            not while the iteration is still far from the solution.
/// The convergence test is not touched.
class NewtonRelaxationRecovery
{
public:
    enum class Rule { Off, Reset, Step, Monotone, Rate };

    NewtonRelaxationRecovery() = default;

    /// Reads "off" or "<reset|step|mono|rate>:<K>" with K >= 1.
    explicit NewtonRelaxationRecovery(const std::string& spec);

    /// The rule given by the run-time parameter NewtonRelaxRecovery.
    static NewtonRelaxationRecovery fromParameters();

    static void registerParameters();

    Rule rule() const
    { return rule_; }

    int iterations() const
    { return iterations_; }

    /// Forget the iterations counted in the previous time step.
    void beginTimeStep()
    { quiet_ = 0; }

    /// The relaxation for this Newton update, given the one the oscillation
    /// test left and the residual norms of the iterations so far. A raised
    /// relaxation is reported to the log when log is true.
    template <class Scalar>
    Scalar relaxation(bool oscillating,
                      Scalar relaxation,
                      Scalar increment,
                      const std::vector<std::vector<Scalar>>& residualHistory,
                      bool log);

private:
    Rule rule_ = Rule::Off;
    int iterations_ = 0;
    int quiet_ = 0;
};

} // namespace Opm

#endif // OPM_NEWTON_RELAXATION_RECOVERY_HEADER_INCLUDED
