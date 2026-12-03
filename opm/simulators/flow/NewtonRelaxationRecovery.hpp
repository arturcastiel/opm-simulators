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

#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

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
///            residual norm rose.
/// The convergence test is not touched.
class NewtonRelaxationRecovery
{
public:
    enum class Rule { Off, Reset, Step, Monotone };

    NewtonRelaxationRecovery() = default;

    /// Reads "off" or "<reset|step|mono>:<K>" with K >= 1.
    explicit NewtonRelaxationRecovery(const std::string& spec)
    {
        if (spec == "off") {
            return;
        }
        const auto colon = spec.find(':');
        const auto name = spec.substr(0, colon);
        if (name == "reset") {
            rule_ = Rule::Reset;
        } else if (name == "step") {
            rule_ = Rule::Step;
        } else if (name == "mono") {
            rule_ = Rule::Monotone;
        } else {
            throw std::invalid_argument("Unknown Newton relaxation recovery '" + spec +
                                        "': use off, reset:K, step:K or mono:K");
        }
        const auto count = colon == std::string::npos ? std::string{} : spec.substr(colon + 1);
        if (count.empty() || !std::ranges::all_of(count, [](const char c) { return c >= '0' && c <= '9'; })
            || std::stoi(count) < 1) {
            throw std::invalid_argument("Newton relaxation recovery '" + spec +
                                        "' needs a number of iterations K >= 1");
        }
        iterations_ = std::stoi(count);
    }

    Rule rule() const
    { return rule_; }

    int iterations() const
    { return iterations_; }

    /// Forget the iterations counted in the previous time step.
    void beginTimeStep()
    { quiet_ = 0; }

    /// The relaxation for this Newton update, given the one the oscillation
    /// test left and the residual norms of the iterations so far.
    template <class Scalar>
    Scalar relaxation(const bool oscillating,
                      const Scalar relaxation,
                      const Scalar increment,
                      const std::vector<std::vector<Scalar>>& residualHistory)
    {
        if (rule_ == Rule::Off || oscillating || !(relaxation < 1)) {
            quiet_ = 0;
            return relaxation;
        }

        bool quiet = true;
        if (rule_ == Rule::Monotone) {
            const std::size_t n = residualHistory.size();
            quiet = n >= 2 && std::ranges::equal(residualHistory[n - 1], residualHistory[n - 2],
                                                 std::less_equal<>{});
        }
        quiet_ = quiet ? quiet_ + 1 : 0;
        if (quiet_ < iterations_) {
            return relaxation;
        }

        if (rule_ == Rule::Step) {
            const Scalar raised = relaxation + increment;
            // 1 itself, not a value a rounding away from it: a relaxation of
            // exactly 1 leaves the update untouched.
            return raised < Scalar{1} - Scalar{1e-6} ? raised : Scalar{1};
        }
        return Scalar{1};
    }

private:
    Rule rule_ = Rule::Off;
    int iterations_ = 0;
    int quiet_ = 0;
};

} // namespace Opm

#endif // OPM_NEWTON_RELAXATION_RECOVERY_HEADER_INCLUDED
