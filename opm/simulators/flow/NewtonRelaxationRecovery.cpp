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

#include <config.h>
#include <opm/simulators/flow/NewtonRelaxationRecovery.hpp>

#include <opm/common/OpmLog/OpmLog.hpp>

#include <opm/models/utils/parametersystem.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>

namespace {

// How close to the damped rate (1 - relaxation) the contraction of every
// residual norm must be for the Rate rule.
constexpr double rateFactor = 1.2;

} // Anonymous namespace

namespace Opm {

NewtonRelaxationRecovery::NewtonRelaxationRecovery(const std::string& spec)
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
    } else if (name == "rate") {
        rule_ = Rule::Rate;
    } else {
        throw std::invalid_argument("Unknown Newton relaxation recovery '" + spec +
                                    "': use off, reset:K, step:K, mono:K or rate:K");
    }
    const auto count = colon == std::string::npos ? std::string{} : spec.substr(colon + 1);
    if (count.empty() || !std::ranges::all_of(count, [](const char c) { return c >= '0' && c <= '9'; })
        || std::stoi(count) < 1) {
        throw std::invalid_argument("Newton relaxation recovery '" + spec +
                                    "' needs a number of iterations K >= 1");
    }
    iterations_ = std::stoi(count);
}

NewtonRelaxationRecovery
NewtonRelaxationRecovery::fromParameters()
{
    return NewtonRelaxationRecovery{Parameters::Get<Parameters::NewtonRelaxRecovery>()};
}

void NewtonRelaxationRecovery::registerParameters()
{
    Parameters::Register<Parameters::NewtonRelaxRecovery>
        ("Whether the Newton relaxation lowered by the update stabilization "
         "recovers within a time step: off (it stays for the rest of the step), "
         "reset:K (back to 1 after K iterations without oscillation), step:K "
         "(raised by the relaxation increment in every such iteration from the "
         "K-th on), mono:K (back to 1 after K such iterations in which no "
         "residual norm rose) or rate:K (back to 1 after K such iterations in "
         "which every residual norm fell at least to 1.2 (1 - relaxation) times "
         "its previous value, the rate of damped Newton near the solution)");
}

template <class Scalar>
Scalar NewtonRelaxationRecovery::
relaxation(const bool oscillating,
           const Scalar relaxation,
           const Scalar increment,
           const std::vector<std::vector<Scalar>>& residualHistory,
           const bool log)
{
    if (rule_ == Rule::Off || oscillating || !(relaxation < 1)) {
        quiet_ = 0;
        return relaxation;
    }

    bool quiet = true;
    const std::size_t n = residualHistory.size();
    if (rule_ == Rule::Monotone) {
        quiet = n >= 2 && std::ranges::equal(residualHistory[n - 1], residualHistory[n - 2],
                                             std::less_equal<>{});
    } else if (rule_ == Rule::Rate) {
        const Scalar factor = static_cast<Scalar>(rateFactor) * (1 - relaxation);
        quiet = n >= 2 && std::ranges::equal(residualHistory[n - 1], residualHistory[n - 2],
                                             [factor](const Scalar now, const Scalar before)
                                             { return now <= factor * before; });
    }
    quiet_ = quiet ? quiet_ + 1 : 0;
    if (quiet_ < iterations_) {
        return relaxation;
    }

    Scalar raised{1};
    if (rule_ == Rule::Step) {
        // 1 itself, not a value a rounding away from it: a relaxation of
        // exactly 1 leaves the update untouched.
        raised = relaxation + increment < Scalar{1} - Scalar{1e-6} ? relaxation + increment : Scalar{1};
    }
    if (log) {
        OpmLog::info("    No oscillation any more: Relaxation set to " + std::to_string(raised));
    }
    return raised;
}

template double NewtonRelaxationRecovery::relaxation(bool, double, double,
                                                     const std::vector<std::vector<double>>&, bool);

#if FLOW_INSTANTIATE_FLOAT
template float NewtonRelaxationRecovery::relaxation(bool, float, float,
                                                    const std::vector<std::vector<float>>&, bool);
#endif

} // namespace Opm
