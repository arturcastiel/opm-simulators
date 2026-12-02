// grav9 diagnosis only (not for merging): trace of the flash state per cell and the
// upwind decision per face during time steps shorter than GRAV9_DTMAX seconds.
#ifndef OPM_GRAV9_TRACE_HH
#define OPM_GRAV9_TRACE_HH

#include <cstdio>
#include <cstdlib>
#include <set>
#include <sstream>
#include <string>

namespace Opm::grav9 {

inline bool& traceOn()
{
    static bool on = false;
    return on;
}

inline int& iteration()
{
    static int it = 0;
    return it;
}

inline double dtMax()
{
    static const double v = std::getenv("GRAV9_DTMAX") ? std::atof(std::getenv("GRAV9_DTMAX")) : -1.0;
    return v;
}

// hot10 diagnosis: the cells to trace in detail (HOT10_CELLS=a,b,c; HOT10_ALLCELLS=1 for all)
// and the residual threshold of the per-cell residual lines (HOT10_RESMIN, default 0).
inline bool cellSelected(unsigned cell)
{
    static const std::set<unsigned> cells = [] {
        std::set<unsigned> s;
        if (const char* e = std::getenv("HOT10_CELLS")) {
            std::stringstream in(e);
            std::string tok;
            while (std::getline(in, tok, ',')) {
                if (!tok.empty()) {
                    s.insert(static_cast<unsigned>(std::stoul(tok)));
                }
            }
        }
        return s;
    }();
    static const bool all = std::getenv("HOT10_ALLCELLS") != nullptr;
    return all || cells.count(cell) > 0;
}

inline double resMin()
{
    static const double v = std::getenv("HOT10_RESMIN") ? std::atof(std::getenv("HOT10_RESMIN")) : 0.0;
    return v;
}

} // namespace Opm::grav9

#endif
