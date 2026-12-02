// grav9 diagnosis only (not for merging): trace of the flash state per cell and the
// upwind decision per face during time steps shorter than GRAV9_DTMAX seconds.
#ifndef OPM_GRAV9_TRACE_HH
#define OPM_GRAV9_TRACE_HH

#include <cstdio>
#include <cstdlib>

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

} // namespace Opm::grav9

#endif
