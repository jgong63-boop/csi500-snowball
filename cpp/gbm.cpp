#include <cmath>
#include <cstddef>

// The caller owns buffers. Paths use the same day-major normals as Python.
extern "C" void gbm_price(
    const double* z, int paths, int days, int first_call, int call_every, int year,
    double ki, double ko, double coupon, double r, double q, double vol, double* output
) {
    const double dt = 1.0 / year;
    const double drift = (r - q - 0.5 * vol * vol) * dt;
    const double scale = vol * std::sqrt(dt);
    const double log_ki = std::log(ki);
    const double log_ko = std::log(ko);
    for (int path = 0; path < paths; ++path) {
        double log_spot = 0;
        bool knocked = false;
        for (int day = 1; day <= days; ++day) {
            const std::size_t offset = static_cast<std::size_t>(day - 1) * paths + path;
            log_spot += drift + scale * z[offset];
            knocked = knocked || log_spot <= log_ki;
            const bool observation = day == days || (day >= first_call && day % call_every == 0);
            if (observation && log_spot >= log_ko) {
                output[path] = std::exp(-r * dt * day) * (1 + coupon * dt * day);
                break;
            }
            if (day == days) {
                const double cash = knocked ? (log_spot < 0 ? std::exp(log_spot) : 1.0) : 1 + coupon * dt * day;
                output[path] = std::exp(-r * dt * day) * cash;
            }
        }
    }
}
