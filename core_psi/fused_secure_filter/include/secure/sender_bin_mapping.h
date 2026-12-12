#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace approx_psi::secure::detail {

struct SenderBinMapping {
    std::vector<std::uint64_t> id;
    std::vector<bool> valid;
};

// HISTORICAL regression fixture, no longer used by the two-process production
// path. Preserves the original defect for its explicit counterexample test.
// New code must use the matched payload shares, never this single-ID inverse.
inline SenderBinMapping invertSenderMapping(
    const std::vector<std::array<std::uint64_t, 3>>& mapping,
    const std::vector<std::uint64_t>& ids,
    std::size_t numBins)
{
    SenderBinMapping out;
    out.id.assign(numBins, 0);
    out.valid.assign(numBins, false);
    for (std::size_t row = 0; row < mapping.size(); ++row) {
        if (row >= ids.size()) continue;
        for (std::size_t slot = 0; slot < mapping[row].size(); ++slot) {
            const std::uint64_t bin = mapping[row][slot];
            if (bin >= numBins) continue;
            out.id[bin] = ids[row];
            out.valid[bin] = true;
        }
    }
    return out;
}

} // namespace approx_psi::secure::detail
