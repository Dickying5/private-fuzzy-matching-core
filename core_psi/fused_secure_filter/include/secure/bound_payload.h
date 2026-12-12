#pragma once

#include "types.h"
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>

namespace approx_psi::secure {

// Canonical wire payload: little-endian uint64 local ID, followed by packed
// vector bits (least-significant bit first). No plaintext decode is performed
// on either party's RsCpsi output share; only EMP combines those shares.
inline std::size_t boundPayloadBytes(std::size_t length) {
    if (length == 0 || length > std::numeric_limits<std::size_t>::max() - 7)
        throw std::invalid_argument("invalid bound payload vector length");
    return 8 + (length + 7) / 8;
}

inline std::uint64_t parseLocalId(const std::string& text) {
    std::uint64_t id = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), id);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("local ID must be a complete unsigned decimal integer");
    return id;
}

inline std::string encodeBoundPayload(const Element& element, std::size_t length) {
    if (element.bits.size() != length)
        throw std::invalid_argument("payload vector length mismatch");
    std::string payload(boundPayloadBytes(length), '\0');
    const auto id = static_cast<std::uint64_t>(element.id);
    for (std::size_t b = 0; b < 8; ++b)
        payload[b] = static_cast<char>((id >> (8 * b)) & 255);
    for (std::size_t j = 0; j < length; ++j) {
        if (element.bits[j] > 1) throw std::invalid_argument("payload vector is not binary");
        payload[8 + j / 8] = static_cast<char>(
            static_cast<unsigned char>(payload[8 + j / 8]) | (element.bits[j] << (j % 8)));
    }
    return payload;
}

inline bool payloadShareBit(const std::string& share, std::size_t index) {
    if (index / 8 >= share.size()) throw std::out_of_range("payload share bit out of range");
    return (static_cast<unsigned char>(share[index / 8]) >> (index % 8)) & 1u;
}

} // namespace approx_psi::secure
