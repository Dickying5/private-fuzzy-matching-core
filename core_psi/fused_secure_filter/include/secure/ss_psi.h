#pragma once

#include "secure/common/secure_types.h"
#include "secure/emp/emp_context.h"

#ifdef APPROX_PSI_HAS_VOLEPSI
#include "coproto/Socket/Socket.h"
#else
namespace coproto { class Socket; }
#endif

#include <cstdint>
#include <string>
#include <vector>

namespace approx_psi::secure {

// Local view of one RsCpsi output bin.
//
// IMPORTANT: in the two-process secure path this structure contains ONLY local
// information.  In particular, peer_id is never filled and the peer's flag share
// is never exchanged.  flag_share is fed directly into EMP, where the real hit
// bit is reconstructed as flag_A XOR flag_B.
struct PSIPayloadShare
{
    std::uint64_t bin = 0;
    std::uint64_t my_id = 0;
    std::uint64_t peer_id = 0; // single-process/debug path only

    // Two-process path: local_valid/my_id describe ONLY receiver mapping.
    // The sender must not infer a matched ID from its many-to-one hash bins.
    bool local_valid = false;
    std::uint8_t flag_share = 0;

    // This party's XOR share of the ACTUAL matched sender's ID + vector.
    // Meaningless on a non-hit; combined only inside the gated EMP circuit.
    std::string local_payload_share;

    // Kept for the single-process/debug backend and for inspecting RsCpsi output.
    // The end-to-end two-process pipeline does not open or exchange these fields.
    std::string sender_payload_share;
    std::string receiver_payload_share;
};

class SSPSI
{
public:
    SSPSI();
    explicit SSPSI(EMPContext* context);
    ~SSPSI();

    void setContext(EMPContext* context);

    std::vector<PSIPayloadShare>
    run(
        const std::vector<std::pair<std::string, std::string>>& sender_input,
        const std::vector<std::pair<std::string, std::string>>& receiver_input
    );

    // Two-process entry points. Each party supplies only its own projected set.
    // They return ALL RsCpsi output bins in ascending bin order.  No hit bit,
    // peer id, or peer vector is opened here.  Each returned row contains this
    // party's flag/payload share, plus receiver-only local mapping.
    // Sender values are fixed-width binary encodedBoundPayload values;
    // receiver values are strict decimal local IDs. payload_bytes is public.
    //
    // Legacy public round seed parameter retained for call-site compatibility.
    // It must NOT seed RsCpsi's private PRNG: each party uses fresh private
    // randomness, and RsCpsi exchanges its own cuckoo seed over psi_sock.
    std::vector<PSIPayloadShare>
    run_as_sender(
        const std::vector<std::pair<std::string, std::string>>& my_input,
        coproto::Socket& psi_sock,
        std::uint64_t seed,
        std::size_t payload_bytes
    );

    std::vector<PSIPayloadShare>
    run_as_receiver(
        const std::vector<std::pair<std::string, std::string>>& my_input,
        coproto::Socket& psi_sock,
        std::uint64_t seed,
        std::size_t payload_bytes
    );

private:
    EMPContext* context_;
};

std::vector<PSIPayloadShare> ss_psi_volepsi_run(
    const std::vector<std::pair<std::string, std::string>>& sender_input,
    const std::vector<std::pair<std::string, std::string>>& receiver_input
);

std::vector<PSIPayloadShare> ss_psi_volepsi_run_sender(
    const std::vector<std::pair<std::string, std::string>>& my_input,
    coproto::Socket& psi_sock,
    std::uint64_t seed,
    std::size_t payload_bytes
);

std::vector<PSIPayloadShare> ss_psi_volepsi_run_receiver(
    const std::vector<std::pair<std::string, std::string>>& my_input,
    coproto::Socket& psi_sock,
    std::uint64_t seed,
    std::size_t payload_bytes
);

} // namespace approx_psi::secure
