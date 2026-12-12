#include "secure/secure_approx_psi.h"

#include "projection.h"
#include "hamming.h"
#include "secure/bound_payload.h"

#ifdef APPROX_PSI_HAS_EMP
#include <emp-tool/runtime/io/net_io_channel.h>
#include "secure/ss_ham_vmult_impl.h"
#include "secure/secure_filter_impl.h"
#include "secure/hamming_threshold.h"
#include <emp-sh2pc/emp-sh2pc.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace approx_psi {
namespace secure {

namespace {

std::unordered_map<std::size_t, const Element*>
indexById(const std::vector<Element>& elements)
{
    std::unordered_map<std::size_t, const Element*> index;
    index.reserve(elements.size());
    for (const auto& element : elements) {
        index.emplace(element.id, &element);
    }
    return index;
}

std::uint64_t roundSeed(std::uint64_t base, std::size_t round)
{
    return base * 1000003ull + round;
}

std::vector<std::pair<std::string, std::string>>
buildSecureInput(
    const std::vector<Element>& elements,
    const BitIndex& projection,
    std::mt19937_64& rng,
    bool sender,
    std::size_t length)
{
    auto projected = projectSetWithRandomRepresentative(elements, projection, rng);

    std::vector<std::pair<std::string, std::string>> input;
    input.reserve(projected.size());
    for (const auto& item : projected) {
        input.push_back({item.first, sender ? encodeBoundPayload(item.second.original, length)
                                           : std::to_string(item.second.original.id)});
    }

    std::sort(input.begin(), input.end(),
        [](const auto& x, const auto& y) { return x.first < y.first; });
    return input;
}

static const char* diagTag(bool am_alice)
{
    return am_alice ? "alice" : "bob";
}

} // namespace

SecureApproxPSI::SecureApproxPSI(
    ApproxPSIConfig config,
    SSPSI& ssPsi,
    SSHamming& ssHam,
    SSVMult& ssVMult)
    : config_(config), ssPsi_(ssPsi), ssHam_(ssHam), ssVMult_(ssVMult)
{
}

// -----------------------------------------------------------------------------
// Single-process fallback/debug path.  Kept to preserve the existing unit tests.
// This is NOT the end-to-end secure protocol.
// -----------------------------------------------------------------------------
ExperimentResult SecureApproxPSI::run(
    const std::vector<Element>& A,
    const std::vector<Element>& B)
{
    ExperimentResult result;
    const auto& params = config_.parameters;
    const std::size_t d = params.d;

    auto aIndex = indexById(A);
    auto bIndex = indexById(B);
    std::set<std::pair<std::size_t, std::size_t>> seen;
    std::mt19937_64 rng(config_.seed);

    for (std::size_t round = 0; round < params.k; ++round) {
        auto projection = sampleProjection(params.length, params.p, rng);
        auto Aproj = projectSetWithRandomRepresentative(A, projection, rng);
        auto Bproj = projectSetWithRandomRepresentative(B, projection, rng);

        std::vector<std::pair<std::string, std::string>> secureInputA;
        std::vector<std::pair<std::string, std::string>> secureInputB;
        for (auto& item : Aproj) {
            secureInputA.push_back({item.first, std::to_string(item.second.original.id)});
        }
        for (auto& item : Bproj) {
            secureInputB.push_back({item.first, std::to_string(item.second.original.id)});
        }

        auto candidates = ssPsi_.run(secureInputA, secureInputB);
        result.stats.projection_intersections += candidates.size();

        for (const auto& candidate : candidates) {
            const std::size_t a_id = static_cast<std::size_t>(candidate.my_id);
            const std::size_t b_id = static_cast<std::size_t>(candidate.peer_id);
            auto aIt = aIndex.find(a_id);
            auto bIt = bIndex.find(b_id);
            if (aIt == aIndex.end() || bIt == bIndex.end()) continue;

            VerifyShare share = secureVerify(*aIt->second, *bIt->second, round);
            result.stats.hamming_checks++;

            const bool accepted = (share.c_my_share != 0);
            std::size_t dist = d + 1;
            if (accepted) {
                std::size_t count = 0;
                for (std::uint8_t bit : share.masked_my_share) {
                    if (bit) ++count;
                }
                dist = count;
            }

            if (dist <= d && seen.insert({a_id, b_id}).second) {
                result.matches.push_back(PairMatch{a_id, b_id, dist, round});
            }
        }
    }

    result.stats.rounds = params.k;
    return result;
}

// -----------------------------------------------------------------------------
// End-to-end two-process secure composition.
// -----------------------------------------------------------------------------
namespace {

#if defined(APPROX_PSI_HAS_EMP) && defined(APPROX_PSI_HAS_VOLEPSI)
void run_round_secure(
    SecureApproxPSI& self,
    const std::vector<Element>& local,
    coproto::Socket& psi_sock,
    bool am_alice,
    std::size_t round,
    SSPSI& ssPsi,
    const ApproxPSIConfig& config,
    ExperimentResult& result,
    std::set<std::size_t>& seen_local)
{
    const auto& params = config.parameters;

    std::cerr << "[" << diagTag(am_alice) << "-round " << round
              << "] enter, local_size=" << local.size() << std::endl;

    const auto projection_start = std::chrono::steady_clock::now();
    std::mt19937_64 rng(roundSeed(config.seed, round));
    auto projection = sampleProjection(params.length, params.p, rng);
    result.stats.total_projection_coordinates += projection.size();

    std::mt19937_64 projRng(roundSeed(config.seed, round));
    auto secureInput = buildSecureInput(local, projection, projRng, am_alice, params.length);

    const auto projection_end = std::chrono::steady_clock::now();
    std::cerr << "[" << diagTag(am_alice) << "-round " << round
              << "] RsCpsi start" << std::endl;

    const auto psi_start = std::chrono::steady_clock::now();
    const std::size_t psi_sent0 = psi_sock.bytesSent();
    const std::size_t psi_recv0 = psi_sock.bytesReceived();
    auto bins = am_alice
        ? ssPsi.run_as_sender(secureInput, psi_sock, roundSeed(config.seed, round), boundPayloadBytes(params.length))
        : ssPsi.run_as_receiver(secureInput, psi_sock, roundSeed(config.seed, round), boundPayloadBytes(params.length));
    const std::uint64_t localBinCount = bins.size();
    std::uint64_t remoteBinCount = 0;
    if (am_alice) {
        coproto::sync_wait(psi_sock.send(coproto::copy(localBinCount)));
        coproto::sync_wait(psi_sock.recv(remoteBinCount));
    } else {
        coproto::sync_wait(psi_sock.recv(remoteBinCount));
        coproto::sync_wait(psi_sock.send(coproto::copy(localBinCount)));
    }
    coproto::sync_wait(psi_sock.flush());
    if (localBinCount != remoteBinCount) throw std::runtime_error("bound PSI bin counts disagree");
    result.stats.psi_bytes_sent += psi_sock.bytesSent() - psi_sent0;
    result.stats.psi_bytes_received += psi_sock.bytesReceived() - psi_recv0;

    const auto psi_end = std::chrono::steady_clock::now();
    std::sort(bins.begin(), bins.end(),
        [](const PSIPayloadShare& x, const PSIPayloadShare& y) {
            return x.bin < y.bin;
        });

    std::cerr << "[" << diagTag(am_alice) << "-round " << round
              << "] RsCpsi done, secure_bins=" << bins.size() << std::endl;

    std::size_t numLocalValid = 0;
    for (const auto& bin : bins) {
        if (bin.local_valid) ++numLocalValid;
    }

    std::cerr << "[" << diagTag(am_alice) << "-round " << round
              << "] psi sizes: my_input=" << secureInput.size()
              << ", bins=" << bins.size()
              << ", local_valid=" << numLocalValid << std::endl;

    auto localIndex = indexById(local);

    // No data-dependent skipping: ALL PSI bins are evaluated securely.
    std::vector<Element> batch_elements;
    batch_elements.reserve(bins.size());
    for (const auto& bin : bins) {
        bool valid = !am_alice && bin.local_valid;
        Element e;
        if (valid) {
            const auto it = localIndex.find(static_cast<std::size_t>(bin.my_id));
            if (it == localIndex.end()) throw std::runtime_error("receiver bin refers to an unknown local ID");
            else e = *it->second;
        }
        if (!valid) {
            e.id = static_cast<std::size_t>(bin.my_id);
            e.bits.assign(params.length, 0);
        }
        batch_elements.push_back(std::move(e));
    }

    // Batch ALL local inputs, then compute ALL circuits, then open only the
    // final membership bits. The EMP session was created once in main.
    //
    // Projection coordinates are public and equal on both sides of every PSI
    // hit, so they cannot contribute to the distance and are not compared.
    // APPROX_PSI_COMPARE_ALL is a diagnostic switch: it disables the
    // projected-coordinate skip so the masked and full comparisons can be
    // A/B-compared on identical inputs.
    static const bool compare_all = std::getenv("APPROX_PSI_COMPARE_ALL") != nullptr;
    std::vector<std::uint8_t> compare_mask(params.length, 1);
    if (!compare_all) {
        for (const std::size_t index : projection) {
            if (index < compare_mask.size()) compare_mask[index] = 0;
        }
    }
    const std::size_t compared_bits =
        static_cast<std::size_t>(std::count(compare_mask.begin(), compare_mask.end(),
                                            std::uint8_t{1}));

    auto* emp_io = self.empContext() ? self.empContext()->io() : nullptr;
    const std::uint64_t emp_sent0 = emp_io ? emp_io->send_counter : 0;
    const std::uint64_t emp_recv0 = emp_io ? emp_io->recv_counter : 0;
    const auto secure_start = std::chrono::steady_clock::now();
    const auto keeps = self.secureFilterBoundBatch(bins, batch_elements, compare_mask);
    const auto secure_end = std::chrono::steady_clock::now();
    if (emp_io) {
        result.stats.emp_bytes_sent += static_cast<std::size_t>(emp_io->send_counter - emp_sent0);
        result.stats.emp_bytes_received += static_cast<std::size_t>(emp_io->recv_counter - emp_recv0);
    }
    result.stats.hamming_checks += bins.size();
    const std::size_t hidden = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < keeps.size(); ++i) {
        if (keeps[i].matched && seen_local.insert(keeps[i].local_id).second) {
            if (!localIndex.count(keeps[i].local_id))
                throw std::runtime_error("matched local ID not in owner's input");
            if (am_alice) {
                result.matches.push_back(PairMatch{keeps[i].local_id, hidden, hidden, round});
            } else {
                result.matches.push_back(PairMatch{hidden, keeps[i].local_id, hidden, round});
            }
        }
    }
    std::cerr << "STAGE_TIMING party=" << diagTag(am_alice)
              << " round=" << round
              << " projection_ms=" << std::chrono::duration<double, std::milli>(projection_end-projection_start).count()
              << " psi_ms=" << std::chrono::duration<double, std::milli>(psi_end-psi_start).count()
              << " emp_batch_ms=" << std::chrono::duration<double, std::milli>(secure_end-secure_start).count()
              << " bins=" << bins.size()
              << " compared_bits=" << compared_bits << "\n";
    std::cerr << "[" << diagTag(am_alice) << "-round " << round
              << "] batch_emp_ms=" << std::fixed << std::setprecision(3)
              << std::chrono::duration<double, std::milli>(secure_end-secure_start).count()
              << " batch_bins=" << bins.size() << std::endl;

    std::cerr << "[" << diagTag(am_alice) << "-round " << round
              << "] secureFilterBin done" << std::endl;
    std::cerr << "[" << diagTag(am_alice) << "-round " << round
              << "] done, matches=" << result.matches.size() << std::endl;

    // EMP NetIO requires flush() at the end of any protocol step that ends
    // in sends, before blocking on a different channel.  Without this, the
    // sender's last bytes stay in the 32 KiB send buffer, the receiver waits
    // for them, and the next RsCpsi handshake on psi_sock desynchronizes.
    // This was the actual cause of the round-0/bin-54 hang.
    {
        auto* ctx = self.empContext();
        if (ctx != nullptr && ctx->io() != nullptr) {
            ctx->io()->flush();
        }
    }
}

ExperimentResult run_two_party(
    SecureApproxPSI& self,
    const std::vector<Element>& local,
    coproto::Socket& psi_sock,
    bool am_alice,
    SSPSI& ssPsi,
    const ApproxPSIConfig& config)
{
    ExperimentResult result;
    std::set<std::size_t> seen_local;

    // Public shape agreement prevents differing circuit/input schedules. Only
    // well-formedness is public; vectors/IDs/PSI hits remain private.
    const auto& params = config.parameters;
    bool valid = params.length > 0 && params.d <= params.length && params.k > 0
        && std::isfinite(params.p) && params.p >= 0 && params.p <= 1;
    std::set<std::size_t> ids;
    for (const auto& element : local) {
        valid = valid && ids.insert(element.id).second && element.bits.size() == params.length;
        for (auto bit : element.bits) valid = valid && bit <= 1;
    }
    std::uint64_t pBits = 0;
    static_assert(sizeof(pBits) == sizeof(params.p));
    std::memcpy(&pBits, &params.p, sizeof(pBits));
    const std::array<std::uint64_t, 7> own = {
        2, params.length, params.d, params.k, config.seed, pBits, valid ? 1u : 0u};
    std::array<std::uint64_t, 7> peer{};
    const auto sent0 = psi_sock.bytesSent(), recv0 = psi_sock.bytesReceived();
    if (am_alice) {
        coproto::sync_wait(psi_sock.send(coproto::copy(own)));
        coproto::sync_wait(psi_sock.recv(peer));
    } else {
        coproto::sync_wait(psi_sock.recv(peer));
        coproto::sync_wait(psi_sock.send(coproto::copy(own)));
    }
    coproto::sync_wait(psi_sock.flush());
    result.stats.psi_bytes_sent += psi_sock.bytesSent() - sent0;
    result.stats.psi_bytes_received += psi_sock.bytesReceived() - recv0;
    if (!valid || !peer.back() || !std::equal(own.begin(), own.end()-1, peer.begin()))
        throw std::invalid_argument("bound protocol public configuration/input mismatch");

    // Diagnostic: surface k so we can tell a last-round teardown failure from a
    // mid-run one.
    std::cerr << "[" << diagTag(am_alice) << "] starting rounds, k="
              << config.parameters.k << ", p=" << config.parameters.p
              << std::endl;

    for (std::size_t round = 0; round < config.parameters.k; ++round) {
        if (round > 0) {
            std::cerr << "[" << diagTag(am_alice) << "] between round "
                      << (round - 1) << " and " << round << std::endl;
        }
        run_round_secure(
            self, local, psi_sock, am_alice, round,
            ssPsi, config, result, seen_local);

        std::cerr << "[" << diagTag(am_alice) << "] round " << round << "/"
                  << config.parameters.k << " done" << std::endl;
    }

    result.stats.rounds = config.parameters.k;
    return result;
}
#endif

} // namespace

ExperimentResult SecureApproxPSI::run_alice(
    const std::vector<Element>& A,
    coproto::Socket& psi_sock)
{
#if defined(APPROX_PSI_HAS_EMP) && defined(APPROX_PSI_HAS_VOLEPSI)
    return run_two_party(*this, A, psi_sock, true, ssPsi_, config_);
#else
    (void)A;
    (void)psi_sock;
    throw std::runtime_error("run_alice requires both EMP and volePSI support");
#endif
}

ExperimentResult SecureApproxPSI::run_bob(
    const std::vector<Element>& B,
    coproto::Socket& psi_sock)
{
#if defined(APPROX_PSI_HAS_EMP) && defined(APPROX_PSI_HAS_VOLEPSI)
    return run_two_party(*this, B, psi_sock, false, ssPsi_, config_);
#else
    (void)B;
    (void)psi_sock;
    throw std::runtime_error("run_bob requires both EMP and volePSI support");
#endif
}

EMPContext* SecureApproxPSI::empContext() const
{
    return ssHam_.context();
}

SecureFilterResult SecureApproxPSI::secureFilterBin(
    const Element& local_element,
    bool local_valid,
    std::uint8_t local_flag_share)
{
#ifdef APPROX_PSI_HAS_EMP
    using namespace emp;
    using Ctx = SH2PCSession::ctx_t;
    using B = Bit_T<Ctx>;

    auto* context = ssHam_.context();
    auto* sess = context ? context->session() : nullptr;
    if (sess == nullptr) {
        throw std::runtime_error("secureFilterBin requires an active EMP session");
    }

    const bool am_alice = (context->role() == Role::ALICE);
    const std::size_t length = config_.parameters.length;

    // Each party contributes only its local RsCpsi flag share.
    B flag_a = sess->input<B>(
        ALICE, am_alice ? (local_flag_share != 0) : false);
    B flag_b = sess->input<B>(
        BOB, !am_alice ? (local_flag_share != 0) : false);

    // Mapping validity stays private as well.  This prevents empty/padded bins
    // from accidentally matching the all-zero vector.
    B valid_a = sess->input<B>(ALICE, am_alice ? local_valid : false);
    B valid_b = sess->input<B>(BOB, !am_alice ? local_valid : false);

    std::vector<B> a_wires;
    std::vector<B> b_wires;
    a_wires.reserve(length);
    b_wires.reserve(length);

    for (std::size_t i = 0; i < length; ++i) {
        const bool local_bit =
            local_valid && i < local_element.bits.size() &&
            ((local_element.bits[i] & 1u) != 0);

        B a = sess->input<B>(ALICE, am_alice ? local_bit : false);
        B b = sess->input<B>(BOB, !am_alice ? local_bit : false);
        a_wires.push_back(a);
        b_wires.push_back(b);
    }

    auto wires = secure_filter_impl<Ctx>(
        flag_a, flag_b, valid_a, valid_b,
        a_wires, b_wires, config_.parameters.d);

    // The final membership bit is legitimate output to both parties.  Revealing
    // it does NOT reveal whether failure came from PSI non-hit or Hamming reject.
    auto keep_to_alice = sess->reveal(wires.keep, ALICE);
    auto keep_to_bob = sess->reveal(wires.keep, BOB);

    const bool matched = am_alice
        ? (keep_to_alice.has_value() && *keep_to_alice)
        : (keep_to_bob.has_value() && *keep_to_bob);

    // F_ssVMult output: open only each party's own masked payload.
    std::vector<std::uint8_t> masked_local(length, 0);
    for (std::size_t i = 0; i < length; ++i) {
        auto out_a = sess->reveal(wires.masked_a[i], ALICE);
        auto out_b = sess->reveal(wires.masked_b[i], BOB);

        if (am_alice) {
            masked_local[i] =
                (out_a.has_value() && *out_a) ? std::uint8_t{1} : std::uint8_t{0};
        } else {
            masked_local[i] =
                (out_b.has_value() && *out_b) ? std::uint8_t{1} : std::uint8_t{0};
        }
    }

    // Internal consistency check: if the final bit is one, the owner-only
    // F_ssVMult output must equal that owner's original vector.
    if (matched && local_valid) {
        for (std::size_t i = 0; i < length; ++i) {
            const std::uint8_t expected =
                (i < local_element.bits.size())
                    ? static_cast<std::uint8_t>(local_element.bits[i] & 1u)
                    : std::uint8_t{0};
            if (masked_local[i] != expected) {
                throw std::runtime_error(
                    "secureFilterBin: owner masked payload mismatch");
            }
        }
    }

    return SecureFilterResult{matched, std::move(masked_local)};
#else
    (void)local_element;
    (void)local_valid;
    (void)local_flag_share;
    throw std::runtime_error("secureFilterBin built without EMP support");
#endif
}

// Legacy direct-vector circuit. The actual RsCpsi composition below uses
// secureFilterBoundBatch instead; never feed a guessed sender-bin vector here.
std::vector<bool> SecureApproxPSI::secureFilterBatch(
    const std::vector<Element>& local_elements,
    const std::vector<bool>& local_valid,
    const std::vector<std::uint8_t>& local_flag_shares,
    const std::vector<std::uint8_t>& compare_mask)
{
#ifdef APPROX_PSI_HAS_EMP
    using namespace emp;
    using Ctx = SH2PCSession::ctx_t;
    using B = Bit_T<Ctx>;
    const std::size_t m = local_elements.size();
    if (local_valid.size() != m || local_flag_shares.size() != m)
        throw std::invalid_argument("secureFilterBatch: unequal bin counts");
    const auto ell = config_.parameters.length;
    if (ell == 0)
        throw std::invalid_argument("secureFilterBatch: ell must be positive");
    if (!compare_mask.empty() && compare_mask.size() != ell)
        throw std::invalid_argument("secureFilterBatch: compare_mask length != ell");
    auto* context = ssHam_.context();
    auto* sess = context ? context->session() : nullptr;
    if (!sess) throw std::runtime_error("secureFilterBatch: EMP session missing");
    const bool alice = (context->role() == Role::ALICE);

    // Public list of coordinates that must actually be compared.  The skipped
    // ones are projection coordinates; a PSI hit means both sides agree there,
    // so those XOR bits are zero for every accepted pair.
    std::vector<std::size_t> coords;
    coords.reserve(ell);
    for (std::size_t j = 0; j < ell; ++j) {
        if (compare_mask.empty() || compare_mask[j] != 0) coords.push_back(j);
    }
    const std::size_t nbits = coords.size();
    const std::size_t gate_bits = nbits;

    std::vector<B> flag_a, flag_b, valid_a, valid_b;
    std::vector<std::vector<B>> wire_a(m), wire_b(m);
    flag_a.reserve(m); flag_b.reserve(m);
    valid_a.reserve(m); valid_b.reserve(m);
    // Phase 1: construct the entire batch of PRIVATE input wires.
    for (std::size_t i = 0; i < m; ++i) {
        flag_a.push_back(sess->input<B>(ALICE, alice && local_flag_shares[i] != 0));
        flag_b.push_back(sess->input<B>(BOB, !alice && local_flag_shares[i] != 0));
        valid_a.push_back(sess->input<B>(ALICE, alice && local_valid[i]));
        valid_b.push_back(sess->input<B>(BOB, !alice && local_valid[i]));
        wire_a[i].reserve(gate_bits); wire_b[i].reserve(gate_bits);
        for (const std::size_t j : coords) {
            const bool bit = local_valid[i] && j < local_elements[i].bits.size() &&
                             (local_elements[i].bits[j] & 1u);
            wire_a[i].push_back(sess->input<B>(ALICE, alice && bit));
            wire_b[i].push_back(sess->input<B>(BOB, !alice && bit));
        }
    }

    // Phase 2: compute all Hamming predicates and final masked membership bits.
    // The masked *local* vector is derivable from the final membership and its
    // own original input, so opening 2*ell extra bits per bin is unnecessary.
    std::vector<B> keep_wires;
    keep_wires.reserve(m);
    for (std::size_t i = 0; i < m; ++i) {
        std::vector<B> diff;
        diff.reserve(gate_bits);
        for (std::size_t j = 0; j < gate_bits; ++j) {
            diff.push_back(wire_a[i][j] ^ wire_b[i][j]);
        }
        const B ham_ok = gate_bits == 0
            ? B::constant(sess->ctx(), true)   // no compared coordinate => distance 0
            : hamming_leq_small<Ctx>(diff, config_.parameters.d);
        const B keep = (flag_a[i] ^ flag_b[i]) & valid_a[i] & valid_b[i] & ham_ok;
        keep_wires.push_back(keep);
    }

    // Phase 3: only authorized FINAL membership is opened; never reveal hit,
    // distance, validity, or the peer's original vector.
    std::vector<bool> matched(m, false);
    for (std::size_t i = 0; i < m; ++i) {
        const auto a = sess->reveal(keep_wires[i], ALICE);
        const auto b = sess->reveal(keep_wires[i], BOB);
        matched[i] = alice ? (a.has_value() && *a) : (b.has_value() && *b);
    }
    context->flush();
    return matched;
#else
    (void)local_elements; (void)local_valid; (void)local_flag_shares;
    (void)compare_mask;
    throw std::runtime_error("secureFilterBatch built without EMP support");
#endif
}

std::vector<BoundFilterResult> SecureApproxPSI::secureFilterBoundBatch(
    const std::vector<PSIPayloadShare>& bins,
    const std::vector<Element>& receiver_elements,
    const std::vector<std::uint8_t>& compare_mask)
{
#ifdef APPROX_PSI_HAS_EMP
    using namespace emp;
    using Ctx = SH2PCSession::ctx_t;
    using B = Bit_T<Ctx>;
    const auto m = bins.size(), ell = config_.parameters.length;
    const auto bytes = boundPayloadBytes(ell);
    if (receiver_elements.size() != m || (!compare_mask.empty() && compare_mask.size() != ell))
        throw std::invalid_argument("bound filter input shape mismatch");
    auto* context = ssHam_.context();
    auto* sess = context ? context->session() : nullptr;
    if (!sess) throw std::runtime_error("bound filter requires EMP session");
    const bool alice = context->role() == Role::ALICE;
    std::vector<std::size_t> coords;
    for (std::size_t j = 0; j < ell; ++j) {
        if (!compare_mask.empty() && compare_mask[j] > 1)
            throw std::invalid_argument("bound filter mask must be binary");
        if (compare_mask.empty() || compare_mask[j]) coords.push_back(j);
    }
    for (std::size_t i = 0; i < m; ++i) {
        if (bins[i].local_payload_share.size() != bytes)
            throw std::invalid_argument("bound payload share length mismatch");
        if (!alice && bins[i].local_valid) {
            if (receiver_elements[i].bits.size() != ell)
                throw std::invalid_argument("bound receiver vector length mismatch");
            for (auto bit : receiver_elements[i].bits)
                if (bit > 1) throw std::invalid_argument("bound receiver vector is not binary");
        }
    }
    std::vector<B> flagA, flagB, validB;
    std::vector<std::vector<B>> idA(m), idB(m), vecA(m), vecB(m), query(m), maskedId(m);
    for (std::size_t i = 0; i < m; ++i) {
        flagA.push_back(sess->input<B>(ALICE, alice && bins[i].flag_share != 0));
        flagB.push_back(sess->input<B>(BOB, !alice && bins[i].flag_share != 0));
        validB.push_back(sess->input<B>(BOB, !alice && bins[i].local_valid));
        for (std::size_t j = 0; j < 64; ++j) {
            const bool bit = payloadShareBit(bins[i].local_payload_share, j);
            idA[i].push_back(sess->input<B>(ALICE, alice && bit));
            idB[i].push_back(sess->input<B>(BOB, !alice && bit));
        }
        for (auto j : coords) {
            const bool bit = payloadShareBit(bins[i].local_payload_share, 64+j);
            vecA[i].push_back(sess->input<B>(ALICE, alice && bit));
            vecB[i].push_back(sess->input<B>(BOB, !alice && bit));
            const bool q = !alice && bins[i].local_valid && receiver_elements[i].bits[j];
            query[i].push_back(sess->input<B>(BOB, q));
        }
    }
    std::vector<B> keeps;
    for (std::size_t i = 0; i < m; ++i) {
        std::vector<B> diff;
        for (std::size_t j = 0; j < coords.size(); ++j)
            diff.push_back(vecA[i][j] ^ vecB[i][j] ^ query[i][j]);
        const B ok = diff.empty() ? B::constant(sess->ctx(), true)
                                  : hamming_leq_small<Ctx>(diff, config_.parameters.d);
        const B keep = (flagA[i] ^ flagB[i]) & validB[i] & ok;
        keeps.push_back(keep);
        for (std::size_t j = 0; j < 64; ++j)
            maskedId[i].push_back((idA[i][j] ^ idB[i][j]) & keep);
    }
    std::vector<BoundFilterResult> result(m);
    for (std::size_t i = 0; i < m; ++i) {
        const auto ka = sess->reveal(keeps[i], ALICE);
        const auto kb = sess->reveal(keeps[i], BOB);
        result[i].matched = alice ? ka.value_or(false) : kb.value_or(false);
        std::uint64_t id = 0;
        // The schedule is public and fixed: all 64 masked ID bits are opened
        // to Alice in EVERY bin, never branch on a secret hit/keep.
        for (std::size_t j = 0; j < 64; ++j) {
            const auto bit = sess->reveal(maskedId[i][j], ALICE);
            if (!alice && bit.has_value()) throw std::runtime_error("sender ID opened to wrong party");
            if (alice && bit.value_or(false)) id |= std::uint64_t{1} << j;
        }
        if (result[i].matched)
            result[i].local_id = alice ? id : receiver_elements[i].id;
        else if (alice && id != 0)
            throw std::runtime_error("nonmatch sender ID was not masked");
    }
    context->flush();
    return result;
#else
    (void)bins; (void)receiver_elements; (void)compare_mask;
    throw std::runtime_error("bound filter requires EMP; no plaintext fallback");
#endif
}

// -----------------------------------------------------------------------------
// Legacy standalone/fallback verifier retained for existing tests.
// -----------------------------------------------------------------------------
VerifyShare SecureApproxPSI::secureVerify(
    const Element& a,
    const Element& b,
    std::size_t round)
{
#ifdef APPROX_PSI_HAS_EMP
    using namespace emp;
    using Ctx = SH2PCSession::ctx_t;
    using B = Bit_T<Ctx>;

    auto* context = ssHam_.context();
    auto* sess = context->session();
    if (sess == nullptr) {
        return VerifyShare{};
    }

    const int party = (context->role() == Role::ALICE) ? ALICE : BOB;
    const std::size_t length = a.bits.size();

    auto a_share = makeVectorShare(a.bits, config_.seed + round * 2);
    auto b_share = makeVectorShare(b.bits, config_.seed + round * 2 + 1);

    std::vector<B> a_wires;
    std::vector<B> b_wires;
    a_wires.reserve(length);
    b_wires.reserve(length);

    for (std::size_t i = 0; i < length; ++i) {
        B a_s = sess->input<B>(
            ALICE, (party == ALICE) ? (a_share.first.local[i] != 0) : false);
        B a_r = sess->input<B>(
            BOB, (party == BOB) ? (a_share.second.local[i] != 0) : false);
        B b_s = sess->input<B>(
            ALICE, (party == ALICE) ? (b_share.first.local[i] != 0) : false);
        B b_r = sess->input<B>(
            BOB, (party == BOB) ? (b_share.second.local[i] != 0) : false);

        a_wires.push_back(a_s ^ a_r);
        b_wires.push_back(b_s ^ b_r);
    }

    auto masked_wires =
        ss_ham_and_vmult_impl<Ctx>(a_wires, b_wires, config_.parameters.d);

    std::vector<std::uint8_t> masked_my(masked_wires.size(), 0);
    for (std::size_t i = 0; i < masked_wires.size(); ++i) {
        auto r = sess->reveal(masked_wires[i], XOR);
        masked_my[i] = (r.has_value() && *r) ? std::uint8_t{1} : std::uint8_t{0};
    }

    VerifyShare ret;
    ret.masked_my_share = std::move(masked_my);
    return ret;
#else
    const std::size_t d = config_.parameters.d;

    BitVector diff(a.bits.size(), 0);
    for (std::size_t i = 0; i < a.bits.size() && i < b.bits.size(); ++i) {
        diff[i] = static_cast<std::uint8_t>((a.bits[i] ^ b.bits[i]) & 1u);
    }

    std::size_t dist = 0;
    for (std::uint8_t v : diff) {
        if (v) ++dist;
    }

    VerifyShare ret;
    ret.c_my_share = (dist <= d) ? std::uint8_t{1} : std::uint8_t{0};
    ret.masked_my_share = std::move(diff);
    return ret;
#endif
}

} // namespace secure
} // namespace approx_psi
