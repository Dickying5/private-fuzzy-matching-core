#pragma once

// Research subcircuit ONLY. This does not perform PSI or hide candidate routing.
// Frozen schema: 50 Q20 name coordinates + six (9-bit bucket,present) pairs.
// The caller must input payload shares, gate by PSI hit/padding validity,
// aggregate by private query identity, and open ONLY final query results.
// Gray-zone pairs are not negative predictions: abort before opening results,
// or use a separately verified higher-precision secure fallback.
#include <emp-sh2pc/emp-sh2pc.h>
#include <array>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace approx_psi::secure {
constexpr int compactFractionBits = 20;
constexpr std::uint64_t compactScale = 1ULL << compactFractionBits;
constexpr std::uint64_t compactDenominator = 40 * compactScale * compactScale;
constexpr std::uint64_t compactGuard = (compactDenominator + 9999) / 10000;
constexpr std::size_t compactPayloadBits = 50*20 + 6*10 + 1;
constexpr std::size_t compactPayloadBytes = (compactPayloadBits+7)/8;
constexpr std::array<std::uint64_t,6> exactUnits = {5,5,3,3,4,4};

template<class Ctx> struct CompactScoreWires {
    std::array<emp::UInt_T<Ctx,20>,50> name;
    std::array<emp::UInt_T<Ctx,9>,6> bucket;
    std::array<emp::Bit_T<Ctx>,6> present;
    emp::Bit_T<Ctx> valid;
};

template<class Ctx> struct WeightedDecisionWires {
    emp::Bit_T<Ctx> accept;
    emp::Bit_T<Ctx> gray;
};

template<class Ctx>
CompactScoreWires<Ctx> xor_compact_payload(
    const CompactScoreWires<Ctx>& a,const CompactScoreWires<Ctx>& b)
{
    CompactScoreWires<Ctx> r;
    for(std::size_t j=0;j<50;++j) r.name[j]=a.name[j]^b.name[j];
    for(std::size_t j=0;j<6;++j) {
        r.bucket[j]=a.bucket[j]^b.bucket[j];
        r.present[j]=a.present[j]^b.present[j];
    }
    r.valid=a.valid^b.valid;
    return r;
}

template<class Ctx>
emp::UInt_T<Ctx,64> compact_dot_carry_save(
    const CompactScoreWires<Ctx>& a,const CompactScoreWires<Ctx>& b)
{
    using B=emp::Bit_T<Ctx>;
    using U64=emp::UInt_T<Ctx,64>;
    Ctx& ctx=*a.valid.context();
    // Compress ALL 50 products together, rather than 50 separate widened
    // shift/add multipliers. Every control-flow choice is public geometry.
    std::array<std::vector<B>,64> columns;
    for(std::size_t j=0;j<50;++j)
        for(int x=0;x<20;++x)
            for(int y=0;y<20;++y) columns[x+y].push_back(a.name[j][x]&b.name[j][y]);
    for(std::size_t k=0;k<columns.size();++k) {
        auto& column=columns[k];
        while(column.size()>2) {
            const B x=column.back();column.pop_back();
            const B y=column.back();column.pop_back();
            const B z=column.back();column.pop_back();
            column.push_back(x^y^z);
            // majority(x,y,z) = x XOR ((x XOR y) AND (x XOR z)):
            // one non-free AND per full adder, no secret-dependent branch.
            const B carry=x^((x^y)&(x^z));
            if(k+1>=columns.size()) throw std::logic_error("impossible dot-product width overflow");
            columns[k+1].push_back(carry);
        }
    }
    U64 first=U64::constant(ctx,0),second=U64::constant(ctx,0);
    for(std::size_t k=0;k<columns.size();++k) {
        if(!columns[k].empty()) first.w[k]=columns[k][0].w;
        if(columns[k].size()==2) second.w[k]=columns[k][1].w;
    }
    return first+second;
}

template<class Ctx>
WeightedDecisionWires<Ctx> weighted_score_impl(
    const CompactScoreWires<Ctx>& sender,
    const CompactScoreWires<Ctx>& query,
    const emp::Bit_T<Ctx>& hit,
    std::uint64_t threshold,
    bool carry_save=true)
{
    using U64=emp::UInt_T<Ctx,64>;
    using U40=emp::UInt_T<Ctx,40>;
    Ctx& ctx=*hit.context();
    if(threshold<compactGuard || threshold>compactDenominator-compactGuard)
        throw std::invalid_argument("compact score threshold outside guarded range");
    U64 dot=U64::constant(ctx,0);
    if(carry_save) dot=compact_dot_carry_save(sender,query);
    else for(std::size_t j=0;j<50;++j) {
        // Extend BEFORE multiplication: 20-bit multiplication would silently
        // discard its upper 20 bits. The full 40-bit product is then widened.
        U40 x=U40::constant(ctx,0),y=U40::constant(ctx,0);
        for(int k=0;k<20;++k) {x.w[k]=sender.name[j].w[k];y.w[k]=query.name[j].w[k];}
        const U40 product=x*y;
        U64 term=U64::constant(ctx,0);
        for(int k=0;k<40;++k) term.w[k]=product.w[k];
        dot=dot+term;
    }
    // Max over ALL representable 20-bit inputs is < 2^57 after *40;
    // six exact terms add <2^45. Unsigned 64-bit arithmetic cannot overflow.
    U64 score=(dot<<5)+(dot<<3);
    for(std::size_t j=0;j<6;++j) {
        const auto eq=sender.present[j]&query.present[j]&(sender.bucket[j]==query.bucket[j]);
        score=score+U64::constant(ctx,0).select(eq,U64::constant(ctx,exactUnits[j]*compactScale*compactScale));
    }
    const auto positive=score>U64::constant(ctx,threshold+compactGuard);
    const auto negative=score<=U64::constant(ctx,threshold-compactGuard);
    const auto eligible=hit&sender.valid&query.valid;
    return {eligible&positive,eligible&!(positive|negative)};
}
} // namespace approx_psi::secure
