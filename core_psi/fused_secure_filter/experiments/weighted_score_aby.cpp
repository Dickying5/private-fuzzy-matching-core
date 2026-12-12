// Isolated research benchmark. Shares are supplied by offline fixtures, NOT a
// live RsCpsi join. No candidate router is claimed. ABY performs all crypto.
#include <abycore/aby/abyparty.h>
#include <abycore/circuit/arithmeticcircuits.h>
#include <abycore/circuit/booleancircuits.h>
#include <abycore/sharing/sharing.h>
#include <ENCRYPTO_utils/crypto/crypto.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "aby_mt_choice.h"

#ifdef PFM_ABY_TRANSPORT_LIFETIME
#include <sys/resource.h>
extern std::uint64_t pfm_transport_sent();
extern std::uint64_t pfm_transport_received();
struct LifetimeReceipt {
    std::uint64_t tx=pfm_transport_sent(),rx=pfm_transport_received();
    std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
    bool accepted=false;
    ~LifetimeReceipt() {
        rusage usage{};
        const auto rss=getrusage(RUSAGE_SELF,&usage)==0?usage.ru_maxrss:-1;
        std::cout<<"TRANSPORT_LIFETIME accepted="<<accepted
                 <<" sent_bytes="<<pfm_transport_sent()-tx
                 <<" received_bytes="<<pfm_transport_received()-rx
                 <<" wall_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()
                 <<" peak_rss_kib="<<rss
                 <<" scope=ABY_subcircuit_including_teardown_no_PSI\n";
    }
};
#endif

#ifdef PFM_Q16_ADD32
constexpr std::size_t payloadBytes=228;
constexpr std::uint32_t ringBits=32,scoreBits=38;
constexpr std::uint64_t scale=1ULL<<16;
constexpr const char* fixtureMagic="WEIGHTED_SCORE_ADD32_Q16_V1";
#else
constexpr std::size_t payloadBytes=133;
constexpr std::uint32_t ringBits=64,scoreBits=64;
constexpr std::uint64_t scale=1ULL<<20;
constexpr const char* fixtureMagic="WEIGHTED_SCORE_FIXTURE_V1";
#endif
constexpr std::uint64_t denominator=40*scale*scale,guard=(denominator+9999)/10000;
constexpr std::array<std::uint64_t,6> units={5,5,3,3,4,4};
struct Case {std::uint64_t threshold;bool flag;std::string share,query;bool expected;};

std::string unhex(const std::string& text) {
    if(text.size()!=payloadBytes*2) throw std::invalid_argument("fixture payload length");
    auto nibble=[](char c)->int {
        if(c>='0'&&c<='9')return c-'0';
        if(c>='a'&&c<='f')return c-'a'+10;
        throw std::invalid_argument("noncanonical hex");};
    std::string out(payloadBytes,'\0');
    for(std::size_t j=0;j<out.size();++j)out[j]=static_cast<char>(16*nibble(text[2*j])+nibble(text[2*j+1]));
    return out;
}
std::uint64_t field(const std::string& bytes,std::size_t offset,std::size_t width) {
    if(width>64||offset+width>payloadBytes*8)throw std::invalid_argument("field range");
    std::uint64_t value=0;
    for(std::size_t j=0;j<width;++j)
        value|=std::uint64_t((static_cast<unsigned char>(bytes[(offset+j)/8])>>((offset+j)%8))&1)<<j;
    return value;
}
std::uint64_t number(const std::string& text) {
    std::size_t used=0;
    if(text.empty()||text.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("bad number");
    const auto n=std::stoull(text,&used);if(used!=text.size())throw std::invalid_argument("bad number");return n;
}

int main(int argc,char** argv) {
    if(argc!=4&&argc!=5)return 2;
    try {
        const int partyId=std::stoi(argv[1]),port=std::stoi(argv[2]);
        if((partyId!=1&&partyId!=2)||port<1||port>65535)return 2;
        const bool alice=partyId==1;const auto role=alice?SERVER:CLIENT;
        const bool diagnostic=argc==5&&std::string(argv[4])=="diagnostic";
        const bool legacyB2Y=argc==5&&std::string(argv[4])=="legacy_b2y";
        const bool traceAll=argc==5&&std::string(argv[4])=="trace_all";
        const bool wireTrace=argc==5&&(std::string(argv[4])=="trace_wires"||traceAll);
        if(argc==5&&!diagnostic&&!legacyB2Y&&!wireTrace)return 2;
#ifdef PFM_Q16_ADD32
        if(argc!=4)throw std::invalid_argument("Q16 variant has no intermediate trace mode");
#endif
        std::ifstream file(argv[3]);std::string magic;std::size_t count=0;int abortExpected=-1;
        if(!(file>>magic>>count>>abortExpected)||magic!=fixtureMagic||!count||count>128||
            (abortExpected!=0&&abortExpected!=1))throw std::invalid_argument("fixture header");
        std::vector<Case> cases;
        for(std::size_t j=0;j<count;++j) {
            std::string t,share,query;int flag=-1,expected=-1;
            if(!(file>>t>>flag>>share>>query>>expected)||flag<0||flag>1||expected<0||expected>1)throw std::invalid_argument("fixture row");
            const auto threshold=number(t);
            if(threshold<guard||threshold>denominator-guard)throw std::invalid_argument("threshold range");
            cases.push_back({threshold,flag!=0,unhex(share),unhex(query),expected!=0});
        }
        if((diagnostic||wireTrace)&&(count!=3||abortExpected!=1))throw std::invalid_argument("diagnostic only allowed for the 3-pair synthetic gray fixture");
        std::size_t queryCount=count;
        std::vector<std::uint64_t> privateRoute;
        std::vector<bool> expectedQuery;
        std::string trailing;
        if(file>>trailing) {
            if(trailing!="PRIVATE_ROUTING_V1"||!(file>>queryCount)||!queryCount||queryCount>200)
                throw std::invalid_argument("routing header");
            for(std::size_t j=0;j<count;++j) {
                std::uint64_t index;if(!(file>>index)||index>=queryCount)throw std::invalid_argument("routing index");
                privateRoute.push_back(index);
            }
            for(std::size_t j=0;j<queryCount;++j) {
                int expected;if(!(file>>expected)||expected<0||expected>1)throw std::invalid_argument("routing expectation");
                expectedQuery.push_back(expected!=0);
            }
            if(file>>trailing)throw std::invalid_argument("trailing routing data");
        }
        const auto start=std::chrono::steady_clock::now();
#ifdef PFM_ABY_TRANSPORT_LIFETIME
        // Declared before party: destructor runs AFTER party/workers/sockets.
        LifetimeReceipt lifetime;
#endif
        ABYParty party(role,"127.0.0.1",static_cast<std::uint16_t>(port),get_sec_lvl(128),ringBits,1,research_mt_choice(),1000000);
        auto* ac=dynamic_cast<ArithmeticCircuit*>(party.GetSharings()[S_ARITH]->GetCircuitBuildRoutine());
        auto* bc=dynamic_cast<BooleanCircuit*>(party.GetSharings()[S_BOOL]->GetCircuitBuildRoutine());
        auto* yc=dynamic_cast<BooleanCircuit*>(party.GetSharings()[S_YAO]->GetCircuitBuildRoutine());
        if(!ac||!bc||!yc)throw std::runtime_error("missing mixed circuit context");
        std::vector<std::unique_ptr<share>> arena;
        auto own=[&](share* p)->share* {arena.emplace_back(p);return p;};
        auto sharedY=[&](std::uint64_t v,std::uint32_t bits)->share* {
            if(legacyB2Y)return own(yc->PutB2YGate(own(bc->PutSharedINGate(v,bits))));
            // Conservative ingress: input BOTH private XOR shares explicitly
            // and combine them inside Yao, as in the validated EMP binding.
            // This alternative was tested but also has unresolved synthetic
            // failures. Neither ingress is approved for a full PSI experiment.
            auto* a=own(yc->PutINGate(alice?v:std::uint64_t{0},bits,SERVER));
            auto* b=own(yc->PutINGate(alice?std::uint64_t{0}:v,bits,CLIENT));
            return own(yc->PutXORGate(a,b));};
        auto queryY=[&](std::uint64_t v,std::uint32_t bits)->share* {
            return own(yc->PutINGate(alice?std::uint64_t{0}:v,bits,CLIENT));};
        auto yconst=[&](std::uint64_t v)->share* {return own(yc->PutCONSGate(v,scoreBits));};
        auto land=[&](share* a,share* b)->share* {return own(yc->PutANDGate(a,b));};
        auto lnot=[&](share* a)->share* {return own(yc->PutINVGate(a));};
        share* anyGray=own(yc->PutCONSGate(std::uint64_t{0},1));
        std::vector<share*> accepts;
        std::vector<share*> debug;
        std::string traceIds;
        auto trace=[&](const std::string& tag,share* value) {
            if(!wireTrace)return;
            std::cerr<<"TRACE_LAYOUT "<<tag;
            for(auto id:value->get_wires()) {std::cerr<<" "<<id;traceIds+=std::to_string(id)+",";}
            std::cerr<<"\n";
        };
        std::size_t caseIndex=0;
        for(const auto& c:cases) {
#ifdef PFM_Q16_ADD32
            // Native RsCpsi add32 shares enter the SAME ring directly. Never
            // zero-extend the local additive shares into a 64-bit ring.
            share* dot=own(ac->PutCONSGate(std::uint64_t{0},32));
            for(std::size_t j=0;j<50;++j) {
                auto* a=own(ac->PutSharedINGate(std::uint32_t(field(c.share,j*32,32)),32));
                auto* b=own(ac->PutINGate(alice?std::uint32_t{0}:std::uint32_t(field(c.query,j*32,32)),32,CLIENT));
                dot=own(ac->PutADDGate(dot,own(ac->PutMULGate(a,b))));
            }
            auto* yd=own(yc->PutA2YGate(dot));
            auto shift=[&](unsigned offset)->share* {
                auto wires=yconst(0)->get_wires();
                for(unsigned j=0;j<32;++j)wires[j+offset]=yd->get_wire_id(j);
                return own(new boolshare(wires,yc));
            };
            // Widen BEFORE *40: valid weighted name dot <2^31, but *40
            // does not fit uint32. Both shifts and every total fit 38 bits.
            share* score=own(yc->PutADDGate(shift(5),shift(3)));
            auto exactWordY=[&](unsigned word)->share* {
                // Projection Z/(2^32) -> Z/(2^10) is a ring homomorphism.
                // Canonical exact words fit 10 bits, so add only low shares.
                // No A2Y32 conversion and no opening of either share is needed.
                const auto low=field(c.share,word*32,10);
                auto* a=own(yc->PutINGate(alice?low:std::uint64_t{0},10,SERVER));
                auto* b=own(yc->PutINGate(alice?std::uint64_t{0}:low,10,CLIENT));
                return own(yc->PutADDGate(a,b));
            };
            for(std::size_t j=0;j<6;++j) {
                auto* w=exactWordY(50+j);auto ids=w->get_wires();
                auto* bucket=own(new boolshare(9,yc));
                for(unsigned bit=0;bit<9;++bit)bucket->set_wire_id(bit,ids.at(bit));
                auto* present=own(w->get_wire_ids_as_share(9));
                const auto q=field(c.query,(50+j)*32,32);
                auto* eq=own(yc->PutEQGate(bucket,queryY(q&511,9)));
                eq=land(eq,land(present,queryY((q>>9)&1,1)));
                auto* term=own(yc->PutMUXGate(yconst(units[j]*scale*scale),yconst(0),eq));
                score=own(yc->PutADDGate(score,term));
            }
            // Modulo 2 addition is XOR; valid is a canonical bit.
            auto* senderValid=sharedY(field(c.share,56*32,1),1);
            auto* queryValid=queryY(field(c.query,56*32,1),1);
#else
            share* dot=own(ac->PutCONSGate(std::uint64_t{0},64));
            for(std::size_t j=0;j<50;++j) {
                auto* bits=own(bc->PutSharedINGate(field(c.share,j*20,20),20));
                auto* a=own(ac->PutB2AGate(bits)); // 20 Boolean bits -> 64-bit arithmetic ring
                auto* b=own(ac->PutINGate(alice?std::uint64_t{0}:field(c.query,j*20,20),64,CLIENT));
                dot=own(ac->PutADDGate(dot,own(ac->PutMULGate(a,b))));
            }
            auto* scaled=own(ac->PutMULGate(dot,own(ac->PutCONSGate(std::uint64_t{40},64))));
            share* score=own(yc->PutA2YGate(scaled));
            trace("name"+std::to_string(caseIndex),score);
            for(std::size_t j=0;j<6;++j) {
                const auto at=1000+10*j;
                auto* bucket=sharedY(field(c.share,at,9),9);
                auto* present=sharedY(field(c.share,at+9,1),1);
                auto* eq=own(yc->PutEQGate(bucket,queryY(field(c.query,at,9),9)));
                eq=land(eq,land(present,queryY(field(c.query,at+9,1),1)));
                trace("eq"+std::to_string(caseIndex)+"_"+std::to_string(j),eq);
                auto* term=own(yc->PutMUXGate(yconst(units[j]*scale*scale),yconst(0),eq));
                score=own(yc->PutADDGate(score,term));
            }
            auto* senderValid=sharedY(field(c.share,1060,1),1);
            auto* queryValid=queryY(field(c.query,1060,1),1);
#endif
            auto* hit=sharedY(c.flag,1); // RsCpsi flags remain XOR shares, even in add32 mode.
            auto* eligible=land(hit,land(senderValid,queryValid));
            auto* positive=own(yc->PutGTGate(score,yconst(c.threshold+guard)));
            auto* negative=lnot(own(yc->PutGTGate(score,yconst(c.threshold-guard))));
            auto* gray=land(eligible,land(lnot(positive),lnot(negative)));
            trace("score"+std::to_string(caseIndex),score);trace("hit"+std::to_string(caseIndex),hit);
            trace("sv"+std::to_string(caseIndex),senderValid);trace("qv"+std::to_string(caseIndex),queryValid);
            trace("eligible"+std::to_string(caseIndex),eligible);trace("positive"+std::to_string(caseIndex),positive);
            trace("negative"+std::to_string(caseIndex),negative);trace("gray"+std::to_string(caseIndex),gray);
            ++caseIndex;
            if(diagnostic)for(auto* value:{score,eligible,positive,negative,gray})debug.push_back(own(yc->PutOUTGate(value,ALL)));
            accepts.push_back(land(eligible,positive));
            anyGray=own(yc->PutORGate(anyGray,gray));
        }
        trace("any_gray",anyGray);
        if(wireTrace)setenv("ABY_RESEARCH_TRACE_IDS",traceAll?"*":traceIds.c_str(),1);
        // Final role-addressed outputs; earlier Y2B output experiments did not
        // eliminate the failure and are not used as a claimed repair.
        auto* abortAlice=own(yc->PutOUTGate(anyGray,SERVER));
        auto* abortBob=own(yc->PutOUTGate(anyGray,CLIENT));
        const auto scoreAnds=yc->GetNumANDGates();
        std::vector<share*> memberships=accepts;
        if(!privateRoute.empty()) {
            memberships.assign(queryCount,nullptr);
            for(auto& value:memberships)value=own(yc->PutCONSGate(std::uint64_t{0},1));
#ifndef PFM_RECEIVER_ONEHOT
            std::uint32_t indexBits=1;
            while((std::uint64_t{1}<<indexBits)<queryCount)++indexBits;
#endif
            for(std::size_t j=0;j<count;++j) {
                // Bob's receiver mapping stays private. No per-bin result is
                // opened. The public schedule visits EVERY query/output slot.
#ifndef PFM_RECEIVER_ONEHOT
                auto* index=queryY(privateRoute[j],indexBits);
#endif
                for(std::size_t q=0;q<queryCount;++q) {
#ifdef PFM_RECEIVER_ONEHOT
                    // Equality depends ONLY on Bob's own index and public q.
                    // Move that receiver-local preprocessing outside the GC;
                    // input its private one-hot bit through the SAME OT path.
                    // Semi-honest scope unchanged; no Alice share is opened.
                    auto* eq=queryY(privateRoute[j]==q,1);
#else
                    auto* eq=own(yc->PutEQGate(index,own(yc->PutCONSGate(std::uint64_t(q),indexBits))));
#endif
                    memberships[q]=own(yc->PutORGate(memberships[q],land(eq,accepts[j])));
                }
            }
        }
        const auto routingAnds=yc->GetNumANDGates()-scoreAnds;
        std::vector<share*> outputs;
        for(auto* accept:memberships)outputs.push_back(own(yc->PutOUTGate(land(accept,lnot(anyGray)),CLIENT)));
        const auto muls=ac->GetNumMULGates(),b2a=ac->GetNumCONVGates(),ands=yc->GetNumANDGates();
        party.ExecCircuit();
        const bool aborted=(alice?abortAlice:abortBob)->get_clear_value<std::uint64_t>()!=0;
        if(diagnostic) {
            std::cout<<"SYNTHETIC_DIAGNOSTIC_ONLY";
            for(auto* value:debug)std::cout<<" "<<value->get_clear_value<std::uint64_t>();
            std::cout<<" aggregate_gray="<<aborted<<" expected="<<abortExpected<<"\n";
        }
        if(aborted!=(abortExpected!=0))throw std::runtime_error("aggregate gray abort mismatch actual="+std::to_string(aborted)+" expected="+std::to_string(abortExpected));
        if(!alice)for(std::size_t j=0;j<queryCount;++j)
            if(bool(outputs[j]->get_clear_value<std::uint64_t>())!=((privateRoute.empty()?cases[j].expected:expectedQuery[j])&&!aborted))
                throw std::runtime_error("mixed score predicate mismatch");
        const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        // Read-only instrumentation includes connection metadata, base OT and
        // execution, not phase deltas (which can miss boundary bytes).
        const auto tx=party.GetLifetimeSentData();
        const auto rx=party.GetLifetimeReceivedData();
        std::cout<<"PASS ABY_MIXED_SUBCIRCUIT_ONLY party="<<partyId<<" cases="<<count<<" aborted="<<aborted
#ifdef PFM_Q16_ADD32
                 <<" encoding=q16_add32"
#else
                 <<" encoding=q20_xor"
#endif
#ifdef PFM_Q16_ADD32
                 <<" ingress=direct_add32_low10_fields_xor_flags"
#else
                 <<" ingress="<<(legacyB2Y?"legacy_b2y":"explicit_xor")
#endif
                 <<" routed="<<!privateRoute.empty()<<" query_outputs="<<queryCount
#ifdef PFM_RECEIVER_ONEHOT
                 <<" routing_encoding=receiver_onehot"
#else
                 <<" routing_encoding=binary_index"
#endif
                 <<" arithmetic_muls="<<muls<<" b2a_input_bits="<<b2a<<" yao_ands="<<ands
                 <<" score_ands="<<scoreAnds<<" routing_ands="<<routingAnds<<" output_ands="<<ands-scoreAnds-routingAnds
                 <<" sent_bytes="<<tx<<" received_bytes="<<rx<<" wall_ms="<<ms
                 <<" base_ot_sent="<<party.GetSentData(P_BASE_OT)<<" base_ot_received="<<party.GetReceivedData(P_BASE_OT)<<"\n";
#ifdef PFM_ABY_TRANSPORT_LIFETIME
        lifetime.accepted=true;
#endif
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
