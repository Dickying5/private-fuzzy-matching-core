// Research subprotocol, no live RsCpsi join. Three INDEPENDENT sessions:
// XOR -> arithmetic shares; arithmetic dot products; EMP final score/routing.
// Intermediate outputs are only the current party's uniformly masked shares.
#include <abycore/aby/abyparty.h>
#include <abycore/circuit/arithmeticcircuits.h>
#include <abycore/circuit/booleancircuits.h>
#include <abycore/sharing/sharing.h>
#include <ENCRYPTO_utils/crypto/crypto.h>
#include <emp-sh2pc/emp-sh2pc.h>
#include <emp-tool/runtime/io/net_io_channel.h>
#include "weighted_fixture_io.h"
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <sstream>

using Clock=std::chrono::steady_clock;
struct StageStats {std::uint64_t sent=0,received=0;double milliseconds=0;};
struct Converted {std::vector<std::array<std::uint64_t,50>> shares;StageStats stats;};
struct NameScores {std::vector<std::uint64_t> shares;StageStats stats;};

Converted convert_names(const WeightedFixture& f,bool alice,int port) {
    const auto start=Clock::now();
    ABYParty party(alice?SERVER:CLIENT,"127.0.0.1",port,get_sec_lvl(128),64,1,MT_OT,1000000);
    auto* bc=static_cast<BooleanCircuit*>(party.GetSharings()[S_BOOL]->GetCircuitBuildRoutine());
    auto* ac=static_cast<ArithmeticCircuit*>(party.GetSharings()[S_ARITH]->GetCircuitBuildRoutine());
    std::vector<std::unique_ptr<share>> arena;std::vector<share*> outputs;
    auto own=[&](share* s)->share* {arena.emplace_back(s);return s;};
    for(const auto& c:f.cases)for(std::size_t j=0;j<50;++j) {
        auto* x=own(bc->PutSharedINGate(compact_field(c.share,j*20,20),20));
        outputs.push_back(own(ac->PutSharedOUTGate(own(ac->PutB2AGate(x)))));
    }
    party.ExecCircuit();Converted r;r.shares.resize(f.cases.size());
    for(std::size_t i=0;i<r.shares.size();++i)for(std::size_t j=0;j<50;++j)
        r.shares[i][j]=outputs[i*50+j]->get_clear_value<std::uint64_t>();
    r.stats={party.GetLifetimeSentData(),party.GetLifetimeReceivedData(),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};
    return r;
}

NameScores multiply_names(const WeightedFixture& f,const Converted& input,bool alice,int port) {
    const auto start=Clock::now();
    ABYParty party(alice?SERVER:CLIENT,"127.0.0.1",port,get_sec_lvl(128),64,1,MT_OT,1000000);
    auto* ac=static_cast<ArithmeticCircuit*>(party.GetSharings()[S_ARITH]->GetCircuitBuildRoutine());
    std::vector<std::unique_ptr<share>> arena;std::vector<share*> outputs;
    auto own=[&](share* s)->share* {arena.emplace_back(s);return s;};
    for(std::size_t i=0;i<f.cases.size();++i) {
        auto* sum=own(ac->PutCONSGate(std::uint64_t{0},64));
        for(std::size_t j=0;j<50;++j) {
            auto* a=own(ac->PutSharedINGate(input.shares[i][j],64));
            auto* b=own(ac->PutINGate(alice?std::uint64_t{0}:compact_field(f.cases[i].query,j*20,20),64,CLIENT));
            sum=own(ac->PutADDGate(sum,own(ac->PutMULGate(a,b))));
        }
        auto* scaled=own(ac->PutMULGate(sum,own(ac->PutCONSGate(std::uint64_t{40},64))));
        outputs.push_back(own(ac->PutSharedOUTGate(scaled)));
    }
    party.ExecCircuit();NameScores r;
    for(auto* output:outputs)r.shares.push_back(output->get_clear_value<std::uint64_t>());
    r.stats={party.GetLifetimeSentData(),party.GetLifetimeReceivedData(),std::chrono::duration<double,std::milli>(Clock::now()-start).count()};
    return r;
}

int main(int argc,char** argv) {
    if(argc!=4)return 2;
    try {
        const int id=std::stoi(argv[1]),port=std::stoi(argv[2]);const bool alice=id==1;
        if((id!=1&&id!=2)||port<1||port>65530)return 2;
        const auto f=read_weighted_fixture(argv[3]);const auto start=Clock::now();
        const auto converted=convert_names(f,alice,port);
        const auto names=multiply_names(f,converted,alice,port+2);
        auto io=alice?emp::NetIO::listen(port+4):emp::NetIO::connect("127.0.0.1",port+4);
        emp::SH2PCSession sess(io.get(),alice?emp::ALICE:emp::BOB);
        using Ctx=emp::SH2PCSession::ctx_t;using B=emp::Bit_T<Ctx>;
        using U9=emp::UInt_T<Ctx,9>;using U8=emp::UInt_T<Ctx,8>;using U64=emp::UInt_T<Ctx,64>;
        auto zero=B::constant(sess.ctx(),false);B anyGray=zero;
        std::vector<B> decisions;constexpr std::array<std::uint64_t,6> weights={5,5,3,3,4,4};
        constexpr std::uint64_t D=40ULL*(1ULL<<40),G=(D+9999)/10000;
        const auto gates0=sess.num_and();
        auto sharedBit=[&](bool local) {
            return sess.input<B>(emp::ALICE,alice&&local)^sess.input<B>(emp::BOB,!alice&&local);};
        for(std::size_t i=0;i<f.cases.size();++i) {
            const auto& c=f.cases[i];
            const auto a=sess.input<U64>(emp::ALICE,alice?names.shares[i]:0);
            const auto b=sess.input<U64>(emp::BOB,alice?0:names.shares[i]);
            U64 score=a+b; // mod 2^64, true supported score is far below 2^64
            for(std::size_t j=0;j<6;++j) {
                const auto at=1000+10*j;
                const auto sa=sess.input<U9>(emp::ALICE,alice?compact_field(c.share,at,9):0);
                const auto sb=sess.input<U9>(emp::BOB,alice?0:compact_field(c.share,at,9));
                const auto q=sess.input<U9>(emp::BOB,alice?0:compact_field(c.query,at,9));
                const auto sp=sharedBit(compact_field(c.share,at+9,1)!=0);
                const auto qp=sess.input<B>(emp::BOB,!alice&&compact_field(c.query,at+9,1));
                const auto eq=((sa^sb)==q)&sp&qp;
                score=score+U64::constant(sess.ctx(),0).select(eq,U64::constant(sess.ctx(),weights[j]*(1ULL<<40)));
            }
            const auto hit=sharedBit(c.flag);
            const auto valid=sharedBit(compact_field(c.share,1060,1)!=0)&sess.input<B>(emp::BOB,!alice&&compact_field(c.query,1060,1));
            const auto positive=score>U64::constant(sess.ctx(),c.threshold+G);
            const auto negative=score<=U64::constant(sess.ctx(),c.threshold-G);
            const auto eligible=hit&valid;
            decisions.push_back(eligible&positive);anyGray=anyGray|(eligible&!(positive|negative));
        }
        std::vector<B> output=decisions;
        if(!f.route.empty()) {
            output.assign(f.queryCount,zero);
            for(std::size_t i=0;i<decisions.size();++i) {
                const auto index=sess.input<U8>(emp::BOB,alice?0:f.route[i]);
                for(std::size_t q=0;q<f.queryCount;++q)
                    output[q]=output[q]|((index==U8::constant(sess.ctx(),q))&decisions[i]);
            }
        }
        const auto ga=sess.reveal(anyGray,emp::ALICE),gb=sess.reveal(anyGray,emp::BOB);
        const bool aborted=alice?ga.value_or(false):gb.value_or(false);
        if(aborted!=f.abortExpected)throw std::runtime_error("staged gray abort mismatch");
        for(std::size_t j=0;j<output.size();++j) {
            const auto result=sess.reveal(output[j]&!anyGray,emp::BOB);
            if(alice&&result.has_value())throw std::runtime_error("staged query membership leaked to Alice");
            const bool expected=f.route.empty()?f.cases[j].expected:f.expectedQuery[j];
            if(!alice&&(!result.has_value()||*result!=(expected&&!aborted)))throw std::runtime_error("staged score predicate mismatch");
        }
        sess.finalize();io->flush();
        const auto ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        std::cout<<"PASS STAGED_WEIGHTED_SUBPROTOCOL_ONLY party="<<id<<" cases="<<f.cases.size()<<" aborted="<<aborted
            <<" query_outputs="<<f.queryCount<<" emp_ands="<<(sess.num_and()-gates0)<<" wall_ms="<<ms
            <<" conversion_sent="<<converted.stats.sent<<" conversion_received="<<converted.stats.received
            <<" multiplication_sent="<<names.stats.sent<<" multiplication_received="<<names.stats.received<<"\n";
        std::cout<<io->get_statistics_string();return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
