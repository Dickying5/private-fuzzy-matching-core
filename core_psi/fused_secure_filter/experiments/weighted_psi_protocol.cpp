// Semi-honest weighted PSI research protocol. No fixture oracle, labels, or
// plaintext candidate intersection. Only final Bob membership / global abort.
#include <volePSI/RsCpsi.h>
#include <coproto/Socket/AsioSocket.h>
#include <cryptoTools/Crypto/RandomOracle.h>
#include <abycore/aby/abyparty.h>
#include <abycore/circuit/arithmeticcircuits.h>
#include <abycore/circuit/booleancircuits.h>
#include <abycore/sharing/sharing.h>
#include <ENCRYPTO_utils/crypto/crypto.h>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <vector>

// Patched pinned ABY image: counters include worker/socket destruction.
extern std::uint64_t pfm_transport_sent();
extern std::uint64_t pfm_transport_received();

namespace wp {
static_assert(std::endian::native==std::endian::little);
constexpr std::uint64_t S2=1ULL<<32,D=40*S2,G=(D+9999)/10000,MAX_NORM=1718280017ULL;
constexpr std::size_t W=57,B=228;
constexpr std::array<unsigned,6> units={5,5,3,3,4,4};
using Record=std::array<std::uint32_t,W>;
using Digest=std::array<std::uint8_t,32>;
Digest hash(const std::string& s) {
    oc::RandomOracle ro(32);Digest out{};ro.Update(s.data(),s.size());ro.Final(out.data());return out;
}
Record decode(const std::string& s) {
    if(s.size()!=B*2)throw std::invalid_argument("record length");
    auto nibble=[](char c)->unsigned {if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::invalid_argument("record hex");};
    std::array<std::uint8_t,B> bytes{};
    for(std::size_t j=0;j<B;++j)bytes[j]=16*nibble(s[j*2])+nibble(s[j*2+1]);
    Record r{};std::memcpy(r.data(),bytes.data(),B);std::uint64_t norm=0;
    for(unsigned j=0;j<50;++j) {if(r[j]>=65536)throw std::invalid_argument("name coordinate");norm+=std::uint64_t(r[j])*r[j];}
    if(norm>MAX_NORM||r[56]>1)throw std::invalid_argument("name norm/valid");
    for(unsigned j=50;j<56;++j)if(r[j]>=1024||(r[j]<512&&r[j]!=0))throw std::invalid_argument("exact encoding");
    return r;
}
struct Config {
    std::uint64_t nd=0,nq=0,cap=0,ranks=0,chunk=0,t=0;
    std::string semantic;
    std::vector<unsigned> patterns;
};
std::vector<unsigned> patterns(std::uint64_t t) {
    if(t<G+40*MAX_NORM)throw std::invalid_argument("threshold cannot support exact blocking");
    const auto lower=t-G-40*MAX_NORM;
    std::vector<unsigned> out;
    for(unsigned mask=1;mask<64;++mask) {
        unsigned sum=0;for(unsigned j=0;j<6;++j)if(mask&(1<<j))sum+=units[j];
        if(sum*S2<=lower)continue;
        bool minimal=true;
        for(unsigned j=0;j<6;++j)if((mask&(1<<j))&&(sum-units[j])*S2>lower)minimal=false;
        if(minimal)out.push_back(mask);
    }
    return out;
}
std::string key(unsigned mask,const Record& r) {
    std::string s="real:"+std::to_string(mask);
    for(unsigned j=0;j<6;++j)if(mask&(1<<j)) {if(r[50+j]<512)return {};s+=":"+std::to_string(r[50+j]-512);}
    return s;
}
using Buckets=std::map<std::string,std::vector<std::size_t>>;
Buckets buckets(const std::vector<Record>& rows,unsigned mask,std::size_t cap) {
    Buckets b;
    for(std::size_t j=0;j<rows.size();++j)if(rows[j][56]) {
        auto k=key(mask,rows[j]);if(k.empty())continue;
        auto& list=b[k];list.push_back(j);
        if(list.size()>cap)throw std::invalid_argument("local capacity overflow");
    }
    return b;
}
template<class T> void exchange(coproto::Socket& socket,const T& local,T& remote,bool alice) {
    if(alice) {coproto::sync_wait(socket.send(coproto::copy(local)));coproto::sync_wait(socket.recv(remote));}
    else {coproto::sync_wait(socket.recv(remote));coproto::sync_wait(socket.send(coproto::copy(local)));}
    coproto::sync_wait(socket.flush());
}
void barrier(coproto::Socket& socket,const std::string& tag,bool alice) {
    auto local=hash(tag);Digest remote{};exchange(socket,local,remote,alice);
    if(local!=remote)throw std::runtime_error("session/schedule mismatch");
}
unsigned freePortRange() {
    // ABY creates adjacent worker sockets. Probe on the ACTUAL Linux host,
    // not the Windows launcher; avoid TIME_WAIT from earlier fresh circuits.
    for(unsigned attempt=0;attempt<100;++attempt) {
        std::vector<int> fds;unsigned first=0;bool good=true;
        for(unsigned j=0;j<5;++j) {
            const int fd=::socket(AF_INET,SOCK_STREAM,0);
            if(fd<0) {good=false;break;}
            fds.push_back(fd);sockaddr_in address{};address.sin_family=AF_INET;
            address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);address.sin_port=htons(j?first+j:0);
            if(::bind(fd,reinterpret_cast<sockaddr*>(&address),sizeof(address))!=0) {good=false;break;}
            if(!j) {socklen_t length=sizeof(address);if(::getsockname(fd,reinterpret_cast<sockaddr*>(&address),&length)!=0) {good=false;break;}
                first=ntohs(address.sin_port);if(first>65530) {good=false;break;}}
        }
        for(auto fd:fds)::close(fd);
        if(good)return first;
    }
    throw std::runtime_error("no free ABY port range");
}
struct Score {
    ABYParty party;
    ArithmeticCircuit* ac;
    BooleanCircuit* bc;
    BooleanCircuit* yc;
    bool alice;
    std::vector<std::unique_ptr<share>> arena;
    Score(bool a,int port):party(a?SERVER:CLIENT,"127.0.0.1",port,get_sec_lvl(128),32,1,MT_OT,1000000),alice(a) {
        ac=dynamic_cast<ArithmeticCircuit*>(party.GetSharings()[S_ARITH]->GetCircuitBuildRoutine());
        bc=dynamic_cast<BooleanCircuit*>(party.GetSharings()[S_BOOL]->GetCircuitBuildRoutine());
        yc=dynamic_cast<BooleanCircuit*>(party.GetSharings()[S_YAO]->GetCircuitBuildRoutine());
        if(!ac||!bc||!yc)throw std::runtime_error("circuit setup");
    }
    share* own(share* s) {arena.emplace_back(s);return s;}
    share* constant(std::uint64_t n,unsigned bits=38) {return own(yc->PutCONSGate(n,bits));}
    share* query(std::uint64_t n,unsigned bits) {return own(yc->PutINGate(alice?std::uint64_t{0}:n,bits,CLIENT));}
    share* shared(std::uint64_t n,unsigned bits=1) {
        auto* a=own(yc->PutINGate(alice?n:std::uint64_t{0},bits,SERVER));
        auto* b=own(yc->PutINGate(alice?std::uint64_t{0}:n,bits,CLIENT));
        return own(yc->PutXORGate(a,b));
    }
    share* land(share* a,share* b) {return own(yc->PutANDGate(a,b));}
    share* lor(share* a,share* b) {return own(yc->PutORGate(a,b));}
    share* inv(share* a) {return own(yc->PutINVGate(a));}
    std::pair<share*,share*> evaluate(const Record& v,const Record& q,bool flag,std::uint64_t t) {
        // Same native-add32 scoring layout as the accepted Q16 component.
        auto* dot=own(ac->PutCONSGate(std::uint64_t{0},32));
        for(unsigned j=0;j<50;++j) {
            auto* a=own(ac->PutSharedINGate(v[j],32));
            auto* b=own(ac->PutINGate(alice?std::uint32_t{0}:q[j],32,CLIENT));
            dot=own(ac->PutADDGate(dot,own(ac->PutMULGate(a,b))));
        }
        auto* yd=own(yc->PutA2YGate(dot));
        auto shifted=[&](unsigned offset) {auto wires=constant(0)->get_wires();for(unsigned j=0;j<32;++j)wires[j+offset]=yd->get_wire_id(j);return own(new boolshare(wires,yc));};
        auto* total=own(yc->PutADDGate(shifted(5),shifted(3)));
        for(unsigned j=0;j<6;++j) {
            auto* a=own(yc->PutINGate(alice?std::uint64_t(v[50+j]&1023):std::uint64_t{0},10,SERVER));
            auto* b=own(yc->PutINGate(alice?std::uint64_t{0}:std::uint64_t(v[50+j]&1023),10,CLIENT));
            auto* sum=own(yc->PutADDGate(a,b));
            std::vector<std::uint32_t> wires;for(unsigned k=0;k<9;++k)wires.push_back(sum->get_wire_id(k));
            auto* bucket=own(new boolshare(wires,yc));
            auto* present=own(sum->get_wire_ids_as_share(9));
            auto* eq=own(yc->PutEQGate(bucket,query(q[50+j]&511,9)));
            eq=land(eq,land(present,query((q[50+j]>>9)&1,1)));
            total=own(yc->PutADDGate(total,own(yc->PutMUXGate(constant(units[j]*S2),constant(0),eq))));
        }
        auto* eligible=land(shared(flag),land(shared(v[56]&1),query(q[56],1)));
        auto* positive=own(yc->PutGTGate(total,constant(t+G)));
        auto* negative=inv(own(yc->PutGTGate(total,constant(t-G))));
        return {land(eligible,positive),land(eligible,land(inv(positive),inv(negative)))};
    }
};

int run(bool alice,int port,const std::string& path) {
    const auto start=std::chrono::steady_clock::now();Config c;std::vector<Record> rows;
    std::string header,error;bool valid=true;
    try {
        std::ifstream file(path);if(!std::getline(file,header))throw std::invalid_argument("missing role input");
        std::istringstream parser(header);std::string magic,extra;
        if(!(parser>>magic>>c.nd>>c.nq>>c.cap>>c.ranks>>c.chunk>>c.t>>c.semantic)||parser>>extra||
           magic!="PFM_WEIGHTED_PSI_V1"||!c.nd||c.nd>20000||!c.nq||c.nq>200||!c.cap||c.cap>16||
           !c.ranks||c.ranks>16||!c.chunk||c.chunk>16||c.t<G||c.t>D-G||c.semantic.size()!=64||
           c.semantic.find_first_not_of("0123456789abcdef")!=std::string::npos)throw std::invalid_argument("public header");
        c.patterns=patterns(c.t);
        for(std::size_t j=0;j<(alice?c.nd:c.nq);++j) {std::string s;if(!(file>>s))throw std::invalid_argument("missing record");rows.push_back(decode(s));}
        if(file>>extra)throw std::invalid_argument("extra fields/oracle forbidden");
        for(auto mask:c.patterns)buckets(rows,mask,alice?c.cap:c.ranks);
        // Conservative checked scratch admission; external cgroup limits are
        // still required. Never imply this partial bound is peak memory.
        if(c.nd*c.ranks*(c.cap*B*8+64)>(2ULL<<30))throw std::invalid_argument("native scratch admission exceeds 2 GiB");
    } catch(const std::exception& e) {valid=false;error=e.what();}
    auto socket=coproto::asioConnect("127.0.0.1:"+std::to_string(port),alice);
    const auto configuration=hash(header);Digest remoteConfig{};exchange(socket,configuration,remoteConfig,alice);
    if(remoteConfig!=configuration)throw std::invalid_argument("bilateral input/configuration rejection");
    std::uint64_t chunks=0,scorePairs=0,abyTx=0,abyRx=0;
    // Reveal ONLY the joint admission decision, not the peer's validation bit
    // when our own input is invalid. Fixed graph independent of private data.
    std::array<std::uint64_t,1> endpoint={alice?freePortRange():0},peerEndpoint{};
    exchange(socket,endpoint,peerEndpoint,alice);
    const auto admissionPort=alice?endpoint[0]:peerEndpoint[0];
    if(admissionPort<1024||admissionPort>65530||(alice&&peerEndpoint[0]))throw std::runtime_error("admission endpoint");
    bool admitted=false;
    const auto admissionTx=pfm_transport_sent(),admissionRx=pfm_transport_received();
    {
        Score gc(alice,admissionPort);
        auto* a=gc.own(gc.yc->PutINGate(std::uint64_t(alice&&valid),1,SERVER));
        auto* b=gc.query(valid,1);
        auto* out=gc.own(gc.yc->PutOUTGate(gc.land(a,b),ALL));
        gc.party.ExecCircuit();admitted=out->get_clear_value<std::uint64_t>()!=0;
    }
    abyTx+=pfm_transport_sent()-admissionTx;abyRx+=pfm_transport_received()-admissionRx;
    if(!admitted)throw std::invalid_argument("bilateral input/configuration rejection "+error);
    auto nonce=oc::sysRandomSeed();oc::block peerNonce;exchange(socket,nonce,peerNonce,alice);
    std::string session(reinterpret_cast<const char*>(configuration.data()),configuration.size());
    for(const auto& n:{alice?nonce:peerNonce,alice?peerNonce:nonce})session.append(reinterpret_cast<const char*>(&n),sizeof(n));
    std::vector<std::uint64_t> state(c.nq+1,0); // OWN XOR shares, never clear prefix results.
    for(std::size_t pattern=0;pattern<c.patterns.size();++pattern) {
        const auto mask=c.patterns[pattern];const auto localBuckets=buckets(rows,mask,alice?c.cap:c.ranks);
        const auto ns=c.nd*c.ranks,nr=c.nq;const auto width=c.cap*B;
        oc::Matrix<oc::u8> shares;oc::BitVector flags;std::vector<std::size_t> mapping;
        {
            std::vector<oc::block> keys;keys.reserve(alice?ns:nr);
            auto pushKey=[&](const std::string& k) {
                oc::RandomOracle ro(sizeof(oc::block));ro.Update(session.data(),session.size());
                const auto domain="pfm-weighted-psi-v1:"+std::to_string(pattern)+":";
                ro.Update(domain.data(),domain.size());ro.Update(k.data(),k.size());oc::block value;ro.Final(value);keys.push_back(value);
            };
            if(alice) {
                oc::Matrix<oc::u8> payloads(ns,width);std::memset(payloads.data(),0,ns*width);
                std::size_t index=0;
                for(const auto& [k,list]:localBuckets)for(std::size_t rank=0;rank<c.ranks;++rank) {
                    pushKey(k+":"+std::to_string(rank));
                    for(std::size_t j=0;j<list.size();++j)std::memcpy(&payloads(index,j*B),rows[list[j]].data(),B);
                    ++index;
                }
                while(index<ns)pushKey("dummy-alice:"+std::to_string(index++));
                volePSI::RsCpsiSender sender;volePSI::RsCpsiSender::Sharing out;
                sender.init(ns,nr,width,40,oc::sysRandomSeed(),1,volePSI::ValueShareType::add32);
                coproto::sync_wait(sender.send(keys,payloads,out,socket));
                shares=std::move(out.mValues);flags=std::move(out.mFlagBits);
            } else {
                std::vector<std::string> byRow(nr);
                for(const auto& [k,list]:localBuckets)for(std::size_t rank=0;rank<list.size();++rank)byRow[list[rank]]=k+":"+std::to_string(rank);
                for(std::size_t j=0;j<nr;++j)pushKey(byRow[j].empty()?"dummy-bob:"+std::to_string(j):byRow[j]);
                volePSI::RsCpsiReceiver receiver;volePSI::RsCpsiReceiver::Sharing out;
                receiver.init(ns,nr,width,40,oc::sysRandomSeed(),1,volePSI::ValueShareType::add32);
                coproto::sync_wait(receiver.receive(keys,out,socket));
                shares=std::move(out.mValues);flags=std::move(out.mFlagBits);
                mapping.assign(flags.size(),nr);
                if(out.mMapping.size()!=nr)throw std::runtime_error("receiver map length");
                for(std::size_t j=0;j<nr;++j) {auto bin=out.mMapping[j];if(bin>=mapping.size()||mapping[bin]!=nr)throw std::runtime_error("receiver map collision");mapping[bin]=j;}
            }
        } // Release PSI/OPPRF/payload scratch BEFORE constructing the GC.
        const auto bins=flags.size();
        if(!bins||shares.rows()!=bins||shares.cols()!=width)throw std::runtime_error("share shape");
        for(std::size_t first=0;first<bins;first+=c.chunk) {
            const auto last=std::min(first+c.chunk,bins);
            const bool final=pattern+1==c.patterns.size()&&last==bins;
            barrier(socket,session+":chunk:"+std::to_string(chunks)+":"+std::to_string(bins),alice);
            std::array<std::uint64_t,2> offer={chunks,alice?freePortRange():0},peer{};
            exchange(socket,offer,peer,alice);
            const auto gcPort=alice?offer[1]:peer[1];
            if(peer[0]!=chunks||gcPort<1024||gcPort>65530||(alice&&peer[1]))throw std::runtime_error("invalid circuit endpoint");
            const auto txBefore=pfm_transport_sent(),rxBefore=pfm_transport_received();
            {
                Score gc(alice,gcPort);std::vector<share*> memberships;
                for(std::size_t q=0;q<c.nq;++q)memberships.push_back(gc.shared(state[q]));
                auto* gray=gc.shared(state[c.nq]);
                for(std::size_t bin=first;bin<last;++bin) {
                    Record query{};std::size_t route=c.nq;
                    if(!alice&&mapping[bin]<c.nq) {route=mapping[bin];query=rows[route];}
                    auto* binAccept=gc.constant(0,1);
                    for(std::size_t j=0;j<c.cap;++j) {
                        Record v{};std::memcpy(v.data(),&shares(bin,j*B),B);
                        auto [accept,ambiguous]=gc.evaluate(v,query,flags[bin],c.t);
                        binAccept=gc.lor(binAccept,accept);gray=gc.lor(gray,ambiguous);++scorePairs;
                    }
                    for(std::size_t q=0;q<c.nq;++q)memberships[q]=gc.lor(memberships[q],gc.land(binAccept,gc.query(route==q,1)));
                }
                std::vector<share*> output;
                if(final) {
                    for(auto* v:memberships)output.push_back(gc.own(gc.yc->PutOUTGate(gc.land(v,gc.inv(gray)),CLIENT)));
                    // BOTH roles must build the identical output graph.
                    output.push_back(gc.own(gc.yc->PutOUTGate(gray,ALL)));
                } else {
                    memberships.push_back(gray);
                    for(auto* v:memberships)output.push_back(gc.own(gc.bc->PutSharedOUTGate(gc.own(gc.bc->PutY2BGate(v)))));
                }
                gc.party.ExecCircuit();
                if(final) {
                    const bool aborted=output.back()->get_clear_value<std::uint64_t>()!=0;
                    // No input truth or per-bin values ever appear in output.
                    std::cout<<"RESULT {\"aborted\":"<<(aborted?"true":"false");
                    if(!alice&&!aborted) {std::cout<<",\"membership\":[";for(std::size_t q=0;q<c.nq;++q)std::cout<<(q?",":"")<<output[q]->get_clear_value<std::uint64_t>();std::cout<<"]";}
                    std::cout<<"}\n";
                } else for(std::size_t q=0;q<=c.nq;++q)state[q]=output[q]->get_clear_value<std::uint64_t>();
            }
            abyTx+=pfm_transport_sent()-txBefore;abyRx+=pfm_transport_received()-rxBefore;
            ++chunks;
        }
    }
    coproto::sync_wait(socket.flush());rusage usage{};getrusage(RUSAGE_SELF,&usage);
    std::cout<<"RECEIPT party="<<(alice?1:2)<<" patterns="<<c.patterns.size()<<" chunks="<<chunks<<" score_pairs="<<scorePairs
             <<" psi_sent_pre_close="<<socket.bytesSent()<<" psi_received_pre_close="<<socket.bytesReceived()<<" aby_sent="<<abyTx
             <<" aby_received="<<abyRx<<" peak_rss_kib="<<usage.ru_maxrss
             <<" wall_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()
             <<" scope=weighted_semi_honest_protocol_not_native_Hamming\n";
    return 0;
}
} // namespace wp
int main(int argc,char** argv) {
    try {if(argc!=4)throw std::invalid_argument("role port own-input");const int role=std::stoi(argv[1]),port=std::stoi(argv[2]);
        if((role!=1&&role!=2)||port<1024||port>65000)throw std::invalid_argument("role/port");
        return wp::run(role==1,port,argv[3]);
    } catch(const std::exception& e) {std::cerr<<"REJECT "<<e.what()<<"\n";return 1;}
}
