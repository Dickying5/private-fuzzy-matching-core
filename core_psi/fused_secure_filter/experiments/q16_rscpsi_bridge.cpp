// Research transport bridge: real two-process RsCpsi add32 -> OWN local ABY
// fixture. Does not reconstruct payloads/hits or invert sender many-to-one bins.
// This is primitive composition testing, NOT a full private blocking join.
#include <volePSI/RsCpsi.h>
#include <coproto/Socket/AsioSocket.h>
#include <cryptoTools/Crypto/RandomOracle.h>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(std::endian::native==std::endian::little,"canonical add32 word encoding requires little endian");
constexpr std::size_t bytes=228;
constexpr std::uint64_t denominator=40ULL*(1ULL<<32),guard=(denominator+9999)/10000;
struct Row {std::string key,payload;std::uint64_t route;bool expected;};

std::string decode(const std::string& hex) {
    if(hex.size()!=bytes*2)throw std::invalid_argument("payload length");
    auto nibble=[](char c)->unsigned {
        if(c>='0'&&c<='9')return c-'0';
        if(c>='a'&&c<='f')return c-'a'+10;
        throw std::invalid_argument("noncanonical hex");};
    std::string p(bytes,'\0');
    for(std::size_t i=0;i<bytes;++i)p[i]=char(16*nibble(hex[2*i])+nibble(hex[2*i+1]));
    std::array<std::uint32_t,57> w{};std::memcpy(w.data(),p.data(),bytes);
    std::uint64_t norm=0;
    for(unsigned i=0;i<50;++i) {
        if(w[i]>=65536)throw std::invalid_argument("Q16 coordinate domain");
        norm+=std::uint64_t(w[i])*w[i];
    }
    if(norm>1718280017ULL||w[56]>1)throw std::invalid_argument("norm/valid domain");
    for(unsigned i=50;i<56;++i)
        if(w[i]>=1024||(w[i]<512&&w[i]!=0))throw std::invalid_argument("exact word domain");
    return p;
}
std::string hex(const void* data,std::size_t size) {
    std::ostringstream out;out<<std::hex<<std::setfill('0');
    for(std::size_t i=0;i<size;++i)out<<std::setw(2)<<unsigned(static_cast<const unsigned char*>(data)[i]);
    return out.str();
}

int main(int argc,char** argv) {
    if(argc!=5)return 2;
    try {
        const int party=std::stoi(argv[1]),port=std::stoi(argv[2]);const bool alice=party==1;
        if((party!=1&&party!=2)||port<1||port>65535)throw std::invalid_argument("role/port");
        std::ifstream input(argv[3]);std::string magic;
        std::uint64_t ns=0,nr=0,nq=0,threshold=0,abortExpected=0;
        std::vector<Row> rows;std::set<std::string> unique;std::vector<oc::block> keys;
        bool valid=true;std::string error;
        try {
        if(!(input>>magic>>ns>>nr>>nq>>threshold>>abortExpected)||magic!="Q16_NATIVE_INPUT_V1"||
            !ns||ns>4096||!nr||nr>32||!nq||nq>200||threshold<guard||threshold>denominator-guard||abortExpected>1)
            throw std::invalid_argument("bounded primitive input header");
        const auto count=alice?ns:nr;
        for(std::uint64_t i=0;i<count;++i) {
            std::string key,p;std::uint64_t route=0,expected=0;
            if(!(input>>key>>p>>route>>expected)||key.size()>128||route>=nq||expected>1||!unique.insert(key).second)
                throw std::invalid_argument("row domain/duplicate key");
            rows.push_back({key,decode(p),route,expected!=0});
            oc::RandomOracle ro(sizeof(oc::block));const std::string domain="pfm-q16-add32-primitive-v1:";
            ro.Update(domain.data(),domain.size());ro.Update(key.data(),key.size());
            oc::block k;ro.Final(k);keys.push_back(k);
        }
        std::string trailing;if(input>>trailing)throw std::invalid_argument("trailing input");
        } catch(const std::exception& e) {valid=false;error=e.what();}
        auto socket=coproto::asioConnect("127.0.0.1:"+std::to_string(port),alice);
        const std::array<std::uint64_t,8> local={0x5131364144443332ULL,ns,nr,nq,threshold,abortExpected,bytes,valid?1ULL:0ULL};
        std::array<std::uint64_t,8> remote{};
        if(alice) {coproto::sync_wait(socket.send(coproto::copy(local)));coproto::sync_wait(socket.recv(remote));}
        else {coproto::sync_wait(socket.recv(remote));coproto::sync_wait(socket.send(coproto::copy(local)));}
        coproto::sync_wait(socket.flush());
        if(!valid||!remote.back()||remote!=local)throw std::invalid_argument("public configuration/input rejection "+error);
        oc::Matrix<oc::u8> values;oc::BitVector flags;std::vector<std::uint64_t> binToRow;
        if(alice) {
            oc::Matrix<oc::u8> payloads(ns,bytes);
            for(std::size_t i=0;i<rows.size();++i)std::memcpy(&payloads(i,0),rows[i].payload.data(),bytes);
            volePSI::RsCpsiSender sender;volePSI::RsCpsiSender::Sharing shares;
            sender.init(ns,nr,bytes,40,oc::sysRandomSeed(),1,volePSI::ValueShareType::add32);
            coproto::sync_wait(sender.send(keys,payloads,shares,socket));
            flags=std::move(shares.mFlagBits);values=std::move(shares.mValues);
        } else {
            volePSI::RsCpsiReceiver receiver;volePSI::RsCpsiReceiver::Sharing shares;
            receiver.init(ns,nr,bytes,40,oc::sysRandomSeed(),1,volePSI::ValueShareType::add32);
            coproto::sync_wait(receiver.receive(keys,shares,socket));
            flags=std::move(shares.mFlagBits);values=std::move(shares.mValues);
            binToRow.assign(flags.size(),nr);
            if(shares.mMapping.size()!=nr)throw std::runtime_error("receiver mapping shape");
            for(std::uint64_t row=0;row<nr;++row) {
                auto bin=shares.mMapping[row];
                if(bin>=binToRow.size()||binToRow[bin]!=nr)throw std::runtime_error("noninjective receiver mapping");
                binToRow[bin]=row;
            }
        }
        coproto::sync_wait(socket.flush());
        const auto bins=flags.size();
        if(!bins||bins>128||values.rows()!=bins||values.cols()!=bytes)throw std::runtime_error("bounded share shape");
        std::ofstream output(argv[4]);if(!output)throw std::runtime_error("private share output unavailable");
        const std::string blank(bytes*2,'0');std::vector<std::uint64_t> routes(bins,0),expected(nq,0);
        output<<"WEIGHTED_SCORE_ADD32_Q16_V1 "<<bins<<" "<<abortExpected<<"\n";
        for(std::uint64_t bin=0;bin<bins;++bin) {
            const bool mapped=!alice&&binToRow[bin]<nr;
            const Row* row=mapped?&rows[binToRow[bin]]:nullptr;
            output<<threshold<<" "<<unsigned(flags[bin])<<" "<<hex(&values(bin,0),bytes)<<" "
                  <<(row?hex(row->payload.data(),bytes):blank)<<" "<<(row&&row->expected)<<"\n";
            if(row) {routes[bin]=row->route;expected[row->route]|=row->expected&&!abortExpected;}
        }
        output<<"PRIVATE_ROUTING_V1 "<<nq<<"\n";
        for(auto r:routes)output<<r<<" ";
        output<<"\n";
        for(auto e:expected)output<<e<<" ";
        output<<"\n";
        output.close();if(!output)throw std::runtime_error("share file write failed");
        std::cout<<"PASS NATIVE_Q16_ADD32_BRIDGE party="<<party<<" bins="<<bins
                 <<" sent_bytes="<<socket.bytesSent()<<" received_bytes="<<socket.bytesReceived()
                 <<" scope=RsCpsi_primitive_no_blocking_join_no_payload_opening\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<"REJECT "<<e.what()<<"\n";return 1;}
}
