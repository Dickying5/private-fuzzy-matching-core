#pragma once
// Offline fixture reader ONLY; inputs are not a production wire protocol.
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
struct WeightedCase {std::uint64_t threshold;bool flag;std::string share,query;bool expected;};
struct WeightedFixture {
    std::vector<WeightedCase> cases;bool abortExpected;std::size_t queryCount;
    std::vector<std::uint64_t> route;std::vector<bool> expectedQuery;
};
inline std::uint64_t compact_field(const std::string& bytes,std::size_t at,std::size_t width) {
    if(bytes.size()!=133||width>64||at+width>1061)throw std::invalid_argument("compact field domain");
    std::uint64_t out=0;
    for(std::size_t j=0;j<width;++j)out|=std::uint64_t((static_cast<unsigned char>(bytes[(at+j)/8])>>((at+j)%8))&1)<<j;
    return out;
}
inline WeightedFixture read_weighted_fixture(const std::string& path) {
    constexpr std::uint64_t D=40ULL*(1ULL<<40),G=(D+9999)/10000;
    auto unhex=[](const std::string& s) {
        if(s.size()!=266)throw std::invalid_argument("compact hex length");
        auto digit=[](char c)->int {
            if(c>='0'&&c<='9')return c-'0';
            if(c>='a'&&c<='f')return c-'a'+10;
            throw std::invalid_argument("compact hex encoding");};
        std::string out(133,'\0');
        for(std::size_t j=0;j<out.size();++j)out[j]=static_cast<char>(16*digit(s[2*j])+digit(s[2*j+1]));
        return out;
    };
    WeightedFixture out;std::ifstream in(path);std::string magic;std::size_t count;int aborted;
    if(!(in>>magic>>count>>aborted)||magic!="WEIGHTED_SCORE_FIXTURE_V1"||!count||count>128||(aborted!=0&&aborted!=1))
        throw std::invalid_argument("fixture header");
    out.abortExpected=aborted;out.queryCount=count;
    for(std::size_t j=0;j<count;++j) {
        std::uint64_t t;int flag,expected;std::string a,b;
        if(!(in>>t>>flag>>a>>b>>expected)||t<G||t>D-G||flag<0||flag>1||expected<0||expected>1)
            throw std::invalid_argument("fixture row");
        out.cases.push_back({t,flag!=0,unhex(a),unhex(b),expected!=0});
    }
    if(in>>magic) {
        if(magic!="PRIVATE_ROUTING_V1"||!(in>>out.queryCount)||!out.queryCount||out.queryCount>200)
            throw std::invalid_argument("routing header");
        for(std::size_t j=0;j<count;++j) {
            std::uint64_t index;if(!(in>>index)||index>=out.queryCount)throw std::invalid_argument("routing index");
            out.route.push_back(index);
        }
        for(std::size_t j=0;j<out.queryCount;++j) {
            int expected;if(!(in>>expected)||expected<0||expected>1)throw std::invalid_argument("routing expected bit");
            out.expectedQuery.push_back(expected!=0);
        }
        if(in>>magic)throw std::invalid_argument("trailing routing data");
    }
    return out;
}
