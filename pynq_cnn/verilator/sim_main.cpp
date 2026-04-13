#include <verilated.h>
#include "Vgenre_cnn_top.h"
#include "Vgenre_cnn_top___024root.h"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kFramePixels = 128u * 128u;

uint32_t get_u_bits(const WData* data, int lsb, int width) {
    uint32_t out = 0u;
    for (int b = 0; b < width; ++b) {
        const int bit_idx = lsb + b;
        const int word = bit_idx >> 5;
        const int bit = bit_idx & 31;
        out |= ((data[word] >> bit) & 1u) << b;
    }
    return out;
}

int32_t sign_extend(uint32_t v, int bits) {
    const uint32_t sign = 1u << (bits - 1);
    const uint32_t mask = (1u << bits) - 1u;
    v &= mask;
    return (v & sign) ? static_cast<int32_t>(v | ~mask) : static_cast<int32_t>(v);
}

void dump_debug(Vgenre_cnn_top* dut) {
    auto* root = dut->rootp;
    std::cout << "DEBUG GAP ";
    for (int ch = 0; ch < 8; ++ch) {
        const uint32_t u = get_u_bits(root->genre_cnn_top__DOT__gap_data.data(), ch * 12, 12);
        std::cout << u;
        if (ch != 7) std::cout << ",";
    }
    std::cout << "\n";

    std::cout << "DEBUG FC ";
    for (int oc = 0; oc < 10; ++oc) {
        const uint32_t u = get_u_bits(root->genre_cnn_top__DOT__fc_data.data(), oc * 20, 20);
        std::cout << sign_extend(u, 20);
        if (oc != 9) std::cout << ",";
    }
    std::cout << "\n";
}

struct StageStats {
    int32_t c1_min = 0, c1_max = 0;
    int32_t c2_min = 0, c2_max = 0;
    int32_t c3_min = 0, c3_max = 0;
    uint32_t p1_max = 0, p2_max = 0, p3_max = 0, gap_max = 0;
};

void update_stage_stats(Vgenre_cnn_top* dut, StageStats& st) {
    auto* root = dut->rootp;
    if (root->genre_cnn_top__DOT__c1_valid) {
        for (int ch = 0; ch < 16; ++ch) {
            const int32_t v = sign_extend(get_u_bits(root->genre_cnn_top__DOT__c1_data.data(), ch * 12, 12), 12);
            if (v < st.c1_min) st.c1_min = v;
            if (v > st.c1_max) st.c1_max = v;
        }
    }
    if (root->genre_cnn_top__DOT__p1_valid) {
        for (int ch = 0; ch < 16; ++ch) {
            const uint32_t v = get_u_bits(root->genre_cnn_top__DOT__p1_data.data(), ch * 12, 12);
            if (v > st.p1_max) st.p1_max = v;
        }
    }
    if (root->genre_cnn_top__DOT__c2_valid) {
        for (int ch = 0; ch < 32; ++ch) {
            const int32_t v = sign_extend(get_u_bits(root->genre_cnn_top__DOT__c2_data.data(), ch * 12, 12), 12);
            if (v < st.c2_min) st.c2_min = v;
            if (v > st.c2_max) st.c2_max = v;
        }
    }
    if (root->genre_cnn_top__DOT__p2_valid) {
        for (int ch = 0; ch < 32; ++ch) {
            const uint32_t v = get_u_bits(root->genre_cnn_top__DOT__p2_data.data(), ch * 12, 12);
            if (v > st.p2_max) st.p2_max = v;
        }
    }
    if (root->genre_cnn_top__DOT__c3_valid) {
        for (int ch = 0; ch < 64; ++ch) {
            const int32_t v = sign_extend(get_u_bits(root->genre_cnn_top__DOT__c3_data.data(), ch * 12, 12), 12);
            if (v < st.c3_min) st.c3_min = v;
            if (v > st.c3_max) st.c3_max = v;
        }
    }
    if (root->genre_cnn_top__DOT__p3_valid) {
        for (int ch = 0; ch < 64; ++ch) {
            const uint32_t v = get_u_bits(root->genre_cnn_top__DOT__p3_data.data(), ch * 12, 12);
            if (v > st.p3_max) st.p3_max = v;
        }
    }
    if (root->genre_cnn_top__DOT__gap_valid) {
        for (int ch = 0; ch < 64; ++ch) {
            const uint32_t v = get_u_bits(root->genre_cnn_top__DOT__gap_data.data(), ch * 12, 12);
            if (v > st.gap_max) st.gap_max = v;
        }
    }
}

void dump_stage_stats(const StageStats& st) {
    std::cout << "DEBUG STATS "
              << "c1[min,max]=" << st.c1_min << "," << st.c1_max
              << " p1_max=" << st.p1_max
              << " c2[min,max]=" << st.c2_min << "," << st.c2_max
              << " p2_max=" << st.p2_max
              << " c3[min,max]=" << st.c3_min << "," << st.c3_max
              << " p3_max=" << st.p3_max
              << " gap_max=" << st.gap_max
              << "\n";
}

bool ends_with(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    return s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string strip_comment(const std::string& line) {
    std::size_t p = line.find("//");
    if (p == std::string::npos) return line;
    return line.substr(0, p);
}

std::vector<uint8_t> load_mem_hex(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open frame file: " + path);
    }

    std::vector<uint8_t> data;
    std::string line;
    while (std::getline(in, line)) {
        line = strip_comment(line);
        std::stringstream ss(line);
        std::string tok;
        while (ss >> tok) {
            if (tok.empty()) continue;
            if (tok.size() > 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
                tok = tok.substr(2);
            }
            unsigned int v = 0;
            std::stringstream hs;
            hs << std::hex << tok;
            if (!(hs >> v)) {
                throw std::runtime_error("Bad hex token in frame file: " + tok);
            }
            data.push_back(static_cast<uint8_t>(v & 0xFFu));
        }
    }

    return data;
}

std::vector<uint8_t> load_raw_bin(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open frame file: " + path);
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<uint8_t> load_frame(const std::string& path) {
    std::vector<uint8_t> frame = ends_with(path, ".mem") ? load_mem_hex(path) : load_raw_bin(path);
    if (frame.size() != kFramePixels) {
        std::stringstream err;
        err << "Frame must contain exactly " << kFramePixels
            << " bytes, got " << frame.size();
        throw std::runtime_error(err.str());
    }
    return frame;
}

void tick(Vgenre_cnn_top* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

void usage(const char* argv0) {
    std::cerr << "Usage: " << argv0
              << " --frame <frame.mem|frame.bin> [--max-cycles N]\n";
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    std::string frame_path;
    uint64_t max_cycles = 3000000ull;
    bool debug_dump = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--frame" && i + 1 < argc) {
            frame_path = argv[++i];
        } else if (arg == "--max-cycles" && i + 1 < argc) {
            max_cycles = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if (arg == "--debug") {
            debug_dump = true;
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            usage(argv[0]);
            return 2;
        }
    }

    if (frame_path.empty()) {
        usage(argv[0]);
        return 2;
    }

    try {
        const std::vector<uint8_t> frame = load_frame(frame_path);

        auto* dut = new Vgenre_cnn_top;
        StageStats stats;

        dut->clk = 0;
        dut->rst_n = 0;
        dut->s_axis_tdata = 0;
        dut->s_axis_tvalid = 0;
        dut->s_axis_tlast = 0;
        dut->s_axil_araddr = 0;
        dut->s_axil_arvalid = 0;
        dut->s_axil_rready = 1;
        dut->eval();

        for (int i = 0; i < 8; ++i) { tick(dut); if (debug_dump) update_stage_stats(dut, stats); }
        dut->rst_n = 1;
        for (int i = 0; i < 2; ++i) { tick(dut); if (debug_dump) update_stage_stats(dut, stats); }

        for (std::size_t i = 0; i < frame.size(); ++i) {
            dut->s_axis_tvalid = 1;
            dut->s_axis_tdata = frame[i];
            dut->s_axis_tlast = (i + 1u == frame.size()) ? 1 : 0;
            tick(dut);
            if (debug_dump) update_stage_stats(dut, stats);
        }

        dut->s_axis_tvalid = 0;
        dut->s_axis_tdata = 0;
        dut->s_axis_tlast = 0;

        uint64_t wait_cycles = 0;
        while (!Verilated::gotFinish() && wait_cycles < max_cycles && dut->done_out == 0) {
            tick(dut);
            if (debug_dump) update_stage_stats(dut, stats);
            ++wait_cycles;
        }

        if (dut->done_out) {
            if (debug_dump) {
                dump_stage_stats(stats);
                dump_debug(dut);
            }
            std::cout << "DONE 1\n";
            std::cout << "GENRE " << static_cast<unsigned>(dut->genre_out) << "\n";
            std::cout << "WAIT_CYCLES " << wait_cycles << "\n";
            delete dut;
            return 0;
        }

        std::cout << "DONE 0\n";
        std::cout << "GENRE " << static_cast<unsigned>(dut->genre_out) << "\n";
        std::cout << "WAIT_CYCLES " << wait_cycles << "\n";
        std::cerr << "Timeout waiting for done_out\n";
        delete dut;
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
