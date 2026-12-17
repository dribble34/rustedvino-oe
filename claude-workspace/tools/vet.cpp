#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/tokenizer.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <chrono>
static bool vet(const std::string& json, ov::genai::Tokenizer& tok) {
    ov::genai::StructuredOutputConfig soc;
    soc.structural_tags_config = ov::genai::StructuredOutputConfig::StructuralTag(json);
    auto t0 = std::chrono::steady_clock::now();
    try { soc.validate(tok); }
    catch (const std::exception& e) { std::cout << "  REFUSED: " << std::string(e.what()).substr(0, 160) << "\n"; return false; }
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  ok (" << ms << " ms)\n"; return true;
}
int main(int argc, char** argv) {
    ov::genai::Tokenizer tok(argv[1]);
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i]); std::stringstream b; b << f.rdbuf();
        std::cout << argv[i] << "\n"; vet(b.str(), tok);
    }
}
