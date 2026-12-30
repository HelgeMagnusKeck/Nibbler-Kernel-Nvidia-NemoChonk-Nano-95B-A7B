// pictures.h - for the tests of pictures through the kernel: checks, pictures that are made instead of decoded, and the
// requests around them.
#pragma once

#include <cstdint>
#include <cstdio>
#include <format>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "sdk/api/kernel.h"

namespace mediatest {

inline int checks = 0, failed = 0;
inline bool check(bool ok, std::string_view what) {
    ++checks;
    if (!ok && ++failed <= 30) std::printf("FAILED %.*s\n", static_cast<int>(what.size()), what.data());
    return ok;
}
inline bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

inline uint64_t fnv1a(const void* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// A picture whose pixels `make` gives.
class FakePicture final : public nibbler::Media {
public:
    using Make = std::function<std::vector<uint8_t>()>;
    FakePicture(int w, int h, uint64_t hash, Make make) : make_(std::move(make)) { width = w, height = h, content = hash; }
    nibbler::Result<> read(std::span<const int64_t>, const std::function<void(std::span<const uint8_t>)>& frame) const override {
        ++reads;
        if (!error.empty()) return nibbler::fail("{}", error);
        frame(make_());
        return {};
    }
    mutable int reads = 0;
    std::string error;   // what read() fails with

private:
    Make make_;
};

// A pattern that depends on `seed`.
inline FakePicture pattern(int w, int h, uint32_t seed, uint64_t hash) {
    return {w, h, hash, [=] {
                std::vector<uint8_t> rgb;
                rgb.reserve(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        const uint32_t v = (static_cast<uint32_t>(x) * 7u + static_cast<uint32_t>(y) * 13u) ^ (seed * 2654435761u);
                        rgb.push_back(static_cast<uint8_t>(x)), rgb.push_back(static_cast<uint8_t>(v >> 8)), rgb.push_back(static_cast<uint8_t>(v));
                    }
                return rgb;
            }};
}

// 640 x 400, white: a red circle on the left, a blue square on the right.
inline FakePicture shapes() {
    return {640, 400, 0x5ea9e5, [] {
                std::vector<uint8_t> rgb(640 * 400 * 3, 255);
                for (int y = 0; y < 400; ++y)
                    for (int x = 0; x < 640; ++x) {
                        uint8_t* p = rgb.data() + (y * 640 + x) * 3;
                        if ((x - 160) * (x - 160) + (y - 200) * (y - 200) <= 100 * 100) p[0] = 220, p[1] = 20, p[2] = 20;
                        if (x >= 380 && x <= 580 && y >= 100 && y <= 300) p[0] = 20, p[1] = 40, p[2] = 220;
                    }
                return rgb;
            }};
}

inline std::string picture_part(int n) {
    return std::format(R"({{"type":"image_url","image_url":{{"url":"media:{}"}}}})", n);
}
inline std::string text_part(std::string_view text) { return std::format(R"({{"type":"text","text":"{}"}})", text); }
inline std::string ask(const std::string& parts, std::string_view more = "") {
    return std::format(R"({{"messages":[{{"role":"user","content":[{}]}}]{}}})", parts, more);
}

}  // namespace mediatest
