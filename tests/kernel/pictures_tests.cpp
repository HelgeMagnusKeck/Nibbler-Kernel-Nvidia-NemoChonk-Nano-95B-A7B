// pictures_tests.cpp - prompts with pictures, and the picture cache, without a GPU: the tokens a request becomes, what a
// picture is cached by, what is refused and with which sentence, and the way from the pixels to the rows with an encoder
// on the processor: cache, eviction, failures, several requests at once. Needs the model's tokenizer.
#include <atomic>
#include <bit>
#include <thread>

#include "kernel/vision.h"
#include "tests/devdirs.h"
#include "tests/kernel/pictures.h"

using namespace nibbler;
using namespace nano5;
using namespace mediatest;
namespace tk = fp4::text::tekken;

namespace {

std::string g_folder;

// Rows that follow from the patches, so a wrong place or order shows.
class FakeEncoder final : public PictureEncoder {
public:
    FakeEncoder(int64_t rows, int64_t patches) : memory_(static_cast<size_t>(rows * kRowWidth)), rows_(rows), patches_(patches) {}
    ~FakeEncoder() override { ++closed; }
    uint16_t* memory() const override { return const_cast<uint16_t*>(memory_.data()); }
    int64_t rows() const override { return rows_; }
    int64_t max_patch_rows() const override { return patches_; }
    std::string describe() const override { return "a fake"; }
    Result<> encode(const float* p, const fp4::media::Grid& grid, uint16_t* out) override {
        ++calls;
        if (fails) return fail("no rows today");
        constexpr int kValues = fp4::media::kPixtralRow;
        for (int y = 0; y < grid.h / 2; ++y)
            for (int x = 0; x < grid.w / 2; ++x)
                for (int c = 0; c < kRowWidth; ++c)   // one value of the cell's first patch
                    *out++ = static_cast<uint16_t>(std::bit_cast<uint32_t>(p[(2 * y * grid.w + 2 * x) * kValues + c % kValues]) >> 16);
        return {};
    }
    static inline std::atomic<int> calls = 0, closed = 0;
    static inline bool fails = false;

private:
    std::vector<uint16_t> memory_;
    int64_t rows_, patches_;
};
std::unique_ptr<Vision> fake_vision(int64_t rows, int64_t patches = 12100) {
    return std::make_unique<Vision>(std::make_unique<FakeEncoder>(rows, patches));
}

std::unique_ptr<NanoFront> open_front(std::initializer_list<std::pair<const char*, const char*>> set = {}) {
    Options o(options());
    for (const auto& [name, value] : set) check(o.set(name, value).has_value(), name);
    auto f = NanoFront::open({.folder = g_folder, .options = &o}, 1 << 21);
    if (!f) return std::printf("%s\n", f.error().message.c_str()), nullptr;
    return std::move(*f);
}
NanoPrompt& of(const std::unique_ptr<Prompt>& p) { return static_cast<NanoPrompt&>(*p); }

using List = std::vector<const Media*>;
Result<std::unique_ptr<Prompt>> chat(const NanoFront& f, const std::string& request, const List& list) {
    return f.chat(request, {.media = list});
}
std::unique_ptr<Prompt> make(const NanoFront& f, const std::string& request, const List& list) {
    auto p = chat(f, request, list);
    if (check(p.has_value(), "a prompt is made: " + (p ? "" : p.error().message))) return std::move(*p);
    std::exit(1);
}
std::unique_ptr<Prompt> about(const NanoFront& f, const Media& picture) {
    return make(f, ask(picture_part(0) + "," + text_part("What is it?")), {&picture});
}
size_t bytes_of(const NanoPrompt& p, size_t i) { return static_cast<size_t>(int64_t{p.rows[i].gh} * p.rows[i].gw * kRowBytes); }

void prompts() {
    const auto front = open_front();
    const FakePicture a = pattern(64, 64, 1, 11), b = pattern(1000, 700, 3, 13), wide = pattern(3000, 40, 5, 17);
    struct Want {
        const FakePicture& picture;
        int h, w;   // tokens; a cell is 28 x 28 pixels
    };
    for (const Want& w : {Want{a, 3, 3}, Want{b, 25, 36}, Want{wide, 1, 55}}) {
        const auto p = about(*front, w.picture);
        const NanoPrompt& q = of(p);
        check(w.picture.reads == 0, "no pixel is read for the tokens");
        const auto count = [&](int32_t id) { return std::ranges::count(p->ids, id); };
        check(count(tk::kImg) == w.h * w.w && count(tk::kImgBreak) == w.h - 1 && count(tk::kImgEnd) == 1,
              std::format("{} x {}: {} cells, {} row ends", w.picture.width, w.picture.height, count(tk::kImg), count(tk::kImgBreak)));
        check(q.spans.size() == 1 && p->ids[q.spans[0].cell] == tk::kImg, "its place");
    }
    const auto small = open_front({{"image-size", "280"}});
    check(std::ranges::count(about(*small, b)->ids, tk::kImg) == 10 * 7, "image-size 280: 10 x 7");

    const auto two = make(*front, R"({"messages":[{"role":"user","content":[)" + picture_part(1) + "," + text_part("and") + "," +
                                      picture_part(0) + R"(]},{"role":"assistant","content":"Two."},{"role":"user","content":"Why?"}]})",
                          {&a, &b});
    const auto vision = fake_vision(4000);
    check(vision->prepare(of(two), true) && of(two).rows.size() == 2, "two pictures, not in the order of the list");
    check(bytes_of(of(two), 0) == size_t{900} * kRowBytes && bytes_of(of(two), 1) == size_t{9} * kRowBytes, "each its size");
    const auto one = about(*front, a);
    check(vision->prepare(of(one), true) && of(one).rows[0].rows == of(two).rows[1].rows && of(one).rows[0].key == of(two).rows[1].key,
          "the same picture in another place has the same rows and the same key");
    const auto shrunk = about(*small, b);
    check(vision->prepare(of(shrunk), true) && of(shrunk).rows[0].key != of(two).rows[0].key, "at another size it has another key");
}

void refusals() {
    const auto front = open_front(), blind = open_front({{"vision", "off"}});
    const FakePicture a = pattern(64, 64, 1, 11);
    const auto refused = [&](const NanoFront& f, const std::string& request, const List& list, std::string_view says) {
        const auto p = chat(f, request, list);
        check(!p && p.error().fault == Fault::request && has(p.error().message, says),
              std::format("refused with '{}', not '{}'", says, p ? "" : p.error().message));
    };
    const std::string one = ask(picture_part(0) + "," + text_part("x"));
    refused(*blind, one, {&a}, "--no-vision");
    check(blind->chat(ask(text_part("x")), {}).has_value(), "text goes without the encoder");
    refused(*front, one, {}, "'media:0' is not one of the 0 pictures");
    for (const char* url : {"media:", "media:0x", "media:-1", "data:image/png;base64,AAAABBBBCCCCDDDD", "media:99999999999999999999999"})
        refused(*front, ask(std::format(R"({{"type":"image_url","image_url":{{"url":"{}"}}}},)", url) + text_part("x")), {&a},
                "is not one of the 1");
    refused(*front, ask(R"({"type":"video_url","video_url":{"url":"media:0"}},)" + text_part("x")), {&a}, "video");
}

void cache() {
    const auto front = open_front();
    const FakePicture a = pattern(64, 64, 1, 11), b = pattern(64, 64, 2, 12), c = pattern(64, 64, 9, 99), large = pattern(1000, 700, 3, 13);
    {
        const auto vision = fake_vision(20);   // two pictures of 9 rows
        auto p = about(*front, a);
        check(!vision->prepared(of(p)), "a prompt is not prepared before prepare()");
        check(vision->prepare(of(p), true) && a.reads == 1, "the first time its pixels are read");
        const uint64_t first = fnv1a(of(p).rows[0].rows, bytes_of(of(p), 0));
        auto again = about(*front, a);
        const int calls = FakeEncoder::calls;
        check(vision->prepare(of(again), true) && a.reads == 1 && FakeEncoder::calls == calls && of(again).rows[0].rows == of(p).rows[0].rows,
              "the second time they are not, and the rows are the same ones");
        auto fresh = about(*front, a);
        check(vision->prepare(of(fresh), false) && a.reads == 2 && of(fresh).rows[0].rows != of(p).rows[0].rows &&
                  fnv1a(of(fresh).rows[0].rows, bytes_of(of(fresh), 0)) == first, "without the cache everything is made again");
        const VisionStats s = vision->stats();
        check(s.prompts == 3 && s.pictures == 3 && s.hits == 1 && s.misses == 2 && s.encoder_calls == 2 && s.entries == 1 &&
                  s.rows_cached == 9 && s.rows_used == 18 && s.rows == 20, "the counts");
        auto other = about(*front, b);
        const auto full = vision->prepare(of(other), true);
        check(!full && full.error().fault == Fault::busy && has(full.error().message, "--image-cache-mib") && !vision->prepared(of(other)),
              "a full cache asks to try again");
        check(fnv1a(of(p).rows[0].rows, bytes_of(of(p), 0)) == first, "and leaves the others' rows alone");
        fresh.reset();
        check(vision->stats().rows_used == 9 && vision->prepare(of(other), true), "then there is room");
        other.reset(), again.reset();
        const auto third = about(*front, c);
        check(vision->prepare(of(third), true) && vision->stats().evictions == 1 && vision->prepared(of(p)), "what a request holds stays");
        const auto whole = about(*front, large);
        const auto r = vision->prepare(of(whole), true);
        check(!r && r.error().fault == Fault::request && has(r.error().message, "900") && has(r.error().message, "20"),
              "a request larger than the whole cache is refused");
    }
    const auto vision = fake_vision(1000);
    const auto p = about(*front, a);
    FakeEncoder::fails = true;
    const auto r = vision->prepare(of(p), true);
    FakeEncoder::fails = false;
    check(!r && r.error().fault == Fault::broken && has(r.error().message, "no rows today") && vision->stats().rows_used == 0,
          "an encoder that fails is the server's fault, and its rows are free again");
    check(vision->prepare(of(p), true) && vision->prepared(of(p)), "the next try works");
    FakePicture bad = pattern(64, 64, 1, 5);
    bad.error = "the file ends early";
    const auto q = about(*front, bad);
    const auto e = vision->prepare(of(q), true);
    check(!e && e.error().fault == Fault::request && has(e.error().message, "image 1 of the request") &&
              has(e.error().message, "the file ends early"), "what the decoder says arrives");
    const auto later = fake_vision(1000);
    check(!later->prepared(of(p)) && later->prepare(of(p), true) && later->prepared(of(p)), "a model loaded again makes its own rows");
}

void together() {
    const auto front = open_front();
    const auto vision = fake_vision(1500);
    std::vector<std::thread> threads;
    std::atomic<int> wrong = 0, busy = 0, done = 0;
    std::atomic<uint64_t> rows[3] = {};
    for (size_t t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            const FakePicture own[] = {pattern(64, 64, 1, 11), pattern(64, 64, 2, 12), pattern(1000, 700, 3, 13)};
            for (size_t i = 0; i < 12; ++i) {
                const size_t n = (t + i) % 3;
                const auto p = about(*front, own[n]);
                const auto r = vision->prepare(of(p), i % 4 != 0);
                if (!r) { ++(r.error().fault == Fault::busy ? busy : wrong); continue; }
                const uint64_t hash = fnv1a(of(p).rows[0].rows, bytes_of(of(p), 0));
                uint64_t none = 0;
                if (!rows[n].compare_exchange_strong(none, hash) && none != hash) ++wrong;
                ++done;
            }
        });
    for (auto& t : threads) t.join();
    const VisionStats s = vision->stats();
    check(wrong == 0 && done > 0 && s.rows_used == s.rows_cached, "eight threads: every prompt has its picture's rows, none is lost");
    std::printf("together: 96 prompts on 8 threads, %d prepared, %d found the cache full\n", done.load(), busy.load());
}

}  // namespace

int main() {
    g_folder = fp4::model::dev_model_dir();
    if (!open_front()) return 1;
    prompts();
    refusals();
    cache();
    together();
    std::printf("pictures_tests: %d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
