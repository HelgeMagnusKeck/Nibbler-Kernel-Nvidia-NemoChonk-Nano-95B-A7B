// encoder.cpp - the image encoder as the picture cache uses it (vision.h): vision/ on a stream of its own, and the picture
// cache's memory. That is pinned system memory the GPU maps, as the encoder's weights are: the GPU's own is left to the
// conversations, and a row is written once and read once per prompt.
#include <format>

#include "kernel/vision.h"
#include "sdk/nvidia/device.h"
#include "sdk/nvidia/stream.h"
#include "vision/pixtral.h"

namespace nano5 {

using namespace nibbler;
namespace vision = fp4::vision;

namespace {

class GpuEncoder final : public PictureEncoder {
public:
    static Result<std::unique_ptr<PictureEncoder>> open(const std::string& folder, const VisionSettings& s) {
        NIBBLER_TRY(gpu::attach());
        std::unique_ptr<GpuEncoder> e(new GpuEncoder);
        auto stream = gpu::Stream::create(0);   // the engine's rounds go first: their stream has the highest priority
        if (!stream) return std::unexpected(stream.error());
        e->stream_ = std::move(*stream);
        vision::PixtralOptions o;
        o.model_dir = std::u8string(folder.begin(), folder.end());
        o.max_rows = static_cast<int>(s.patch_rows());
        auto tower = vision::Pixtral::load(o, e->stream_.get());
        if (!tower) return std::unexpected(tower.error());
        e->tower_ = std::move(*tower);
        if (e->tower_->config().lm_width != kRowWidth)
            return fail("the image encoder writes rows of {} values, not {}", e->tower_->config().lm_width, kRowWidth);
        const uint64_t weights = e->tower_->weight_bytes(), work = e->tower_->workspace_bytes();
        const bool host = e->tower_->weights_on_host();
        e->note(static_cast<int64_t>(work + (host ? 0 : weights)), static_cast<int64_t>(host ? weights : 0));
        const int64_t bytes = s.cache_rows * kRowBytes;
        NIBBLER_CUDA(cudaHostAlloc(&e->host_, static_cast<size_t>(bytes), cudaHostAllocMapped | cudaHostAllocPortable));
        NIBBLER_CUDA(cudaHostGetDevicePointer(&e->memory_, e->host_, 0));
        e->note(0, bytes);
        e->rows_ = s.cache_rows;
        return e;
    }
    ~GpuEncoder() override {
        if (stream_.get()) (void)stream_.sync();
        if (host_) cudaFreeHost(host_);
        gpu::note_held(-device_, -pinned_);
    }

    uint16_t* memory() const override { return static_cast<uint16_t*>(memory_); }
    int64_t rows() const override { return rows_; }
    int64_t max_patch_rows() const override { return tower_->max_rows(); }
    std::string describe() const override {
        constexpr double kGiB = 1 << 30;
        return std::format("weights {:.2f} GiB in {}, work memory {:.2f} GiB for {} patches, picture cache {} MiB in pinned "
                           "RAM, loaded in {:.1f} s", static_cast<double>(tower_->weight_bytes()) / kGiB,
                           tower_->weights_on_host() ? "pinned RAM" : "GPU memory",
                           static_cast<double>(tower_->workspace_bytes()) / kGiB, tower_->max_rows(), rows_ * kRowBytes >> 20,
                           tower_->load_seconds());
    }

    Result<> encode(const float* patches, const fp4::media::Grid& grid, uint16_t* out) override {
        NIBBLER_TRY(tower_->encode(patches, grid.h, grid.w, out, stream_.get()));
        return stream_.sync();   // the engine reads rows that are complete
    }

private:
    GpuEncoder() = default;
    void note(int64_t device, int64_t pinned) {
        gpu::note_held(device, pinned);
        device_ += device, pinned_ += pinned;
    }

    gpu::Stream stream_;
    std::unique_ptr<vision::Pixtral> tower_;
    void *host_ = nullptr, *memory_ = nullptr;   // the picture cache as the processor and as the GPU address it
    int64_t rows_ = 0, device_ = 0, pinned_ = 0;
};

}  // namespace

Result<std::unique_ptr<PictureEncoder>> open_encoder(const std::string& folder, const VisionSettings& settings) {
    return GpuEncoder::open(folder, settings);
}

}  // namespace nano5
